"""
Joint Pairwise + Random Projections Maximum Entropy Model (CombinedMERPModel)
for binary neural population activity x in {0, 1}^N.

Unified physics sign convention (matching RPModel):
    P(x) = exp(-E_total(x)) / Z

where:
    E_total(x) = E_rp(x) - E_pw(x)
               = sum_{k=1}^M lambda_k * h_k(x)
                 - (sum_{i=1}^N h_i * x_i + sum_{1 <= i < j <= N} J_{ij} * x_i * x_j)

with h_k(x) = I(sum_j A_{kj} x_j - theta_k > 0) in {0, 1}.

Exact NLL gradients (minimizing NLL = <E_total(x)>_data + log Z):
    grad_lambda  NLL = <h(x)>_data    - <h(x)>_model
    grad_factors NLL = <f_pw(x)>_model - <f_pw(x)>_data
"""

from typing import Optional, Tuple, Union

import numpy as np
from scipy.stats import beta
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class CombinedMERPModel(nn.Module):
    """
    Joint Maximum Entropy model combining Pairwise (1st + 2nd order) and
    Random Projection (RP) features in a single energy function:
        E_total(x) = H(x) @ lambdas - (x @ h + sum_{i<j} J_{ij} x_i x_j)
        P(x) = exp(-E_total(x)) / Z
    """

    def __init__(
        self,
        n_neurons: int,
        n_projections: int,
        indegree: float = 5.0,
        theta: Optional[Union[float, torch.Tensor]] = None,
        non_zero_init: bool = False,
        given_factors: Optional[torch.Tensor] = None,
        given_lambdas: Optional[torch.Tensor] = None,
        given_A: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        if n_neurons <= 0:
            raise ValueError(f"n_neurons must be positive, got {n_neurons}")
        if n_projections <= 0:
            raise ValueError(f"n_projections must be positive, got {n_projections}")

        self.n_neurons = n_neurons
        self.size = n_neurons  # alias for PairwiseMEModel compatibility
        self.n_projections = n_projections
        self.indegree = indegree
        self.num_pw_factors = n_neurons + (n_neurons * (n_neurons - 1) // 2)
        self.num_total_features = self.num_pw_factors + n_projections

        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        # 1. Pairwise learnable parameters: factors = [h_1..h_N, J_{1,2}..J_{N-1,N}]
        if given_factors is None:
            if non_zero_init:
                initial_factors = torch.randn(self.num_pw_factors, dtype=torch.float32) * 0.01
            else:
                initial_factors = torch.zeros(self.num_pw_factors, dtype=torch.float32)
        else:
            initial_factors = given_factors.clone().detach().to(torch.float32)
            if initial_factors.shape != (self.num_pw_factors,):
                raise ValueError(
                    f"given_factors must have shape ({self.num_pw_factors},), "
                    f"got {tuple(initial_factors.shape)}"
                )
        self.factors = nn.Parameter(initial_factors)

        # 2. RP learnable readout parameters: lambdas in R^M
        if given_lambdas is None:
            if non_zero_init:
                initial_lambdas = torch.randn(n_projections, dtype=torch.float32) * 0.01
            else:
                initial_lambdas = torch.zeros(n_projections, dtype=torch.float32)
        else:
            initial_lambdas = given_lambdas.clone().detach().to(torch.float32)
            if initial_lambdas.shape != (n_projections,):
                raise ValueError(
                    f"given_lambdas must have shape ({n_projections},), "
                    f"got {tuple(initial_lambdas.shape)}"
                )
        self.lambdas = nn.Parameter(initial_lambdas)

        # 3. Fixed sparse random projection matrix A (M, N)
        if given_A is not None:
            A = given_A.clone().detach().to(torch.float32)
            if A.shape != (n_projections, n_neurons):
                raise ValueError(
                    f"given_A must have shape ({n_projections}, {n_neurons}), "
                    f"got {tuple(A.shape)}"
                )
            connection_mask = (A != 0).to(torch.float32)
        else:
            p_connect = float(np.clip(indegree / n_neurons, 0.0, 1.0))
            connection_mask = torch.bernoulli(
                torch.full((n_projections, n_neurons), p_connect, dtype=torch.float32)
            )
            raw_weights = torch.randn(n_projections, n_neurons, dtype=torch.float32) + 1.0
            A = connection_mask * raw_weights

        # Precompute sparse connected projections per neuron for incremental Gibbs
        self.connected_projections = [
            torch.nonzero(connection_mask[:, j], as_tuple=False).squeeze(1).to(self.device)
            for j in range(n_neurons)
        ]

        # 4. Fixed activation threshold theta (scalar or shape (M,))
        if theta is None:
            theta_tensor = torch.tensor(0.1 * indegree, dtype=torch.float32)
        elif isinstance(theta, torch.Tensor):
            theta_tensor = theta.clone().detach().to(torch.float32)
            if theta_tensor.ndim > 1 or (
                theta_tensor.ndim == 1 and theta_tensor.shape[0] != n_projections
            ):
                raise ValueError(
                    f"theta tensor must be scalar or have shape ({n_projections},), "
                    f"got {tuple(theta_tensor.shape)}"
                )
        else:
            theta_tensor = torch.tensor(float(theta), dtype=torch.float32)

        # Register fixed buffers (move with .to() and saved in state_dict)
        self.register_buffer("A", A)
        self.register_buffer("theta", theta_tensor)
        triu_idx = torch.triu_indices(n_neurons, n_neurons, offset=1)
        self.register_buffer("_triu_row", triu_idx[0])
        self.register_buffer("_triu_col", triu_idx[1])

        self.to(self.device)

        # Lazily populated caches for exact 2^N enumeration (N <= 20)
        self._all_words_tensor: Optional[torch.Tensor] = None
        self._all_words_features: Optional[torch.Tensor] = None
        self._cached_probs: Optional[torch.Tensor] = None
        self.log_z: Optional[float] = None

    # ------------------------------------------------------------------
    # 1. Exact Enumeration & N <= 20 Gating
    # ------------------------------------------------------------------

    @property
    def all_words_tensor(self) -> torch.Tensor:
        """Lazily construct and cache all 2^N binary states for exact inference (N <= 20)."""
        if self.n_neurons > 20:
            raise RuntimeError(
                f"Exact 2^N state enumeration (all_words_tensor) is disabled for "
                f"n_neurons={self.n_neurons} (> 20) to prevent OOM. Use Gibbs/AIS methods instead."
            )
        target_device = self.lambdas.device
        target_dtype = self.lambdas.dtype
        if (
            self._all_words_tensor is None
            or self._all_words_tensor.device != target_device
            or self._all_words_tensor.dtype != target_dtype
        ):
            states = torch.arange(1 << self.n_neurons, device=target_device, dtype=torch.long)
            bits = torch.arange(self.n_neurons - 1, -1, -1, device=target_device)
            self._all_words_tensor = ((states.unsqueeze(1) >> bits) & 1).to(target_dtype)
            self._all_words_features = None
        return self._all_words_tensor

    @property
    def all_words_features(self) -> torch.Tensor:
        """Lazily compute and cache RP features H(x) for all 2^N binary states (N <= 20)."""
        words = self.all_words_tensor
        if (
            self._all_words_features is None
            or self._all_words_features.device != words.device
            or self._all_words_features.dtype != words.dtype
        ):
            self._all_words_features = self.compute_rp_features(words)
        return self._all_words_features

    def compute_log_partition_function(self, chunk_size: int = 65536) -> torch.Tensor:
        """
        Compute exact log Z = log sum_{x in {0,1}^N} exp(-E_total(x)) for N <= 20.
        Uses row chunking automatically when 2^N * M is large.
        """
        words = self.all_words_tensor
        num_states = words.shape[0]
        if num_states * self.n_projections > 50_000_000:
            energies = torch.cat(
                [
                    self.energy(words[start : start + chunk_size])
                    for start in range(0, num_states, chunk_size)
                ],
                dim=0,
            )
        else:
            energies = self.energy(words, rp_features=self.all_words_features)

        log_z = torch.logsumexp(-energies, dim=0)
        self._cached_probs = torch.exp(-energies - log_z).detach()
        self.log_z = float(log_z.detach().item())
        return log_z

    def get_exact_marginals(self, use_cached: bool = False) -> torch.Tensor:
        """
        Compute exact model marginals [<x_i>, <x_i x_j>, <h_k(x)>] of shape
        (N + N*(N-1)//2 + M,) by summing over all 2^N states (N <= 20).
        """
        words = self.all_words_tensor
        if use_cached and self._cached_probs is not None:
            probs = self._cached_probs
        else:
            log_z = self.compute_log_partition_function()
            probs = self._cached_probs
            del log_z

        # Pairwise exact marginals via weighted second-moment matrix
        second_moments = torch.matmul(words.t(), words * probs.unsqueeze(1))
        means = torch.diagonal(second_moments)
        pairs = second_moments[self._triu_row, self._triu_col]

        # RP exact marginals (chunked if 2^N * M is large)
        num_states = words.shape[0]
        if num_states * self.n_projections > 50_000_000:
            rp_margs = torch.zeros(self.n_projections, dtype=probs.dtype, device=probs.device)
            chunk_size = 65536
            for start in range(0, num_states, chunk_size):
                end = min(start + chunk_size, num_states)
                h_chunk = self.compute_rp_features(words[start:end])
                rp_margs += torch.matmul(probs[start:end], h_chunk)
        else:
            rp_margs = torch.matmul(probs, self.all_words_features)

        return torch.cat((means, pairs, rp_margs))

    # ------------------------------------------------------------------
    # 2. Weight Helpers, Features & Joint Energy Function
    # ------------------------------------------------------------------

    def get_symmetric_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return (h, J_sym) from self.factors, where h has shape (N,) and
        J_sym has shape (N, N) symmetric with zeros on the diagonal.
        """
        h = self.factors[: self.n_neurons]
        J_sym = torch.zeros(
            (self.n_neurons, self.n_neurons),
            dtype=self.factors.dtype,
            device=self.factors.device,
        )
        if self._triu_row.numel() > 0:
            j_vals = self.factors[self.n_neurons :]
            J_sym[self._triu_row, self._triu_col] = j_vals
            J_sym[self._triu_col, self._triu_row] = j_vals
        return h, J_sym

    def split_marginals(
        self, marginals: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split concatenated marginals of shape (num_pw + M,) into (pw_marginals, rp_marginals)."""
        return marginals[: self.num_pw_factors], marginals[self.num_pw_factors :]

    def compute_pairwise_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute per-sample pairwise feature vectors f_pw(x) = [x_1..x_N, x_1*x_2..x_{N-1}*x_N]
        of shape (B, N + N*(N-1)//2).
        """
        x = x.to(self.factors.device, dtype=self.factors.dtype)
        if self._triu_row.numel() == 0:
            return x
        pairs = x[:, self._triu_row] * x[:, self._triu_col]
        return torch.cat((x, pairs), dim=1)

    def get_empirical_pairwise_marginals(self, samples: torch.Tensor) -> torch.Tensor:
        """
        Compute empirical pairwise marginals [<x_i>, <x_i x_j>] of shape (N + N*(N-1)//2,)
        efficiently via X^T @ X / T.
        """
        samples = samples.to(self.factors.device, dtype=self.factors.dtype)
        means = torch.mean(samples, dim=0)
        if self._triu_row.numel() == 0:
            return means
        co_occ = torch.matmul(samples.t(), samples) / samples.shape[0]
        pairs = co_occ[self._triu_row, self._triu_col]
        return torch.cat((means, pairs))

    def compute_rp_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute binary RP features H(x) = I(X @ A^T - theta > 0) of shape (B, M)."""
        x = x.to(self.A.device, dtype=self.A.dtype)
        z_pre = torch.matmul(x, self.A.t()) - self.theta
        return (z_pre > 0).to(self.lambdas.dtype)

    def compute_features(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for compute_rp_features(x) for RPModel API parity."""
        return self.compute_rp_features(x)

    def get_empirical_rp_marginals(
        self, samples: torch.Tensor, chunk_size: int = 65536
    ) -> torch.Tensor:
        """Compute empirical RP feature means <h_k(x)>_data of shape (M,)."""
        samples = samples.to(self.device, dtype=self.lambdas.dtype)
        if samples.shape[0] * self.n_projections > 50_000_000:
            total = torch.zeros(self.n_projections, dtype=self.lambdas.dtype, device=self.device)
            for start in range(0, samples.shape[0], chunk_size):
                total += self.compute_rp_features(samples[start : start + chunk_size]).sum(dim=0)
            return total / samples.shape[0]
        return torch.mean(self.compute_rp_features(samples), dim=0)

    def compute_empirical_marginals(self, samples: torch.Tensor) -> torch.Tensor:
        """Compute full concatenated empirical marginals [<x_i>, <x_i x_j>, <h_k(x)>]."""
        pw_emp = self.get_empirical_pairwise_marginals(samples)
        rp_emp = self.get_empirical_rp_marginals(samples)
        return torch.cat((pw_emp, rp_emp))

    def pairwise_energy(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Pairwise energy E_pw(x) = sum_i h_i x_i + sum_{i<j} J_{ij} x_i x_j
        (positive convention, matching PairwiseMEModel.get_energies).
        """
        x = x.to(self.factors.device, dtype=self.factors.dtype)
        h, J_sym = self.get_symmetric_weights()
        e1 = torch.matmul(x, h)
        e2 = 0.5 * torch.sum(torch.matmul(x, J_sym) * x, dim=1)
        return e1 + e2

    def rp_energy(
        self, x: torch.Tensor, rp_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute RP energy E_rp(x) = H(x) @ lambdas (matching RPModel.energy)."""
        if rp_features is None:
            rp_features = self.compute_rp_features(x)
        return torch.matmul(rp_features, self.lambdas)

    def energy(
        self, x: torch.Tensor, rp_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute unified joint energy:
            E_total(x) = E_rp(x) - E_pw(x)
        so that P(x) = exp(-E_total(x)) / Z.
        """
        x = x.to(self.device, dtype=self.lambdas.dtype)
        return self.rp_energy(x, rp_features=rp_features) - self.pairwise_energy(x)

    def forward(
        self, x: torch.Tensor, rp_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass returning E_total(x)."""
        return self.energy(x, rp_features=rp_features)

    # ------------------------------------------------------------------
    # 3. Gradients & Training Loops (Exact Z and PCD Gibbs)
    # ------------------------------------------------------------------

    def compute_gradients(
        self, emp_marginals: torch.Tensor, model_marginals: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute exact analytical NLL gradients for (factors, lambdas):
            grad_factors NLL = <f_pw>_model - <f_pw>_data
            grad_lambdas NLL = <h>_data     - <h>_model
        """
        emp_pw, emp_rp = self.split_marginals(emp_marginals)
        mod_pw, mod_rp = self.split_marginals(model_marginals)
        grad_factors = mod_pw - emp_pw
        grad_lambdas = emp_rp - mod_rp
        return grad_factors, grad_lambdas

    def train_exact_z(
        self,
        samples: torch.Tensor,
        lr: float = 0.05,
        lr_pw: Optional[float] = None,
        lr_rp: Optional[float] = None,
        iterations: int = 400,
        eval_interval: int = 10,
        use_clopper_pearson: bool = False,
        alpha: float = 0.31731050786291415,
        convergence_fraction: float = 1.0,
    ):
        """
        Train CombinedMERPModel using exact partition function (N <= 20) and exact NLL gradients.
        """
        samples = samples.to(self.device, dtype=self.lambdas.dtype)
        param_groups = [
            {"params": [self.factors], "lr": lr if lr_pw is None else lr_pw},
            {"params": [self.lambdas], "lr": lr if lr_rp is None else lr_rp},
        ]
        optimizer = optim.Adam(param_groups)

        emp_rp_features = self.compute_rp_features(samples)
        empirical_marginals = self.compute_empirical_marginals(samples)

        if use_clopper_pearson:
            lower_bounds, upper_bounds = self.compute_clopper_pearson_bounds(
                empirical_marginals, samples.shape[0], alpha=alpha
            )

        loss_history = []
        marginal_distances = []
        recorded_iterations = []

        for it in range(iterations):
            optimizer.zero_grad()

            mean_energy = torch.mean(self.energy(samples, rp_features=emp_rp_features))
            log_z = self.compute_log_partition_function()
            nll = mean_energy + log_z
            loss_history.append(nll.item())

            nll.backward()
            optimizer.step()

            if (it + 1) % eval_interval == 0 or it == 0:
                with torch.no_grad():
                    model_marginals = self.get_exact_marginals(use_cached=False)
                    distance = torch.max(torch.abs(empirical_marginals - model_marginals)).item()
                    marginal_distances.append(distance)
                    recorded_iterations.append(it + 1)

                    if use_clopper_pearson and self.check_convergence(
                        model_marginals,
                        lower_bounds,
                        upper_bounds,
                        convergence_fraction=convergence_fraction,
                    ):
                        break

        return loss_history, marginal_distances, recorded_iterations

    def train_gibbs(
        self,
        samples: torch.Tensor,
        lr: float = 0.05,
        lr_pw: Optional[float] = None,
        lr_rp: Optional[float] = None,
        max_iterations: int = 1000,
        n_chains: int = 100,
        gibbs_sweeps: int = 2,
        initial_burnin: int = 50,
        n_samples: Optional[int] = None,
        eval_interval: int = 10,
        patience: int = 2,
        optimizer_cls: type = optim.Adam,
        progressive_sampling: bool = True,
        alpha: float = 0.13361440253771614,
        gibbs_z: float = 1.3,
        max_samples_per_chain: Optional[int] = 5,
        convergence_fraction: float = 1.0,
    ):
        """
        Train CombinedMERPModel using Persistent Contrastive Divergence (PCD) Gibbs sampling
        and unified Clopper-Pearson confidence-interval stopping over all
        N + N*(N-1)//2 + M binary features.
        """
        samples = samples.to(self.device, dtype=self.lambdas.dtype)
        if n_samples is None:
            n_samples = min(2 * samples.shape[0], 40000)

        param_groups = [
            {"params": [self.factors], "lr": lr if lr_pw is None else lr_pw},
            {"params": [self.lambdas], "lr": lr if lr_rp is None else lr_rp},
        ]
        optimizer = optimizer_cls(param_groups)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=0.001
        )

        empirical_marginals = self.compute_empirical_marginals(samples)
        lower_bounds, upper_bounds = self.compute_clopper_pearson_bounds(
            empirical_marginals, samples.shape[0], alpha=alpha
        )

        if max_samples_per_chain is not None and max_samples_per_chain > 0:
            n_chains = max(
                n_chains, (n_samples + max_samples_per_chain - 1) // max_samples_per_chain
            )
        resolved_max_spc = (n_samples + n_chains - 1) // n_chains
        current_samples_per_chain = 1 if progressive_sampling else resolved_max_spc

        states, z_pre = self.init_chains(n_chains)

        t_emp = samples.shape[0]
        safe_marginals = torch.clamp(
            empirical_marginals, min=1.0 / t_emp, max=1.0 - (1.0 / t_emp)
        )

        loss_history = []
        marginal_distances = []
        recorded_iterations = []
        convergence_counter = 0
        recent_errors = []

        for it in range(max_iterations):
            model_marginals, chain_state = self.sample_gibbs(
                n_samples=current_samples_per_chain * n_chains,
                n_chains=n_chains,
                burnin_sweeps=initial_burnin if it == 0 else gibbs_sweeps,
                separation_sweeps=gibbs_sweeps,
                init_chain_state=(states, z_pre),
                return_samples=False,
                return_marginals=True,
                return_last_state=True,
            )
            states, z_pre = chain_state

            errors = torch.abs(empirical_marginals - model_marginals)

            if (it + 1) % eval_interval == 0 or it == 0:
                with torch.no_grad():
                    emp_pw, emp_rp = self.split_marginals(empirical_marginals)
                    mod_pw, mod_rp = self.split_marginals(model_marginals)
                    # Contrastive surrogate matching <E_total>_emp - <E_total>_model
                    surrogate_loss = torch.sum((emp_rp - mod_rp) * self.lambdas) - torch.sum(
                        (emp_pw - mod_pw) * self.factors
                    )
                    loss_history.append(surrogate_loss.item())
                    marginal_distances.append(torch.max(errors).item())
                    recorded_iterations.append(it)

            if progressive_sampling and current_samples_per_chain < resolved_max_spc:
                current_n_samples = current_samples_per_chain * n_chains
                current_stds = torch.sqrt(
                    safe_marginals
                    * (1.0 - safe_marginals)
                    * (1.0 / t_emp + 1.0 / current_n_samples)
                )
                if torch.mean(errors) <= 1.2 * torch.mean(current_stds) or torch.all(
                    errors <= current_stds
                ):
                    current_samples_per_chain = min(
                        current_samples_per_chain * 2, resolved_max_spc
                    )
                    convergence_counter = 0
                    recent_errors.clear()

            if current_samples_per_chain == resolved_max_spc:
                final_n_samples = current_samples_per_chain * n_chains
                gibbs_var = (
                    (gibbs_z ** 2) * safe_marginals * (1.0 - safe_marginals) / final_n_samples
                )
                d_low = empirical_marginals - lower_bounds
                d_high = upper_bounds - empirical_marginals
                eff_lower = empirical_marginals - torch.sqrt(d_low ** 2 + gibbs_var)
                eff_upper = empirical_marginals + torch.sqrt(d_high ** 2 + gibbs_var)
                if self.check_convergence(
                    model_marginals,
                    eff_lower,
                    eff_upper,
                    convergence_fraction=convergence_fraction,
                ):
                    convergence_counter += 1
                    if convergence_counter >= patience:
                        break
                else:
                    convergence_counter = 0

            optimizer.zero_grad()
            grad_factors, grad_lambdas = self.compute_gradients(
                empirical_marginals, model_marginals
            )
            self.factors.grad = grad_factors
            self.lambdas.grad = grad_lambdas
            optimizer.step()

            recent_errors.append(torch.mean(errors).item())
            if (it + 1) % eval_interval == 0:
                avg_err = sum(recent_errors) / len(recent_errors)
                scheduler.step(avg_err)
                recent_errors.clear()

        return loss_history, marginal_distances, recorded_iterations

    def fit(
        self,
        samples: torch.Tensor,
        force_gibbs: bool = False,
        **kwargs,
    ):
        """
        Convenience training router: uses exact Z for N <= 20 (unless force_gibbs=True)
        and PCD Gibbs for N > 20.
        """
        if self.n_neurons <= 20 and not force_gibbs:
            return self.train_exact_z(samples, **kwargs)
        return self.train_gibbs(samples, **kwargs)

    # ------------------------------------------------------------------
    # 4. Gibbs Sampling Module (Joint Pairwise + Incremental RP Updates)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def init_chains(
        self, n_chains: int, init_samples: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Initialize parallel fantasy chains (states, z_pre = X @ A^T - theta)."""
        if init_samples is not None:
            states = init_samples[:n_chains].clone().detach().to(
                self.device, dtype=self.lambdas.dtype
            )
        else:
            states = torch.randint(
                0, 2, (n_chains, self.n_neurons), dtype=self.lambdas.dtype, device=self.device
            )
        z_pre = torch.matmul(states, self.A.t()) - self.theta
        return states, z_pre

    @torch.no_grad()
    def gibbs_sweep(
        self,
        states: torch.Tensor,
        z_pre: torch.Tensor,
        n_sweeps: int = 1,
        beta_temp: float = 1.0,
        h_0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform full Gibbs sweeps across all N neurons under the joint distribution:
            P(x) propto exp(-E_total(x)) = exp(-(E_rp(x) - E_pw(x)))
        or, for AIS annealing (beta_temp < 1, h_0 provided):
            P_beta(x) propto exp(-beta_temp * E_total(x) + (1 - beta_temp) * (x @ h_0)).
        """
        h, J_sym = self.get_symmetric_weights()
        n_chains = states.shape[0]

        for _ in range(n_sweeps):
            for j in torch.randperm(self.n_neurons, device=self.device).tolist():
                # 1. Pairwise local field for x_j: 0 -> 1 (J_sym has 0 on diagonal)
                delta_E_pw = h[j] + torch.matmul(states, J_sym[:, j])

                # 2. RP energy difference for x_j: 0 -> 1
                idx = self.connected_projections[j]
                if idx.numel() > 0:
                    a_j = self.A[idx, j]
                    u_j = z_pre[:, idx]
                    x_j_old = states[:, j : j + 1]
                    u_0 = u_j - a_j * x_j_old
                    u_1 = u_0 + a_j
                    delta_h = (u_1 > 0).to(z_pre.dtype) - (u_0 > 0).to(z_pre.dtype)
                    delta_E_rp = torch.matmul(delta_h, self.lambdas[idx])
                else:
                    # Do NOT continue: pairwise and AIS terms still apply
                    delta_E_rp = torch.zeros(n_chains, device=self.device, dtype=states.dtype)

                # 3. Combine: E_total = E_rp - E_pw
                delta_E = delta_E_rp - delta_E_pw

                # 4. AIS annealing interpolation
                if h_0 is not None and beta_temp < 1.0:
                    delta_E = beta_temp * delta_E - (1.0 - beta_temp) * h_0[j]

                # 5. Sample new state and incrementally update z_pre
                p_x_j_on = torch.sigmoid(-delta_E)
                new_x_j = torch.bernoulli(p_x_j_on).to(states.dtype)
                states[:, j] = new_x_j

                if idx.numel() > 0:
                    z_pre[:, idx] = u_0 + a_j * new_x_j.unsqueeze(1)

        return states, z_pre

    @torch.no_grad()
    def sample_gibbs(
        self,
        n_samples: int,
        n_chains: int = 100,
        burnin_sweeps: int = 50,
        separation_sweeps: int = 2,
        init_chain_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_marginals: bool = False,
        return_last_state: bool = False,
        return_samples: bool = True,
    ):
        """
        Draw samples (and/or full concatenated pairwise+RP marginals) from the joint model
        using batched Gibbs sampling.
        """
        if n_samples <= 0:
            return torch.empty((0, self.n_neurons), dtype=torch.float32, device=self.device)
        separation_sweeps = max(separation_sweeps, 1)

        if init_chain_state is not None:
            states, z_pre = init_chain_state
            n_chains = states.shape[0]
        else:
            states, z_pre = self.init_chains(n_chains)

        if burnin_sweeps > 0:
            states, z_pre = self.gibbs_sweep(states, z_pre, n_sweeps=burnin_sweeps)

        n_rounds = (n_samples + n_chains - 1) // n_chains
        collected_samples = [] if return_samples else None

        if return_marginals:
            pw_mean_sum = torch.zeros(self.n_neurons, dtype=self.lambdas.dtype, device=self.device)
            pw_pair_sum = torch.zeros(
                (self.n_neurons, self.n_neurons), dtype=self.lambdas.dtype, device=self.device
            )
            rp_feature_sum = torch.zeros(
                self.n_projections, dtype=self.lambdas.dtype, device=self.device
            )

        for r in range(n_rounds):
            take = min(n_chains, n_samples - r * n_chains)

            if return_samples:
                collected_samples.append(states[:take].clone().detach())

            if return_marginals:
                s_take = states[:take]
                pw_mean_sum += s_take.sum(dim=0)
                if self._triu_row.numel() > 0:
                    pw_pair_sum += torch.matmul(s_take.t(), s_take)
                rp_feature_sum += (z_pre[:take] > 0).to(self.lambdas.dtype).sum(dim=0)

            if r < n_rounds - 1:
                states, z_pre = self.gibbs_sweep(states, z_pre, n_sweeps=separation_sweeps)

        results = []
        if return_samples:
            results.append(torch.cat(collected_samples, dim=0)[:n_samples])
        if return_marginals:
            pw_means = pw_mean_sum / n_samples
            if self._triu_row.numel() > 0:
                pw_pairs = (pw_pair_sum / n_samples)[self._triu_row, self._triu_col]
                pw_marginals = torch.cat((pw_means, pw_pairs))
            else:
                pw_marginals = pw_means
            rp_marginals = rp_feature_sum / n_samples
            results.append(torch.cat((pw_marginals, rp_marginals)))
        if return_last_state:
            results.append((states, z_pre))

        if len(results) == 1:
            return results[0]
        return tuple(results)

    # ------------------------------------------------------------------
    # 5. Convergence & Stopping Criterion (Clopper-Pearson)
    # ------------------------------------------------------------------

    def compute_clopper_pearson_bounds(
        self,
        emp_marginals: torch.Tensor,
        n_samples: int,
        alpha: float = 0.31731050786291415,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact Clopper-Pearson binomial confidence intervals [l_i, u_i]."""
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")

        k = np.clip(
            np.round(emp_marginals.detach().cpu().numpy() * n_samples),
            0.0,
            float(n_samples),
        )
        lower = np.zeros_like(k, dtype=np.float64)
        upper = np.ones_like(k, dtype=np.float64)

        pos = k > 0
        lower[pos] = beta.ppf(alpha / 2.0, k[pos], n_samples - k[pos] + 1)

        below_n = k < n_samples
        upper[below_n] = beta.ppf(1.0 - alpha / 2.0, k[below_n] + 1, n_samples - k[below_n])

        lower_bounds = torch.tensor(lower, dtype=emp_marginals.dtype, device=emp_marginals.device)
        upper_bounds = torch.tensor(upper, dtype=emp_marginals.dtype, device=emp_marginals.device)
        return lower_bounds, upper_bounds

    def check_convergence(
        self,
        model_marginals: torch.Tensor,
        lower_bounds: torch.Tensor,
        upper_bounds: torch.Tensor,
        convergence_fraction: float = 1.0,
    ) -> bool:
        """
        Check whether at least `convergence_fraction` (default 1.0 = all) of the concatenated
        model marginals fall within [lower_bounds, upper_bounds].
        """
        within_bounds = (model_marginals >= lower_bounds) & (model_marginals <= upper_bounds)
        if convergence_fraction >= 1.0:
            return bool(torch.all(within_bounds).item())
        return bool(torch.mean(within_bounds.float()).item() >= convergence_fraction)

    # ------------------------------------------------------------------
    # 6. Post-Training Normalization (AIS) & Evaluation
    # ------------------------------------------------------------------

    def estimate_log_z(
        self,
        samples: Optional[torch.Tensor] = None,
        k: int = 200,
        M: int = 500,
        separation: int = 1,
    ) -> Tuple[float, float, float]:
        """
        Estimate log(Z) for the joint model using Annealed Importance Sampling (AIS)
        and store the estimate in self.log_z.

        Returns:
            Tuple[float, float, float]: (log_z_approx, se_log_z, ess_w).
        """
        with torch.no_grad():
            dtype = self.lambdas.dtype

            if samples is not None:
                samples = samples.to(self.device)
                probs = torch.mean(samples.to(dtype), dim=0)
                eps = 1.0 / (2.0 * samples.shape[0])
                probs_safe = torch.clamp(probs, min=eps, max=1.0 - eps)
                h_0 = torch.log(probs_safe) - torch.log(1.0 - probs_safe)
            else:
                h_0 = torch.zeros(self.n_neurons, device=self.device, dtype=dtype)

            log_Z_0 = torch.sum(F.softplus(h_0))

            betas = torch.linspace(0.0, 1.0, steps=k + 1, device=self.device, dtype=dtype)
            probs_0 = torch.sigmoid(h_0)
            states = (torch.rand((M, self.n_neurons), device=self.device) < probs_0).to(dtype)
            z_pre = torch.matmul(states, self.A.t()) - self.theta

            log_weights = torch.zeros(M, device=self.device, dtype=dtype)

            K = len(betas)
            for step in range(1, K):
                beta_curr = betas[step]
                delta_beta = beta_curr - betas[step - 1]

                # Full joint energy E_total = E_rp - E_pw, reusing cached z_pre for E_rp
                rp_features = (z_pre > 0).to(dtype)
                energies_model = self.energy(states, rp_features=rp_features)
                log_p0_unnorm = torch.matmul(states, h_0)
                log_weights += delta_beta * (-energies_model - log_p0_unnorm)

                if step < K - 1:
                    states, z_pre = self.gibbs_sweep(
                        states,
                        z_pre,
                        n_sweeps=separation,
                        beta_temp=float(beta_curr.item()),
                        h_0=h_0,
                    )

            log_Z_ratio = torch.logsumexp(log_weights, dim=0) - torch.log(
                torch.tensor(M, device=self.device, dtype=dtype)
            )
            log_Z_approx = log_Z_0 + log_Z_ratio

            max_log_w = torch.max(log_weights)
            shifted_weights = torch.exp(log_weights - max_log_w)
            mean_w = torch.mean(shifted_weights)
            std_w = (
                torch.std(shifted_weights, unbiased=True)
                if M > 1
                else torch.zeros((), device=self.device, dtype=dtype)
            )
            se_log_Z = std_w / (
                mean_w * torch.sqrt(torch.tensor(M, device=self.device, dtype=dtype))
            )
            sum_w = torch.sum(shifted_weights)
            ess_w = (sum_w ** 2) / torch.sum(shifted_weights ** 2)

            self.log_z = float(log_Z_approx.item())
            return self.log_z, float(se_log_Z.item()), float(ess_w.item())

    def log_likelihood(
        self,
        samples: torch.Tensor,
        log_z: Optional[float] = None,
        chunk_size: int = 65536,
    ) -> torch.Tensor:
        """Evaluate normalized log-probabilities log p(x) = -E_total(x) - log Z."""
        z_val = self.log_z if log_z is None else log_z
        if z_val is None:
            raise ValueError(
                "log_z is not set. Pass log_z explicitly or call estimate_log_z() / "
                "compute_log_partition_function() first."
            )
        samples = samples.to(self.device, dtype=self.lambdas.dtype)
        if samples.shape[0] * self.n_projections > 50_000_000:
            energies = torch.cat(
                [
                    self.energy(samples[start : start + chunk_size])
                    for start in range(0, samples.shape[0], chunk_size)
                ],
                dim=0,
            )
        else:
            energies = self.energy(samples)
        return -energies - z_val

    def get_probabilities(
        self, samples: torch.Tensor, log_z: Optional[float] = None
    ) -> torch.Tensor:
        """Compute normalized probabilities p(x) = exp(-E_total(x) - log Z)."""
        return torch.exp(self.log_likelihood(samples, log_z=log_z))
