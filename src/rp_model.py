"""
Random Projections (RP) Maximum Entropy Model for Binary Neural Population Activity.

Based on:
    Maoz, O., Tkačik, G., Esteki, M. S., Kiani, R., & Schneidman, E. (2020).
    "Learning probabilistic representations with randomly connected neural circuits."
    Proceedings of the National Academy of Sciences (PNAS), 117(40), 25066-25073.

Mathematical Background:
------------------------
Given an ensemble of N binary neurons x = (x_1, ..., x_N) in {0, 1}^N, the Random
Projections (RP) model constructs M fixed, sparse, random nonlinear features:

    h_i(x) = I( sum_{j=1}^N A_{ij} x_j - theta_i > 0 )  in {0, 1},   i = 1, ..., M

where:
    - C in {0, 1}^{M x N} is a sparse binary connectivity mask with
      C_{ij} ~ Bernoulli(indegree / N).
    - W in R^{M x N} is a random weight matrix with W_{ij} ~ Normal(1, 1).
    - A = C * W (element-wise product) is the fixed projection matrix.
    - theta is the activation threshold (scalar or length-M vector).

Maximum Entropy Distribution:
-----------------------------
Maximizing Shannon entropy subject to matching the empirical feature expectations
<h_i(x)>_model = <h_i(x)>_emp yields the exponential-family distribution:

    P(x) = (1 / Z(lambda)) * exp( -E(x) )

with energy (unnormalized readout membrane potential / surprise):
    E(x) = y(x) = sum_{i=1}^M lambda_i * h_i(x) = H(x) @ lambda

and partition function:
    Z(lambda) = sum_{x in {0, 1}^N} exp( -E(x) ).

Training & Evaluation:
----------------------
- Because h_i(x) uses a non-differentiable Heaviside step function and A, theta are
  fixed, gradients are only computed with respect to lambda:
      grad_lambda NLL = <h(x)>_emp - <h(x)>_model
- <h(x)>_model is approximated without 2^N enumeration using Persistent Contrastive
  Divergence (PCD) Gibbs sampling with incremental pre-activation updates.
- Convergence is determined by checking whether all model feature means fall within
  the +/- 1 SD Clopper-Pearson exact binomial confidence intervals around the
  empirical feature means.
- After training converges, log Z(lambda) can be estimated once (e.g., via Annealed
  Importance Sampling or Wang-Landau) to evaluate normalized log-likelihoods.
"""

from typing import Optional, Tuple, Union

import numpy as np
from scipy.stats import beta
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class RPModel(nn.Module):
    """
    PyTorch implementation of the Random Projections (RP) Maximum Entropy model
    for binary neural spike patterns.
    """

    def __init__(
        self,
        n_neurons: int, n_projections: int, indegree: float,
        theta: Optional[Union[float, torch.Tensor]] = None,
        non_zero_init: bool = False,
        given_lambdas: Optional[torch.Tensor] = None,
        given_A: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initializes the Random Projections model with fixed sparse random projections
        and learnable readout weights (lambdas).

        Args:
            n_neurons (int): Number of input neurons N (x_j in {0, 1}).
            n_projections (int): Number of random projections M (h_i).
            indegree (float): Expected number of active incoming connections per projection.
            theta (float | torch.Tensor | None): Activation threshold. Defaults to
                0.1 * indegree if None. May be a scalar or a 1D tensor of length M.
            non_zero_init (bool): If True and given_lambdas is None, initializes lambdas
                with small Gaussian noise instead of zeros.
            given_lambdas (torch.Tensor | None): Optional pre-specified lambda vector of
                shape (M,) to initialize the model parameters.
            given_A (torch.Tensor | None): Optional pre-specified projection matrix A of
                shape (M, N). If None, samples sparse random weights A = C * W.
            device (torch.device | None): Target device. Defaults to CUDA if available,
                otherwise CPU.
        """
        super().__init__()

        self.n_neurons = n_neurons
        self.n_projections = n_projections
        self.indegree = indegree
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Learnable readout parameters: lambda in R^M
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

        if given_A is not None:
            A = given_A.clone().detach().to(torch.float32)
            if A.shape != (n_projections, n_neurons):
                raise ValueError(
                    f"given_A must have shape ({n_projections}, {n_neurons}), "
                    f"got {tuple(A.shape)}"
                )
            connection_mask = (A != 0).to(torch.float32)
        else:
            # Fixed sparse random connectivity mask C_{i,j} ~ Bernoulli(indegree / N)
            p_connect = float(np.clip(indegree / n_neurons, 0.0, 1.0))
            connection_mask = torch.bernoulli(
                torch.full((n_projections, n_neurons), p_connect, dtype=torch.float32)
            )

            # Fixed random projection weights W_{i,j} ~ Normal(1, 1), masked by C
            raw_weights = torch.randn(n_projections, n_neurons, dtype=torch.float32) + 1.0
            A = connection_mask * raw_weights

        # Save the connected projections for each neuron (for incremental Gibbs updates)
        self.connected_projections = [
            torch.nonzero(connection_mask[:, j], as_tuple=False).squeeze(1).to(self.device)
            for j in range(n_neurons)
        ]

        # Fixed activation threshold theta (scalar or shape (M,))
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

        # Register A and theta as non-trainable buffers
        # Buffers are saved and moved with the model but not updated by the optimizer
        self.register_buffer("A", A)
        self.register_buffer("theta", theta_tensor)

        self.to(self.device)

        # Lazily populated caches for exact 2^N enumeration (small N <= 20)
        self._all_words_tensor = None
        self._all_words_features = None
        self._cached_probs = None
        self.log_z: Optional[float] = None

    @property
    def all_words_tensor(self) -> torch.Tensor:
        """
        Lazily construct and cache all 2^N binary states for exact inference (small N <= 20).
        """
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
        """
        Lazily compute and cache H(x) for all 2^N binary states (small N <= 20).
        """
        words = self.all_words_tensor
        if (
            self._all_words_features is None
            or self._all_words_features.device != words.device
            or self._all_words_features.dtype != words.dtype
        ):
            self._all_words_features = self.compute_features(words)
        return self._all_words_features

    def compute_log_partition_function(self, chunk_size: int = 65536) -> torch.Tensor:
        """
        Compute the exact log partition function log Z(lambda) = log sum_x exp(-E(x))
        by enumerating all 2^N binary states (small N only).

        Uses row chunking automatically when 2^N * M is large (e.g., N=20, M=1000)
        to avoid materializing a multi-GB (2^N, M) feature tensor.

        Returns:
            torch.Tensor: Scalar log partition function log Z(lambda).
        """
        words = self.all_words_tensor
        num_states = words.shape[0]
        if num_states * self.n_projections > 50_000_000:
            energies_chunks = [
                self.energy(words[start : start + chunk_size])
                for start in range(0, num_states, chunk_size)
            ]
            energies = torch.cat(energies_chunks, dim=0)
        else:
            energies = self.energy(words, features=self.all_words_features)

        log_z = torch.logsumexp(-energies, dim=0)
        self._cached_probs = torch.exp(-energies - log_z).detach()
        self.log_z = float(log_z.detach().item())
        return log_z

    def get_exact_marginals(self, use_cached: bool = False) -> torch.Tensor:
        """
        Compute the model's exact predicted feature marginals <h(x)>_model by summing
        over all 2^N binary states (small N only).

        Args:
            use_cached (bool): If True, reuse cached state probabilities when available.

        Returns:
            torch.Tensor: Exact model feature means of shape (M,).
        """
        if use_cached and self._cached_probs is not None:
            probs = self._cached_probs
        else:
            energies = self.energy(self.all_words_tensor, features=self.all_words_features)
            probs = torch.softmax(-energies, dim=0)

        return torch.matmul(probs, self.all_words_features)

    # ------------------------------------------------------------------
    # 2. Feature Computation & Energy Function
    # ------------------------------------------------------------------

    def compute_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute binary random projection features H(x) = I(X @ A^T - theta > 0).

        Args:
            x (torch.Tensor): Binary spike patterns of shape (B, N).

        Returns:
            torch.Tensor: Binary feature matrix H(x) of shape (B, M).
        """
        # first compute the pre-activation: z_pre = X @ A^T - theta
        z_pre = torch.matmul(x, self.A.t()) - self.theta
        # then apply the Heaviside step function to get binary features
        features = (z_pre > 0).float()
        return features

    def energy(
        self, x: torch.Tensor, features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute the unnormalized energy / readout membrane potential E(x) = H(x) @ lambda.

        Args:
            x (torch.Tensor): Binary spike patterns of shape (B, N).
            features (torch.Tensor | None): Optional precomputed features H(x) of shape (B, M).

        Returns:
            torch.Tensor: Energy vector E(x) of shape (B,).
        """
        if features is None:
            features = self.compute_features(x)
        return torch.matmul(features, self.lambdas)

    def forward(
        self, x: torch.Tensor, features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass returning the unnormalized energy y(x) = H(x) @ lambda.

        Args:
            x (torch.Tensor): Binary spike patterns of shape (B, N).
            features (torch.Tensor | None): Optional precomputed features H(x) of shape (B, M).

        Returns:
            torch.Tensor: Unnormalized energies y(x) of shape (B,).
        """
        return self.energy(x, features=features)

    # ------------------------------------------------------------------
    # 3. Empirical Statistics, Gradient Computation & Training Loop
    # ------------------------------------------------------------------

    def compute_empirical_marginals(self, samples: torch.Tensor) -> torch.Tensor:
        """
        Compute empirical feature expectations <h(x)>_emp over the training dataset.

        Args:
            samples (torch.Tensor): Binary spike patterns of shape (T, N).

        Returns:
            torch.Tensor: Empirical feature means of shape (M,).
        """
        # Compute the empirical marginals by averaging the features over the training set
        return torch.mean(self.compute_features(samples), dim=0)

    def compute_gradient(
        self, emp_marginals: torch.Tensor, model_marginals: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the analytical NLL gradient with respect to lambdas:
            grad_lambda NLL = <h(x)>_emp - <h(x)>_model.

        Args:
            emp_marginals (torch.Tensor): Empirical feature means <h(x)>_emp of shape (M,).
            model_marginals (torch.Tensor): Model feature means <h(x)>_model of shape (M,).

        Returns:
            torch.Tensor: Gradient vector of shape (M,).
        """
        return emp_marginals - model_marginals

    def train_exact_z(
        self,
        samples: torch.Tensor,
        lr: float = 0.05,
        iterations: int = 400,
        eval_interval: int = 10,
        use_clopper_pearson: bool = False,
        alpha: float = 0.31731050786291415,
    ):
        """
        Train the RPModel using exact partition function (Z) calculation and gradient
        descent on the negative log-likelihood (NLL) for small N (e.g., N <= 20).
        Modeled after PairwiseMEModel.train in pairwise_model.py.

        Args:
            samples (torch.Tensor): Training spike raster of shape (T, N).
            lr (float): Learning rate for Adam.
            iterations (int): Maximum number of gradient descent iterations.
            eval_interval (int): Interval (in iterations) for evaluating marginal distance
                and optional Clopper-Pearson convergence.
            use_clopper_pearson (bool): If True, stop early once all exact model marginals
                fall within the Clopper-Pearson confidence intervals.
            alpha (float): Two-sided significance level for Clopper-Pearson bounds.

        Returns:
            Tuple[list, list, list]: (loss_history, marginal_distances, recorded_iterations).
        """
        samples = samples.to(self.device)
        optimizer = optim.Adam(self.parameters(), lr=lr)

        # Precompute fixed random-projection features and empirical marginals once
        emp_features = self.compute_features(samples)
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

            # NLL(lambda) = <E(x)>_emp + log Z(lambda)
            mean_energy = torch.mean(self.forward(samples, features=emp_features))
            log_z = self.compute_log_partition_function()
            nll = mean_energy + log_z
            loss_history.append(nll.item())

            # Backpropagate through lambda and step optimizer
            nll.backward()
            optimizer.step()

            # Periodically evaluate distance to empirical marginals
            if (it + 1) % eval_interval == 0 or it == 0:
                with torch.no_grad():
                    model_marginals = self.get_exact_marginals(use_cached=False)
                    distance = torch.max(
                        torch.abs(empirical_marginals - model_marginals)
                    ).item()
                    marginal_distances.append(distance)
                    recorded_iterations.append(it + 1)

                    if use_clopper_pearson and self.check_convergence(
                        model_marginals, lower_bounds, upper_bounds
                    ):
                        break

        return loss_history, marginal_distances, recorded_iterations

    def train_gibbs(
        self,
        samples: torch.Tensor,
        lr: float = 0.05,
        max_iterations: int = 1000,
        n_chains: int = 100,
        gibbs_sweeps: int = 5,
        initial_burnin: int = 50,
        n_samples: Optional[int] = None,
        eval_interval: int = 10,
        patience: int = 2,
        optimizer_cls: type = optim.Adam,
        progressive_sampling: bool = False,
        alpha: float = 0.13361440253771614,
        gibbs_z: float = 1.3,
        max_samples_per_chain: Optional[int] = 5,
    ):
        """
        Train the RPModel using Persistent Contrastive Divergence (PCD) Gibbs sampling
        and Clopper-Pearson confidence-interval stopping (for larger N where exact Z is
        intractable).

        Args:
            samples (torch.Tensor): Training spike raster of shape (T, N).
            lr (float): Learning rate for the optimizer.
            max_iterations (int): Maximum number of parameter update steps.
            n_chains (int): Number of parallel persistent Gibbs chains.
            gibbs_sweeps (int): Number of full neuron sweeps for re-equilibration and
                separation between samples after iteration 0.
            initial_burnin (int): Number of burn-in sweeps on the first iteration.
            n_samples (int | None): Target total number of Gibbs samples drawn per iteration
                (at the final stage if progressive_sampling is True). Defaults to
                min(2 * T, 40000) if None.
            eval_interval (int): Interval (in iterations) for logging loss and marginal
                distances.
            patience (int): Number of consecutive converged checks required to stop.
            optimizer_cls (type): PyTorch optimizer class (e.g., optim.Adam, optim.SGD).
            progressive_sampling (bool): If True, start with 1 sample per chain and
                double until reaching ceil(n_samples / n_chains) as errors reach the
                current sampling noise floor.
            alpha (float): Two-sided Clopper-Pearson significance level for the data
                bounds (default ~0.1336 corresponds to +/- 1.5 SD).
            gibbs_z (float): Standard-error multiplier applied to the Gibbs sampling
                noise term in the combined stopping criterion (default 1.3).
            max_samples_per_chain (int | None): Optional cap on samples drawn per chain
                per iteration. When set, n_chains automatically scales up to
                max(n_chains, ceil(n_samples / max_samples_per_chain)) so large datasets
                parallelize across more chains instead of longer sequential loops.

        Returns:
            Tuple[list, list, list]: (loss_history, marginal_distances, recorded_iterations).
        """
        ###############
        # STEP 1: Initializtion and pre-computation
        ###############
        samples = samples.to(self.device)
        if n_samples is None:
            n_samples = min(2 * samples.shape[0], 40000)
        optimizer = optimizer_cls(self.parameters(), lr=lr)
        # Reduce learning rate by 0.5x when mean marginal error plateaus at the final sample size
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=0.001
        )
        # Precompute empirical marginals once
        empirical_marginals = self.compute_empirical_marginals(samples)
        # prepare Clopper-Pearson bounds for convergence checking
        # default alpha ~0.1336 corresponds to +/- 1.5 SD confidence intervals
        lower_bounds, upper_bounds = self.compute_clopper_pearson_bounds(
            empirical_marginals, samples.shape[0], alpha=alpha
        )

        if max_samples_per_chain is not None and max_samples_per_chain > 0:
            n_chains = max(n_chains, (n_samples + max_samples_per_chain - 1) // max_samples_per_chain)
        max_samples_per_chain = (n_samples + n_chains - 1) // n_chains  # ceil(n_samples / n_chains)
        current_samples_per_chain = 1 if progressive_sampling else max_samples_per_chain

        # initilize persistent chains and pre-activations for PCD gibbs sampling
        states, z_pre = self.init_chains(n_chains)

        # compute safe marginals for progressive sampling convergence checks
        t_emp = samples.shape[0]
        safe_marginals = torch.clamp(
                empirical_marginals, min=1.0 / t_emp, max=1.0 - (1.0 / t_emp)
                            )

        # initizlie tracking history for convergence and early stopping
        loss_history = []
        marginal_distances = []
        recorded_iterations = []
        convergence_counter = 0
        recent_errors = []  # tracks mean error over each eval_interval window for LR scheduler

        ###############
        # STEP 2: Main training loop
        ###############
        for it in range(max_iterations):
            # in each iteration, we perform a Gibbs sampling step to estimate the model marginals
            # for the firest iteration we use the initial burnin sweeps, and for subsequent iterations we use the regular gibbs sweeps
            # we use progressive sampling to gradually increase the number of samples drawn from the model during training
            # so current_samples_per_chain is set to 1 for the first iteration and then gradually increased to max_samples_per_chain

            model_marginals, chain_state = self.sample_gibbs(  # chain_state is a tuple of (states, z_pre) for the next iteration
                n_samples=current_samples_per_chain * n_chains,
                n_chains=n_chains,
                burnin_sweeps=initial_burnin if it == 0 else gibbs_sweeps,
                separation_sweeps=gibbs_sweeps,
                init_chain_state=(states, z_pre),
                return_samples=False,
                return_marginals=True,
                return_last_state=True,
                )
            states, z_pre = chain_state  # update the persistent chains for the next iteration

            errors = torch.abs(empirical_marginals - model_marginals)

            # record the loss and marginal distance for logging and convergence checking
            # instead of recording loss we record the contrastive surrogate loss, which is the difference between the empirical and model marginals
            # we also record the max absolute difference between the empirical and model marginals
            # only record every eval_interval iterations to reduce overhead
            if (it + 1) % eval_interval == 0 or it == 0:
                with torch.no_grad():
                    surrogate_loss = torch.sum(
                        (empirical_marginals - model_marginals) * self.lambdas
                    )
                    loss_history.append(surrogate_loss.item())
                    marginal_distances.append(torch.max(errors).item())
                    recorded_iterations.append(it)

            # if using progressive sampling, gradually increase the number of samples drawn from the model during training
            if progressive_sampling and current_samples_per_chain < max_samples_per_chain:
                    
                    current_n_samples = current_samples_per_chain * n_chains
                    current_stds = torch.sqrt(
                        safe_marginals * (1.0 - safe_marginals) * (1.0 / t_emp + 1.0 / current_n_samples)
                    )
                    if torch.mean(errors) <= 1.2 * torch.mean(current_stds) or torch.all(errors <= current_stds):
                        current_samples_per_chain = min(
                            current_samples_per_chain * 2, max_samples_per_chain
                        )
                        convergence_counter = 0
                        recent_errors.clear()

            # check convergence using Clopper-Pearson bounds combined in quadrature with scaled Gibbs variance
            if current_samples_per_chain == max_samples_per_chain:
                final_n_samples = current_samples_per_chain * n_chains
                gibbs_var = (gibbs_z ** 2) * safe_marginals * (1.0 - safe_marginals) / final_n_samples
                d_low = empirical_marginals - lower_bounds
                d_high = upper_bounds - empirical_marginals
                eff_lower = empirical_marginals - torch.sqrt(d_low ** 2 + gibbs_var)
                eff_upper = empirical_marginals + torch.sqrt(d_high ** 2 + gibbs_var)
                if self.check_convergence(model_marginals, eff_lower, eff_upper):
                    convergence_counter += 1
                    if convergence_counter >= patience:
                        break
                else:
                    convergence_counter = 0

            # training step: compute the NLL gradient and update lambdas
            optimizer.zero_grad()
            self.lambdas.grad = self.compute_gradient(empirical_marginals, model_marginals)
            optimizer.step()

            # Track mean marginal error and decay LR whenever average error plateaus
            recent_errors.append(torch.mean(errors).item())
            if (it + 1) % eval_interval == 0:
                avg_err = sum(recent_errors) / len(recent_errors)
                scheduler.step(avg_err)
                recent_errors.clear()

        return loss_history, marginal_distances, recorded_iterations

    # ------------------------------------------------------------------
    # 4. Gibbs Sampling Module (PCD & Incremental Pre-Activation Updates)
    # ------------------------------------------------------------------


    @torch.no_grad()
    def init_chains(
        self, n_chains: int, init_samples: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Initialize parallel fantasy chains and their corresponding pre-activations
        Z_pre = X @ A^T - theta for incremental Gibbs updates.

        Args:
            n_chains (int): Number of parallel chains.
            init_samples (torch.Tensor | None): Optional initial states of shape (n_chains, N).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (states, z_pre) with shapes
                (n_chains, N) and (n_chains, M).
        """
        if init_samples is not None:
            states = init_samples[:n_chains].clone().detach().to(self.device, dtype=self.lambdas.dtype)
        else:
            # Randomly initialize binary states for each chain
            states = torch.randint(0, 2, (n_chains, self.n_neurons), dtype=self.lambdas.dtype, device=self.device)

        # Compute initial pre-activations for all chains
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
        Perform full Gibbs sweeps across all N neurons using incremental pre-activation
        updates (+/- A[:, j]) and single-neuron flip probability sigma(-Delta E_j).

        Optionally supports annealed intermediate distributions for AIS:
            P_beta(x) propto exp(-beta_temp * E_model(x) + (1 - beta_temp) * (x @ h_0)).

        Args:
            states (torch.Tensor): Current binary chain states of shape (B, N).
            z_pre (torch.Tensor): Current pre-activations X @ A^T - theta of shape (B, M).
            n_sweeps (int): Number of full sweeps over all N neurons.
            beta_temp (float): Inverse temperature in [0, 1] (default 1.0 for model).
            h_0 (torch.Tensor | None): Base independent model biases of shape (N,) for AIS.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Updated (states, z_pre).
        """
        for _ in range(n_sweeps):
            # Randomly permute the order of neurons to update in this sweep
            for j in torch.randperm(self.n_neurons, device=self.device).tolist():
                # get the indices of projections connected to neuron j
                connected_proj_indices = self.connected_projections[j]
                idx = connected_proj_indices

                if connected_proj_indices.numel() == 0:
                    if h_0 is not None and beta_temp < 1.0:
                        p_on = torch.sigmoid((1.0 - beta_temp) * h_0[j])
                        states[:, j] = torch.bernoulli(
                            torch.full((states.shape[0],), p_on.item(), device=self.device, dtype=states.dtype)
                        )
                    else:
                        # delta_E_j = 0 for all chains, so the flip probability is 0.5
                        states[:, j] = torch.bernoulli(torch.full((states.shape[0],), 0.5,
                                                                  device=self.device, dtype=states.dtype))
                    continue  # skip if no projections are connected to neuron j

                # Compute the change in energy to sample the j-th neuron:
                # first extract the relevant pre-activations for the connected projections
                a_j = self.A[idx, j]  # at length d=len(connected_proj_indices of neuron j)
                u_j = z_pre[:, idx]  # shape (n_chains, d), current cached pre-activations for the projections across all chains
                x_j_old = states[:, j:j+1]  # shape (n_chains, 1), current state of neuron j across all chains

                # compute pre-activations for each value of x_j (0 or 1) for the connected projections
                u_0 = u_j - a_j * x_j_old  # pre-activation if x_j=0
                u_1 = u_0 + a_j  # pre-activation if x_j=1

                # compute the change in energy for each chain if we flip x_j
                delta_h = (u_1 > 0).to(z_pre.dtype) - (u_0 > 0).to(z_pre.dtype)
                delta_E = delta_h @ self.lambdas[idx]  # shape (n_chains,)

                if h_0 is not None and beta_temp < 1.0:
                    delta_E = beta_temp * delta_E - (1.0 - beta_temp) * h_0[j]

                # sample the new state of neuron j for each chain
                p_x_j_on = torch.sigmoid(-delta_E)  # shape (n_chains,)
                new_x_j = torch.bernoulli(p_x_j_on).to(states.dtype)

                # update the states and pre-activations for the connected projections
                states[:, j] = new_x_j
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
    ) -> torch.Tensor:
        """
        Draw samples from the current model distribution using batched Gibbs sampling.

        Args:
            n_samples (int): Total number of samples to collect.
            n_chains (int): Number of parallel chains.
            burnin_sweeps (int): Number of initial full sweeps to discard.
            separation_sweeps (int): Number of full sweeps between collected samples.
            init_chain_state (Optional[Tuple[torch.Tensor, torch.Tensor]]): Initial state of the chains.
            return_marginals (bool): Whether to return the marginal probabilities.
            return_last_state (bool): Whether to return the last state of the chains.
            return_samples (bool): Whether to return the collected samples.

        Returns:
            torch.Tensor: Sampled binary patterns of shape (n_samples, N).
        """
        if n_samples <= 0:
            return torch.empty((0, self.n_neurons), dtype=torch.float32, device=self.device)
        # ensure separation sweeps is non-zero
        # separation=1 means we collect samples after every sweep, which is usually too correlated
        separation_sweeps = max(separation_sweeps, 1)

        # Initialize chains and pre-activations (or resume from the provided state)
        if init_chain_state is not None:
            states, z_pre = init_chain_state
            n_chains = states.shape[0]
        else:
            states, z_pre = self.init_chains(n_chains)

        # Burn-in phase
        if burnin_sweeps > 0:
            states, z_pre = self.gibbs_sweep(states, z_pre, n_sweeps=burnin_sweeps)

        # we need to go n_rounds = ceil(n_samples / n_chains) rounds of sampling to collect enough samples
        n_rounds = (n_samples + n_chains - 1) // n_chains
        collected_samples = [] if return_samples else None  # a list to hold the collected samples, grows dynamically

        # only collect features during sampling if we need to return marginals
        feature_sum = (
            torch.zeros(self.n_projections, dtype=self.lambdas.dtype, device=self.device)
            if return_marginals
            else None
        )

        for r in range(n_rounds):
            # on the final round, we may not need to collect all n_chains samples if n_samples is not a multiple of n_chains
            take = min(n_chains, n_samples - r * n_chains)

            # collect the current states as samples (right after burn-in or after separation sweeps)
            # only if we are returning samples, otherwise we just update the feature sum for marginals
            if return_samples:
                collected_samples.append(states.clone().detach()) 

            # if we need to return marginals, accumulate the feature sums for the collected samples
            if return_marginals:
                feature_sum += (z_pre[:take] > 0).to(self.lambdas.dtype).sum(dim=0)

            # if we're not in the last round, perform separation sweeps to decorrelate the chains
            if r < n_rounds - 1:
                states, z_pre = self.gibbs_sweep(states, z_pre, n_sweeps=separation_sweeps)

        # create a results list based on what we want to return
        results = []
        if return_samples:
            # concatenate all collected samples and trim to the requested n_samples
            all_samples = torch.cat(collected_samples, dim=0)[:n_samples]
            results.append(all_samples)
        if return_marginals:
            # compute the empirical marginals from the collected samples
            model_marginals = feature_sum / n_samples
            results.append(model_marginals)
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
        """
        Compute exact Clopper-Pearson binomial confidence intervals [l_i, u_i] for each
        projection using Beta distribution quantiles. Default alpha (~0.3173) corresponds
        to the central ~68.27% (+/- 1 SD) interval.

        Args:
            emp_marginals (torch.Tensor): Empirical feature means of shape (M,), where M
                is the number of random projections (features).
            n_samples (int): Number of training samples T.
            alpha (float): Two-sided significance level (default ~0.3173 for +/- 1 SD).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (lower_bounds, upper_bounds), each of shape (M,).
        """
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")

        # Convert empirical means to integer success counts k_i in [0, T]
        k = np.clip(
            np.round(emp_marginals.detach().cpu().numpy() * n_samples),
            0.0,
            float(n_samples),
        )

        lower = np.zeros_like(k, dtype=np.float64)
        upper = np.ones_like(k, dtype=np.float64)

        # Mask out k == 0 and k == T so Beta parameters (a, b) are strictly > 0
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
        min_fraction: float = 0.95,
    ) -> bool:
        """
        Check whether at least `min_fraction` (default 0.95 = 95%) of model feature
        means fall within the Clopper-Pearson bounds l_i <= mu_i^model <= u_i.

        Args:
            model_marginals (torch.Tensor): Estimated model feature means of shape (M,).
            lower_bounds (torch.Tensor): Clopper-Pearson lower bounds of shape (M,).
            upper_bounds (torch.Tensor): Clopper-Pearson upper bounds of shape (M,).
            min_fraction (float): Minimum fraction of projections required within bounds.

        Returns:
            bool: True if at least `min_fraction` of projections are within bounds.
        """
        within_bounds = (model_marginals >= lower_bounds) & (model_marginals <= upper_bounds)
        return bool((within_bounds.float().mean() >= min_fraction).item())

    # ------------------------------------------------------------------
    # 6. Post-Training Normalization & Evaluation
    # ------------------------------------------------------------------

    def estimate_log_z(
        self,
        samples: Optional[torch.Tensor] = None,
        k: int = 200,
        M: int = 500,
        separation: int = 1,
    ) -> Tuple[float, float, float]:
        """
        Approximates the log partition function log(Z) using Annealed Importance Sampling (AIS),
        and saves the estimate in self.log_z.

        Args:
            samples (torch.Tensor | None): Empirical binary data (T, N) used to fit the
                independent base distribution P_0(x) matching empirical firing rates <x_i>.
                If None, uses a uniform base distribution (h_0 = 0).
            k (int): Number of intermediate annealing distributions (beta steps from 0 to 1).
            M (int): Number of independent parallel AIS chains (more chains -> tighter SE).
            separation (int): Number of full Gibbs sweeps per intermediate beta step.

        Returns:
            Tuple[float, float, float]: (log_z_approx, se_log_z, ess_w).
        """
        with torch.no_grad():
            dtype = self.lambdas.dtype

            # Step 1: Base distribution P_0(x) = exp(x^T h_0) / Z_0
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

            # Step 2: Annealed Importance Sampling (AIS) loop
            K = len(betas)
            for step in range(1, K):
                beta_curr = betas[step]
                delta_beta = beta_curr - betas[step - 1]

                # Under P_model(x) prop to exp(-E_model(x)) and P_0(x) propto exp(x @ h_0):
                # log(p_k*(x) / p_{k-1}*(x)) = delta_beta * (-E_model(x) - (x @ h_0))
                features = (z_pre > 0).to(dtype)
                energies_model = torch.matmul(features, self.lambdas)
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

            # Step 3: Compute AIS estimate of log(Z)
            log_Z_ratio = torch.logsumexp(log_weights, dim=0) - torch.log(
                torch.tensor(M, device=self.device, dtype=dtype)
            )
            log_Z_approx = log_Z_0 + log_Z_ratio

            # Step 4: Standard error and Effective Sample Size (ESS)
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
        self, samples: torch.Tensor, log_z: Optional[float] = None, chunk_size: int = 65536
    ) -> torch.Tensor:
        """
        Evaluate normalized log-probabilities log p_hat(x) = -E(x) - log Z on a dataset.

        Args:
            samples (torch.Tensor): Binary spike patterns of shape (B, N).
            log_z (float | None): Pre-estimated log partition function log Z(lambda).
                If None, uses self.log_z.
            chunk_size (int): Row chunk size used when B * M is large to limit peak memory.

        Returns:
            torch.Tensor: Per-sample log-likelihoods of shape (B,).
        """
        z_val = self.log_z if log_z is None else log_z
        if z_val is None:
            raise ValueError(
                "log_z is not set. Pass log_z explicitly or call estimate_log_z() / "
                "compute_log_partition_function() first."
            )
        samples = samples.to(self.device)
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
        """
        Compute normalized probabilities p_hat(x) = exp(-E(x) - log Z) for the given samples.

        Args:
            samples (torch.Tensor): Binary spike patterns of shape (B, N).
            log_z (float | None): Pre-estimated log partition function log Z(lambda).
                If None, uses self.log_z.

        Returns:
            torch.Tensor: Per-sample probabilities of shape (B,).
        """
        return torch.exp(self.log_likelihood(samples, log_z=log_z))
