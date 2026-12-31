"""
Gated Mixture of Experts (MoE) Maximum Entropy Model for Binary Neural Population Activity.

Combines a pre-trained, frozen Pairwise Maximum Entropy model (`PairwiseMEModel`) and
a pre-trained, frozen Random Projections Maximum Entropy model (`RPModel`) via a
learned neural gating function g_phi(x) in (0, 1):

    P_mix(x; phi) = (1 / Z(phi)) * [ g_phi(x) * P_pw(x) + (1 - g_phi(x)) * P_rp(x) ]

where:
    - P_pw(x) = exp(+E_pw(x) - log Z_pw)   (+ energy convention from PairwiseMEModel)
    - P_rp(x) = exp(-E_rp(x) - log Z_rp)   (- energy convention from RPModel)
    - g_phi(x) = sigmoid(s_phi(x))         (2-layer MLP gating network)
    - Z(phi) = sum_x [ g_phi(x) * P_pw(x) + (1 - g_phi(x)) * P_rp(x) ]
             = E_{x ~ P_pw}[g_phi(x)] + E_{x ~ P_rp}[1 - g_phi(x)]  in (0, 2).

Key Properties:
---------------
- Zero MCMC inside the training loop: base log-probabilities and (for N > 20) a fixed
  bank of Gibbs samples from each frozen expert are precomputed once offline.
- Exact 2^N normalization for N <= 20; unbiased Monte Carlo Z(phi) estimation for N > 20.
- Exact sampling via multinomial draw (N <= 20) or vectorized rejection sampling (any N)
  with acceptance probability Z(phi) / 2 ~ 0.5.
"""

import copy
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.pairwise_model import PairwiseMEModel
from src.rp_model import RPModel


class MoEMaxEntModel(nn.Module):
    """
    Gated Mixture of Experts Maximum Entropy model combining a frozen PairwiseMEModel
    and a frozen RPModel through a lightweight neural gating network g_phi(x).
    """

    def __init__(
        self,
        pw_model: PairwiseMEModel,
        rp_model: RPModel,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        log_z_pw: Optional[float] = None,
        log_z_rp: Optional[float] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            pw_model (PairwiseMEModel): Pre-trained pairwise MaxEnt expert (frozen).
            rp_model (RPModel): Pre-trained Random Projections MaxEnt expert (frozen).
            hidden_dim (int): Hidden width of the 2-layer gating MLP (default 64).
            dropout (float): Dropout probability in the gating MLP (default 0.1).
            log_z_pw (float | None): Optional precomputed log Z for pw_model.
            log_z_rp (float | None): Optional precomputed log Z for rp_model.
            device (torch.device | None): Target device; defaults to pw_model.device.
        """
        super().__init__()

        if pw_model.size != rp_model.n_neurons:
            raise ValueError(
                f"Expert neuron count mismatch: pw_model.size={pw_model.size} "
                f"vs rp_model.n_neurons={rp_model.n_neurons}"
            )

        self.n_neurons = pw_model.size
        self.size = self.n_neurons
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.device = device if device is not None else pw_model.device

        # Store experts as submodules and freeze all their parameters
        self.pw_model = pw_model
        self.rp_model = rp_model
        self._freeze_experts()

        # Lightweight 2-layer gating MLP: Linear -> SiLU -> [Dropout] -> Linear(hidden_dim, 1)
        layers = [
            nn.Linear(self.n_neurons, hidden_dim),
            nn.SiLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(p=dropout))
        final_layer = nn.Linear(hidden_dim, 1)
        # Small weights + zero bias so g_phi(x) ~ 0.5 at initialization
        nn.init.normal_(final_layer.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(final_layer.bias)
        layers.append(final_layer)
        self.gate_net = nn.Sequential(*layers)

        # Move everything to target device and keep expert .device attributes consistent
        self.to(self.device)
        self.pw_model.device = self.device
        self.rp_model.device = self.device

        # Precomputed / cached log partition functions
        self.log_z_pw: Optional[float] = (
            float(log_z_pw)
            if log_z_pw is not None
            else (
                float(getattr(pw_model, "log_z"))
                if getattr(pw_model, "log_z", None) is not None
                else None
            )
        )
        self.log_z_rp: Optional[float] = (
            float(log_z_rp)
            if log_z_rp is not None
            else (
                float(getattr(rp_model, "log_z"))
                if getattr(rp_model, "log_z", None) is not None
                else None
            )
        )
        self.log_z: Optional[float] = None
        self.se_log_z: Optional[float] = None

        # Lazily populated caches
        self._all_words_tensor: Optional[torch.Tensor] = None
        self._cached_probs: Optional[torch.Tensor] = None
        self._cached_samples_pw: Optional[torch.Tensor] = None
        self._cached_samples_rp: Optional[torch.Tensor] = None

    def _freeze_experts(self) -> None:
        """Freeze parameters and set eval mode on both expert models safely."""
        for p in self.pw_model.parameters():
            p.requires_grad_(False)
        for p in self.rp_model.parameters():
            p.requires_grad_(False)
        # Use nn.Module.train directly because PairwiseMEModel overrides .train(samples, ...)
        nn.Module.train(self.pw_model, False)
        nn.Module.train(self.rp_model, False)

    def train(self, mode: bool = True):
        """
        Toggle training mode for gate_net only while keeping frozen experts in eval mode.
        Avoids calling PairwiseMEModel.train(bool) which is overridden for model fitting.
        """
        self.training = mode
        self.gate_net.train(mode)
        nn.Module.train(self.pw_model, False)
        nn.Module.train(self.rp_model, False)
        return self

    @property
    def all_words_tensor(self) -> torch.Tensor:
        """
        Lazily construct and cache all 2^N binary states for exact inference (N <= 20).
        """
        if self.n_neurons > 20:
            raise RuntimeError(
                f"Exact 2^N state enumeration (all_words_tensor) is disabled for "
                f"n_neurons={self.n_neurons} (> 20) to prevent OOM. Use Monte Carlo methods instead."
            )
        target_device = next(self.gate_net.parameters()).device
        target_dtype = next(self.gate_net.parameters()).dtype
        if (
            self._all_words_tensor is None
            or self._all_words_tensor.device != target_device
            or self._all_words_tensor.dtype != target_dtype
        ):
            states = torch.arange(1 << self.n_neurons, device=target_device, dtype=torch.long)
            bits = torch.arange(self.n_neurons - 1, -1, -1, device=target_device)
            self._all_words_tensor = ((states.unsqueeze(1) >> bits) & 1).to(target_dtype)
        return self._all_words_tensor

    # ------------------------------------------------------------------
    # 1. Gating & Base Expert Log-Probabilities
    # ------------------------------------------------------------------

    def gate_logits(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute raw scalar gating logits s_phi(x) of shape (B,).
        """
        x = x.to(device=self.device, dtype=torch.float32)
        return self.gate_net(x).squeeze(-1)

    def gate_probs(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute gating probabilities g_phi(x) = sigmoid(s_phi(x)) in (0, 1) of shape (B,).
        """
        return torch.sigmoid(self.gate_logits(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning raw gating logits s_phi(x) of shape (B,).
        """
        return self.gate_logits(x)

    def _ensure_base_log_z(
        self,
        ref_samples: Optional[torch.Tensor] = None,
        ais_k: int = 200,
        ais_M: int = 500,
        ais_separation: int = 1,
    ) -> Tuple[float, float]:
        """
        Ensure self.log_z_pw and self.log_z_rp are populated (exact for N <= 20, AIS for N > 20).
        """
        with torch.no_grad():
            if self.log_z_pw is None:
                if self.n_neurons <= 20:
                    self.log_z_pw = float(self.pw_model.compute_log_partition_function().item())
                else:
                    lz_pw, _, _ = self.pw_model.approximate_z(
                        samples=ref_samples, k=ais_k, M=ais_M, separation=ais_separation
                    )
                    self.log_z_pw = float(lz_pw)

            if self.log_z_rp is None:
                if self.n_neurons <= 20:
                    self.log_z_rp = float(self.rp_model.compute_log_partition_function().item())
                else:
                    lz_rp, _, _ = self.rp_model.estimate_log_z(
                        samples=ref_samples, k=ais_k, M=ais_M, separation=ais_separation
                    )
                    self.log_z_rp = float(lz_rp)

        return self.log_z_pw, self.log_z_rp

    @torch.no_grad()
    def _base_log_probs(
        self, x: torch.Tensor, chunk_size: int = 65536
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute normalized base log-probabilities (log P_pw(x), log P_rp(x)) for x of shape (B, N).
        Respects the sign conventions of both experts:
            log P_pw(x) = +E_pw(x) - log Z_pw
            log P_rp(x) = -E_rp(x) - log Z_rp
        """
        if self.log_z_pw is None or self.log_z_rp is None:
            raise ValueError(
                "Base log partition functions (log_z_pw, log_z_rp) are not set. "
                "Call train_gate(), compute_log_partition_function(), or pass them to __init__."
            )

        x = x.to(device=self.device, dtype=torch.float32)
        n = x.shape[0]

        if n > chunk_size:
            pw_chunks = [
                self.pw_model.get_energies(x[start : start + chunk_size]) - self.log_z_pw
                for start in range(0, n, chunk_size)
            ]
            log_p_pw = torch.cat(pw_chunks, dim=0)
        else:
            log_p_pw = self.pw_model.get_energies(x) - self.log_z_pw

        log_p_rp = self.rp_model.log_likelihood(x, log_z=self.log_z_rp, chunk_size=chunk_size)
        return log_p_pw, log_p_rp

    def _exact_log_z_from_precomputed(
        self,
        all_words: torch.Tensor,
        all_log_p_pw: torch.Tensor,
        all_log_p_rp: torch.Tensor,
        chunk_size: int = 65536,
    ) -> torch.Tensor:
        """
        Compute exact log Z(phi) = logsumexp_x log P_tilde(x; phi) using precomputed
        base log-probabilities over all 2^N states. Differentiable w.r.t. gate_net.
        """
        num_states = all_words.shape[0]
        if num_states <= chunk_size:
            s_all = self.gate_logits(all_words)
            log_tilde = torch.logaddexp(
                F.logsigmoid(s_all) + all_log_p_pw,
                F.logsigmoid(-s_all) + all_log_p_rp,
            )
            return torch.logsumexp(log_tilde, dim=0)

        chunk_lse = []
        for start in range(0, num_states, chunk_size):
            end = min(start + chunk_size, num_states)
            s_c = self.gate_logits(all_words[start:end])
            lt_c = torch.logaddexp(
                F.logsigmoid(s_c) + all_log_p_pw[start:end],
                F.logsigmoid(-s_c) + all_log_p_rp[start:end],
            )
            chunk_lse.append(torch.logsumexp(lt_c, dim=0))
        return torch.logsumexp(torch.stack(chunk_lse), dim=0)

    def _mc_log_z_from_bank(
        self,
        samples_pw: torch.Tensor,
        samples_rp: torch.Tensor,
        chunk_size: int = 65536,
    ) -> torch.Tensor:
        """
        Compute Monte Carlo log Z_hat(phi) = log(mean(sigmoid(s(S_pw))) + mean(sigmoid(-s(S_rp)))).
        Differentiable w.r.t. gate_net.
        """
        if samples_pw.shape[0] <= chunk_size:
            mean_pw = torch.sigmoid(self.gate_logits(samples_pw)).mean()
        else:
            sum_pw = torch.zeros((), device=self.device, dtype=torch.float32)
            for start in range(0, samples_pw.shape[0], chunk_size):
                sum_pw = sum_pw + torch.sigmoid(
                    self.gate_logits(samples_pw[start : start + chunk_size])
                ).sum()
            mean_pw = sum_pw / samples_pw.shape[0]

        if samples_rp.shape[0] <= chunk_size:
            mean_rp = torch.sigmoid(-self.gate_logits(samples_rp)).mean()
        else:
            sum_rp = torch.zeros((), device=self.device, dtype=torch.float32)
            for start in range(0, samples_rp.shape[0], chunk_size):
                sum_rp = sum_rp + torch.sigmoid(
                    -self.gate_logits(samples_rp[start : start + chunk_size])
                ).sum()
            mean_rp = sum_rp / samples_rp.shape[0]

        z_hat = torch.clamp(mean_pw + mean_rp, min=1e-12)
        return torch.log(z_hat)

    # ------------------------------------------------------------------
    # 2. Gate Training (Offline Precomputation + AdamW + Early Stopping)
    # ------------------------------------------------------------------

    def train_gate(
        self,
        train_samples: torch.Tensor,
        val_samples: torch.Tensor,
        epochs: int = 200,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        patience: int = 20,
        min_delta: float = 1e-5,
        log_z_pw: Optional[float] = None,
        log_z_rp: Optional[float] = None,
        samples_pw: Optional[torch.Tensor] = None,
        samples_rp: Optional[torch.Tensor] = None,
        n_mc_samples: int = 20000,
        mc_batch_size: Optional[int] = 2048,
        ais_k: int = 200,
        ais_M: int = 500,
        chunk_size: int = 65536,
        verbose: bool = False,
    ) -> Dict[str, object]:
        """
        Train the gating network phi via gradient descent on exact (N <= 20) or
        Monte Carlo (N > 20) negative log-likelihood with zero MCMC inside the loop.

        Args:
            train_samples (torch.Tensor): Held-out gate training spikes of shape (T_tr, N).
            val_samples (torch.Tensor): Held-out gate validation spikes of shape (T_val, N).
            epochs (int): Maximum number of training epochs.
            batch_size (int): Mini-batch size for data NLL term.
            lr (float): AdamW learning rate (default 1e-3).
            weight_decay (float): AdamW weight decay (default 1e-2).
            patience (int): Early stopping patience in epochs without validation NLL improvement.
            min_delta (float): Minimum improvement in validation NLL to reset patience.
            log_z_pw (float | None): Optional precomputed log Z_pw.
            log_z_rp (float | None): Optional precomputed log Z_rp.
            samples_pw (torch.Tensor | None): Optional pre-generated Gibbs samples from pw_model (N > 20).
            samples_rp (torch.Tensor | None): Optional pre-generated Gibbs samples from rp_model (N > 20).
            n_mc_samples (int): Number of Gibbs samples per expert to draw offline when N > 20.
            mc_batch_size (int | None): Sub-batch size drawn from cached expert banks per step (N > 20).
                If None, uses the entire cached bank every step.
            ais_k (int): AIS annealing steps if log Z must be estimated (N > 20).
            ais_M (int): AIS chains if log Z must be estimated (N > 20).
            chunk_size (int): Chunk size for large state evaluations.
            verbose (bool): Print periodic epoch progress if True.

        Returns:
            dict: Training history containing 'train_nll', 'val_nll', 'best_val_nll',
                'best_epoch', 'epochs_trained', and 'log_z'.
        """
        # 1. Offline precomputation (freeze experts, compute base log Z & log-probs once)
        self._freeze_experts()

        train_x = train_samples.to(device=self.device, dtype=torch.float32)
        val_x = val_samples.to(device=self.device, dtype=torch.float32)

        if log_z_pw is not None:
            self.log_z_pw = float(log_z_pw)
        if log_z_rp is not None:
            self.log_z_rp = float(log_z_rp)
        self._ensure_base_log_z(ref_samples=train_x, ais_k=ais_k, ais_M=ais_M)

        train_log_p_pw, train_log_p_rp = self._base_log_probs(train_x, chunk_size=chunk_size)
        val_log_p_pw, val_log_p_rp = self._base_log_probs(val_x, chunk_size=chunk_size)

        use_exact = self.n_neurons <= 20
        if use_exact:
            all_words = self.all_words_tensor
            all_log_p_pw, all_log_p_rp = self._base_log_probs(all_words, chunk_size=chunk_size)
            s_pw_bank = None
            s_rp_bank = None
        else:
            all_words = None
            all_log_p_pw = None
            all_log_p_rp = None
            with torch.no_grad():
                if samples_pw is not None:
                    s_pw_bank = samples_pw.to(device=self.device, dtype=torch.float32)
                else:
                    s_pw_bank = self.pw_model.generate_gibbs_samples_batched(
                        n_samples=n_mc_samples, burnin=50, separation=2
                    ).to(device=self.device, dtype=torch.float32)

                if samples_rp is not None:
                    s_rp_bank = samples_rp.to(device=self.device, dtype=torch.float32)
                else:
                    s_rp_bank = self.rp_model.sample_gibbs(
                        n_samples=n_mc_samples,
                        n_chains=min(500, n_mc_samples),
                        burnin_sweeps=50,
                        separation_sweeps=2,
                    ).to(device=self.device, dtype=torch.float32)

            self._cached_samples_pw = s_pw_bank
            self._cached_samples_rp = s_rp_bank

        # 2. Gradient descent loop on phi
        optimizer = optim.AdamW(self.gate_net.parameters(), lr=lr, weight_decay=weight_decay)

        n_train = train_x.shape[0]
        train_nll_history = []
        val_nll_history = []
        best_val_nll = float("inf")
        best_epoch = 0
        best_state_dict = copy.deepcopy(self.gate_net.state_dict())
        epochs_no_improve = 0

        # Evaluate epoch-0 baseline before any updates so we never degrade past init
        self.eval()
        with torch.no_grad():
            if use_exact:
                val_log_z_0 = self._exact_log_z_from_precomputed(
                    all_words, all_log_p_pw, all_log_p_rp, chunk_size=chunk_size
                )
            else:
                val_log_z_0 = self._mc_log_z_from_bank(s_pw_bank, s_rp_bank, chunk_size=chunk_size)
            s_val_0 = self.gate_logits(val_x)
            val_lp_0 = torch.logaddexp(
                F.logsigmoid(s_val_0) + val_log_p_pw,
                F.logsigmoid(-s_val_0) + val_log_p_rp,
            )
            best_val_nll = float((-val_lp_0.mean() + val_log_z_0).item())

        for epoch in range(1, epochs + 1):
            self.train(True)
            perm = torch.randperm(n_train, device=self.device)
            epoch_loss_sum = 0.0
            epoch_count = 0

            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                x_b = train_x[idx]
                lp_pw_b = train_log_p_pw[idx]
                lp_rp_b = train_log_p_rp[idx]

                optimizer.zero_grad()

                s_b = self.gate_logits(x_b)
                log_p_tilde = torch.logaddexp(
                    F.logsigmoid(s_b) + lp_pw_b,
                    F.logsigmoid(-s_b) + lp_rp_b,
                )

                if use_exact:
                    log_z = self._exact_log_z_from_precomputed(
                        all_words, all_log_p_pw, all_log_p_rp, chunk_size=chunk_size
                    )
                else:
                    if mc_batch_size is not None and mc_batch_size < s_pw_bank.shape[0]:
                        pw_idx = torch.randint(0, s_pw_bank.shape[0], (mc_batch_size,), device=self.device)
                        b_pw = s_pw_bank[pw_idx]
                    else:
                        b_pw = s_pw_bank

                    if mc_batch_size is not None and mc_batch_size < s_rp_bank.shape[0]:
                        rp_idx = torch.randint(0, s_rp_bank.shape[0], (mc_batch_size,), device=self.device)
                        b_rp = s_rp_bank[rp_idx]
                    else:
                        b_rp = s_rp_bank

                    log_z = self._mc_log_z_from_bank(b_pw, b_rp, chunk_size=chunk_size)

                loss = -log_p_tilde.mean() + log_z
                loss.backward()
                optimizer.step()

                bs = idx.shape[0]
                epoch_loss_sum += float(loss.item()) * bs
                epoch_count += bs

            train_nll = epoch_loss_sum / max(epoch_count, 1)
            train_nll_history.append(train_nll)

            # Validation evaluation (eval mode, full normalization reference)
            self.eval()
            with torch.no_grad():
                if use_exact:
                    val_log_z = self._exact_log_z_from_precomputed(
                        all_words, all_log_p_pw, all_log_p_rp, chunk_size=chunk_size
                    )
                else:
                    val_log_z = self._mc_log_z_from_bank(s_pw_bank, s_rp_bank, chunk_size=chunk_size)

                s_val = self.gate_logits(val_x)
                val_log_p_tilde = torch.logaddexp(
                    F.logsigmoid(s_val) + val_log_p_pw,
                    F.logsigmoid(-s_val) + val_log_p_rp,
                )
                val_nll = float((-val_log_p_tilde.mean() + val_log_z).item())
                val_nll_history.append(val_nll)

            if val_nll < best_val_nll - min_delta:
                best_val_nll = val_nll
                best_epoch = epoch
                best_state_dict = copy.deepcopy(self.gate_net.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if verbose and (epoch == 1 or epoch % 20 == 0 or epochs_no_improve >= patience):
                print(
                    f"[MoE Epoch {epoch:3d}/{epochs}] "
                    f"train_nll={train_nll:.5f}  val_nll={val_nll:.5f}  best_val={best_val_nll:.5f}"
                )

            if epochs_no_improve >= patience:
                break

        # Restore best checkpoint and compute final normalization constant
        self.gate_net.load_state_dict(best_state_dict)
        self.eval()
        if use_exact:
            self.compute_log_partition_function(chunk_size=chunk_size)
        else:
            self.estimate_log_z(samples_pw=s_pw_bank, samples_rp=s_rp_bank, chunk_size=chunk_size)

        return {
            "train_nll": train_nll_history,
            "val_nll": val_nll_history,
            "best_val_nll": best_val_nll,
            "best_epoch": best_epoch,
            "epochs_trained": len(val_nll_history),
            "log_z": self.log_z,
        }

    # ------------------------------------------------------------------
    # 3. Post-Training Normalization, Likelihoods & Sampling
    # ------------------------------------------------------------------

    def compute_log_partition_function(self, chunk_size: int = 65536) -> torch.Tensor:
        """
        Compute the exact log partition function log Z(phi) by summing over all 2^N binary states.
        Strictly gated to N <= 20 (raises RuntimeError for N > 20).
        """
        words = self.all_words_tensor  # Raises RuntimeError if N > 20
        self._ensure_base_log_z()
        all_log_p_pw, all_log_p_rp = self._base_log_probs(words, chunk_size=chunk_size)

        num_states = words.shape[0]
        if num_states <= chunk_size:
            s_all = self.gate_logits(words)
            log_tilde = torch.logaddexp(
                F.logsigmoid(s_all) + all_log_p_pw,
                F.logsigmoid(-s_all) + all_log_p_rp,
            )
            log_z = torch.logsumexp(log_tilde, dim=0)
            self._cached_probs = torch.exp(log_tilde - log_z).detach()
        else:
            log_tilde_chunks = []
            for start in range(0, num_states, chunk_size):
                end = min(start + chunk_size, num_states)
                s_c = self.gate_logits(words[start:end])
                lt_c = torch.logaddexp(
                    F.logsigmoid(s_c) + all_log_p_pw[start:end],
                    F.logsigmoid(-s_c) + all_log_p_rp[start:end],
                )
                log_tilde_chunks.append(lt_c)
            log_tilde = torch.cat(log_tilde_chunks, dim=0)
            log_z = torch.logsumexp(log_tilde, dim=0)
            self._cached_probs = torch.exp(log_tilde - log_z).detach()

        self.log_z = float(log_z.detach().item())
        self.se_log_z = 0.0
        return log_z

    @torch.no_grad()
    def estimate_log_z(
        self,
        samples_pw: Optional[torch.Tensor] = None,
        samples_rp: Optional[torch.Tensor] = None,
        n_samples: int = 50000,
        chunk_size: int = 65536,
    ) -> Tuple[float, float]:
        """
        Estimate log Z(phi) via Monte Carlo using samples from each frozen expert:
            Z_hat(phi) = mean(g_phi(S_pw)) + mean(1 - g_phi(S_rp))
        with Delta-Method standard error SE(log Z_hat) = sqrt(Var(Z_hat)) / Z_hat.

        Stores self.log_z and self.se_log_z and returns (log_z, se_log_z).
        """
        was_training = self.training
        self.eval()
        try:
            if samples_pw is None:
                s_pw = self.pw_model.generate_gibbs_samples_batched(
                    n_samples=n_samples, burnin=50, separation=2
                ).to(device=self.device, dtype=torch.float32)
            else:
                s_pw = samples_pw.to(device=self.device, dtype=torch.float32)

            if samples_rp is None:
                s_rp = self.rp_model.sample_gibbs(
                    n_samples=n_samples,
                    n_chains=min(500, n_samples),
                    burnin_sweeps=50,
                    separation_sweeps=2,
                ).to(device=self.device, dtype=torch.float32)
            else:
                s_rp = samples_rp.to(device=self.device, dtype=torch.float32)

            g_pw = torch.cat(
                [
                    torch.sigmoid(self.gate_logits(s_pw[i : i + chunk_size]))
                    for i in range(0, s_pw.shape[0], chunk_size)
                ],
                dim=0,
            )
            one_minus_g_rp = torch.cat(
                [
                    torch.sigmoid(-self.gate_logits(s_rp[i : i + chunk_size]))
                    for i in range(0, s_rp.shape[0], chunk_size)
                ],
                dim=0,
            )

            mean_pw = g_pw.mean()
            mean_rp = one_minus_g_rp.mean()
            z_hat = torch.clamp(mean_pw + mean_rp, min=1e-12)

            var_pw = g_pw.var(unbiased=True) / g_pw.shape[0] if g_pw.shape[0] > 1 else torch.zeros_like(z_hat)
            var_rp = (
                one_minus_g_rp.var(unbiased=True) / one_minus_g_rp.shape[0]
                if one_minus_g_rp.shape[0] > 1
                else torch.zeros_like(z_hat)
            )
            se_log_z = torch.sqrt(var_pw + var_rp) / z_hat
            log_z = torch.log(z_hat)

            self.log_z = float(log_z.item())
            self.se_log_z = float(se_log_z.item())
            return self.log_z, self.se_log_z
        finally:
            if was_training:
                self.train(True)

    def log_likelihood(
        self,
        samples: torch.Tensor,
        log_z: Optional[float] = None,
        chunk_size: int = 65536,
    ) -> torch.Tensor:
        """
        Evaluate normalized log-probabilities log P_mix(x; phi) on a batch of samples.
        """
        z_val = self.log_z if log_z is None else float(log_z)
        if z_val is None:
            raise ValueError(
                "log_z is not set. Pass log_z explicitly or call compute_log_partition_function() "
                "/ estimate_log_z() / train_gate() first."
            )

        x = samples.to(device=self.device, dtype=torch.float32)
        n = x.shape[0]
        if n <= chunk_size:
            s = self.gate_logits(x)
            log_p_pw, log_p_rp = self._base_log_probs(x, chunk_size=chunk_size)
            log_p_tilde = torch.logaddexp(
                F.logsigmoid(s) + log_p_pw,
                F.logsigmoid(-s) + log_p_rp,
            )
            return log_p_tilde - z_val

        out_chunks = []
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            x_c = x[start:end]
            s_c = self.gate_logits(x_c)
            lp_pw_c, lp_rp_c = self._base_log_probs(x_c, chunk_size=chunk_size)
            lt_c = torch.logaddexp(
                F.logsigmoid(s_c) + lp_pw_c,
                F.logsigmoid(-s_c) + lp_rp_c,
            )
            out_chunks.append(lt_c - z_val)
        return torch.cat(out_chunks, dim=0)

    def get_probabilities(
        self,
        samples: torch.Tensor,
        log_z: Optional[float] = None,
        chunk_size: int = 65536,
    ) -> torch.Tensor:
        """
        Compute normalized probabilities P_mix(x; phi) for the given samples.
        """
        return torch.exp(self.log_likelihood(samples, log_z=log_z, chunk_size=chunk_size))

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        samples_pw: Optional[torch.Tensor] = None,
        samples_rp: Optional[torch.Tensor] = None,
        method: str = "auto",
        chunk_size: int = 65536,
    ) -> torch.Tensor:
        """
        Draw samples from the normalized MoE distribution P_mix(x; phi).

        Args:
            n_samples (int): Number of binary patterns to sample.
            samples_pw (torch.Tensor | None): Optional candidate pool from pw_model for rejection sampling.
            samples_rp (torch.Tensor | None): Optional candidate pool from rp_model for rejection sampling.
            method (str): One of 'auto', 'exact', or 'rejection'.
                - 'auto': uses exact 2^N multinomial sampling if N <= 20 and no candidate pools
                  are supplied, otherwise uses exact vectorized rejection sampling.
                - 'exact': exact multinomial draw over all 2^N states (requires N <= 20).
                - 'rejection': exact vectorized rejection sampling (works for any N). Proposes
                  equal numbers of candidates from P_pw and P_rp, accepting PW candidates with
                  probability g_phi(x) and RP candidates with probability 1 - g_phi(x).
            chunk_size (int): Chunk size for gating evaluations.

        Returns:
            torch.Tensor: Sampled binary patterns of shape (n_samples, N).
        """
        if n_samples <= 0:
            return torch.empty((0, self.n_neurons), dtype=torch.float32, device=self.device)

        if method not in ("auto", "exact", "rejection"):
            raise ValueError(f"method must be 'auto', 'exact', or 'rejection', got {method!r}")

        use_exact = (
            method == "exact"
            or (method == "auto" and self.n_neurons <= 20 and samples_pw is None and samples_rp is None)
        )

        was_training = self.training
        self.eval()
        try:
            if use_exact:
                self.compute_log_partition_function(chunk_size=chunk_size)
                idx = torch.multinomial(self._cached_probs, num_samples=n_samples, replacement=True)
                return self.all_words_tensor[idx].clone()

            # Exact vectorized rejection sampling:
            # Proposal Q(x) = 0.5 * P_pw(x) + 0.5 * P_rp(x)
            # Accept PW candidate with prob g_phi(x), RP candidate with prob 1 - g_phi(x).
            # Acceptance rate = Z(phi) / 2, exact target = P_mix(x).
            accepted_chunks = []
            collected = 0

            pool_pw = (
                samples_pw.to(device=self.device, dtype=torch.float32)
                if samples_pw is not None
                else None
            )
            pool_rp = (
                samples_rp.to(device=self.device, dtype=torch.float32)
                if samples_rp is not None
                else None
            )

            max_rounds = 100
            for round_idx in range(max_rounds):
                remaining = n_samples - collected
                if remaining <= 0:
                    break

                # Propose equal counts from PW and RP to preserve exact 50/50 proposal ratio
                batch_m = max(int(1.5 * remaining), 2048)

                if pool_pw is not None:
                    if round_idx == 0 and pool_pw.shape[0] >= batch_m:
                        idx_pw = torch.randperm(pool_pw.shape[0], device=self.device)[:batch_m]
                    else:
                        idx_pw = torch.randint(0, pool_pw.shape[0], (batch_m,), device=self.device)
                    cand_pw = pool_pw[idx_pw]
                else:
                    cand_pw = self.pw_model.generate_gibbs_samples_batched(
                        n_samples=batch_m, burnin=40, separation=2
                    ).to(device=self.device, dtype=torch.float32)

                if pool_rp is not None:
                    if round_idx == 0 and pool_rp.shape[0] >= batch_m:
                        idx_rp = torch.randperm(pool_rp.shape[0], device=self.device)[:batch_m]
                    else:
                        idx_rp = torch.randint(0, pool_rp.shape[0], (batch_m,), device=self.device)
                    cand_rp = pool_rp[idx_rp]
                else:
                    cand_rp = self.rp_model.sample_gibbs(
                        n_samples=batch_m,
                        n_chains=min(500, batch_m),
                        burnin_sweeps=40,
                        separation_sweeps=2,
                    ).to(device=self.device, dtype=torch.float32)

                # Evaluate acceptance probabilities
                p_acc_pw = torch.cat(
                    [
                        torch.sigmoid(self.gate_logits(cand_pw[i : i + chunk_size]))
                        for i in range(0, cand_pw.shape[0], chunk_size)
                    ],
                    dim=0,
                )
                p_acc_rp = torch.cat(
                    [
                        torch.sigmoid(-self.gate_logits(cand_rp[i : i + chunk_size]))
                        for i in range(0, cand_rp.shape[0], chunk_size)
                    ],
                    dim=0,
                )

                acc_pw = cand_pw[torch.rand_like(p_acc_pw) < p_acc_pw]
                acc_rp = cand_rp[torch.rand_like(p_acc_rp) < p_acc_rp]

                if acc_pw.shape[0] > 0:
                    accepted_chunks.append(acc_pw)
                    collected += acc_pw.shape[0]
                if acc_rp.shape[0] > 0:
                    accepted_chunks.append(acc_rp)
                    collected += acc_rp.shape[0]

            if collected < n_samples:
                raise RuntimeError(
                    f"Rejection sampling collected only {collected}/{n_samples} samples "
                    f"after {max_rounds} rounds (gate may be degenerate)."
                )

            all_accepted = torch.cat(accepted_chunks, dim=0)
            perm = torch.randperm(all_accepted.shape[0], device=self.device)[:n_samples]
            return all_accepted[perm]
        finally:
            if was_training:
                self.train(True)


# ======================================================================
# Verification & Synthetic Benchmarks (No Real V1 Dataset)
# ======================================================================


def run_small_n_sanity_check(n_neurons: int = 10, seed: int = 42) -> None:
    """
    Small-N exact sanity check verifying:
      1. Monte Carlo estimate_log_z() matches exact compute_log_partition_function() within SE.
      2. Rejection-sampled marginals <x_i> and population count P(K) match exact 2^N MoE probs.
    """
    print("=" * 72)
    print(f"1. Small-N Exact Sanity Check (N = {n_neurons})")
    print("=" * 72)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Construct two non-trivial frozen experts
    num_pw_factors = n_neurons + (n_neurons * (n_neurons - 1) // 2)
    pw_factors = torch.zeros(num_pw_factors, dtype=torch.float32)
    pw_factors[:n_neurons] = torch.randn(n_neurons) * 0.6 - 0.5
    pw_factors[n_neurons:] = torch.randn(num_pw_factors - n_neurons) * 0.35
    pw_model = PairwiseMEModel(n_neurons, given_factors=pw_factors)

    rp_lambdas = torch.randn(50, dtype=torch.float32) * 0.6
    rp_model = RPModel(
        n_neurons=n_neurons,
        n_projections=50,
        indegree=3.0,
        theta=1.2,
        given_lambdas=rp_lambdas,
    )

    moe = MoEMaxEntModel(pw_model, rp_model, hidden_dim=32, dropout=0.0)
    # Perturb final gate layer so g_phi(x) varies strongly across patterns (not constant 0.5)
    with torch.no_grad():
        for m in moe.gate_net.modules():
            if isinstance(m, nn.Linear) and m.out_features == 1:
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                nn.init.constant_(m.bias, 0.3)
    moe.eval()

    # Exact log Z and exact 2^N distribution
    log_z_exact = float(moe.compute_log_partition_function().item())
    all_words = moe.all_words_tensor
    exact_probs = moe.get_probabilities(all_words, log_z=log_z_exact).detach()
    exact_g = moe.gate_probs(all_words).detach()
    print(
        f"Gate range over 2^{n_neurons} states: "
        f"min={exact_g.min().item():.4f}, mean={exact_g.mean().item():.4f}, max={exact_g.max().item():.4f}"
    )

    # Monte Carlo log Z check
    n_mc = 40000
    log_z_mc, se_log_z = moe.estimate_log_z(n_samples=n_mc)
    z_err = abs(log_z_mc - log_z_exact)
    print(
        f"log Z exact = {log_z_exact:.6f} | "
        f"log Z MC ({n_mc} samples) = {log_z_mc:.6f} +/- {se_log_z:.6f} | "
        f"|err| = {z_err:.6f} ({z_err / max(se_log_z, 1e-12):.2f} SE)"
    )
    assert z_err < max(5.0 * se_log_z, 0.015), (
        f"Monte Carlo log Z mismatch: exact={log_z_exact:.6f}, mc={log_z_mc:.6f}, se={se_log_z:.6f}"
    )

    # Rejection sampling vs exact marginals <x_i> and P(K)
    n_rej = 40000
    rej_samples = moe.sample(n_samples=n_rej, method="rejection")

    exact_marginals = torch.matmul(exact_probs, all_words)
    rej_marginals = rej_samples.mean(dim=0)
    max_marg_err = float(torch.max(torch.abs(exact_marginals - rej_marginals)).item())

    exact_k = all_words.sum(dim=1).long()
    p_k_exact = torch.zeros(n_neurons + 1, device=all_words.device)
    p_k_exact.scatter_add_(0, exact_k, exact_probs)

    rej_k = rej_samples.sum(dim=1).long()
    p_k_rej = torch.bincount(rej_k, minlength=n_neurons + 1).float() / n_rej
    max_pk_err = float(torch.max(torch.abs(p_k_exact - p_k_rej)).item())

    print(
        f"Rejection sampling ({n_rej} samples): "
        f"max |<x_i>_rej - <x_i>_exact| = {max_marg_err:.5f} | "
        f"max |P_rej(K) - P_exact(K)| = {max_pk_err:.5f}"
    )
    assert max_marg_err < 0.02, f"Marginal mismatch too large: {max_marg_err:.5f}"
    assert max_pk_err < 0.02, f"P(K) mismatch too large: {max_pk_err:.5f}"
    print("Small-N exact sanity check PASSED.\n")


def _sample_exact_from_probs(
    all_words: torch.Tensor, probs: torch.Tensor, n_samples: int
) -> torch.Tensor:
    """Draw exact i.i.d. samples from a discrete distribution over all 2^N states."""
    idx = torch.multinomial(probs, num_samples=n_samples, replacement=True)
    return all_words[idx].clone()


def _evaluate_synthetic_case(
    case_name: str,
    gt_all_words: torch.Tensor,
    gt_probs: torch.Tensor,
    n_neurons: int,
    rp_n_projections: int = 80,
    rp_indegree: float = 4.0,
    rp_theta: float = 2.0,
    given_rp_A: Optional[torch.Tensor] = None,
    seed: int = 123,
) -> Dict[str, float]:
    """
    Generate synthetic dataset from (gt_all_words, gt_probs), split into
    base_train / gate_train / gate_val / test, fit PairwiseMEModel and RPModel
    on base_train, fit MoEMaxEntModel on gate_train/gate_val, and evaluate on test.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Exact i.i.d. draws from ground-truth distribution
    n_base_train = 6000
    n_gate_train = 2500
    n_gate_val = 2000
    n_test = 3000
    all_data = _sample_exact_from_probs(
        gt_all_words, gt_probs, n_base_train + n_gate_train + n_gate_val + n_test
    )
    base_train = all_data[:n_base_train]
    gate_train = all_data[n_base_train : n_base_train + n_gate_train]
    gate_val = all_data[n_base_train + n_gate_train : n_base_train + n_gate_train + n_gate_val]
    test_data = all_data[n_base_train + n_gate_train + n_gate_val :]

    # Train PairwiseMEModel on base_train
    pw_model = PairwiseMEModel(n_neurons)
    pw_model.train_regularized(base_train, lr=0.05, iterations=400, std_factor=0.3)
    with torch.no_grad():
        log_z_pw = float(pw_model.compute_log_partition_function().item())

    # Train RPModel on base_train
    rp_model = RPModel(
        n_neurons=n_neurons,
        n_projections=rp_n_projections,
        indegree=rp_indegree,
        theta=rp_theta,
        given_A=given_rp_A,
    )
    rp_model.train_exact_z(
        base_train, lr=0.05, iterations=400, use_clopper_pearson=True, alpha=0.3173
    )
    with torch.no_grad():
        log_z_rp = float(rp_model.compute_log_partition_function().item())

    # Train MoEMaxEntModel on held-out gate_train / gate_val
    moe_model = MoEMaxEntModel(
        pw_model,
        rp_model,
        hidden_dim=64,
        dropout=0.1,
        log_z_pw=log_z_pw,
        log_z_rp=log_z_rp,
    )
    moe_model.train_gate(
        train_samples=gate_train,
        val_samples=gate_val,
        epochs=250,
        batch_size=256,
        lr=3e-3,
        weight_decay=1e-2,
        patience=25,
        verbose=False,
    )

    # Evaluate test NLL and mean g_phi(x)
    moe_model.eval()
    with torch.no_grad():
        test_x = test_data.to(moe_model.device)
        log_p_pw_test = pw_model.get_energies(test_x) - log_z_pw
        log_p_rp_test = rp_model.log_likelihood(test_x, log_z=log_z_rp)

        nll_pw = float((-log_p_pw_test.mean()).item())
        nll_rp = float((-log_p_rp_test.mean()).item())

        # Static 50/50 mixture: Z = 0.5*1 + 0.5*1 = 1 -> log Z = 0
        log_half = float(np.log(0.5))
        log_p_5050 = torch.logaddexp(log_half + log_p_pw_test, log_half + log_p_rp_test)
        nll_5050 = float((-log_p_5050.mean()).item())

        log_p_moe_test = moe_model.log_likelihood(test_x)
        nll_moe = float((-log_p_moe_test.mean()).item())
        mean_g = float(moe_model.gate_probs(test_x).mean().item())

    return {
        "case": case_name,
        "nll_pw": nll_pw,
        "nll_rp": nll_rp,
        "nll_5050": nll_5050,
        "nll_moe": nll_moe,
        "mean_g": mean_g,
    }


def test_moe_on_synthetic_rp_and_boltzmann(n_neurons: int = 10, seed: int = 123) -> None:
    """
    Synthetic benchmark verifying MoEMaxEntModel on:
      - Case A: Synthetic RP data (higher-order threshold interactions) -> MoE matches/beats RP, mean g -> 0.
      - Case B: Synthetic Boltzmann (Pairwise) data -> MoE matches/beats Pairwise, mean g -> 1.
    """
    print("=" * 72)
    print(f"2. Synthetic Benchmark: RP vs. Boltzmann Ground Truth (N = {n_neurons})")
    print("=" * 72)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # --- Case A: Ground-truth RPModel with prominent higher-order threshold features ---
    gt_rp_lambdas = torch.randn(60, dtype=torch.float32) * 1.8
    gt_rp = RPModel(
        n_neurons=n_neurons,
        n_projections=60,
        indegree=4.0,
        theta=2.2,
        given_lambdas=gt_rp_lambdas,
    )
    with torch.no_grad():
        gt_rp_log_z = float(gt_rp.compute_log_partition_function().item())
        gt_rp_words = gt_rp.all_words_tensor
        gt_rp_probs = gt_rp.get_probabilities(gt_rp_words, log_z=gt_rp_log_z)

    res_a = _evaluate_synthetic_case(
        case_name="Case A: Synthetic RP",
        gt_all_words=gt_rp_words,
        gt_probs=gt_rp_probs,
        n_neurons=n_neurons,
        rp_n_projections=60,
        rp_indegree=4.0,
        rp_theta=2.2,
        given_rp_A=gt_rp.A,
        seed=seed + 1,
    )

    # --- Case B: Ground-truth PairwiseMEModel (Boltzmann) ---
    torch.manual_seed(seed + 10)
    num_pw_factors = n_neurons + (n_neurons * (n_neurons - 1) // 2)
    gt_pw_factors = torch.zeros(num_pw_factors, dtype=torch.float32)
    gt_pw_factors[:n_neurons] = torch.randn(n_neurons) * 0.7 - 1.0
    gt_pw_factors[n_neurons:] = torch.randn(num_pw_factors - n_neurons) * 0.75
    gt_pw = PairwiseMEModel(n_neurons, given_factors=gt_pw_factors)
    with torch.no_grad():
        gt_pw_log_z = float(gt_pw.compute_log_partition_function().item())
        gt_pw_words = gt_pw.all_words_tensor
        gt_pw_probs = gt_pw.get_probabilities(gt_pw_words, log_z=gt_pw_log_z)

    res_b = _evaluate_synthetic_case(
        case_name="Case B: Synthetic Boltzmann",
        gt_all_words=gt_pw_words,
        gt_probs=gt_pw_probs,
        n_neurons=n_neurons,
        rp_n_projections=60,
        rp_indegree=4.0,
        rp_theta=2.2,
        given_rp_A=None,
        seed=seed + 2,
    )

    # Print clean summary table
    header = (
        f"{'Dataset':<28} | {'Pairwise':>9} | {'RP':>9} | "
        f"{'50/50 Mix':>9} | {'MoE':>9} | {'Mean g(x)':>9}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)
    for r in (res_a, res_b):
        print(
            f"{r['case']:<28} | {r['nll_pw']:9.5f} | {r['nll_rp']:9.5f} | "
            f"{r['nll_5050']:9.5f} | {r['nll_moe']:9.5f} | {r['mean_g']:9.4f}"
        )
    print(sep)

    # Assertions: MoE should select the true expert and match or beat it (within small tolerance)
    assert res_a["nll_rp"] < res_a["nll_pw"], (
        f"Expected RP to beat Pairwise on Synthetic RP data: RP={res_a['nll_rp']:.5f}, PW={res_a['nll_pw']:.5f}"
    )
    assert res_a["nll_moe"] <= res_a["nll_rp"] + 0.015, (
        f"Expected MoE to match/beat RP on Synthetic RP data: MoE={res_a['nll_moe']:.5f}, RP={res_a['nll_rp']:.5f}"
    )
    assert res_a["mean_g"] < 0.25, (
        f"Expected mean g_phi(x) -> 0 on Synthetic RP data, got {res_a['mean_g']:.4f}"
    )

    assert res_b["nll_pw"] < res_b["nll_rp"], (
        f"Expected Pairwise to beat RP on Synthetic Boltzmann data: PW={res_b['nll_pw']:.5f}, RP={res_b['nll_rp']:.5f}"
    )
    assert res_b["nll_moe"] <= res_b["nll_pw"] + 0.015, (
        f"Expected MoE to match/beat Pairwise on Synthetic Boltzmann data: MoE={res_b['nll_moe']:.5f}, PW={res_b['nll_pw']:.5f}"
    )
    assert res_b["mean_g"] > 0.75, (
        f"Expected mean g_phi(x) -> 1 on Synthetic Boltzmann data, got {res_b['mean_g']:.4f}"
    )

    print("Synthetic RP & Boltzmann benchmarks PASSED.")


if __name__ == "__main__":
    run_small_n_sanity_check(n_neurons=10, seed=42)
    test_moe_on_synthetic_rp_and_boltzmann(n_neurons=10, seed=123)
