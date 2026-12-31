"""
Independent Maximum Entropy Model for binary neural population responses.

Mathematical Background:
------------------------
Given N binary neurons x = (x_1, ..., x_N) in {0, 1}^N, the Maximum Entropy
model constrained only by the first-order empirical means (<x_i>_model = <x_i>_data)
assumes conditional independence across neurons:

    P(x) = (1 / Z) * exp( sum_{i=1}^N h_i * x_i ) = prod_{i=1}^N P_i(x_i)

Because there are no interaction terms x_i * x_j, both the partition function Z
and the maximum-likelihood parameters h_i have exact closed forms for any N:

    Z     = prod_{i=1}^N (1 + exp(h_i))
    log Z = sum_{i=1}^N log(1 + exp(h_i)) = sum_{i=1}^N softplus(h_i)
    h_i   = log(p_i / (1 - p_i))

Matches the positive sign convention and core interface of `PairwiseMEModel`.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class IndependentMEModel(nn.Module):
    """
    PyTorch implementation of an independent (first-order) Maximum Entropy model
    for binary neural population states x in {0, 1}^N.
    """

    def __init__(
        self,
        n_neurons: int,
        given_factors: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the IndependentMEModel with `n_neurons` bias parameters (h_1..h_N).
        """
        super().__init__()
        self.size = n_neurons
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if given_factors is None:
            initial_factors = torch.zeros(n_neurons, dtype=torch.float32)
        else:
            initial_factors = given_factors.clone().detach().to(dtype=torch.float32)

        self.factors = nn.Parameter(initial_factors)
        self.to(self.device)

    @property
    def alphas(self) -> nn.Parameter:
        """Alias for `self.factors` (backward compatibility with legacy independent.py)."""
        return self.factors

    def get_empirical_marginals(
        self,
        samples: torch.Tensor,
        eps: float = 0.0,
        laplace_alpha: float = 0.0,
    ) -> torch.Tensor:
        """
        Compute empirical mean firing probability <x_i> for each neuron from
        `samples` of shape (num_samples, n_neurons).

        Optional smoothing prevents log(0) / log(1) when a neuron is silent or
        always active in a finite sample:
          - If `laplace_alpha > 0`: (count_i + alpha) / (M + 2 * alpha) (Beta prior).
          - If `eps > 0`: clamps marginals to [eps, 1 - eps].
        """
        x = samples.to(device=self.device, dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)

        if laplace_alpha > 0.0:
            n_samples = float(x.shape[0])
            marginals = (x.sum(dim=0) + laplace_alpha) / (n_samples + 2.0 * laplace_alpha)
        else:
            marginals = x.mean(dim=0)

        if eps > 0.0:
            marginals = marginals.clamp(min=eps, max=1.0 - eps)
        return marginals

    def calculate_factors(
        self,
        samples: torch.Tensor,
        eps: float = 1e-6,
        laplace_alpha: float = 0.0,
    ) -> torch.Tensor:
        """
        Compute exact closed-form MLE bias parameters:
            h_i = log(p_i) - log(1 - p_i)
        and store them in `self.factors`.
        """
        p = self.get_empirical_marginals(samples, eps=eps, laplace_alpha=laplace_alpha)
        factors = torch.log(p) - torch.log1p(-p)
        with torch.no_grad():
            self.factors.copy_(factors)
        return self.factors

    def fit(
        self,
        samples: torch.Tensor,
        eps: float = 1e-6,
        laplace_alpha: float = 0.0,
    ) -> torch.Tensor:
        """Closed-form MLE fit (alias for `calculate_factors`)."""
        return self.calculate_factors(samples, eps=eps, laplace_alpha=laplace_alpha)

    def get_marginals(self) -> torch.Tensor:
        """Return model marginal probabilities P(x_i = 1) = sigmoid(h_i)."""
        return torch.sigmoid(self.factors)

    def compute_energies(self, samples: torch.Tensor) -> torch.Tensor:
        """Compute E(x) = x @ h under the positive convention P(x) = exp(E(x)) / Z."""
        x = samples.to(device=self.device, dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return torch.matmul(x, self.factors)

    def compute_log_partition_function(self) -> torch.Tensor:
        """
        Exact closed-form log partition function (works for any N):
            log Z = sum_{i=1}^N log(1 + exp(h_i)) = sum_{i=1}^N softplus(h_i).
        """
        return torch.sum(F.softplus(self.factors))

    def get_log_probabilities(self, samples: torch.Tensor) -> torch.Tensor:
        """Return exact log P(x) = x @ h - log Z."""
        return self.compute_energies(samples) - self.compute_log_partition_function()

    def get_probabilities(self, samples: torch.Tensor) -> torch.Tensor:
        """Return exact P(x) = exp(x @ h - log Z)."""
        return torch.exp(self.get_log_probabilities(samples))
