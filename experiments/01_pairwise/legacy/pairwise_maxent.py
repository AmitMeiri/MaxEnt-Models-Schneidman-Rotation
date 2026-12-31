"""
========================================================================================
Pairwise Maximum Entropy (MaxEnt) Model for Binary Multivariate Data
========================================================================================

Mathematical Background:
------------------------
Given an ensemble of N binary variables, where each variable at any sample
is represented as x_i in {0, 1}:
A full population state is described by a binary word x = (x_1, x_2, ..., x_N) in {0, 1}^N.
There are 2^N possible states, which requires (2^N - 1) free parameters to fully characterize.

The Maximum Entropy principle seeks a probability distribution P(x) that maximizes
Shannon entropy:
    S = - sum_{x} P(x) * log P(x)

Subject to empirical constraints derived from observed data:
    1. Normalization constraint:
       sum_{x} P(x) = 1

    2. First-order constraints (individual means / marginals):
       <x_i>_model = <x_i>_data  for all i in {1, ..., N}

    3. Second-order constraints (pairwise correlations / co-occurrences):
       <x_i * x_j>_model = <x_i * x_j>_data  for all pairs i < j

Constrained Optimization (Lagrangian):
--------------------------------------
Solving for P(x) yields the Boltzmann (Ising-like) distribution:
    P(x) = (1 / Z) * exp( sum_i h_i * x_i + sum_{i < j} J_ij * x_i * x_j )

Where the partition function Z(h, J) normalizes the distribution:
    Z(h, J) = sum_{x in {0,1}^N} exp( sum_i h_i * x_i + sum_{i < j} J_ij * x_i * x_j )

Evaluation via Multi-Information Explained (Schneidman et al., Nature 2006):
----------------------------------------------------------------------------
    I_N = S_1 - S_N   (Total empirical correlation structure)
    I_2 = S_1 - S_2   (Structure explained by 1st and 2nd-order terms)
    Fraction Explained = I_2 / I_N * 100%
"""

from typing import Tuple, Optional, Dict, List
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np


# ======================================================================================
# DATA GENERATION SUITE
# ======================================================================================

def generate_boltzmann_triplet_data(
    num_neurons: int = 3,
    num_samples: int = 3000,
    triplet_strength: float = 0.35,
    random_seed: Optional[int] = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Test 1: Boltzmann Distribution + Weak Triplet Interaction (~5% 3rd-order).
    """
    if random_seed is not None:
        torch.manual_seed(random_seed)

    all_states = PairwiseMaxEntModel._generate_all_binary_states(num_neurons)
    h_true = torch.tensor([-1.2, -1.0, -1.1], dtype=torch.float32)
    J_true = torch.tensor([
        [0.0,  0.8,  0.6],
        [0.0,  0.0,  0.7],
        [0.0,  0.0,  0.0]
    ], dtype=torch.float32)

    first_order = all_states @ h_true
    second_order = torch.sum((all_states @ J_true) * all_states, dim=1)
    triplet_term = triplet_strength * torch.prod(all_states, dim=1)

    energy_true = first_order + second_order + triplet_term
    p_true = torch.softmax(energy_true, dim=0)

    sampled_indices = torch.multinomial(p_true, num_samples=num_samples, replacement=True)
    data = all_states[sampled_indices]
    return data, p_true


def generate_mixture_noise_data(
    num_neurons: int = 3,
    num_samples: int = 3000,
    noise_ratio: float = 0.05,
    random_seed: Optional[int] = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Test 2: Mixture Model (95% Pairwise MaxEnt + 5% Uniform Noise).
    """
    if random_seed is not None:
        torch.manual_seed(random_seed)

    num_states = 2 ** num_neurons
    all_states = PairwiseMaxEntModel._generate_all_binary_states(num_neurons)

    h_true = torch.tensor([-1.3, -0.9, -1.0], dtype=torch.float32)
    J_true = torch.tensor([
        [0.0,  0.9,  0.5],
        [0.0,  0.0,  0.8],
        [0.0,  0.0,  0.0]
    ], dtype=torch.float32)

    energy_pairwise = all_states @ h_true + torch.sum((all_states @ J_true) * all_states, dim=1)
    p_pairwise = torch.softmax(energy_pairwise, dim=0)
    p_uniform = torch.full((num_states,), 1.0 / num_states, dtype=torch.float32)
    p_true = (1.0 - noise_ratio) * p_pairwise + noise_ratio * p_uniform

    sampled_indices = torch.multinomial(p_true, num_samples=num_samples, replacement=True)
    data = all_states[sampled_indices]
    return data, p_true


def generate_pairwise_source_data(
    num_neurons: int = 3,
    num_samples: int = 3000,
    p_independent: float = 0.20,
    q_pair_12: float = 0.35,
    q_pair_23: float = 0.30,
    random_seed: Optional[int] = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Test 3: Open Pairwise Source Chain (x1 <-> x2 <-> x3).
    """
    if random_seed is not None:
        torch.manual_seed(random_seed)

    s_ind = (torch.rand(num_samples, 3) < p_independent).float()
    s_12 = (torch.rand(num_samples, 1) < q_pair_12).float()
    s_23 = (torch.rand(num_samples, 1) < q_pair_23).float()

    x1 = torch.clamp(s_ind[:, [0]] + s_12, max=1.0)
    x2 = torch.clamp(s_ind[:, [1]] + s_12 + s_23, max=1.0)
    x3 = torch.clamp(s_ind[:, [2]] + s_23, max=1.0)
    data = torch.cat([x1, x2, x3], dim=1)

    p_true = torch.zeros(8)
    for cfg in range(32):
        b1  = (cfg >> 0) & 1
        b2  = (cfg >> 1) & 1
        b3  = (cfg >> 2) & 1
        b12 = (cfg >> 3) & 1
        b23 = (cfg >> 4) & 1

        prob_cfg = (
            (p_independent if b1 else 1.0 - p_independent) *
            (p_independent if b2 else 1.0 - p_independent) *
            (p_independent if b3 else 1.0 - p_independent) *
            (q_pair_12 if b12 else 1.0 - q_pair_12) *
            (q_pair_23 if b23 else 1.0 - q_pair_23)
        )
        res_x1 = int(bool(b1 or b12))
        res_x2 = int(bool(b2 or b12 or b23))
        res_x3 = int(bool(b3 or b23))
        s_idx = (res_x1 << 2) | (res_x2 << 1) | res_x3
        p_true[s_idx] += prob_cfg

    return data, p_true


def generate_pure_xor_data(
    num_neurons: int = 3,
    num_samples: int = 3000,
    random_seed: Optional[int] = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Test 4: Pure Parity / XOR Relation (x3 = x1 XOR x2).
    """
    if random_seed is not None:
        torch.manual_seed(random_seed)

    x1 = (torch.rand(num_samples, 1) < 0.5).float()
    x2 = (torch.rand(num_samples, 1) < 0.5).float()
    x3 = torch.logical_xor(x1.bool(), x2.bool()).float()
    data = torch.cat([x1, x2, x3], dim=1)

    p_true = torch.zeros(8)
    p_true[0] = 0.25
    p_true[3] = 0.25
    p_true[5] = 0.25
    p_true[6] = 0.25
    return data, p_true


def generate_noisy_xor_data(
    num_neurons: int = 3,
    num_samples: int = 3000,
    pair_strength: float = 0.40,
    xor_flip_prob: float = 0.18,
    random_seed: Optional[int] = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Test 5: Noisy XOR with Pairwise Baseline (~50-60% target).
    """
    if random_seed is not None:
        torch.manual_seed(random_seed)

    s_common = (torch.rand(num_samples, 1) < pair_strength).float()
    s1 = (torch.rand(num_samples, 1) < 0.25).float()
    s2 = (torch.rand(num_samples, 1) < 0.25).float()

    x1 = torch.clamp(s1 + s_common, max=1.0)
    x2 = torch.clamp(s2 + s_common, max=1.0)

    xor_clean = torch.logical_xor(x1.bool(), x2.bool()).float()
    flips = (torch.rand(num_samples, 1) < xor_flip_prob).float()
    x3 = torch.logical_xor(xor_clean.bool(), flips.bool()).float()
    data = torch.cat([x1, x2, x3], dim=1)

    p_true = torch.zeros(8)
    for cfg in range(16):
        b_c = (cfg >> 0) & 1
        b_1 = (cfg >> 1) & 1
        b_2 = (cfg >> 2) & 1
        b_f = (cfg >> 3) & 1

        prob = (
            (pair_strength if b_c else 1.0 - pair_strength) *
            (0.25 if b_1 else 0.75) *
            (0.25 if b_2 else 0.75) *
            (xor_flip_prob if b_f else 1.0 - xor_flip_prob)
        )
        res_x1 = int(bool(b_1 or b_c))
        res_x2 = int(bool(b_2 or b_c))
        res_xor = int(res_x1 != res_x2)
        res_x3 = int(res_xor != b_f)
        s_idx = (res_x1 << 2) | (res_x2 << 1) | res_x3
        p_true[s_idx] += prob

    return data, p_true


def generate_global_triplet_data(
    num_neurons: int = 3,
    num_samples: int = 3000,
    p_ind: float = 0.15,
    q_pair: float = 0.15,
    q_global: float = 0.35,
    random_seed: Optional[int] = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Test 6: Population Synchrony / Global Triplet Bursts (s_123).
    """
    if random_seed is not None:
        torch.manual_seed(random_seed)

    s_ind = (torch.rand(num_samples, 3) < p_ind).float()
    s_12 = (torch.rand(num_samples, 1) < q_pair).float()
    s_23 = (torch.rand(num_samples, 1) < q_pair).float()
    s_123 = (torch.rand(num_samples, 1) < q_global).float()

    x1 = torch.clamp(s_ind[:, [0]] + s_12 + s_123, max=1.0)
    x2 = torch.clamp(s_ind[:, [1]] + s_12 + s_23 + s_123, max=1.0)
    x3 = torch.clamp(s_ind[:, [2]] + s_23 + s_123, max=1.0)
    data = torch.cat([x1, x2, x3], dim=1)

    p_true = torch.zeros(8)
    for cfg in range(64):
        b1 = (cfg >> 0) & 1
        b2 = (cfg >> 1) & 1
        b3 = (cfg >> 2) & 1
        b12 = (cfg >> 3) & 1
        b23 = (cfg >> 4) & 1
        bg  = (cfg >> 5) & 1

        prob = (
            (p_ind if b1 else 1.0 - p_ind) *
            (p_ind if b2 else 1.0 - p_ind) *
            (p_ind if b3 else 1.0 - p_ind) *
            (q_pair if b12 else 1.0 - q_pair) *
            (q_pair if b23 else 1.0 - q_pair) *
            (q_global if bg else 1.0 - q_global)
        )
        res_x1 = int(bool(b1 or b12 or bg))
        res_x2 = int(bool(b2 or b12 or b23 or bg))
        res_x3 = int(bool(b3 or b23 or bg))
        s_idx = (res_x1 << 2) | (res_x2 << 1) | res_x3
        p_true[s_idx] += prob

    return data, p_true


def generate_sample_data(
    method: str = "boltzmann_triplet",
    num_neurons: int = 3,
    num_samples: int = 3000,
    random_seed: Optional[int] = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unified entry point for data generation."""
    if method == "boltzmann_triplet":
        return generate_boltzmann_triplet_data(num_neurons, num_samples, random_seed=random_seed)
    elif method == "mixture":
        return generate_mixture_noise_data(num_neurons, num_samples, random_seed=random_seed)
    elif method == "pairwise_sources":
        return generate_pairwise_source_data(num_neurons, num_samples, random_seed=random_seed)
    elif method == "pure_xor":
        return generate_pure_xor_data(num_neurons, num_samples, random_seed=random_seed)
    elif method == "noisy_xor":
        return generate_noisy_xor_data(num_neurons, num_samples, random_seed=random_seed)
    elif method == "global_triplet":
        return generate_global_triplet_data(num_neurons, num_samples, random_seed=random_seed)
    else:
        raise ValueError(f"Unknown method: {method}")


# ======================================================================================
# STATISTICAL MOMENTS
# ======================================================================================

def compute_empirical_statistics(
    data: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute empirical first-order and second-order co-occurrences."""
    num_samples, _ = data.shape
    mean_first_order = torch.mean(data, dim=0)
    mean_second_order = (data.t() @ data) / float(num_samples)
    return mean_first_order, mean_second_order


# ======================================================================================
# MODEL DEFINITION
# ======================================================================================

class PairwiseMaxEntModel(nn.Module):
    """PyTorch implementation of the Pairwise Maximum Entropy model."""

    def __init__(self, num_neurons: int = 3):
        super().__init__()
        self.num_neurons = num_neurons
        self.num_states = 2 ** num_neurons

        self.h = nn.Parameter(torch.zeros(num_neurons, dtype=torch.float32))
        self.J = nn.Parameter(torch.zeros((num_neurons, num_neurons), dtype=torch.float32))

        all_states = self._generate_all_binary_states(num_neurons)
        self.register_buffer("all_states", all_states)

        triu_mask = torch.triu(torch.ones((num_neurons, num_neurons), dtype=torch.bool), diagonal=1)
        self.register_buffer("triu_mask", triu_mask)

    @staticmethod
    def _generate_all_binary_states(num_neurons: int) -> torch.Tensor:
        num_states = 2 ** num_neurons
        states = torch.zeros((num_states, num_neurons), dtype=torch.float32)
        for s in range(num_states):
            for i in range(num_neurons):
                states[s, num_neurons - 1 - i] = float((s >> i) & 1)
        return states

    def compute_energy(self, states: torch.Tensor) -> torch.Tensor:
        first_order = states @ self.h
        J_effective = self.J * self.triu_mask.float()
        second_order = torch.sum((states @ J_effective) * states, dim=1)
        return first_order + second_order

    def compute_log_partition(self) -> torch.Tensor:
        all_energies = self.compute_energy(self.all_states)
        return torch.logsumexp(all_energies, dim=0)

    def compute_probabilities(self) -> torch.Tensor:
        all_energies = self.compute_energy(self.all_states)
        log_Z = torch.logsumexp(all_energies, dim=0)
        return torch.exp(all_energies - log_Z)

    def compute_model_expectations(self) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = self.compute_probabilities()
        model_first_order = probs @ self.all_states
        weighted_states = self.all_states * probs.unsqueeze(1)
        model_second_order = self.all_states.t() @ weighted_states
        return model_first_order, model_second_order

    def compute_negative_log_likelihood(
        self,
        mean_first_order: torch.Tensor,
        mean_second_order: torch.Tensor
    ) -> torch.Tensor:
        log_Z = self.compute_log_partition()
        term_first_order = torch.sum(self.h * mean_first_order)
        term_second_order = torch.sum(self.J * self.triu_mask.float() * mean_second_order)
        return log_Z - (term_first_order + term_second_order)


# ======================================================================================
# TRAINING PIPELINE
# ======================================================================================

def train_pairwise_maxent(
    data: torch.Tensor,
    learning_rate: float = 0.15,
    num_iterations: int = 150,
    tolerance: float = 1e-6,
    verbose: bool = False
) -> Tuple[PairwiseMaxEntModel, Dict[str, List[float]]]:
    """Train Pairwise MaxEnt model using PyTorch gradient descent on NLL."""
    num_samples, num_neurons = data.shape
    mean_x_data, mean_xx_data = compute_empirical_statistics(data)

    model = PairwiseMaxEntModel(num_neurons=num_neurons)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        "loss": [],
        "grad_norm": [],
        "max_err_first": [],
        "max_err_second": []
    }

    for iteration in range(1, num_iterations + 1):
        optimizer.zero_grad()
        loss = model.compute_negative_log_likelihood(mean_x_data, mean_xx_data)
        loss.backward()

        with torch.no_grad():
            model.J.grad.mul_(model.triu_mask.float())

        grad_norm = (torch.norm(model.h.grad) + torch.norm(model.J.grad)).item()
        optimizer.step()

        with torch.no_grad():
            model_x, model_xx = model.compute_model_expectations()
            err_1 = torch.max(torch.abs(model_x - mean_x_data)).item()
            err_2 = torch.max(torch.abs((model_xx - mean_xx_data) * model.triu_mask)).item()

        history["loss"].append(loss.item())
        history["grad_norm"].append(grad_norm)
        history["max_err_first"].append(err_1)
        history["max_err_second"].append(err_2)

        if grad_norm < tolerance:
            if verbose:
                print(f"Converged at step {iteration}")
            break

    return model, history


# ======================================================================================
# MULTI-INFORMATION METRICS (Schneidman et al., Nature 2006)
# ======================================================================================

def compute_multi_information_fraction(
    p_data: torch.Tensor,
    p_model: torch.Tensor,
    mean_x_data: torch.Tensor
) -> Dict[str, float]:
    """
    Computes S1, S2, SN, and Multi-Information fraction I_2 / I_N
    directly from the empirical dataset.
    """
    eps = 1e-12
    nonzero_mask = p_data > 0.0
    s_N = -torch.sum(p_data[nonzero_mask] * torch.log2(p_data[nonzero_mask])).item()
    s_2 = -torch.sum(p_model * torch.log2(p_model + eps)).item()

    p_i = torch.clamp(mean_x_data, min=1e-6, max=1.0 - 1e-6)
    s_1 = -torch.sum(p_i * torch.log2(p_i) + (1.0 - p_i) * torch.log2(1.0 - p_i)).item()

    I_N = s_1 - s_N
    I_2 = s_1 - s_2
    fraction = (I_2 / (I_N + eps)) * 100.0

    return {
        "S1": s_1,
        "S2": s_2,
        "SN": s_N,
        "I_N": I_N,
        "I_2": I_2,
        "fraction": fraction
    }


# ======================================================================================
# VISUALIZATION SUITE
# ======================================================================================

def evaluate_and_plot(
    title: str,
    method_name: str,
    data: torch.Tensor,
    p_true: torch.Tensor,
    model: PairwiseMaxEntModel,
    history: Dict[str, List[float]],
    save_path: Optional[str] = None
):
    """
    Generate 4-panel evaluation dashboard demonstrating model performance.
    """
    all_states = model.all_states
    num_states = model.num_states
    state_labels = ["".join(str(int(b.item())) for b in s) for s in all_states]

    # Empirical state probabilities directly from data
    p_empirical = torch.zeros(num_states)
    for s_idx, state in enumerate(all_states):
        p_empirical[s_idx] = torch.all(data == state, dim=1).float().mean()

    p_model = model.compute_probabilities().detach()

    mean_x_data, mean_xx_data = compute_empirical_statistics(data)
    model_x, model_xx = model.compute_model_expectations()
    model_x = model_x.detach()
    model_xx = model_xx.detach()

    info_stats = compute_multi_information_fraction(p_empirical, p_model, mean_x_data)
    frac_explained = info_stats["fraction"]

    eps = 1e-12
    kl_div = torch.sum(p_true * torch.log((p_true + eps) / (p_model + eps))).item()

    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"{title}\n"
        f"Multi-Information Explained: I_2 / I_N = {frac_explained:.2f}%  |  "
        f"S_1 = {info_stats['S1']:.3f}, S_2 = {info_stats['S2']:.3f}, S_N(data) = {info_stats['SN']:.3f} bits  |  "
        f"D_KL = {kl_div:.5f}",
        fontsize=13,
        fontweight='bold'
    )

    # Panel 1: Full State Distribution
    ax1 = axs[0, 0]
    x_indices = np.arange(num_states)
    bar_width = 0.25

    ax1.bar(x_indices - bar_width, p_true.numpy(), width=bar_width, label="True Underlying P(x)", color="#2b5c8f", alpha=0.9)
    ax1.bar(x_indices, p_empirical.numpy(), width=bar_width, label="Empirical Data", color="#e67e22", alpha=0.8)
    ax1.bar(x_indices + bar_width, p_model.numpy(), width=bar_width, label="Pairwise Model P(x)", color="#27ae60", alpha=0.9)

    ax1.set_xticks(x_indices)
    ax1.set_xticklabels(state_labels, fontsize=10)
    ax1.set_xlabel("Binary Word State (x1 x2 x3)", fontsize=11)
    ax1.set_ylabel("Probability P(x)", fontsize=11)
    ax1.set_title("1. Full State Distribution Comparison", fontsize=12, fontweight='bold')
    ax1.legend(frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: Moments Scatter (Data vs Model for 1st, 2nd, and 3rd order)
    ax2 = axs[0, 1]
    data_1st = mean_x_data.numpy()
    model_1st = model_x.numpy()

    mask = model.triu_mask.cpu().numpy()
    data_2nd = mean_xx_data.numpy()[mask]
    model_2nd = model_xx.numpy()[mask]

    data_3rd = torch.mean(torch.prod(data, dim=1)).item()
    triplet_state_idx = (1 << 2) | (1 << 1) | 1  # state 7 [1,1,1]
    model_3rd = p_model[triplet_state_idx].item()

    ax2.scatter(data_1st, model_1st, color="#2980b9", s=90, edgecolors='k', zorder=4, label=r"1st: Marginals $\langle x_i \rangle$")
    ax2.scatter(data_2nd, model_2nd, color="#e74c3c", s=90, marker='s', edgecolors='k', zorder=4, label=r"2nd: Pairs $\langle x_i x_j \rangle$")
    ax2.scatter([data_3rd], [model_3rd], color="#f39c12", s=130, marker='^', edgecolors='k', zorder=5, label=r"3rd: Triplet $\langle x_1 x_2 x_3 \rangle$")

    all_vals = np.concatenate([data_1st, model_1st, data_2nd, model_2nd, [data_3rd, model_3rd]])
    lim_min, lim_max = max(0.0, all_vals.min() * 0.9), all_vals.max() * 1.1
    ax2.plot([lim_min, lim_max], [lim_min, lim_max], "k--", alpha=0.6, label="Perfect Match (y=x)")

    ax2.set_xlim(lim_min, lim_max)
    ax2.set_ylim(lim_min, lim_max)
    ax2.set_xlabel("Empirical Data Moments", fontsize=11)
    ax2.set_ylabel("Model Expectations", fontsize=11)
    ax2.set_title("2. Moments Matching (1st, 2nd, and 3rd Order)", fontsize=12, fontweight='bold')
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Panel 3: Convergence
    ax3 = axs[1, 0]
    epochs = np.arange(1, len(history["loss"]) + 1)
    ax3.plot(epochs, history["loss"], color="#8e44ad", lw=2, label="NLL Loss")
    ax3.set_xlabel("Iteration", fontsize=11)
    ax3.set_ylabel("Negative Log-Likelihood (NLL)", color="#8e44ad", fontsize=11)
    ax3.tick_params(axis='y', labelcolor="#8e44ad")

    ax3_twin = ax3.twinx()
    ax3_twin.plot(epochs, history["max_err_first"], color="#27ae60", ls="--", label=r"Max $|\langle x_i \rangle_{mod} - \langle x_i \rangle_{dat}|$")
    ax3_twin.plot(epochs, history["max_err_second"], color="#d35400", ls=":", label=r"Max $|\langle x_i x_j \rangle_{mod} - \langle x_i x_j \rangle_{dat}|$")
    ax3_twin.set_ylabel("Max Moment Residual Error", color="#2c3e50", fontsize=11)
    ax3_twin.set_yscale("log")

    ax3.set_title("3. Optimization & Convergence History", fontsize=12, fontweight='bold')
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    ax3.grid(True, linestyle="--", alpha=0.5)

    # Panel 4: Per-State Residual Errors (P_model - P_true)
    ax4 = axs[1, 1]
    residuals = (p_model - p_true).numpy()
    colors = ["#e74c3c" if r < 0 else "#3498db" for r in residuals]

    ax4.bar(state_labels, residuals, color=colors, alpha=0.85, edgecolor='k')
    ax4.axhline(0, color="k", linestyle="-", lw=1)
    ax4.set_xlabel("Binary Word State (x1 x2 x3)", fontsize=11)
    ax4.set_ylabel(r"Error: $P_{model}(x) - P_{true}(x)$", fontsize=11)
    ax4.set_title("4. Probability Residuals (Uncaptured Structure)", fontsize=12, fontweight='bold')
    ax4.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 0.93, 0.95])

    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved evaluation figure to: {save_path}")

    plt.close()


# ======================================================================================
# MAIN EXECUTION
# ======================================================================================

def main():
    """
    Main pipeline testing the 5 selected benchmarks:
      1. Boltzmann + Weak Triplet (~5% 3rd order)
      2. Mixture Model (95% Pairwise MaxEnt + 5% Uniform Noise)
      3. Open Pairwise Source Chain (x1 <-> x2 <-> x3)
      4. Pure XOR Counter-Example (x3 = x1 XOR x2)
      5. Noisy XOR Counter-Example (~50-60% target)
      6. Population Synchrony / Global Triplet Bursts (s_123)
    """
    num_neurons = 3
    num_samples = 3000
    output_dir = os.path.dirname(os.path.abspath(__file__))

    experiments = [
        # Pairwise Validations
        {
            "id": "validation1_boltzmann_triplet",
            "name": "Validation 1: Boltzmann Distribution + Weak Triplet (~5% 3rd-order)",
            "method": "boltzmann_triplet"
        },
        {
            "id": "validation2_mixture_noise",
            "name": "Validation 2: Mixture Model (95% Pairwise MaxEnt + 5% Uniform Noise)",
            "method": "mixture"
        },
        {
            "id": "validation3_pairwise_sources_chain",
            "name": "Validation 3: Open Pairwise Source Chain (x1 <-> x2 <-> x3)",
            "method": "pairwise_sources"
        },
        # Counter-Examples (Higher-Order Structure / Discrepancy)
        {
            "id": "counterexample1_pure_xor",
            "name": "Counter-Example 1: Pure Parity / XOR (x3 = x1 XOR x2) [Expected ~0%]",
            "method": "pure_xor"
        },
        {
            "id": "counterexample2_noisy_xor",
            "name": "Counter-Example 2: Noisy XOR + Pairs [Expected ~50-60%]",
            "method": "noisy_xor"
        },
        {
            "id": "counterexample3_global_triplet_bursts",
            "name": "Counter-Example 3: Population Synchrony / Global Triplet Bursts (s_123)",
            "method": "global_triplet"
        }
    ]

    print("=" * 80)
    print("RUNNING COMPLETE BENCHMARK SUITE (6 EXPERIMENTS)")
    print(f"Number of variables: {num_neurons} | Samples per experiment: {num_samples}")
    print("=" * 80)

    for exp in experiments:
        print(f"\n>>> Running {exp['name']}...")

        data, p_true = generate_sample_data(
            method=exp["method"],
            num_neurons=num_neurons,
            num_samples=num_samples,
            random_seed=42
        )

        model, history = train_pairwise_maxent(
            data=data,
            learning_rate=0.15,
            num_iterations=150,
            verbose=False
        )

        p_model = model.compute_probabilities().detach()
        kl_div = torch.sum(p_true * torch.log((p_true + 1e-12) / (p_model + 1e-12))).item()
        final_loss = history["loss"][-1]
        print(f"    Finished training | Final NLL: {final_loss:.4f} | D_KL(P_true || P_model): {kl_div:.5f}")

        save_file = os.path.join(output_dir, f"{exp['id']}_evaluation.png")
        evaluate_and_plot(
            title=exp["name"],
            method_name=exp["method"],
            data=data,
            p_true=p_true,
            model=model,
            history=history,
            save_path=save_file
        )

    print("\n" + "=" * 80)
    print("All 6 benchmark experiments completed successfully!")
    print(f"All figures saved in: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
