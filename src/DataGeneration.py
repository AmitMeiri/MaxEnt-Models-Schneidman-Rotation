"""
DataGeneration — Stimulus-Dependent Synthetic Neural Population Data Generators.

Provides reusable synthetic "ground-truth" neural population generators for testing
and validating `Egron` (Neural Population Code Thesaurus) and MaxEnt models:
    - `BaseStimulusDataGenerator`: Abstract interface (designed so 2D movie / sparse
      receptive-field generators can subclass it cleanly later).
    - `StimulusDependentPWGenerator`: 1D stimulus-dependent Pairwise Boltzmann generator
      reusing a single `PairwiseMEModel` instance for exact (N <= 20) or Gibbs (N > 20)
      sampling and exact Ground Truth evaluation (true log Z, true P(s | r), true D_JS).
"""

from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from src.pairwise_model import PairwiseMEModel


class BaseStimulusDataGenerator:
    """
    Base class for stimulus-dependent synthetic neural population generators.
    Subclasses implement `get_parameters(s)` and `sample_for_stimulus(s, n_samples)`.
    """

    def __init__(self, n_neurons: int, device: Optional[torch.device] = None):
        if not isinstance(n_neurons, int) or n_neurons <= 0:
            raise ValueError(f"n_neurons must be a positive int, got {n_neurons}")
        self.n_neurons = n_neurons
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def sample_stimuli(self, n_stimuli: int) -> torch.Tensor:
        raise NotImplementedError

    def sample_for_stimulus(self, s: Union[float, torch.Tensor], n_samples: int) -> torch.Tensor:
        raise NotImplementedError


class StimulusDependentPWGenerator(BaseStimulusDataGenerator):
    """
    1D Stimulus-Dependent Pairwise Boltzmann Data Generator.

    For each scalar stimulus `s` (default `s ~ Uniform(0, 1)`, or any custom array/tensor):
        P(r | s) = (1 / Z(s)) * exp( sum_i h_i(s) * r_i + sum_{i < j} J_{ij}(s) * r_i * r_j )

    Parameterization:
        1. Local fields h_i(s) — overlapping Gaussian tuning curves:
               h_i(s) = h_{0,i} + a_i * exp( -(s - mu_i)^2 / (2 * sigma_i^2) )
           Overlapping preferred stimuli `mu_i` with moderate stochastic firing rates
           naturally produce genuine non-trivial neural synonyms (high Hamming distance,
           low semantic distance D_JS).
        2. Pairwise couplings J_{ij}(s) — random excitation (+) and inhibition (-):
           - If `j_stimulus_dependent=False`:
                 J_{ij}(s) = J_{ij}^{(0)}   (fixed zero-mean random symmetric matrix)
           - If `j_stimulus_dependent=True`:
                 J_{ij}(s) = J_{ij}^{(0)} + tanh(2 * s - 1) * J_{ij}^{(1)}
             where both J^{(0)} and J^{(1)} have zero-mean random excitatory/inhibitory
             weights, smoothly modulated by `s` and bounded in (-1, 1).

    Architecture:
        Reuses ONE internal `PairwiseMEModel` instance (`self._pw_model`), updating its
        `factors` vector per stimulus `s` — no duplicate sampling code and no memory
        overhead from allocating |S| separate models.
    """

    def __init__(
        self,
        n_neurons: int,
        stim_range: Tuple[float, float] = (0.0, 1.0),
        h0_base: float = -2.2,
        amplitude: float = 2.5,
        tuning_width: float = 0.15,
        j_scale: float = 0.8,
        j_stimulus_dependent: bool = False,
        j_mod_scale: float = 0.8,
        seed: Optional[int] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            n_neurons: Number of binary neurons N.
            stim_range: Default (low, high) range for Uniform stimulus sampling and
                        neuron preferred-stimulus placement `mu_i`.
            h0_base: Baseline local field (negative for sparse firing when unstimulated).
            amplitude: Peak Gaussian tuning drive `a_i` added to `h0_base` at `s = mu_i`.
            tuning_width: Standard deviation `sigma_i` of each neuron's Gaussian tuning curve.
            j_scale: Standard deviation scale for the random excitatory/inhibitory baseline
                     couplings J^{(0)} (automatically scaled by 1 / sqrt(N - 1)).
            j_stimulus_dependent: If True, J(s) = J^{(0)} + tanh(2*s - 1) * J^{(1)} so
                                  correlations themselves are randomly excited/inhibited by `s`.
            j_mod_scale: Standard deviation scale for the stimulus-modulated couplings J^{(1)}
                         (automatically scaled by 1 / sqrt(N - 1)).
            seed: Optional RNG seed for reproducible neuron tuning curves and couplings.
            device: Target torch device (defaults to CUDA if available, else CPU).
        """
        super().__init__(n_neurons=n_neurons, device=device)

        self.stim_low, self.stim_high = float(stim_range[0]), float(stim_range[1])
        self.j_stimulus_dependent = bool(j_stimulus_dependent)
        self.num_pairs = n_neurons * (n_neurons - 1) // 2

        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))

        # --- 1. Gaussian tuning curve parameters for h_i(s) ---
        # Evenly spread preferred stimuli mu_i across stim_range with slight jitter
        mu = torch.linspace(self.stim_low, self.stim_high, n_neurons, dtype=torch.float32)
        jitter = (torch.rand(n_neurons, generator=gen) - 0.5) * (
            0.5 * (self.stim_high - self.stim_low) / max(n_neurons, 1)
        )
        self.mu = torch.clamp(mu + jitter, self.stim_low, self.stim_high).to(self.device)

        # Slight per-neuron heterogeneity in baseline h0, amplitude, and width
        self.h0 = (
            h0_base + 0.15 * torch.randn(n_neurons, generator=gen, dtype=torch.float32)
        ).to(self.device)
        self.amplitude = (
            amplitude * (0.85 + 0.30 * torch.rand(n_neurons, generator=gen, dtype=torch.float32))
        ).to(self.device)
        self.sigma = (
            tuning_width * (0.85 + 0.30 * torch.rand(n_neurons, generator=gen, dtype=torch.float32))
        ).to(self.device)

        # --- 2. Random excitatory (+) and inhibitory (-) pairwise couplings ---
        # Stored in flattened upper-triangular order matching PairwiseMEModel.factors[N:]
        inv_sqrt_deg = 1.0 / np.sqrt(max(1, n_neurons - 1))
        self.J0 = (
            torch.randn(self.num_pairs, generator=gen, dtype=torch.float32)
            * (j_scale * inv_sqrt_deg)
        ).to(self.device)

        if self.j_stimulus_dependent:
            self.J1 = (
                torch.randn(self.num_pairs, generator=gen, dtype=torch.float32)
                * (j_mod_scale * inv_sqrt_deg)
            ).to(self.device)
        else:
            self.J1 = torch.zeros(self.num_pairs, dtype=torch.float32, device=self.device)

        # --- 3. Single reusable PairwiseMEModel instance ---
        self._pw_model = PairwiseMEModel(n_neurons=n_neurons)
        self._pw_model.device = self.device
        self._pw_model.to(self.device)
        # Dedicated CPU generator for deterministic sampling across both CPU and CUDA
        self._sample_gen = gen if seed is not None else None

    def sample_stimuli(self, n_stimuli: int, sort: bool = True) -> torch.Tensor:
        """Sample `n_stimuli` 1D stimuli uniformly from `[stim_low, stim_high]`."""
        u = torch.rand(n_stimuli, generator=self._sample_gen, dtype=torch.float32)
        stims = (self.stim_low + (self.stim_high - self.stim_low) * u).to(self.device)
        if sort:
            stims, _ = torch.sort(stims)
        return stims

    def get_h(self, s: Union[float, torch.Tensor]) -> torch.Tensor:
        """
        Compute local fields h(s) of shape (N,) for a scalar s, or (|S|, N) for a 1D tensor s.
        Formula: h_i(s) = h_{0,i} + a_i * exp(-(s - mu_i)^2 / (2 * sigma_i^2))
        """
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        is_scalar = s_t.ndim == 0
        if is_scalar:
            s_t = s_t.unsqueeze(0)  # (1,)
        # Broadcast: s_t (S, 1) against mu/sigma (1, N) -> (S, N)
        diff = s_t.unsqueeze(1) - self.mu.unsqueeze(0)
        tuning = torch.exp(-0.5 * (diff / self.sigma.unsqueeze(0)) ** 2)
        h = self.h0.unsqueeze(0) + self.amplitude.unsqueeze(0) * tuning
        return h.squeeze(0) if is_scalar else h

    def get_J(self, s: Union[float, torch.Tensor]) -> torch.Tensor:
        """
        Compute flattened upper-triangular couplings J(s) of shape (N*(N-1)//2,) for scalar s,
        or (|S|, N*(N-1)//2) for a 1D tensor s.
        """
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        is_scalar = s_t.ndim == 0
        if is_scalar:
            s_t = s_t.unsqueeze(0)
        if not self.j_stimulus_dependent:
            J = self.J0.unsqueeze(0).expand(s_t.shape[0], -1).clone()
        else:
            # Center s around the midpoint of stim_range and bound smoothly via tanh in (-1, 1)
            mid = 0.5 * (self.stim_low + self.stim_high)
            half_span = max(0.5 * (self.stim_high - self.stim_low), 1e-6)
            gamma = torch.tanh((s_t - mid) / half_span)  # (S,)
            J = self.J0.unsqueeze(0) + gamma.unsqueeze(1) * self.J1.unsqueeze(0)
        return J.squeeze(0) if is_scalar else J

    def get_factors(self, s: Union[float, torch.Tensor]) -> torch.Tensor:
        """Return concatenated `[h(s), J(s)]` matching `PairwiseMEModel.factors` layout."""
        h = self.get_h(s)
        J = self.get_J(s)
        return torch.cat([h, J], dim=-1)

    def _load_stimulus_into_model(self, s: Union[float, torch.Tensor]) -> torch.Tensor:
        """Update the single reusable `PairwiseMEModel` with `[h(s), J(s)]`."""
        factors = self.get_factors(s)
        with torch.no_grad():
            self._pw_model.factors.copy_(factors)
            self._pw_model._cached_probs = None
        return factors

    @torch.no_grad()
    def sample_for_stimulus(
        self,
        s: Union[float, torch.Tensor],
        n_samples: int,
        sampling_method: str = "auto",
        gibbs_burnin: int = 40,
        gibbs_separation: int = 2,
        gibbs_samples_per_batch: int = 10,
    ) -> Tuple[torch.Tensor, Optional[float]]:
        """
        Draw `n_samples` binary patterns r ~ P(r | s) using the reusable PairwiseMEModel.

        Args:
            s: Scalar stimulus value.
            n_samples: Number of binary population repeats to draw.
            sampling_method: `"auto"` (`"exact"` for N <= 20, `"gibbs"` for N > 20),
                             `"exact"`, or `"gibbs"`.
            gibbs_burnin: Burn-in sweeps (used only in `"gibbs"` mode).
            gibbs_separation: Thinning sweeps between samples (used only in `"gibbs"` mode).
            gibbs_samples_per_batch: Samples drawn per parallel chain in `"gibbs"` mode.

        Returns:
            Tuple[torch.Tensor, Optional[float]]:
                `(samples, exact_log_z)` where `samples` has shape `(n_samples, N)`,
                and `exact_log_z` is a float when `sampling_method == "exact"` else `None`.
        """
        if sampling_method == "auto":
            method = "exact" if self.n_neurons <= 20 else "gibbs"
        elif sampling_method in ("exact", "gibbs"):
            method = sampling_method
        else:
            raise ValueError(f"sampling_method must be 'auto', 'exact', or 'gibbs', got '{sampling_method}'")

        self._load_stimulus_into_model(s)

        if method == "exact":
            log_z = self._pw_model.compute_log_partition_function()
            probs = self._pw_model._cached_probs  # shape (2^N,)
            # Sample on CPU with _sample_gen when seeded so results are identical on GPU and CPU
            if self._sample_gen is not None:
                idx = torch.multinomial(
                    probs.cpu(), num_samples=n_samples, replacement=True, generator=self._sample_gen
                ).to(self.device)
            else:
                idx = torch.multinomial(probs, num_samples=n_samples, replacement=True)
            samples = self._pw_model.all_words_tensor[idx].clone()
            return samples, float(log_z.item())

        # Gibbs sampling for N > 20 (reuses PairwiseMEModel's batched Gibbs sampler)
        samples = self._pw_model.generate_gibbs_samples_batched(
            n_samples=n_samples,
            burnin=gibbs_burnin,
            separation=gibbs_separation,
            samples_per_batch=gibbs_samples_per_batch,
        )
        return samples, None

    @torch.no_grad()
    def compute_true_log_Z(
        self,
        stimuli: Union[torch.Tensor, np.ndarray],
        method: str = "auto",
        ais_k: int = 200,
        ais_M: int = 500,
        ais_separation: int = 1,
    ) -> torch.Tensor:
        """
        Compute ground-truth log Z(s) for every stimulus in `stimuli` (shape `(|S|,)`).
        Uses exact 2^N enumeration when `N <= 20` (or `method="exact"`), else AIS.
        """
        stims = torch.as_tensor(stimuli, dtype=torch.float32, device=self.device)
        if method == "auto":
            method = "exact" if self.n_neurons <= 20 else "ais"

        log_Z = torch.empty(stims.shape[0], dtype=torch.float32, device=self.device)
        for idx, s in enumerate(stims):
            self._load_stimulus_into_model(s)
            if method == "exact":
                log_Z[idx] = float(self._pw_model.compute_log_partition_function().item())
            else:
                lz, _, _ = self._pw_model.approximate_z(
                    samples=None, k=ais_k, M=ais_M, separation=ais_separation
                )
                log_Z[idx] = float(lz)
        return log_Z

    @torch.no_grad()
    def compute_ground_truth_posterior(
        self,
        r_patterns: torch.Tensor,
        stimuli: Union[torch.Tensor, np.ndarray],
        true_log_Z: Optional[torch.Tensor] = None,
        prior_s: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute the exact ground-truth posterior P_true(s | r) of shape (B, |S|)
        using the generator's true parameters `[h(s), J(s)]` and `true_log_Z`.
        """
        stims = torch.as_tensor(stimuli, dtype=torch.float32, device=self.device)
        if true_log_Z is None:
            true_log_Z = self.compute_true_log_Z(stims)
        else:
            true_log_Z = true_log_Z.to(device=self.device, dtype=torch.float32)

        r = r_patterns.to(device=self.device, dtype=torch.float32)
        if r.ndim == 1:
            r = r.unsqueeze(0)

        # Build pairwise features [r_i, r_i * r_j] once -> shape (B, K)
        triu_i, triu_j = torch.triu_indices(self.n_neurons, self.n_neurons, offset=1, device=self.device)
        feats = torch.cat([r, r[:, triu_i] * r[:, triu_j]], dim=1)

        # Vectorized log P_true(r | s) = feats @ true_factors.T - true_log_Z -> shape (B, |S|)
        true_factors = self.get_factors(stims)  # (|S|, K)
        log_p_r_given_s = feats @ true_factors.T - true_log_Z.unsqueeze(0)

        if prior_s is not None:
            log_p_r_given_s = log_p_r_given_s + torch.log(
                prior_s.to(device=self.device, dtype=torch.float32)
            ).unsqueeze(0)

        return torch.softmax(log_p_r_given_s, dim=1)

    @torch.no_grad()
    def compute_ground_truth_djs(
        self,
        r_patterns: torch.Tensor,
        stimuli: Union[torch.Tensor, np.ndarray],
        true_log_Z: Optional[torch.Tensor] = None,
        prior_s: Optional[torch.Tensor] = None,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """
        Compute the ground-truth semantic dissimilarity matrix D_JS_true(r_k, r_l) of shape (B, B)
        in [0, 1] bits, for direct comparison against `Egron.compute_semantic_distance_matrix`.
        """
        from src.Egron import Egron

        P = self.compute_ground_truth_posterior(
            r_patterns, stimuli, true_log_Z=true_log_Z, prior_s=prior_s
        )
        return Egron.jensen_shannon_distance_matrix(P, chunk_size=chunk_size)

    @torch.no_grad()
    def generate_dataset(
        self,
        n_stimuli: int = 30,
        m_train: int = 500,
        m_test: int = 200,
        stimuli: Optional[Union[torch.Tensor, np.ndarray]] = None,
        sort_stimuli: bool = True,
        sampling_method: str = "auto",
        compute_true_log_z: bool = True,
        gibbs_burnin: int = 40,
        gibbs_separation: int = 2,
        gibbs_samples_per_batch: int = 10,
    ) -> Dict[str, object]:
        """
        Generate a complete stimulus-dependent dataset ready for `Egron` training and validation.

        Args:
            n_stimuli: Number of stimuli |S| (ignored if `stimuli` is provided explicitly).
            m_train: Number of training repeats per stimulus.
            m_test: Number of held-out test repeats per stimulus (same stimuli, fresh draws).
            stimuli: Optional custom 1D array/tensor of stimuli (e.g., Gaussian, [-1, 1], grid).
                     If None, samples `n_stimuli` uniformly from `self.stim_range`.
            sort_stimuli: If True and `stimuli is None`, sorts sampled stimuli ascending.
            sampling_method: `"auto"`, `"exact"`, or `"gibbs"`.
            compute_true_log_z: If True, also populates `true_log_Z` (free when exact, AIS when Gibbs).

        Returns:
            dict with:
                - `"stimuli"`: (|S|,) float32 tensor of stimulus values.
                - `"train_data"`: (|S|, m_train, N) binary repeats for `egron.train_*`.
                - `"test_data"`: (|S|, m_test, N) held-out binary repeats for testing.
                - `"test_patterns_flat"`: (|S| * m_test, N) flattened test responses.
                - `"test_stim_labels"`: (|S| * m_test,) stimulus index per test response
                  (plugs straight into `egron.plot_mutual_information_comparison`).
                - `"true_h"`: (|S|, N) ground-truth local fields.
                - `"true_J"`: (|S|, N*(N-1)//2) ground-truth couplings.
                - `"true_factors"`: (|S|, K) concatenated `[true_h, true_J]`.
                - `"true_log_Z"`: (|S|,) ground-truth log Z(s) (or `None` if skipped).
        """
        if stimuli is None:
            stims = self.sample_stimuli(n_stimuli, sort=sort_stimuli)
        else:
            stims = torch.as_tensor(stimuli, dtype=torch.float32, device=self.device)
            if stims.ndim != 1:
                raise ValueError(f"stimuli must be 1D, got shape {tuple(stims.shape)}")
            n_stimuli = stims.shape[0]

        total_per_stim = m_train + m_test
        train_list = []
        test_list = []
        log_z_list = []

        for s in stims:
            all_samples, exact_lz = self.sample_for_stimulus(
                s,
                n_samples=total_per_stim,
                sampling_method=sampling_method,
                gibbs_burnin=gibbs_burnin,
                gibbs_separation=gibbs_separation,
                gibbs_samples_per_batch=gibbs_samples_per_batch,
            )
            train_list.append(all_samples[:m_train])
            test_list.append(all_samples[m_train:])
            log_z_list.append(exact_lz)

        train_data = torch.stack(train_list, dim=0)  # (|S|, m_train, N)
        test_data = torch.stack(test_list, dim=0)    # (|S|, m_test, N)

        test_patterns_flat = test_data.reshape(-1, self.n_neurons)
        test_stim_labels = torch.arange(n_stimuli, device=self.device).repeat_interleave(m_test)

        true_h = self.get_h(stims)
        true_J = self.get_J(stims)
        true_factors = torch.cat([true_h, true_J], dim=-1)

        if all(lz is not None for lz in log_z_list):
            true_log_Z = torch.tensor(log_z_list, dtype=torch.float32, device=self.device)
        elif compute_true_log_z:
            true_log_Z = self.compute_true_log_Z(stims, method="ais")
        else:
            true_log_Z = None

        return {
            "stimuli": stims,
            "train_data": train_data,
            "test_data": test_data,
            "test_patterns_flat": test_patterns_flat,
            "test_stim_labels": test_stim_labels,
            "true_h": true_h,
            "true_J": true_J,
            "true_factors": true_factors,
            "true_log_Z": true_log_Z,
        }


# ==============================================================================
# Synthetic Distribution Generators & Neural Raster Loader
# (Extracted from learning_assignment.py for shared use across experiments)
# ==============================================================================
import itertools
import scipy.io
from src.rp_model import RPModel
from src.paths import MAT_DATA_DIR

def generate_true_pairwise_bernouli_distribution(n_neurons=3, bernouli=0.75, num_samples=1024):
    """
    Generates a distribution where each 2 neurons are correlated
    The distribution reflects exactly the math behind the neurons,
    so if p(x)=q for some pattern, there will be exactly num_samples*q of it.

    Going by where each adjacent pair of neurons is correlated 
    via a shared Bernoulli edge variable s_{i, i+1}. each neuron has a Bernoulli node variable s_i and
    2 shared Bernoulli edge variables s_{i-1, i} and s_{i, i+1} (except for the first and last neurons which have only one edge variable).
    The probability of each neuron firing is determined by the product of its node variable and the two adjacent edge variables.
    - n nodes: s_1, s_2, ..., s_{n}
    - n-1 edges: s_{1,2}, s_{2,3}, ..., s_{n-1, n}
    all with the same ~bernouli independent
    Total latent variables = 2n - 1.
    """
    n = n_neurons
    p = bernouli

    # generate 2n-1 bernouli(p)
    num_latent = 2*n - 1
    # generate all possible latent states from the 2n-1 bernouli variables
    latent_states = list(itertools.product([0, 1], repeat=num_latent))

    # calculate probability for each state/pattern:
    pattern_probs = {}
    
    for latent in latent_states:
        nodes = latent[:n]
        edges = latent[n:]  # s_{0,1}, s_{1,2}, ...
        
        # p^k * (1-p)^(K-k)
        k = sum(latent)
        prob = (p ** k) * ((1.0 - p) ** (num_latent - k))
        
        # map the latent state to the observed pattern of spikes
        x = np.zeros(n, dtype=int)
        for i in range(n):
            # Backward edge connects to neuron i - 1 (absent for the first neuron)
            left_edge = edges[i - 1] if i > 0 else 1
            # Forward edge connects to neuron i + 1 (absent for the last neuron)
            right_edge = edges[i] if i < n - 1 else 1
            # Neuron fires only if its node and both adjacent incident edges are active
            x[i] = nodes[i] * left_edge * right_edge
                
        x_tuple = tuple(x)
        pattern_probs[x_tuple] = pattern_probs.get(x_tuple, 0.0) + prob

    # now generate the spike raster tensor based on the pattern probabilities
    exact_samples = []
    for pattern, prob in pattern_probs.items():
        count = int(round(num_samples * prob))
        for _ in range(count):
            exact_samples.append(pattern)
            
    samples_array = np.array(exact_samples, dtype=np.float32)
    # mix the samples to avoid any ordering bias
    np.random.shuffle(samples_array)
    # returns a tensor of shape (num_samples, n_neurons) and the pattern probabilities
    return torch.tensor(samples_array, dtype=torch.float32), pattern_probs

def generate_empiricial_pairewise_bernouli_distirbution(n_neurons=3, bernouli=0.75, num_samples=1024):
    """
    Generates a distribution where each 2 neurons are correlated
    The distribution reflects exactly the math behind the neurons,
    so if p(x)=q for some pattern, there will be exactly num_samples*q of it.

    Going by where each adjacent pair of neurons is correlated 
    via a shared Bernoulli edge variable s_{i, i+1}. each neuron has a Bernoulli node variable s_i and
    2 shared Bernoulli edge variables s_{i-1, i} and s_{i, i+1} (except for the first and last neurons which have only one edge variable).
    The probability of each neuron firing is determined by the product of its node variable and the two adjacent edge variables.
    - n nodes: s_1, s_2, ..., s_{n}
    - n-1 edges: s_{1,2}, s_{2,3}, ..., s_{n-1, n}
    all with the same ~bernouli independent
    Total latent variables = 2n - 1.
    """
    n = n_neurons
    p = bernouli

    # generate 2n-1 bernouli(p)
    num_latent = 2*n - 1
    # generate all possible latent states from the 2n-1 bernouli variables
    latent_states = list(itertools.product([0, 1], repeat=num_latent))

    # calculate probability for each state/pattern:
    pattern_probs = {}
    
    for latent in latent_states:
        nodes = latent[:n]
        edges = latent[n:]  # s_{0,1}, s_{1,2}, ...
        
        # p^k * (1-p)^(K-k)
        k = sum(latent)
        prob = (p ** k) * ((1.0 - p) ** (num_latent - k))
        
        # map the latent state to the observed pattern of spikes
        x = np.zeros(n, dtype=int)
        for i in range(n):
            # Backward edge connects to neuron i - 1 (absent for the first neuron)
            left_edge = edges[i - 1] if i > 0 else 1
            # Forward edge connects to neuron i + 1 (absent for the last neuron)
            right_edge = edges[i] if i < n - 1 else 1
            # Neuron fires only if its node and both adjacent incident edges are active
            x[i] = nodes[i] * left_edge * right_edge

        x_tuple = tuple(x)
        pattern_probs[x_tuple] = pattern_probs.get(x_tuple, 0.0) + prob

    # Now sample from the distribution to create an empirical spike raster
    patterns = list(pattern_probs.keys())
    probabilities = np.array(list(pattern_probs.values()))
    probabilities /= probabilities.sum()  # Normalize to ensure they sum to 1
    # Sample from the patterns based on their probabilities
    sampled_indices = np.random.choice(len(patterns), size=num_samples, p=probabilities)
    sampled_patterns = [patterns[i] for i in sampled_indices]
    # Convert to a tensor of shape (num_samples, n_neurons)
    samples_array = np.array(sampled_patterns, dtype=np.float32)
    return torch.tensor(samples_array, dtype=torch.float32), pattern_probs


def default_boltzmann_3_degree_parameters(n_neurons=3):
    """Generates default 1D [h, J, K] parameters for a 3rd-degree Boltzmann distribution."""
    num_pairs = n_neurons * (n_neurons - 1) // 2
    num_triplets = n_neurons * (n_neurons - 1) * (n_neurons - 2) // 6
    h = torch.empty(n_neurons).uniform_(-2.2, -1.8)
    scale_2 = max(1, n_neurons - 1)
    j_upper = torch.empty(num_pairs).uniform_(1.2, 2.0) / scale_2
    scale_3 = max(1, (n_neurons - 1) * (n_neurons - 2) // 2)
    k_upper = torch.empty(num_triplets).uniform_(-1.0, 1.0) * (6.5 / np.sqrt(scale_3))
    return torch.cat([h, j_upper, k_upper])


class Boltzmann3DegreeModel:
    """
    Lightweight 3rd-degree Boltzmann distribution wrapper for large N (e.g. N > 20),
    supporting batched Gibbs sampling, AIS log(Z) estimation, and get_probabilities().
    Uses the + convention: E(x) = sum h_i x_i + sum_{i<j} J_{ij} x_i x_j + sum_{i<j<k} K_{ijk} x_i x_j x_k,
    P(x) = exp(E(x)) / Z.
    """

    def __init__(self, n_neurons: int, parameters: torch.Tensor = None):
        self.n_neurons = n_neurons
        self.parameters = (
            default_boltzmann_3_degree_parameters(n_neurons)
            if parameters is None
            else parameters.clone().detach().float()
        )
        self.log_z = None

        num_pairs = n_neurons * (n_neurons - 1) // 2
        num_triplets = n_neurons * (n_neurons - 1) * (n_neurons - 2) // 6

        self.h = self.parameters[:n_neurons]
        self.J_sym = torch.zeros((n_neurons, n_neurons), dtype=torch.float32)
        if num_pairs > 0:
            u_idx = torch.triu_indices(n_neurons, n_neurons, offset=1)
            j_vals = self.parameters[n_neurons : n_neurons + num_pairs]
            self.J_sym[u_idx[0], u_idx[1]] = j_vals
            self.J_sym[u_idx[1], u_idx[0]] = j_vals

        self.has_triplets = num_triplets > 0 and self.parameters.numel() >= n_neurons + num_pairs + num_triplets
        self.K_triu = torch.zeros((n_neurons, n_neurons, n_neurons), dtype=torch.float32)
        if self.has_triplets:
            self.triplet_indices = torch.tensor(
                list(itertools.combinations(range(n_neurons), 3)), dtype=torch.long
            )
            self.k_vals = self.parameters[n_neurons + num_pairs : n_neurons + num_pairs + num_triplets]
            ii, jj, kk = self.triplet_indices[:, 0], self.triplet_indices[:, 1], self.triplet_indices[:, 2]
            # For each neuron in (i, j, k), store K_{ijk} in the upper-triangular slice of the other two
            self.K_triu[ii, jj, kk] = self.k_vals
            self.K_triu[jj, ii, kk] = self.k_vals
            self.K_triu[kk, ii, jj] = self.k_vals
        else:
            self.triplet_indices = None
            self.k_vals = None

    @torch.no_grad()
    def get_energies(self, states: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
        states = states.float()
        e1 = states @ self.h
        e2 = 0.5 * ((states @ self.J_sym) * states).sum(dim=1)
        if not self.has_triplets:
            return e1 + e2
        e3 = torch.zeros(states.shape[0], dtype=torch.float32)
        ii, jj, kk = self.triplet_indices[:, 0], self.triplet_indices[:, 1], self.triplet_indices[:, 2]
        for start in range(0, states.shape[0], chunk_size):
            sc = states[start : start + chunk_size]
            e3[start : start + chunk_size] = (sc[:, ii] * sc[:, jj] * sc[:, kk]) @ self.k_vals
        return e1 + e2 + e3

    @torch.no_grad()
    def _gibbs_sweep(self, states: torch.Tensor, beta_temp: float = 1.0, h_0: torch.Tensor = None) -> torch.Tensor:
        order = torch.randperm(self.n_neurons)
        for i in order:
            delta_E = self.h[i] + states @ self.J_sym[:, i]
            if self.has_triplets:
                delta_E = delta_E + ((states @ self.K_triu[i]) * states).sum(dim=1)
            if h_0 is not None and beta_temp < 1.0:
                delta_E = beta_temp * delta_E + (1.0 - beta_temp) * h_0[i]
            states[:, i] = (torch.rand(states.shape[0]) < torch.sigmoid(delta_E)).float()
        return states

    @torch.no_grad()
    def sample_gibbs(
        self,
        n_samples: int,
        n_chains: int = 500,
        burnin_sweeps: int = 50,
        separation_sweeps: int = 3,
    ) -> torch.Tensor:
        states = torch.randint(0, 2, (n_chains, self.n_neurons), dtype=torch.float32)
        for _ in range(burnin_sweeps):
            states = self._gibbs_sweep(states)
        n_rounds = (n_samples + n_chains - 1) // n_chains
        collected = []
        for r in range(n_rounds):
            collected.append(states.clone())
            if r < n_rounds - 1:
                for _ in range(max(1, separation_sweeps)):
                    states = self._gibbs_sweep(states)
        return torch.cat(collected, dim=0)[:n_samples]

    @torch.no_grad()
    def estimate_log_z(
        self,
        samples: torch.Tensor = None,
        k: int = 200,
        M: int = 500,
        separation: int = 1,
    ):
        if samples is not None:
            probs = torch.mean(samples.float(), dim=0)
            eps = 1.0 / (2.0 * samples.shape[0])
            probs_safe = torch.clamp(probs, min=eps, max=1.0 - eps)
            h_0 = torch.log(probs_safe) - torch.log(1.0 - probs_safe)
        else:
            h_0 = torch.zeros(self.n_neurons, dtype=torch.float32)

        log_Z_0 = torch.sum(torch.nn.functional.softplus(h_0))
        betas = torch.linspace(0.0, 1.0, steps=k + 1)
        states = (torch.rand((M, self.n_neurons)) < torch.sigmoid(h_0)).float()
        log_weights = torch.zeros(M, dtype=torch.float32)

        for step in range(1, len(betas)):
            beta_curr = betas[step]
            delta_beta = beta_curr - betas[step - 1]
            energies_model = self.get_energies(states)
            log_p0_unnorm = states @ h_0
            log_weights += delta_beta * (energies_model - log_p0_unnorm)
            if step < len(betas) - 1:
                for _ in range(max(1, separation)):
                    states = self._gibbs_sweep(states, beta_temp=float(beta_curr.item()), h_0=h_0)

        log_Z_approx = log_Z_0 + torch.logsumexp(log_weights, dim=0) - np.log(M)
        shifted = torch.exp(log_weights - torch.max(log_weights))
        mean_w = torch.mean(shifted)
        std_w = torch.std(shifted, unbiased=True) if M > 1 else torch.zeros(())
        se_log_Z = std_w / (mean_w * np.sqrt(M))
        ess_w = (torch.sum(shifted) ** 2) / torch.sum(shifted ** 2)
        self.log_z = float(log_Z_approx.item())
        return self.log_z, float(se_log_Z.item()), float(ess_w.item())

    @torch.no_grad()
    def get_probabilities(self, samples: torch.Tensor, log_z: float = None) -> torch.Tensor:
        z_val = self.log_z if log_z is None else log_z
        if z_val is None:
            raise ValueError("log_z is not set. Call estimate_log_z() first or pass log_z.")
        return torch.exp(self.get_energies(samples) - z_val)


def compute_boltzmann_3_degree_probabilities(n_neurons=3, parameters=None):
    """
    Computes all binary patterns, their Boltzmann probabilities, and the parameter vector
    for a 3rd-degree Boltzmann distribution:
        E(x) = sum_i h_i x_i + sum_{i<j} J_{ij} x_i x_j + sum_{i<j<k} K_{ijk} x_i x_j x_k
        P(x) = exp(E(x)) / Z
    
    Returns:
        patterns: (2^N, N) tensor of binary states
        probs: (2^N,) tensor of Boltzmann probabilities
        parameters: 1D tensor concatenating [h, J, K]
    """
    num_pairs = n_neurons * (n_neurons - 1) // 2
    num_triplets = n_neurons * (n_neurons - 1) * (n_neurons - 2) // 6

    # Set default biases and interactions if not provided
    if parameters is None:
        parameters = default_boltzmann_3_degree_parameters(n_neurons)

    # Build 1st and 2nd degree parameters matrix (diagonal has h, upper triangle has J)
    B = torch.zeros((n_neurons, n_neurons), dtype=parameters.dtype)
    B[torch.arange(n_neurons), torch.arange(n_neurons)] = parameters[:n_neurons]
    if num_pairs > 0:
        upper_triangle_indices = torch.triu_indices(n_neurons, n_neurons, offset=1)
        B[upper_triangle_indices[0], upper_triangle_indices[1]] = parameters[n_neurons : n_neurons + num_pairs]

    # Build 3rd degree triplet indices and weights
    has_triplets = num_triplets > 0 and parameters.numel() >= n_neurons + num_pairs + num_triplets
    if has_triplets:
        triplet_indices = torch.tensor(
            list(itertools.combinations(range(n_neurons), 3)), dtype=torch.long
        )
        k_vals = parameters[n_neurons + num_pairs : n_neurons + num_pairs + num_triplets]

    # Generate all binary patterns for n_neurons (bitwise, fast & low memory even for N=20)
    states_int = torch.arange(1 << n_neurons, dtype=torch.long)
    bits = torch.arange(n_neurons - 1, -1, -1, dtype=torch.long)
    patterns = ((states_int.unsqueeze(1) >> bits) & 1).to(parameters.dtype)

    # Compute energy: E(x) = x^T B x + sum_{i<j<k} K_{ijk} x_i x_j x_k
    energies_2 = ((patterns @ B) * patterns).sum(dim=1)
    if has_triplets:
        # Compute in row chunks to avoid allocating a huge (2^N, N, N, N) intermediate tensor
        energies_3 = torch.zeros(patterns.shape[0], dtype=parameters.dtype)
        i_idx, j_idx, k_idx = triplet_indices[:, 0], triplet_indices[:, 1], triplet_indices[:, 2]
        chunk_size = 65536
        for start in range(0, patterns.shape[0], chunk_size):
            p_chunk = patterns[start : start + chunk_size]
            energies_3[start : start + chunk_size] = (
                p_chunk[:, i_idx] * p_chunk[:, j_idx] * p_chunk[:, k_idx]
            ) @ k_vals
    else:
        energies_3 = 0.0
    energies = energies_2 + energies_3
    probs = torch.softmax(energies, dim=0)

    return patterns, probs, parameters


def generate_true_boltzmann_distribution_3_degree(n_neurons=3, num_samples=1024, parameters=None):
    """
    Generates a spike raster tensor based on a 3rd-degree Boltzmann distribution.
    The generated samples match the distribution exactly (up to rounding).
    """
    if n_neurons > 20:
        b3_model = Boltzmann3DegreeModel(n_neurons=n_neurons, parameters=parameters)
        samples = b3_model.sample_gibbs(n_samples=num_samples, n_chains=500, burnin_sweeps=50, separation_sweeps=3)
        return samples, b3_model.parameters

    patterns, probs, parameters = compute_boltzmann_3_degree_probabilities(n_neurons=n_neurons, parameters=parameters)
    counts = torch.round(probs * num_samples).long()
    samples = torch.repeat_interleave(patterns, counts, dim=0)
    return samples, parameters


def generate_empirical_boltzmann_distribution_3_degree(n_neurons=3, num_samples=1024, parameters=None):
    """
    Generates a spike raster tensor by stochastically sampling from a 3rd-degree Boltzmann distribution.

    The distribution returned is sampled from said boltzman, not necessarily exactly the same.
    """
    if n_neurons > 20:
        b3_model = Boltzmann3DegreeModel(n_neurons=n_neurons, parameters=parameters)
        samples = b3_model.sample_gibbs(n_samples=num_samples, n_chains=500, burnin_sweeps=50, separation_sweeps=3)
        return samples, b3_model.parameters

    patterns, probs, parameters = compute_boltzmann_3_degree_probabilities(n_neurons=n_neurons, parameters=parameters)
    sampled_indices = torch.multinomial(probs, num_samples=num_samples, replacement=True)
    samples = patterns[sampled_indices]
    return samples, parameters


def generate_true_boltzmann_distribution(n_neurons=3, num_samples=1024, parameters=None):
    """
    Generates a spike raster tensor based on a Boltzmann distribution for the given number of neurons.
    The Boltzmann distribution is defined by the energy function: 
        E(x) = sum_i h_i x_i + sum_{i<j} J_{ij} x_i x_j, 
        where h_i are the biases and J_{ij} are the pairwise interaction terms.
    So P(x) = exp(E(x)) / Z, where Z is the partition function,
    Z = sum_{x} exp(E(x)) over all possible binary patterns x.
    """
    # Set default biases and interactions if not provided
    # We use one 1d tensor for the paramters: first  n for h and the rest for J (upper triangular part of the matrix)
    if parameters is None:
        # Negative bias so solo spikes are penalized
        h = torch.empty(n_neurons).uniform_(-2.2, -1.8)

        num_pairs = n_neurons * (n_neurons - 1) // 2
        # Strong pairwise coupling scaled by (n_neurons - 1)
        # Yields a large I_N ~ 0.40 nats, realistic ~45-50% firing rates, and non-zero counts across all 8 states
        scale = max(1, n_neurons - 1)
        j_upper = torch.empty(num_pairs).uniform_(3.2, 4.0) / scale
        parameters = torch.cat([h, j_upper])

    if n_neurons > 20:
        # Avoid enumerating 2^N states for large N; sample via Gibbs instead
        pw_true = PairwiseMEModel(n_neurons, given_factors=parameters)
        with torch.no_grad():
            samples = pw_true.generate_gibbs_samples_batched(
                n_samples=num_samples, burnin=100, separation=5, samples_per_batch=10
            ).cpu()
        return samples, parameters

    # Build the full parameters matrix which combines h and j
    # we can do that because x^2 is the same as x (binary 0,1 vector)
    B = torch.zeros((n_neurons, n_neurons), dtype=parameters.dtype)
    B[torch.arange(n_neurons), torch.arange(n_neurons)] = parameters[:n_neurons]
    upper_triangle_indices = torch.triu_indices(n_neurons, n_neurons, offset=1)
    B[upper_triangle_indices[0], upper_triangle_indices[1]] = parameters[n_neurons:]
    
    # Generate all possible binary patterns for n_neurons (bitwise, fast & low memory even for N=20)
    states_int = torch.arange(1 << n_neurons, dtype=torch.long)
    bits = torch.arange(n_neurons - 1, -1, -1, dtype=torch.long)
    patterns = ((states_int.unsqueeze(1) >> bits) & 1).to(parameters.dtype)
    # calculate their probabilities:
    # first their energy and then the boltzman probability
    energies = ((patterns @ B) * patterns).sum(dim=1)
    probs = torch.softmax(energies, dim=0)

    # generate samples to match exactly the probability (up to a round)
    counts = torch.round(probs * num_samples).long()
    samples = torch.repeat_interleave(patterns, counts, dim=0)


    return samples, parameters


def generate_empirical_boltzmann_distribution(n_neurons=3, num_samples=1024, parameters=None):
    """
    Generates a spike raster tensor based on a Boltzmann distribution for the given number of neurons.
    The Boltzmann distribution is defined by the energy function: 
        E(x) = sum_i h_i x_i + sum_{i<j} J_{ij} x_i x_j, 
        where h_i are the biases and J_{ij} are the pairwise interaction terms.
    So P(x) = exp(E(x)) / Z, where Z is the partition function,
    Z = sum_{x} exp(E(x)) over all possible binary patterns x.

    The generated samples are sampled from said distribution, not necessarily 
    reflect it exactly.
    """
    # Set default biases and interactions if not provided
    # We use one 1d tensor for the paramters: first  n for h and the rest for J (upper triangular part of the matrix)
    if parameters is None:
        # Negative bias so solo spikes are penalized
        h = torch.empty(n_neurons).uniform_(-2.2, -1.8)

        num_pairs = n_neurons * (n_neurons - 1) // 2
        # Strong pairwise coupling scaled by (n_neurons - 1)
        scale = max(1, n_neurons - 1)
        j_upper = torch.empty(num_pairs).uniform_(3.2, 4.0) / scale
        parameters = torch.cat([h, j_upper])

    if n_neurons > 20:
        # Avoid enumerating 2^N states for large N; sample via Gibbs instead
        pw_true = PairwiseMEModel(n_neurons, given_factors=parameters)
        with torch.no_grad():
            samples = pw_true.generate_gibbs_samples_batched(
                n_samples=num_samples, burnin=100, separation=5, samples_per_batch=10
            ).cpu()
        return samples, parameters

    # Build the full parameters matrix which combines h and j
    # we can do that because x^2 is the same as x (binary 0,1 vector)
    B = torch.zeros((n_neurons, n_neurons), dtype=parameters.dtype)
    B[torch.arange(n_neurons), torch.arange(n_neurons)] = parameters[:n_neurons]
    upper_triangle_indices = torch.triu_indices(n_neurons, n_neurons, offset=1)
    B[upper_triangle_indices[0], upper_triangle_indices[1]] = parameters[n_neurons:]
    
    # Generate all possible binary patterns for n_neurons (bitwise, fast & low memory even for N=20)
    states_int = torch.arange(1 << n_neurons, dtype=torch.long)
    bits = torch.arange(n_neurons - 1, -1, -1, dtype=torch.long)
    patterns = ((states_int.unsqueeze(1) >> bits) & 1).to(parameters.dtype)
    # calculate their probabilities:
    # first their energy and then the boltzman probability
    energies = ((patterns @ B) * patterns).sum(dim=1)
    probs = torch.softmax(energies, dim=0)

    # Sample pattern indices with replacement according to probs
    sampled_indices = torch.multinomial(probs, num_samples=num_samples, replacement=True)
    samples = patterns[sampled_indices]
    return samples, parameters


def generate_rp_distribution(
    n_neurons: int = 10,
    n_projections: int = 50,
    indegree: float = 5.0,
    num_samples: int = 1024,
    theta=None,
    lambdas=None,
    exact: bool = False,
    use_gibbs: bool = False,
    burnin_sweeps: int = 100,
    separation_sweeps: int = 5,
    n_chains: int = 100,
):
    """
    Generates a spike raster tensor from a ground-truth Random Projections (RP) model.

    Args:
        n_neurons (int): Number of input neurons N.
        n_projections (int): Number of random projections M.
        indegree (float): Expected number of incoming connections per projection.
        num_samples (int): Number of spike patterns to generate.
        theta (float | torch.Tensor | None): Activation threshold (defaults to 0.1 * indegree).
        lambdas (torch.Tensor | None): Optional ground-truth readout weights of shape (M,).
            If None, sampled from N(0, 1).
        exact (bool): For N <= 20 (when use_gibbs is False), if True returns rounded exact
            counts per state; if False draws stochastic samples via torch.multinomial.
        use_gibbs (bool): If True (or automatically when N > 20), samples via
            true_model.sample_gibbs instead of enumerating all 2^N states.
        burnin_sweeps (int): Burn-in sweeps when sampling with Gibbs.
        separation_sweeps (int): Sweeps between collected samples when sampling with Gibbs.
        n_chains (int): Number of parallel Gibbs chains.

    Returns:
        Tuple[torch.Tensor, RPModel]:
            - samples: Binary spike raster of shape (num_samples, N) (or ~num_samples if exact=True).
            - true_model: The ground-truth RPModel instance (with A, theta, lambdas, and log_z if exact).
    """
    if lambdas is None:
        lambdas = torch.randn(n_projections, dtype=torch.float32)

    true_model = RPModel(
        n_neurons=n_neurons,
        n_projections=n_projections,
        indegree=indegree,
        theta=theta,
        given_lambdas=lambdas,
    )

    with torch.no_grad():
        if use_gibbs or n_neurons > 20:
            samples = true_model.sample_gibbs(
                n_samples=num_samples,
                n_chains=n_chains,
                burnin_sweeps=burnin_sweeps,
                separation_sweeps=separation_sweeps,
            )
        else:
            patterns = true_model.all_words_tensor
            log_z = true_model.compute_log_partition_function().item()
            probs = true_model.get_probabilities(patterns, log_z=log_z)

            if exact:
                counts = torch.round(probs * num_samples).long()
                samples = torch.repeat_interleave(patterns, counts, dim=0)
            else:
                sampled_indices = torch.multinomial(
                    probs, num_samples=num_samples, replacement=True
                )
                samples = patterns[sampled_indices]

    return samples.cpu(), true_model


def generate_true_xor_distribution(n_neurons=3, bernouli=0.75, num_samples=1024):
    """
    Generates samples from a distribution based on Bernoulli latent variables with a XOR relationship:
        x1 = s1 * e12
        x2 = s2 * e12
        x3 = x1 XOR x2
    where s1, s2, e12 are independent Bernoulli(p) latent variables.
    If n_neurons > 3, additional neurons x4, ..., xn are generated as independent Bernoulli variables.

    The returned spike raster reflects the exact probability distribution:
    for each pattern with probability q, exactly round(num_samples * q) samples are generated.
    """
    p = bernouli
    n = n_neurons

    # Latent variables: s1, s2, e12, plus any additional neurons beyond 3
    num_latent = 3 + max(0, n - 3)
    latent_states = list(itertools.product([0, 1], repeat=num_latent))

    # Calculate probability for each pattern
    pattern_probs = {}
    for latent in latent_states:
        s1 = latent[0]
        s2 = latent[1]
        e12 = latent[2]

        # the probability for a pattern is a binomal distribution
        # p^k * (1-p)^(K-k)
        k = sum(latent)
        prob = (p ** k) * ((1.0 - p) ** (num_latent - k))

        # Map latent state to observed spike pattern
        x = np.zeros(n, dtype=int)
        # Option 1 - correlated 2 neurons with XOR relationship
        # x[0] = s1 * e12
        # x[1] = s2 * e12
        # Option 2 - uncorrelated 2 neurons with XOR relationship
        x[0] = s1
        x[1] = s2
        x[2] = int(x[0] ^ x[1])  # x1 XOR x2

        # Any extra neurons
        for i in range(3, n):
            x[i] = latent[3 + (i - 3)]

        x_tuple = tuple(x)
        pattern_probs[x_tuple] = pattern_probs.get(x_tuple, 0.0) + prob

    # Generate the exact spike raster tensor based on the pattern probabilities
    exact_samples = []
    for pattern, prob in pattern_probs.items():
        count = int(round(num_samples * prob))
        for _ in range(count):
            exact_samples.append(pattern)

    samples_array = np.array(exact_samples, dtype=np.float32)
    # Shuffle to avoid ordering bias
    np.random.shuffle(samples_array)

    return torch.tensor(samples_array, dtype=torch.float32), pattern_probs

def generate_empirical_xor_distribution(n_neurons=3, bernouli=0.75, num_samples=1024):
    """
    Generates samples from a distribution based on Bernoulli latent variables with a XOR relationship:
        x1 = s1 * e12
        x2 = s2 * e12
        x3 = x1 XOR x2
    where s1, s2, e12 are independent Bernoulli(p) latent variables.
    If n_neurons > 3, additional neurons x4, ..., xn are generated as independent Bernoulli variables.

    The returned spike raster is sampled from the true distribtions,
    therefore not guaranteed to be accurate
    """
    p = bernouli
    n = n_neurons

    # Latent variables: s1, s2, e12, plus any additional neurons beyond 3
    num_latent = 3 + max(0, n - 3)
    latent_states = list(itertools.product([0, 1], repeat=num_latent))

    # Calculate probability for each pattern
    pattern_probs = {}
    for latent in latent_states:
        s1 = latent[0]
        s2 = latent[1]
        e12 = latent[2]

        # the probability for a pattern is a binomal distribution
        # p^k * (1-p)^(K-k)
        k = sum(latent)
        prob = (p ** k) * ((1.0 - p) ** (num_latent - k))

        # Map latent state to observed spike pattern
        x = np.zeros(n, dtype=int)
        x[0] = s1 * e12
        x[1] = s2 * e12
        x[2] = int(x[0] ^ x[1])  # x1 XOR x2

        # Any extra neurons
        for i in range(3, n):
            x[i] = latent[3 + (i - 3)]

        x_tuple = tuple(x)
        pattern_probs[x_tuple] = pattern_probs.get(x_tuple, 0.0) + prob

    # Sample from said distribution
    patterns = list(pattern_probs.keys())
    probabilities = np.array(list(pattern_probs.values()))
    probabilities /= probabilities.sum()  # Normalize to ensure they sum to 1 for numpy

    # Sample pattern indices with replacement according to probs
    sampled_indices = np.random.choice(len(patterns), size=num_samples, p=probabilities)
    sampled_patterns = [patterns[i] for i in sampled_indices]

    samples_array = np.array(sampled_patterns, dtype=np.float32)
    return torch.tensor(samples_array, dtype=torch.float32), pattern_probs


def build_3rd_degree_parity_parameters(n_neurons=10, triplet_clusters=None, C=0.9, h_base=0.0, j_base=0.0):
    """
    Constructs a 1D Boltzmann parameter tensor [h, J, K] embedding pure 3-body parity interactions:
        E_spin = C * s_i * s_j * s_k  =>  E_binary = C * [8 x_i x_j x_k - 4 sum x_i x_j + 2 sum x_i - 1]
    
    In spin variables s_i in {-1, +1}, this interaction generates:
        <s_i> = 0, <s_i * s_j> = 0, but <s_i * s_j * s_k> = tanh(C) != 0.
    In binary variables x_i in {0, 1}, this completely cancels induced pairwise correlations,
    leaving an irreducible 3rd-order correlation structure.
    
    Args:
        n_neurons: Total number of neurons.
        triplet_clusters: List of 3-tuples representing interacting triplets.
        C: Coupling strength for the 3rd-degree interaction.
        h_base: Baseline bias for all neurons (default: 0.0).
        j_base: Baseline pairwise coupling between all pairs (default: 0.0).
    
    Returns:
        parameters: 1D tensor concatenating [h, J, K].
    """
    if triplet_clusters is None:
        triplet_clusters = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]

    num_pairs = n_neurons * (n_neurons - 1) // 2
    num_triplets = n_neurons * (n_neurons - 1) * (n_neurons - 2) // 6

    # 1. Biases h
    h = torch.full((n_neurons,), float(h_base), dtype=torch.float32)
    for g in triplet_clusters:
        for idx in g:
            h[idx] += 2.0 * C

    # 2. Pairwise couplings J
    j_vec = torch.full((num_pairs,), float(j_base), dtype=torch.float32)
    pair_combos = list(itertools.combinations(range(n_neurons), 2))
    for p_idx, (i, j) in enumerate(pair_combos):
        for g in triplet_clusters:
            if i in g and j in g:
                j_vec[p_idx] += -4.0 * C

    # 3. Triplet couplings K
    k_vec = torch.zeros(num_triplets, dtype=torch.float32)
    triplet_combos = list(itertools.combinations(range(n_neurons), 3))
    triplet_to_idx = {tuple(sorted(t)): idx for idx, t in enumerate(triplet_combos)}
    for g in triplet_clusters:
        key = tuple(sorted(g))
        if key in triplet_to_idx:
            k_vec[triplet_to_idx[key]] += 8.0 * C

    # change the last triplet h to have some value so that the 10th neuron is not random
    h[9] += 0.2

    return torch.cat([h, j_vec, k_vec])


def load_v1_v2_raster(
    region: str = "v1",
    mat_path: str = str(MAT_DATA_DIR / "rasters_V1_V2.mat"),
    num_train_samples: int = 10000,
    num_test_samples: int = 50000,
    shuffle: bool = True,
    seed: int = 42,
):
    """
    Load spike raster data for a single brain region ('v1' or 'v2') from rasters_V1_V2.mat.

    The .mat file stores 'raster_v1' (97 x 360000) and 'raster_v2' (81 x 360000) as uint8 (0/1).
    Returns (train_samples, test_samples) as float32 tensors of shape (T, N).
    """
    import scipy.io as sio

    region_key = region.strip().lower()
    if region_key not in ("v1", "v2"):
        raise ValueError(f"region must be 'v1' or 'v2' (got {region!r}); testing both together is disabled.")

    mat_data = sio.loadmat(mat_path)
    var_name = f"raster_{region_key}"
    raster = mat_data[var_name].T  # (N, T) -> (T, N)
    total_bins = raster.shape[0]

    if shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(total_bins)
        raster = raster[perm]

    n_train = total_bins if num_train_samples is None else min(num_train_samples, total_bins)
    train_samples = torch.tensor(raster[:n_train], dtype=torch.float32)

    remaining = total_bins - n_train
    if remaining <= 0:
        n_test = 0
    elif num_test_samples is None:
        n_test = remaining
    else:
        n_test = min(num_test_samples, remaining)
    test_samples = torch.tensor(raster[n_train : n_train + n_test], dtype=torch.float32) if n_test > 0 else None

    return train_samples, test_samples
