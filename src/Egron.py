"""
Egron (Neural Population Code Thesaurus) — Template.

Implements a stimulus-dependent neural population thesaurus following:
    Ganmor, E., Segev, R., & Schneidman, E. (2015).
    "A thesaurus for a neural population code." eLife, 4:e06134.

Supports BOTH:
    - model_type="rp"       : Random Projections MaxEnt model (shared A, theta across all |S| stimuli)
    - model_type="pairwise" : Pairwise MaxEnt model (as in the original 2015 paper)

Design Principle:
    - During TRAINING (and AIS), we loop over each stimulus s in 0..|S|-1,
      instantiate a single-stimulus RPModel or PairwiseMEModel, train it on
      the repeats of stimulus s, and store only its learned parameter vector
      into `self.weights[s]` and its partition function into `self.log_Z[s]`.
    - During INFERENCE (`compute_energies`, `forward`, `P(s|r)`, `D_JS`),
      NO single-stimulus models are created. We extract the shared feature
      matrix once for the batch of patterns x, then evaluate ALL |S| stimuli
      simultaneously with a single vectorized matrix multiplication.
"""

import os
from typing import Callable, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
import torch
import torch.nn as nn

from src.rp_model import RPModel
from src.pairwise_model import PairwiseMEModel
from src.independent_model import IndependentMEModel
from src import plotting
from src.paths import EGRON_SIM_CHECKPOINTS_DIR, EGRON_SIM_PLOTS_DIR


class Egron(nn.Module):
    """
    Unified Neural Population Thesaurus supporting both RP and Pairwise encoding models.
    """

    def __init__(
        self,
        n_neurons: int,
        n_stimuli: int,
        model_type: str = "rp",
        n_projections: Optional[int] = None,
        indegree: float = 7.0,
        theta: Optional[Union[float, torch.Tensor]] = None,
        given_A: Optional[torch.Tensor] = None,
        stimuli: Optional[Union[torch.Tensor, np.ndarray, List]] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the Egron thesaurus container.

        Args:
            stimuli: Optional array/tensor of length |S| storing the reference stimulus values
                     corresponding to indices 0..|S|-1.
                     NOTE (for future extensions): `self.stimuli` is currently stored strictly as
                     reference metadata (e.g., for verifying training stimuli and confirming that
                     held-out test repeats use the exact same stimulus indexing). Encoding and
                     inference still operate by stimulus index 0..|S|-1; future stimulus-conditioned
                     models or novel-stimulus evaluations can build directly on this buffer.
        """
        super().__init__()
        if model_type not in ["rp", "pairwise", "independent"]:
            raise ValueError("model_type must be 'rp', 'pairwise', or 'independent'")
        if model_type == "rp" and (not isinstance(n_projections, int) or n_projections <= 0):
            raise ValueError("n_projections must be a positive integer when model_type is 'rp'")

        # intialize attributes
        self.n_neurons = n_neurons
        self.n_stimuli = n_stimuli
        self.model_type = model_type
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

       
        if model_type == "rp":
            self.n_projections = n_projections
            self.indegree = indegree
            # Create one shared projection matrix A and threshold theta
            # so that all stimuli share the same architecture.
            tmp_model = None
            if given_A is not None:
                A_buf = given_A.clone().detach().to(device=self.device, dtype=torch.float32)
            else:
                # create a temporary RPModel to generate A and theta if not provided
                tmp_model = RPModel(n_neurons=n_neurons, n_projections=n_projections,
                                    indegree=indegree, theta=theta, device=self.device)
                A_buf = tmp_model.A.clone().detach()
            if theta is not None:
                if isinstance(theta, torch.Tensor):
                    theta_buf = theta.clone().detach().to(device=self.device, dtype=torch.float32)
                else:
                    theta_buf = torch.tensor(float(theta), dtype=torch.float32, device=self.device)
            elif tmp_model is not None:
                theta_buf = tmp_model.theta.clone().detach()
            else:
                # Match RPModel's default threshold when given_A is provided without theta
                theta_buf = torch.tensor(0.1 * indegree, dtype=torch.float32, device=self.device)
            # register as buffers so not trained during optimization
            self.register_buffer('A', A_buf)
            self.register_buffer('theta', theta_buf)
            self.n_features = n_projections

        elif model_type == "pairwise":
            self.n_features = n_neurons + (n_neurons * (n_neurons - 1) // 2)
            # Precompute and register upper-triangular index tensors
            triu_idx = torch.triu_indices(n_neurons, n_neurons, offset=1, device=self.device)
            self.register_buffer('triu_i', triu_idx[0])
            self.register_buffer('triu_j', triu_idx[1])

        elif model_type == "independent":
            self.n_features = n_neurons

        # 4. Allocate the two core storage tensors (as buffers or parameters):
        #    - `self.weights`: float32 tensor of shape `(n_stimuli, self.n_features)` initialized to zeros.
        #      * Row `s` holds `lambdas(s)` for `"rp"` or `[h_1..h_N, J_12..J_{N-1,N}](s)` for `"pairwise"`.
        #    - `self.log_Z`: float32 tensor of shape `(n_stimuli,)` initialized to `float('nan')`
        #      (so it is obvious if `log_Z` has not been computed yet).
        self.weights = nn.Parameter(torch.zeros(n_stimuli, self.n_features, dtype=torch.float32, device=self.device))
        # add the log partition function as a buffer (not a parameter)
        # for each stimulus we will need the log partition function to compute P(s|r) via Bayes' rule
        # either approximate it via AIS or compute it exactly (if N <= 20)
        self.register_buffer('log_Z', torch.full((n_stimuli,), float('nan'), dtype=torch.float32, device=self.device))
        # Optional reference array of the |S| training stimuli (index-aligned with `self.weights` and `self.log_Z`).
        # Stored as a buffer so it is preserved in checkpoints; not used by encoding/inference directly yet.
        self.register_buffer('stimuli', None)
        if stimuli is not None:
            self.set_stimuli(stimuli)

    def set_stimuli(self, stimuli: Union[torch.Tensor, np.ndarray, List]) -> None:
        """
        Store or update the reference stimulus array/tensor of length |S| (aligned with row indices 0..|S|-1).

        NOTE: Currently used only as reference metadata to verify training/test stimulus index alignment
        when evaluating on held-out repeats of the same stimuli (and reserved for future extensions).
        """
        if isinstance(stimuli, torch.Tensor):
            stim_tensor = stimuli.clone().detach().to(device=self.device, dtype=torch.float32)
        else:
            stim_tensor = torch.as_tensor(stimuli, dtype=torch.float32, device=self.device)
        if stim_tensor.shape[0] != self.n_stimuli:
            raise ValueError(
                f"stimuli must have length |S|={self.n_stimuli} along dim 0, got shape {tuple(stim_tensor.shape)}"
            )
        self.stimuli = stim_tensor

    def _default_checkpoint_filename(self) -> str:
        """Build a descriptive checkpoint filename from the model architecture."""
        if self.model_type == "rp":
            submodel = "rp"
            indeg_str = (
                str(int(self.indegree))
                if float(self.indegree).is_integer()
                else str(self.indegree).replace(".", "p")
            )
            return (
                f"egron_{submodel}_N{self.n_neurons}_S{self.n_stimuli}"
                f"_M{self.n_projections}_indeg{indeg_str}.pt"
            )
        submodel = "pw" if self.model_type == "pairwise" else "ind"
        return f"egron_{submodel}_N{self.n_neurons}_S{self.n_stimuli}.pt"

    def save_model(
        self,
        save_dir: str = str(EGRON_SIM_CHECKPOINTS_DIR),
        filename: Optional[str] = None,
    ) -> str:
        """
        Save the trained Egron model (architecture metadata, weights, log_Z, buffers, and stimuli)
        to `<save_dir>/<filename>`.
        """
        os.makedirs(save_dir, exist_ok=True)
        fname = filename if filename is not None else self._default_checkpoint_filename()
        save_path = os.path.join(save_dir, fname)
        payload = {
            "model_type": self.model_type,
            "n_neurons": self.n_neurons,
            "n_stimuli": self.n_stimuli,
            "n_projections": getattr(self, "n_projections", None),
            "indegree": getattr(self, "indegree", None),
            "state_dict": self.state_dict(),
        }
        torch.save(payload, save_path)
        return save_path

    @classmethod
    def load_model(
        cls,
        path: str,
        device: Optional[torch.device] = None,
    ) -> "Egron":
        """Load a saved Egron checkpoint created by `save_model`."""
        target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(path, map_location=target_device)
        state_dict = payload["state_dict"]
        stimuli = state_dict.get("stimuli", None)
        model = cls(
            n_neurons=payload["n_neurons"],
            n_stimuli=payload["n_stimuli"],
            model_type=payload["model_type"],
            n_projections=payload["n_projections"],
            indegree=payload["indegree"] if payload["indegree"] is not None else 7.0,
            stimuli=stimuli,
            device=target_device,
        )
        model.load_state_dict(state_dict, strict=False)
        return model


    def _build_stimulus_model(
        self,
        stim_idx: Optional[int] = None,
    ) -> Union[RPModel, PairwiseMEModel, IndependentMEModel]:
        """
        Instantiate a single-stimulus RPModel or PairwiseMEModel for training or AIS.
        NOTE: This helper is ONLY used during training / AIS — never during inference!
        The reason is that we want to avoid creating |S| separate models during inference,
        which would be slow and memory-intensive.
        We train each stimulus model separately, store its learned weights and log_Z, and then
        use vectorized computations for inference across all stimuli.
        Args:
            stim_idx: Optional index of the stimulus to build the model for.
                      If None, the model will be built without stimulus-specific weights.
        """
        if self.model_type == "rp":
            # build the model using the same shared A and theta,
            # and optionally the learned lambdas for the given stimulus index
            given_lambdas = self.weights[stim_idx] if stim_idx is not None else None
            return RPModel(
                n_neurons=self.n_neurons,
                n_projections=self.n_projections,
                indegree=self.indegree,
                theta=self.theta,
                given_A=self.A,
                given_lambdas=given_lambdas,
                device=self.device
            )

        if self.model_type == "pairwise":
            # build the model using the learned factors for the given stimulus index
            given_factors = self.weights[stim_idx] if stim_idx is not None else None
            # PairwiseMEModel.__init__ does not take `device`, so move it to self.device explicitly
            model = PairwiseMEModel(
                n_neurons=self.n_neurons,
                given_factors=given_factors,
            )
            model.device = self.device
            return model.to(self.device)

        if self.model_type == "independent":
            given_factors = self.weights[stim_idx] if stim_idx is not None else None
            return IndependentMEModel(
                n_neurons=self.n_neurons,
                given_factors=given_factors,
                device=self.device,
            )


    def compute_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the shared feature representation F(x) of shape (B, n_features)
        for a batch of binary population patterns x of shape (B, N).
        Features are computed differently depending on the model type:
        - For model_type="rp": F(x) = 1 if (x @ A.T - theta) > 0 else 0, for each projection.
        - For model_type="pairwise": F(x) = [x_1, x_2, ..., x_N , x_1*x_2, x_1*x_3, ..., x_{N-1}*x_N], for each pair of neurons.
        """
        #Ensure `x` is float32 on `self.device` and has shape `(B, N)`
        if x.ndim == 1:
            x = x.unsqueeze(0)
        x = x.to(torch.float32).to(self.device)

        # if the model is RP, compute the features using the shared projection matrix A and threshold theta
        # where the formula is F(x) = 1 if (x @ A.T - theta) > 0 else 0, for each projection
        if self.model_type == "rp":
            pre_act = x @ self.A.T - self.theta
            return (pre_act > 0).to(torch.float32) # shape `(B, M)`

        # if the model is pairwise, compute the features using the first-order and second-order terms
        # where the formula is F(x) = [x_1, x_2, ..., x_N, x_1*x_2, x_1*x_3, ..., x_{N-1}*x_N], for each pair of neurons
        if self.model_type == "pairwise":
            pairs = x[:, self.triu_i] * x[:, self.triu_j]
            return torch.cat([x, pairs], dim=1)  # shape `(B, N + N*(N-1)//2)`

        if self.model_type == "independent":
            return x  # shape `(B, N)`


    def compute_energies(
        self,
        x: torch.Tensor,
        stim_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Compute energies for patterns x (B, N) across all |S| stimuli simultaneously,
        or for a single stimulus `stim_idx`.
        The option for all stimuli is because of Bayes' rule decoding P(s | x) requires P(x | s) for every
        candidate stimulus s, and shared features F(x) let us compute all |S| energies
        in one matrix multiply.
        The energy is computed as E(x | s) = F(x) @ weights[s] for each stimulus s.

        Note: The sign convention differs between RP and Pairwise models:
        - In RPModel:          P(x|s) = exp(-E(x|s)) / Z(s)  (physics convention)
        - In PairwiseMEModel:  P(x|s) = exp(+E(x|s)) / Z(s)  (positive convention)
        """
        # Compute shared features once: `feats = self.compute_features(x)` -> `(B, K)`.
        # K is `self.n_features`, which is either `n_projections` for RP or `N + N*(N-1)/2` for Pairwise.
        features = self.compute_features(x)  # shape `(B, K)`

        # 2. If `stim_idx is None`:
        #    - Single vectorized matrix multiplication across ALL |S| stimuli:
        #      `energies = feats @ self.weights.T`       -> shape `(B, |S|)`
        if stim_idx is None:
            # compute energies for all stimuli at once
            energies = features @ self.weights.T  # shape `(B, |S|)`
        else:
            # compute energies for the single given stimulus
            energies = features @ self.weights[stim_idx]  # shape `(B,)`

        return energies

    def forward(
        self,
        x: torch.Tensor,
        stim_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Compute normalized log-probabilities log P(x | s) directly from tensors
        (`self.weights` and `self.log_Z`) with NO model instantiation.
        """
        # First check that `self.log_Z` (or `self.log_Z[stim_idx]`) is finite (not NaN);
        #    raise a helpful RuntimeError if `log_Z` hasn't been computed yet.

        if stim_idx is None:
            # Check that all entries of `self.log_Z` are finite (not NaN)
            if not torch.isfinite(self.log_Z).all():
                raise RuntimeError("Partition function log_Z has not been computed yet.")
        else:
            # check that the entry for the given stimulus index is finite (not NaN)
            if not torch.isfinite(self.log_Z[stim_idx]):
                raise RuntimeError("Partition function log_Z for stimulus {} has not been computed yet.".format(stim_idx))

        # Compute energies for the batch of patterns x (B, N) and either all stimuli or a single stimulus:
        energies = self.compute_energies(x, stim_idx=stim_idx)
        # convert energies to unnormalized log-probabilities according to the sign convention:
        if self.model_type == "rp":  # P(x|s) = exp(-E(x|s)) / Z(s)
            log_unnorm = -energies  # shape `(B, |S|)` or `(B,)`
        elif self.model_type in ("pairwise", "independent"):  # P(x|s) = exp(+E(x|s)) / Z(s)
            log_unnorm = energies  # shape `(B, |S|)` or `(B,)`

        # to normalize, subtract the log partition function(s) `self.log_Z`:
        if stim_idx is None:
            # subtract log_Z for all stimuli
            log_prob = log_unnorm - self.log_Z.unsqueeze(0)  # shape `(B, |S|)`
        else:
            # subtract log_Z for the single given stimulus
            log_prob = log_unnorm - self.log_Z[stim_idx]  # shape `(B,)`

        return log_prob  # shape `(B, |S|)` or `(B,)` depending on `stim_idx`
    

    def train_independent(
        self,
        data_by_stim: Union[torch.Tensor, List[torch.Tensor]],
        laplace_alpha: float = 0.5,
        eps: float = 1e-6,
        stimuli: Optional[Union[torch.Tensor, np.ndarray, List]] = None,
        save_dir: Optional[str] = str(EGRON_SIM_CHECKPOINTS_DIR),
        verbose: bool = True,
    ) -> Dict[str, object]:
        """
        Fit one independent Maximum Entropy model per stimulus in exact closed form
        (works for any N with no MCMC or AIS).

        Uses optional Laplace/Beta smoothing (`laplace_alpha`, default 0.5 = Jeffreys
        prior) and clamping (`eps`) so neurons that are silent or always active in a
        finite sample never receive impossible 0 or 1 probabilities.
        """
        if self.model_type != "independent":
            raise ValueError(f"train_independent requires model_type='independent', got '{self.model_type}'")
        if stimuli is not None:
            self.set_stimuli(stimuli)

        if isinstance(data_by_stim, torch.Tensor):
            if data_by_stim.ndim != 3 or data_by_stim.shape[0] != self.n_stimuli or data_by_stim.shape[2] != self.n_neurons:
                raise ValueError(f"data_by_stim must be of shape (|S|, M_repeats, N) with |S|={self.n_stimuli} and N={self.n_neurons}")
        elif isinstance(data_by_stim, list):
            if len(data_by_stim) != self.n_stimuli:
                raise ValueError(f"data_by_stim must be a list of length |S|={self.n_stimuli}")

        history_dict = {"converged": [], "log_Z": [], "laplace_alpha": laplace_alpha, "eps": eps}
        for s in range(self.n_stimuli):
            data_s = data_by_stim[s].to(self.device)
            model = self._build_stimulus_model(stim_idx=None)
            model.fit(data_s, eps=eps, laplace_alpha=laplace_alpha)
            with torch.no_grad():
                self.weights[s].copy_(model.factors.detach())
                self.log_Z[s] = model.compute_log_partition_function().detach()
            history_dict["converged"].append(True)
            history_dict["log_Z"].append(self.log_Z[s].item())

        if verbose:
            print(
                f"Fitted Independent Egron in closed form for {self.n_stimuli} stimuli "
                f"(N={self.n_neurons}, laplace_alpha={laplace_alpha}, eps={eps})."
            )

        if save_dir is not None:
            ckpt_path = self.save_model(save_dir=save_dir)
            history_dict["checkpoint_path"] = ckpt_path
            if verbose:
                print(f"Saved Egron model to: {ckpt_path}")

        return history_dict

    def train_exact_z(
        self,
        data_by_stim: Union[torch.Tensor, List[torch.Tensor]],
        lr: float = 0.05,
        max_iter: int = 1000,
        std_factor: float = 1.2,
        stimuli: Optional[Union[torch.Tensor, np.ndarray, List]] = None,
        save_dir: Optional[str] = str(EGRON_SIM_CHECKPOINTS_DIR),
        verbose: bool = True,
    ) -> Dict[str, object]:
        """
        Train one encoding model per stimulus using EXACT partition function enumeration.
        Intended for N <= 20 (where enumerating all 2^N states is tractable).

        Args:
            data_by_stim: Either a tensor of shape (|S|, M_repeats, N) or a list of |S|
                          tensors, where entry s has shape (M_s, N) of binary repeats.
            stimuli: Optional reference stimulus values of length |S| to store in `self.stimuli`.
            verbose: If True, print progress for each stimulus during training.
        """
        if self.model_type == "independent":
            return self.train_independent(
                data_by_stim, stimuli=stimuli, save_dir=save_dir, verbose=verbose
            )
        if stimuli is not None:
            self.set_stimuli(stimuli)
        # Validate `len(data_by_stim) == self.n_stimuli` (and warn if `self.n_neurons > 20`).
        if isinstance(data_by_stim, torch.Tensor):
            if data_by_stim.ndim != 3 or data_by_stim.shape[0] != self.n_stimuli or data_by_stim.shape[2] != self.n_neurons:
                raise ValueError(f"data_by_stim must be of shape (|S|, M_repeats, N) with |S|={self.n_stimuli} and N={self.n_neurons}")
        elif isinstance(data_by_stim, list):
            if len(data_by_stim) != self.n_stimuli:
                raise ValueError(f"data_by_stim must be a list of length |S|={self.n_stimuli}")
            for s, data_s in enumerate(data_by_stim):
                if not isinstance(data_s, torch.Tensor) or data_s.ndim != 2 or data_s.shape[1] != self.n_neurons:
                    raise ValueError(f"data_by_stim[{s}] must be a tensor of shape (M_s, N) with N={self.n_neurons}")

        if self.n_neurons > 20:
            print("Warning: Exact partition function enumeration may be slow for N > 20.")
            print("Consider using Gibbs sampling instead.")
        

        # initialize a history dict for each model training (e.g., `{"converged": [], "log_Z": [], "histories": []}`).
        # so we save training progresses and data for future plotting and inference
        history_dict = {"converged": [], "log_Z": [], "histories": []}

        # loop over each stimulus s in 0..|S|-1 and train a separate model for each stimulus
        for s in range(self.n_stimuli):
            # extract the data for stimulus s and move it to the correct device
            data_s = data_by_stim[s].to(self.device)
            # build a single-stimulus model for stimulus s
            model = self._build_stimulus_model(stim_idx=None)

            # train the model with exact partition function enumeration
            if self.model_type == "rp":
                loss_hist, marg_dists, rec_iters = model.train_exact_z(
                    data_s, lr=lr, iterations=max_iter, use_clopper_pearson=True
                )
                with torch.no_grad():
                    self.weights[s].copy_(model.lambdas.detach())
            elif self.model_type == "pairwise":
                loss_hist, marg_dists, rec_iters = model.train_regularized(
                    data_s, lr=lr, iterations=max_iter, std_factor=std_factor
                )
                with torch.no_grad():
                    self.weights[s].copy_(model.factors.detach())

            converged = len(loss_hist) < max_iter
            history = {
                "loss_history": loss_hist,
                "marginal_distances": marg_dists,
                "recorded_iterations": rec_iters,
            }

            # compute and store the exact log partition function for stimulus s
            self.log_Z[s] = model.compute_log_partition_function().detach()

            # log progress if verbose
            if verbose:
                print(f"Stimulus {s}: converged={converged}, log_Z={self.log_Z[s].item():.4f}")

            # save training history for this stimulus
            history_dict["converged"].append(converged)
            history_dict["log_Z"].append(self.log_Z[s].item())
            history_dict["histories"].append(history)
            del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if save_dir is not None:
            ckpt_path = self.save_model(save_dir=save_dir)
            history_dict["checkpoint_path"] = ckpt_path
            if verbose:
                print(f"Saved Egron model to: {ckpt_path}")

        # return the summary history dict for all stimuli
        return history_dict


    def train_gibbs(
        self,
        data_by_stim: Union[torch.Tensor, List[torch.Tensor]],
        lr: float = 0.05,
        max_iter: int = 1000,
        n_chains: int = 2000,
        n_gibbs_steps: int = 2,
        std_factor: float = 1.2,
        compute_ais_after: bool = True,
        ais_kwargs: Optional[Dict[str, object]] = None,
        stimuli: Optional[Union[torch.Tensor, np.ndarray, List]] = None,
        save_dir: Optional[str] = str(EGRON_SIM_CHECKPOINTS_DIR),
        save_every: int = 10,
        resume: bool = True,
        verbose: bool = True,
    ) -> Dict[str, object]:
        """
        Train one encoding model per stimulus using Gibbs MCMC (for N >= 20).

        Args:
            data_by_stim: Either a tensor of shape (|S|, M_repeats, N) or a list of |S|
                          tensors, where entry s has shape (M_s, N) of binary repeats.
            compute_ais_after: If True, immediately estimate `self.log_Z[s]` via AIS
                               after each stimulus finishes training (required for Bayes' rule!).
            ais_kwargs: Optional dict of keyword arguments to pass to `self.estimate_log_z_ais()`, like `n_chains`, `n_betas`, etc.
            stimuli: Optional reference stimulus values of length |S| to store in `self.stimuli`.
            save_every: Save a partial resume checkpoint every `save_every` stimuli
                        when `save_dir` is set (set to 0 or None to disable).
            resume: If True and a matching `<filename>.partial.pt` exists in `save_dir`,
                    load it and continue from `last_stim + 1`.
        """
        if self.model_type == "independent":
            return self.train_independent(
                data_by_stim, stimuli=stimuli, save_dir=save_dir, verbose=verbose
            )
        if stimuli is not None:
            self.set_stimuli(stimuli)
        # 1. Validate `len(data_by_stim) == self.n_stimuli`.
        if isinstance(data_by_stim, list):
            if len(data_by_stim) != self.n_stimuli:
                raise ValueError(f"data_by_stim must be a list of length |S|={self.n_stimuli}")
            for s, data_s in enumerate(data_by_stim):
                if not isinstance(data_s, torch.Tensor) or data_s.ndim != 2 or data_s.shape[1] != self.n_neurons:
                    raise ValueError(f"data_by_stim[{s}] must be a tensor of shape (M_s, N) with N={self.n_neurons}")
        elif isinstance(data_by_stim, torch.Tensor):
            if data_by_stim.ndim != 3 or data_by_stim.shape[0] != self.n_stimuli or data_by_stim.shape[2] != self.n_neurons:
                raise ValueError(f"data_by_stim must be of shape (|S|, M_repeats, N) with |S|={self.n_stimuli} and N={self.n_neurons}")

        # Initialize a history dict (e.g., `{"log_Z": [], "log_Z_se": [], "histories": []}`)
        history_dict = {"log_Z": [], "log_Z_se": [], "histories": []}

        # Optional incremental checkpointing & auto-resume
        partial_path = None
        start_stim = 0
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            partial_path = os.path.join(save_dir, f"{self._default_checkpoint_filename()}.partial.pt")
            if resume and os.path.exists(partial_path):
                partial = torch.load(partial_path, map_location=self.device)
                self.load_state_dict(partial["state_dict"])
                start_stim = int(partial["last_stim"]) + 1
                if "log_Z" in partial:
                    history_dict["log_Z"] = list(partial["log_Z"])
                if "log_Z_se" in partial:
                    history_dict["log_Z_se"] = list(partial["log_Z_se"])
                if verbose:
                    print(
                        f"Resuming Egron from {partial_path}: "
                        f"loaded stimuli 0..{start_stim - 1}, continuing from {start_stim}/{self.n_stimuli}"
                    )

        def _save_partial(last_stim_idx: int) -> None:
            if partial_path is None:
                return
            tmp_path = f"{partial_path}.tmp"
            payload = {
                "model_type": self.model_type,
                "n_neurons": self.n_neurons,
                "n_stimuli": self.n_stimuli,
                "n_projections": getattr(self, "n_projections", None),
                "indegree": getattr(self, "indegree", None),
                "theta": getattr(self, "theta", None),
                "state_dict": self.state_dict(),
                "last_stim": int(last_stim_idx),
                "log_Z": history_dict["log_Z"],
                "log_Z_se": history_dict["log_Z_se"],
            }
            torch.save(payload, tmp_path)
            os.replace(tmp_path, partial_path)

        # loop over each stimulus s in start_stim..|S|-1 and train a separate model for each stimulus
        for s in range(start_stim, self.n_stimuli):
            data_s = data_by_stim[s].to(self.device)
            model = self._build_stimulus_model(stim_idx=None)
            # Train the model for the current stimulus
            # and store the learned weights in `self.weights[s]` (either lambdas or factors)
            if self.model_type == "rp":
                loss_hist, marg_dists, rec_iters = model.train_gibbs(
                    data_s,
                    lr=lr,
                    max_iterations=max_iter,
                    n_chains=n_chains,
                    gibbs_sweeps=n_gibbs_steps,
                )
                with torch.no_grad():
                    self.weights[s].copy_(model.lambdas.detach())
            elif self.model_type == "pairwise":
                # Auto-scales to clip(2 * T, n_chains, 40000) with max 5 samples/chain, matching RPModel.train_gibbs
                loss_hist, marg_dists, rec_iters = model.train_mcmc(
                    data_s,
                    lr=lr,
                    iterations=max_iter,
                    std_factor=std_factor,
                    mcmc_n_samples=None,
                    mcmc_separation=n_gibbs_steps,
                    mcmc_samples_per_batch=5,
                    min_chains=n_chains,
                    use_gibbs=True,
                )
                with torch.no_grad():
                    self.weights[s].copy_(model.factors.detach())

            history_dict["histories"].append({
                "loss_history": loss_hist,
                "marginal_distances": marg_dists,
                "recorded_iterations": rec_iters,
            })

            # compute and store the log partition function for stimulus s if requested
            if compute_ais_after:
                log_z_s, se_s, ess_w_s = self.estimate_log_z_ais(s, data_s=data_s, **(ais_kwargs or {}))
                self.log_Z[s] = log_z_s
                history_dict["log_Z"].append(log_z_s)
                history_dict["log_Z_se"].append(se_s)
                if verbose:
                    print(f"Stimulus {s}: log_Z={log_z_s:.4f}, se={se_s:.4f}")
            elif verbose:
                print(f"Stimulus {s}: finished training (AIS skipped)")
            del model

            if save_every and save_every > 0 and (s + 1) % save_every == 0 and (s + 1) < self.n_stimuli:
                _save_partial(s)
                if verbose:
                    print(f"  [checkpoint] Saved partial progress through stimulus {s} -> {partial_path}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if save_dir is not None:
            ckpt_path = self.save_model(save_dir=save_dir)
            history_dict["checkpoint_path"] = ckpt_path
            if partial_path is not None and os.path.exists(partial_path):
                os.remove(partial_path)
            if verbose:
                print(f"Saved Egron model to: {ckpt_path}")

        # return the summary history dict for all stimuli
        return history_dict


    def estimate_log_z_ais(
        self,
        stim_idx: int,
        data_s: Optional[torch.Tensor] = None,
        n_chains: int = 2000,
        n_betas: int = 200,
        separation: int = 1,
    ) -> Tuple[float, float, float]:
        """
        Approximate log Z(s) for a single stimulus `stim_idx` using Annealed Importance Sampling (AIS).
        Reuses the AIS implementations already built in `RPModel` and `PairwiseMEModel`.

        Note: Does NOT modify `self.log_Z` (returns `(log_z, se, ess_w)` without side effects;
        callers such as `train_gibbs` or `compute_log_partition_functions` are responsible for saving it).
        """
        # Build the single-stimulus model loaded with row `stim_idx`:
        tmp_model = self._build_stimulus_model(stim_idx=stim_idx)
        # use the model's AIS method to estimate log Z(s) and its standard error (se):
        # 1. Determine the appropriate AIS method based on the model type:
        if self.model_type == "rp":
            log_z, se, ess_w = tmp_model.estimate_log_z(
                samples=data_s, k=n_betas, M=n_chains, separation=separation
            )
        elif self.model_type == "pairwise":
            log_z, se, ess_w = tmp_model.approximate_z(
                samples=data_s, k=n_betas, M=n_chains, separation=separation
            )
        elif self.model_type == "independent":
            log_z = tmp_model.compute_log_partition_function().item()
            se, ess_w = 0.0, float("inf")

        # return the estimated log partition function, its standard error, and ESS as floats
        return float(log_z), float(se), float(ess_w)
        

    def compute_log_partition_functions(
        self,
        data_by_stim: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        method: str = "auto",
        **ais_kwargs,
    ) -> torch.Tensor:
        """
        Compute and populate `self.log_Z` of shape (|S|,) for all stimuli (mutates `self.log_Z`).
        """
        if method == "auto":
            method = "exact" if (self.n_neurons <= 20 or self.model_type == "independent") else "ais"
        elif method not in ("exact", "ais"):
            raise ValueError(f"method must be 'auto', 'exact', or 'ais', got '{method}'")

        if data_by_stim is not None and len(data_by_stim) != self.n_stimuli:
            raise ValueError(
                f"data_by_stim must have length |S|={self.n_stimuli}, got {len(data_by_stim)}"
            )

        for s in range(self.n_stimuli):
            if method == "exact":
                model = self._build_stimulus_model(stim_idx=s)
                self.log_Z[s] = model.compute_log_partition_function().detach()
            else:
                data_s = data_by_stim[s] if data_by_stim is not None else None
                log_z_s, _, _ = self.estimate_log_z_ais(s, data_s=data_s, **ais_kwargs)
                self.log_Z[s] = log_z_s

        return self.log_Z

    def compute_posterior_s_given_r(
        self,
        r: torch.Tensor,
        prior_s: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Infer the stimulus posterior distribution P(s | r) via Bayes' rule
        for a batch of neural population patterns r of shape (B, N).
        The formula 
        is: P(s | r) = P(r | s) * P(s) / P(r)
        Though we'll compute it in log-space for numerical stability and comfort
        if prior_s isn't provided, we assume a uniform prior over stimuli, which cancels out in the softmax.
        """
        # First compute the "likelihood" log P(r | s) for all stimuli s simultaneously using the forward method.
        log_p_r_given_s = self.forward(r, stim_idx=None)
        # if the prior isn't provided which means uniform prior,
        # we can skip adding it to the log likelihood since it cancels out in the softmax.
        if prior_s is not None:
            log_prior_s = torch.log(
                prior_s.to(device=self.device, dtype=log_p_r_given_s.dtype)
            ).unsqueeze(0)  # shape `(1, |S|)`
            log_p_r_given_s = log_p_r_given_s + log_prior_s  # add prior to log likelihood

        # since we work in log, we can compute the posterior P(s | r) by applying softmax to log P(r | s) + log P(s)
        log_p_s_given_r = torch.log_softmax(log_p_r_given_s, dim=1)
        # dim=1 ensures we normalize across the stimulus dimension for each pattern in the batch.
        
        # return the posterior probabilities P(s | r) in normal space (not log-space)
        return torch.exp(log_p_s_given_r)


    @staticmethod
    @torch.no_grad()
    def jensen_shannon_distance_matrix(
        P: torch.Tensor,
        chunk_size: int = 512,
        eps: float = 1e-10,
        max_chunk_bytes: int = 256 * 1024 * 1024,
    ) -> torch.Tensor:
        """
        Compute the exact pairwise Jensen-Shannon Divergence matrix (in [0, 1] bits)
        from posterior distributions P of shape (B, |S|), processing rows in chunks
        bounded by both `chunk_size` and `max_chunk_bytes` so peak GPU memory stays
        safe for large |S| and large B without dropping any data.
        """
        B, S = P.shape
        H_P = -torch.sum(P * torch.log2(P + eps), dim=1, keepdim=True)  # shape: (B, 1)

        # Adapt row chunk size to keep M_chunk <= max_chunk_bytes (~256 MB -> <1 GB peak with intermediates)
        bytes_per_row = max(1, B * S * P.element_size())
        eff_chunk = max(1, min(int(chunk_size), int(max_chunk_bytes) // bytes_per_row))

        if B <= eff_chunk:
            M = 0.5 * (P.unsqueeze(1) + P.unsqueeze(0))  # shape: (B, B, |S|)
            H_M = -torch.sum(M * torch.log2(M + eps), dim=2)  # shape: (B, B)
            D = H_M - 0.5 * (H_P + H_P.T)
        else:
            D = torch.empty((B, B), dtype=P.dtype, device=P.device)
            for start in range(0, B, eff_chunk):
                end = min(start + eff_chunk, B)
                M_chunk = 0.5 * (P[start:end].unsqueeze(1) + P.unsqueeze(0))
                H_M_chunk = -torch.sum(M_chunk * torch.log2(M_chunk + eps), dim=2)
                D[start:end] = H_M_chunk - 0.5 * (H_P[start:end] + H_P.T)
                del M_chunk, H_M_chunk

        D = torch.clamp(D, min=0.0, max=1.0)
        D.fill_diagonal_(0.0)
        return D

    def compute_semantic_distance_matrix(
        self,
        r_patterns: torch.Tensor,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """
        Compute the pairwise semantic dissimilarity matrix (the Thesaurus):
            d(r_k, r_l) = D_JS( P(s | r_k) || P(s | r_l) )   in [0, 1] bits.
        The returned matrix D has shape (B, B) for a batch of B patterns r_k, r_l,
        and is symmetric with zeros on the diagonal.
        """
        # Compute the posterior distributions P(s | r_k) for all patterns
        P = self.compute_posterior_s_given_r(r_patterns)  # shape: (B, |S|)
        return self.jensen_shannon_distance_matrix(P, chunk_size=chunk_size)

    @torch.no_grad()
    def compute_encoding_djs_matrix(
        self,
        n_samples_per_stim: int = 500,
        n_chains: int = 100,
        burnin_sweeps: int = 50,
        separation_sweeps: int = 3,
        stim_batch_size: int = 45,
        seed: int = 42,
        verbose: bool = True,
    ) -> torch.Tensor:
        """
        Compute the stimulus-by-stimulus (|S| x |S|) Jensen-Shannon divergence matrix
        between the learned encoding distributions P(r | s_i) and P(r | s_j) over all
        2^N binary population patterns:
            D_JS(P(r | s_i) || P(r | s_j))
              = 0.5 * E_{r ~ P(.|s_i)}[ log2(P_i(r) / M_ij(r)) ]
              + 0.5 * E_{r ~ P(.|s_j)}[ log2(P_j(r) / M_ij(r)) ]
        where M_ij(r) = 0.5 * (P_i(r) + P_j(r)), in [0, 1] bits.

        Uses Monte Carlo sampling from each learned P(r | s_i):
          - Independent: exact i.i.d. Bernoulli sampling from sigmoid(weights).
          - RP: vectorized batched Gibbs sampling across stimuli sharing (A, theta).
          - Pairwise: per-stimulus Gibbs sampling via PairwiseMEModel.

        Returns:
            torch.Tensor: Symmetric (|S|, |S|) matrix of D_JS values in [0, 1] bits.
        """
        if not torch.isfinite(self.log_Z).all():
            raise RuntimeError("Partition functions log_Z must be computed before compute_encoding_djs_matrix.")

        S = self.n_stimuli
        N = self.n_neurons
        K = int(n_samples_per_stim)
        ln2 = float(np.log(2.0))
        kl_to_m = torch.zeros((S, S), dtype=torch.float64, device=self.device)

        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))

        if self.model_type == "independent":
            probs = torch.sigmoid(self.weights)  # (S, N)
            for i in range(S):
                p_i = probs[i].unsqueeze(0).expand(K, N)
                samples_i = torch.bernoulli(p_i, generator=gen)
                log_p = self.forward(samples_i, stim_idx=None).to(torch.float64)  # (K, S)
                delta = log_p - log_p[:, i : i + 1]
                kl_to_m[i] = (1.0 - torch.nn.functional.softplus(delta) / ln2).mean(dim=0)
            if verbose:
                print(f"[Independent] Computed {S}x{S} encoding D_JS matrix (K={K} exact MC samples/stim).")

        elif self.model_type == "rp":
            # Precompute connected projection indices per neuron (shared across all S stimuli)
            conn_mask = self.A != 0
            connected_projs = [
                torch.nonzero(conn_mask[:, j], as_tuple=False).squeeze(1).to(self.device)
                for j in range(N)
            ]
            eff_chains = min(int(n_chains), K)
            n_draws = (K + eff_chains - 1) // eff_chains
            batch_s = max(1, min(int(stim_batch_size), S))

            def _batched_rp_gibbs_sweep(states_b, z_pre_b, weights_b, n_sw):
                # states_b: (B_s, C, N), z_pre_b: (B_s, C, M), weights_b: (B_s, M)
                for _ in range(n_sw):
                    perm = torch.randperm(N, generator=gen, device=self.device).tolist()
                    for j in perm:
                        idx = connected_projs[j]
                        if idx.numel() == 0:
                            half = torch.full(
                                states_b.shape[:2], 0.5, dtype=states_b.dtype, device=self.device
                            )
                            states_b[:, :, j] = torch.bernoulli(half, generator=gen)
                            continue
                        a_j = self.A[idx, j]  # (d,)
                        u_j = z_pre_b[:, :, idx]  # (B_s, C, d)
                        x_old = states_b[:, :, j : j + 1]  # (B_s, C, 1)
                        u_0 = u_j - a_j * x_old
                        u_1 = u_0 + a_j
                        delta_h = (u_1 > 0).to(z_pre_b.dtype) - (u_0 > 0).to(z_pre_b.dtype)
                        w_j = weights_b[:, idx]  # (B_s, d)
                        delta_E = (delta_h * w_j.unsqueeze(1)).sum(dim=-1)  # (B_s, C)
                        new_x = torch.bernoulli(torch.sigmoid(-delta_E), generator=gen).to(states_b.dtype)
                        states_b[:, :, j] = new_x
                        z_pre_b[:, :, idx] = u_0 + a_j * new_x.unsqueeze(-1)
                return states_b, z_pre_b

            for s_start in range(0, S, batch_s):
                s_end = min(s_start + batch_s, S)
                B_s = s_end - s_start
                weights_b = self.weights[s_start:s_end]  # (B_s, M)

                states_b = torch.randint(
                    0, 2, (B_s, eff_chains, N), generator=gen, dtype=self.weights.dtype, device=self.device
                )
                z_pre_b = torch.matmul(states_b, self.A.t()) - self.theta

                states_b, z_pre_b = _batched_rp_gibbs_sweep(
                    states_b, z_pre_b, weights_b, burnin_sweeps
                )

                collected = [states_b.clone()]
                for _ in range(1, n_draws):
                    states_b, z_pre_b = _batched_rp_gibbs_sweep(
                        states_b, z_pre_b, weights_b, separation_sweeps
                    )
                    collected.append(states_b.clone())

                # Shape: (B_s, n_draws * eff_chains, N) -> slice first K samples
                samples_b = torch.cat(collected, dim=1)[:, :K, :]
                for local_i in range(B_s):
                    i = s_start + local_i
                    log_p = self.forward(samples_b[local_i], stim_idx=None).to(torch.float64)
                    delta = log_p - log_p[:, i : i + 1]
                    kl_to_m[i] = (1.0 - torch.nn.functional.softplus(delta) / ln2).mean(dim=0)

                if verbose:
                    print(f"[RP] Encoding D_JS progress: {s_end}/{S} stimuli done.")

        elif self.model_type == "pairwise":
            for i in range(S):
                tmp_model = self._build_stimulus_model(stim_idx=i)
                samples_i = tmp_model.sample_gibbs(
                    n_samples=K,
                    n_chains=min(int(n_chains), K),
                    burnin_sweeps=burnin_sweeps,
                    separation_sweeps=separation_sweeps,
                )
                log_p = self.forward(samples_i[:K], stim_idx=None).to(torch.float64)
                delta = log_p - log_p[:, i : i + 1]
                kl_to_m[i] = (1.0 - torch.nn.functional.softplus(delta) / ln2).mean(dim=0)
                if verbose and ((i + 1) % 50 == 0 or (i + 1) == S):
                    print(f"[Pairwise] Encoding D_JS progress: {i + 1}/{S} stimuli done.")
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type!r}")

        D_js = 0.5 * (kl_to_m + kl_to_m.T)
        D_js = torch.clamp(D_js, min=0.0, max=1.0)
        D_js.fill_diagonal_(0.0)
        return D_js.to(torch.float32)

    def cluster_responses(
        self,
        distance_matrix: Optional[Union[torch.Tensor, np.ndarray]] = None,
        r_patterns: Optional[torch.Tensor] = None,
        n_clusters: Optional[int] = None,
        distance_threshold: float = 0.5,
        linkage_method: str = "average",
        sort_by_size: bool = True,
        linkage_matrix: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """
        Cluster neural population responses by semantic similarity (D_JS) using
        Hierarchical Agglomerative Clustering, following Ganmor, Segev & Schneidman (2015)
        and its MATLAB implementation (`linkage` + `cluster` with average linkage).

        Provide EITHER:
            - `distance_matrix`: precomputed (B, B) symmetric D_JS matrix, OR
            - `r_patterns`: (B, N) binary response patterns (D_JS will be computed automatically).

        Args:
            distance_matrix: Optional precomputed (B, B) semantic distance matrix D_JS.
            r_patterns: Optional (B, N) response tensor used to compute D_JS if `distance_matrix` is None.
            n_clusters: If set, cut the dendrogram to produce exactly `n_clusters` clusters
                        (MATLAB equivalent: `cluster(Z, 'maxclust', n_clusters)`).
            distance_threshold: Distance cutoff in bits (used only when `n_clusters is None`;
                                MATLAB equivalent: `cluster(Z, 'cutoff', t, 'criterion', 'distance')`).
            linkage_method: Linkage criterion for hierarchical clustering (default `"average"` = UPGMA,
                            matching the 2015 paper where inter-cluster distance is the mean D_JS).
            sort_by_size: If True, order clusters from largest to smallest along the diagonal
                          (matching Figure 3B of Ganmor et al., 2015), while preserving dendrogram
                          leaf order within each cluster.

        Returns:
            dict with keys:
                - `"labels"`: (B,) int array of 0-based cluster IDs (ordered to match blocks).
                - `"order"`: (B,) int array permutation that reorders D into block-diagonal form.
                - `"linkage_matrix"`: (B - 1, 4) SciPy linkage tree Z (for `dendrogram`).
                - `"distance_matrix"`: (B, B) original float64 distance matrix.
                - `"sorted_distance_matrix"`: (B, B) reordered distance matrix `D[order][:, order]`.
                - `"cluster_sizes"`: (K,) int array of cluster sizes in display order.
                - `"n_clusters"`: int number of clusters K.
        """
        # 1. Obtain the (B, B) semantic distance matrix D_JS (either passed in or computed from r_patterns)
        if distance_matrix is None:
            if r_patterns is None:
                raise ValueError("Provide either `distance_matrix` or `r_patterns`.")
            distance_matrix = self.compute_semantic_distance_matrix(r_patterns)

        # Convert D to a clean, symmetric float64 NumPy matrix with exact zeros on the diagonal
        if isinstance(distance_matrix, torch.Tensor):
            D_np = distance_matrix.detach().cpu().numpy().astype(np.float64)
        else:
            D_np = np.asarray(distance_matrix, dtype=np.float64)

        if D_np.ndim != 2 or D_np.shape[0] != D_np.shape[1]:
            raise ValueError(f"distance_matrix must be square (B, B), got shape {D_np.shape}")

        B = D_np.shape[0]
        if B < 2:
            raise ValueError(f"Need at least 2 patterns to cluster, got B={B}")

        # Enforce exact symmetry, non-negativity, and zero diagonal (required by SciPy's `squareform`).
        # Note: we only lower-bound at 0.0 (no upper clip at 1.0) so this works for ANY distance
        # matrix D — including D_JS in [0, 1], Hamming distance in [0, N], etc.
        D_np = 0.5 * (D_np + D_np.T)
        D_np = np.maximum(D_np, 0.0)
        np.fill_diagonal(D_np, 0.0)

        # 2-3. Build (or reuse) the hierarchical agglomerative clustering tree Z (UPGMA / average linkage)
        #      The linkage tree Z stores EVERY merge from B clusters down to 1 cluster.
        #      If `linkage_matrix` is passed from a previous call, we skip the expensive O(B^2 log B)
        #      linkage step and immediately cut Z at the new `n_clusters` / `distance_threshold`!
        if linkage_matrix is not None:
            Z = np.asarray(linkage_matrix, dtype=np.float64)
        else:
            # Convert full (B, B) matrix to condensed 1D upper-triangle vector of length B*(B-1)/2
            # (MATLAB equivalent: `Y = squareform(D)`)
            condensed_dist = squareform(D_np, checks=False)

            # Build the hierarchical agglomerative clustering tree Z
            # At each merge step, the two closest clusters are merged, where distance between
            # clusters C_m and C_l is the mean pairwise D_JS across all members.
            # (MATLAB equivalent: `Z = linkage(Y, 'average')`)
            Z = linkage(condensed_dist, method=linkage_method)

        # 4. Cut the tree into discrete clusters
        #    - `criterion='maxclust'` -> fixed number of clusters K
        #    - `criterion='distance'` -> merge everything below `distance_threshold` bits
        #    (MATLAB equivalent: `T = cluster(Z, ...)`). SciPy returns 1-based IDs.
        if n_clusters is not None:
            raw_labels = fcluster(Z, t=n_clusters, criterion="maxclust")
        else:
            raw_labels = fcluster(Z, t=distance_threshold, criterion="distance")

        # 5. Extract the dendrogram leaf ordering (places similar patterns adjacent to each other)
        leaf_order = leaves_list(Z)

        # 6. Group pattern indices by cluster while preserving dendrogram leaf order inside each cluster
        unique_ids = np.unique(raw_labels)
        clusters = []
        for cid in unique_ids:
            # Keep members in the exact order they appear in the dendrogram leaves
            members = leaf_order[raw_labels[leaf_order] == cid]
            clusters.append(members)

        # Sort clusters from largest to smallest (as in Figure 3B of Ganmor et al., 2015)
        if sort_by_size:
            clusters.sort(key=len, reverse=True)

        # Build the final permutation `order` and clean 0-based `labels` aligned with display order
        order = np.concatenate(clusters)
        labels = np.empty(B, dtype=np.int64)
        cluster_sizes = np.array([len(c) for c in clusters], dtype=np.int64)
        for new_cid, members in enumerate(clusters):
            labels[members] = new_cid

        # Reorder both rows and columns of D using `order` to reveal block-diagonal clusters
        D_sorted = D_np[np.ix_(order, order)]

        return {
            "labels": labels,
            "order": order,
            "linkage_matrix": Z,
            "distance_matrix": D_np,
            "sorted_distance_matrix": D_sorted,
            "cluster_sizes": cluster_sizes,
            "n_clusters": len(clusters),
        }

    def cut_clusters_at_levels(
        self,
        clustering_result: Dict[str, object],
        n_clusters_list: List[int],
        sort_by_size: bool = True,
    ) -> Dict[int, Dict[str, object]]:
        """
        Cut a previously computed hierarchical linkage tree `Z` at multiple cluster counts
        (e.g., `[10, 25, 50, 100]`) in milliseconds, WITHOUT re-running hierarchical clustering.

        Because `linkage_matrix` Z already records every merge from B clusters down to 1,
        cutting at 50 vs. 100 clusters simply slices the same tree at different heights.

        Returns:
            Dict[int, Dict[str, object]]: Mapping `{k: cluster_result_for_k}` for each `k` in `n_clusters_list`.
        """
        D_np = clustering_result["distance_matrix"]
        Z = clustering_result["linkage_matrix"]
        return {
            k: self.cluster_responses(
                distance_matrix=D_np,
                n_clusters=k,
                sort_by_size=sort_by_size,
                linkage_matrix=Z,
            )
            for k in n_clusters_list
        }

    def compute_hamming_distance_matrix(
        self,
        r_patterns: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the exact pairwise Hamming distance matrix for binary patterns r_patterns (B, N):
            H[k, l] = sum_{i=1}^N |r_{k,i} - r_{l,i}|   in [0, N].
        Works directly with `self.cluster_responses(distance_matrix=H, ...)`.
        """
        if r_patterns.ndim == 1:
            r_patterns = r_patterns.unsqueeze(0)
        r = r_patterns.to(device=self.device, dtype=torch.float32)
        # For binary {0, 1} vectors, L1 distance equals exact Hamming distance
        H = torch.cdist(r, r, p=1.0)
        H.fill_diagonal_(0.0)
        return H

    @staticmethod
    def compute_mutual_information(
        stim_labels: Union[torch.Tensor, np.ndarray],
        response_labels: Union[torch.Tensor, np.ndarray],
    ) -> float:
        """
        Compute empirical mutual information I(S; Y) in bits between discrete stimulus
        indices `stim_labels` (T,) and discrete response/cluster IDs `response_labels` (T,):
            I(S; Y) = sum_{s, y} P(s, y) * log2( P(s, y) / (P(s) * P(y)) )
        """
        s_np = (
            stim_labels.detach().cpu().numpy().astype(np.int64)
            if isinstance(stim_labels, torch.Tensor)
            else np.asarray(stim_labels, dtype=np.int64)
        )
        y_np = (
            response_labels.detach().cpu().numpy().astype(np.int64)
            if isinstance(response_labels, torch.Tensor)
            else np.asarray(response_labels, dtype=np.int64)
        )
        if s_np.shape != y_np.shape or s_np.ndim != 1:
            raise ValueError(
                f"stim_labels and response_labels must be 1D arrays of equal length, "
                f"got {s_np.shape} and {y_np.shape}"
            )

        # Remap arbitrary integer IDs to contiguous 0..n_s-1 and 0..n_y-1
        _, s_idx = np.unique(s_np, return_inverse=True)
        _, y_idx = np.unique(y_np, return_inverse=True)
        n_s = int(s_idx.max()) + 1
        n_y = int(y_idx.max()) + 1

        # Build joint probability matrix P(s, y)
        joint = np.zeros((n_s, n_y), dtype=np.float64)
        np.add.at(joint, (s_idx, y_idx), 1.0)
        joint /= float(len(s_np))

        p_s = joint.sum(axis=1, keepdims=True)
        p_y = joint.sum(axis=0, keepdims=True)
        denom = p_s * p_y

        mask = (joint > 0) & (denom > 0)
        mi_bits = float(np.sum(joint[mask] * np.log2(joint[mask] / denom[mask])))
        return max(0.0, mi_bits)

    @staticmethod
    def _save_plot_if_requested(
        fig,
        save_path: Optional[str],
        output_dir: Optional[str],
        default_filename: str,
    ) -> Optional[str]:
        """Save figure to `save_path` (or auto-named inside `output_dir` if `output_dir` is set)."""
        if save_path is None and output_dir is None:
            return None
        target = save_path if save_path is not None else default_filename
        if output_dir is not None and not os.path.dirname(target):
            target = os.path.join(output_dir, target)
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(target, dpi=200, bbox_inches="tight")
        return target

    def plot_semantic_similarity_matrix(
        self,
        clustering_result: Optional[Dict[str, object]] = None,
        distance_matrix: Optional[Union[torch.Tensor, np.ndarray]] = None,
        r_patterns: Optional[torch.Tensor] = None,
        n_clusters: Optional[int] = None,
        distance_threshold: float = 0.5,
        linkage_method: str = "average",
        include_rate_and_hamming: bool = True,
        include_hamming_own_order: bool = False,
        cmap: str = "Purples_r",
        title: Optional[str] = None,
        figsize: Optional[Tuple[float, float]] = None,
        save_path: Optional[str] = None,
        output_dir: Optional[str] = str(EGRON_SIM_PLOTS_DIR),
        show: bool = True,
    ):
        """
        Plot the clustered semantic similarity matrix (D_JS in bits), matching Figure 3
        of Ganmor, Segev & Schneidman (2015):
            - When `include_rate_and_hamming=True` and `r_patterns` is provided, shows all 3 panels:
                (A) Population rate similarity: D_JS ordered by total population spike count K(r).
                (B) Semantic similarity (d):    D_JS ordered by semantic hierarchical clusters.
                (C) Hamming similarity:         Hamming distance ordered by the SAME semantic clusters
                    (visual synonym test: sharp dark blocks in B + washed-out blocks in C = real synonyms!).
            - Otherwise, plots only panel (B) (with optional bottom raster if `r_patterns` is provided).

        Returns:
            Tuple[plt.Figure, Dict[str, object]]: `(fig, clustering_result)`.
        """
        # Run semantic clustering if a precomputed result wasn't supplied
        if clustering_result is None:
            clustering_result = self.cluster_responses(
                distance_matrix=distance_matrix,
                r_patterns=r_patterns,
                n_clusters=n_clusters,
                distance_threshold=distance_threshold,
                linkage_method=linkage_method,
            )

        D_np = clustering_result["distance_matrix"]
        D_sorted = clustering_result["sorted_distance_matrix"]
        order = clustering_result["order"]
        cluster_sizes = clustering_result["cluster_sizes"]
        K = clustering_result["n_clusters"]
        B = D_sorted.shape[0]

        has_raster = r_patterns is not None
        show_three_panels = include_rate_and_hamming and has_raster

        if has_raster:
            R_np = (
                r_patterns.detach().cpu().numpy()
                if isinstance(r_patterns, torch.Tensor)
                else np.asarray(r_patterns)
            )
            N = R_np.shape[1]

        if show_three_panels:
            # --- Prepare Panel A (Population Rate Order) and Panel C (Hamming under Semantic Order) ---
            spike_counts = R_np.sum(axis=1)
            # Break ties in spike count randomly (fixed seed) so Panel A never leaks input row order
            tie_perm = np.random.default_rng(0).permutation(B)
            rate_order = tie_perm[np.argsort(spike_counts[tie_perm], kind="stable")]
            D_rate_sorted = D_np[np.ix_(rate_order, rate_order)]
            rate_counts_sorted = spike_counts[rate_order]
            rate_boundaries = np.where(np.diff(rate_counts_sorted) > 0)[0] + 1

            # Compute Hamming distance matrix and apply the EXACT SAME semantic `order` from Panel B
            H_np = self.compute_hamming_distance_matrix(
                torch.as_tensor(R_np, dtype=torch.float32, device=self.device)
            ).detach().cpu().numpy()
            H_sem_sorted = H_np[np.ix_(order, order)]
            sem_boundaries = np.cumsum(cluster_sizes)[:-1]

            panel_specs = [
                (
                    "A. Population rate similarity",
                    D_rate_sorted,
                    rate_order,
                    rate_boundaries,
                    0.0,
                    1.0,
                    r"$D_{JS}$ (bits)",
                    [0.0, 0.5, 1.0],
                ),
                (
                    f"B. Semantic similarity (d) ({K} clusters)",
                    D_sorted,
                    order,
                    sem_boundaries,
                    0.0,
                    1.0,
                    r"$D_{JS}$ (bits)",
                    [0.0, 0.5, 1.0],
                ),
                (
                    "C. Hamming similarity (semantic order)",
                    H_sem_sorted,
                    order,
                    sem_boundaries,
                    0.0,
                    float(N),
                    "Hamming distance",
                    [0.0, float(N) / 2.0, float(N)],
                ),
            ]

            if include_hamming_own_order:
                ham_res = self.cluster_responses(
                    distance_matrix=H_np, n_clusters=K, linkage_method=linkage_method
                )
                ham_boundaries = np.cumsum(ham_res["cluster_sizes"])[:-1]
                panel_specs.append(
                    (
                        f"D. Hamming similarity (Hamming order, {K} cl.)",
                        ham_res["sorted_distance_matrix"],
                        ham_res["order"],
                        ham_boundaries,
                        0.0,
                        float(N),
                        "Hamming distance",
                        [0.0, float(N) / 2.0, float(N)],
                    )
                )

            n_cols = len(panel_specs)
            if figsize is None:
                figsize = (5.5 * n_cols, 6.8)

            fig, axes = plt.subplots(
                2, n_cols,
                figsize=figsize,
                gridspec_kw={"height_ratios": [4.0, 1.15], "hspace": 0.14, "wspace": 0.28},
            )

            for col, (p_title, mat, p_order, bounds, vmin, vmax, cbar_lbl, cbar_ticks) in enumerate(panel_specs):
                ax_m = axes[0, col]
                ax_r = axes[1, col]

                im = ax_m.imshow(
                    mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest"
                )
                ax_m.set_title(p_title, fontsize=11)
                if col == 0:
                    ax_m.set_ylabel("Response ID")
                cbar = fig.colorbar(im, ax=ax_m, fraction=0.046, pad=0.04)
                cbar.set_label(cbar_lbl)
                cbar.set_ticks(cbar_ticks)

                ax_r.imshow(
                    R_np[p_order].T,
                    cmap="gray_r",
                    vmin=0.0,
                    vmax=1.0,
                    aspect="auto",
                    interpolation="nearest",
                )
                if col == 0:
                    ax_r.set_ylabel("Cell ID")
                ax_r.set_xlabel("Response ID")
                for b in bounds:
                    ax_r.axvline(x=b - 0.5, color="royalblue", linewidth=0.5, alpha=0.55)

            if title is not None:
                fig.suptitle(title, fontsize=13, y=0.98)
        else:
            if figsize is None:
                figsize = (6.5, 7.8) if has_raster else (6.5, 5.8)

            if has_raster:
                fig, (ax_mat, ax_rast) = plt.subplots(
                    2, 1,
                    figsize=figsize,
                    gridspec_kw={"height_ratios": [4.0, 1.1], "hspace": 0.12},
                    sharex=True,
                )
            else:
                fig, ax_mat = plt.subplots(1, 1, figsize=figsize)
                ax_rast = None

            im = ax_mat.imshow(
                D_sorted,
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                aspect="equal",
                interpolation="nearest",
            )
            ax_mat.set_ylabel("Response ID")
            if not has_raster:
                ax_mat.set_xlabel("Response ID")

            default_title = f"Semantic similarity (d) — {self.model_type.upper()} ({K} clusters, B={B})"
            ax_mat.set_title(title if title is not None else default_title)

            cbar = fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
            cbar.set_label(r"$D_{JS}$ (bits)")
            cbar.set_ticks([0.0, 0.5, 1.0])

            if has_raster:
                ax_rast.imshow(
                    R_np[order].T,
                    cmap="gray_r",
                    vmin=0.0,
                    vmax=1.0,
                    aspect="auto",
                    interpolation="nearest",
                )
                ax_rast.set_ylabel("Cell ID")
                ax_rast.set_xlabel("Response ID")

                boundaries = np.cumsum(cluster_sizes)[:-1]
                for b in boundaries:
                    ax_rast.axvline(x=b - 0.5, color="royalblue", linewidth=0.6, alpha=0.6)

        self._save_plot_if_requested(
            fig,
            save_path=save_path,
            output_dir=output_dir,
            default_filename=f"egron_{self.model_type}_N{self.n_neurons}_S{self.n_stimuli}_semantic_similarity_K{K}_B{B}.png",
        )
        if show:
            plt.show()

        return fig, clustering_result

    @torch.no_grad()
    def plot_mutual_information_comparison(
        self,
        r_patterns: torch.Tensor,
        stim_labels: Union[torch.Tensor, np.ndarray],
        n_clusters_list: List[int],
        linkage_method: str = "average",
        normalize: bool = False,
        posterior_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        djs_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        max_trials: Optional[int] = 8000,
        title: Optional[str] = None,
        figsize: Tuple[float, float] = (7.5, 5.0),
        save_path: Optional[str] = None,
        output_dir: Optional[str] = str(EGRON_SIM_PLOTS_DIR),
        show: bool = True,
    ):
        """
        Compare Retained Mutual Information I(s; C_k(r)) against raw I(s; r) across
        different cluster counts `k` for BOTH Semantic (D_JS) clustering and Hamming
        distance clustering (following Figure 5 of Ganmor, Segev & Schneidman, 2015).

        Each hierarchical linkage tree (Z_js and Z_ham) is built ONLY ONCE on the unique
        observed response patterns, then sliced across all `k` in `n_clusters_list`.

        Args:
            r_patterns: (T, N) binary neural responses (e.g., all repeats of test stimuli).
            stim_labels: (T,) integer stimulus index for each row of `r_patterns`.
            n_clusters_list: List of cluster counts k to evaluate (e.g. `[2, 5, 10, 20, 50, 100]`).
            linkage_method: Linkage criterion (default `"average"`).
            normalize: If True, plot fraction of information retained `I(s; C_k(r)) / I(s; r)`
                       instead of raw bits.
            title: Optional plot title.
            figsize: Figure size `(width, height)`.
            save_path: Optional file path to save the figure.
            show: If True, calls `plt.show()`.

        Returns:
            Tuple[plt.Figure, Dict[str, object]]: `(fig, metrics_dict)` containing `I_raw`,
            `k_values`, `I_semantic`, `I_hamming`, and the two base clustering trees.
        """
        r_tensor = (
            r_patterns.to(device=self.device, dtype=torch.float32)
            if isinstance(r_patterns, torch.Tensor)
            else torch.as_tensor(r_patterns, dtype=torch.float32, device=self.device)
        )
        s_np = (
            stim_labels.detach().cpu().numpy().astype(np.int64)
            if isinstance(stim_labels, torch.Tensor)
            else np.asarray(stim_labels, dtype=np.int64)
        )

        # Unbiased uniform random subsampling of trials if T > max_trials, keeping U <= max_trials
        # so SciPy's O(U^2) float64 linkage stays well within Colab's 12.7 GB system RAM.
        if max_trials is not None and r_tensor.shape[0] > max_trials:
            perm = torch.randperm(r_tensor.shape[0], device=self.device)[:max_trials]
            r_tensor = r_tensor[perm]
            s_np = s_np[perm.detach().cpu().numpy()]

        # Deduplicate patterns so posterior & clustering run on the U unique words
        unique_r, inv_idx, counts = torch.unique(
            r_tensor, dim=0, return_inverse=True, return_counts=True
        )
        inv_idx_np = inv_idx.detach().cpu().numpy()
        U = unique_r.shape[0]
        if U < 2:
            raise ValueError(f"Need at least 2 unique response patterns, got U={U}")

        # 1. Compute posterior P(s | r) on unique patterns ONCE (from posterior_fn or Egron itself),
        #    giving BOTH unbiased I_raw = H(s) - E_r[H(P(s | r))] AND D_JS without 1-sample bias.
        if djs_fn is not None and posterior_fn is None:
            # Fallback if only a custom D_JS function was passed
            mi_raw = self.compute_mutual_information(s_np, inv_idx_np)
            D_js = djs_fn(unique_r)
        else:
            P_unique = (
                posterior_fn(unique_r)
                if posterior_fn is not None
                else self.compute_posterior_s_given_r(unique_r)
            )
            _, s_counts = np.unique(s_np, return_counts=True)
            p_s = s_counts / s_counts.sum()
            H_s = float(-np.sum(p_s * np.log2(p_s)))
            H_P_unique = -torch.sum(P_unique * torch.log2(P_unique + 1e-10), dim=1)
            weights = counts.to(dtype=H_P_unique.dtype) / counts.sum()
            mean_H_cond = float(torch.sum(weights * H_P_unique).item())
            mi_raw = max(0.0, H_s - mean_H_cond)

            D_js = (
                djs_fn(unique_r)
                if djs_fn is not None
                else self.jensen_shannon_distance_matrix(P_unique)
            )
        valid_k = sorted({min(int(k), U) for k in n_clusters_list if int(k) >= 1})
        base_js = self.cluster_responses(
            distance_matrix=D_js, n_clusters=valid_k[-1], linkage_method=linkage_method
        )
        del D_js

        D_ham = self.compute_hamming_distance_matrix(unique_r)
        base_ham = self.cluster_responses(
            distance_matrix=D_ham, n_clusters=valid_k[-1], linkage_method=linkage_method
        )
        del D_ham

        # 3. Slice both trees across all requested cluster counts in milliseconds.
        #    When P_unique is available, compute I(s; C_k(r)) = H(s) - sum_c P(c) H(P(s|c))
        #    from the cluster-averaged posterior P(s|c) — zero finite-sample bias and
        #    guaranteed <= I_raw (100%) by concavity of entropy.
        cuts_js = self.cut_clusters_at_levels(base_js, valid_k)
        cuts_ham = self.cut_clusters_at_levels(base_ham, valid_k)

        mi_sem = []
        mi_ham = []
        if djs_fn is not None and posterior_fn is None:
            for k in valid_k:
                trial_labels_js = cuts_js[k]["labels"][inv_idx_np]
                trial_labels_ham = cuts_ham[k]["labels"][inv_idx_np]
                mi_sem.append(self.compute_mutual_information(s_np, trial_labels_js))
                mi_ham.append(self.compute_mutual_information(s_np, trial_labels_ham))
        else:
            P_u_np = P_unique.detach().cpu().numpy().astype(np.float64)
            counts_np = counts.detach().cpu().numpy().astype(np.float64)
            total_trials = float(counts_np.sum())
            weighted_P_u = P_u_np * counts_np[:, None]  # (U, |S|)

            def _cluster_mi_from_posterior(cluster_labels_u: np.ndarray) -> float:
                k_actual = int(cluster_labels_u.max()) + 1
                cluster_mass = np.bincount(cluster_labels_u, weights=counts_np, minlength=k_actual)
                sum_P = np.zeros((k_actual, P_u_np.shape[1]), dtype=np.float64)
                np.add.at(sum_P, cluster_labels_u, weighted_P_u)
                valid_c = cluster_mass > 0
                P_c = sum_P[valid_c] / cluster_mass[valid_c, None]
                H_c = -np.sum(P_c * np.log2(P_c + 1e-12), axis=1)
                mean_H_c = float(np.sum((cluster_mass[valid_c] / total_trials) * H_c))
                return max(0.0, H_s - mean_H_c)

            for k in valid_k:
                mi_sem.append(_cluster_mi_from_posterior(cuts_js[k]["labels"]))
                mi_ham.append(_cluster_mi_from_posterior(cuts_ham[k]["labels"]))
            del P_unique

        mi_sem_arr = np.asarray(mi_sem, dtype=np.float64)
        mi_ham_arr = np.asarray(mi_ham, dtype=np.float64)

        # 4. Plot I(s; C_k(r)) vs. number of clusters k
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        if normalize and mi_raw > 0:
            y_sem = mi_sem_arr / mi_raw
            y_ham = mi_ham_arr / mi_raw
            y_ref = 1.0
            ylabel = r"Fraction of Information Retained  $I(s; C_k(r)) / I(s; r)$"
        else:
            y_sem = mi_sem_arr
            y_ham = mi_ham_arr
            y_ref = mi_raw
            ylabel = r"Mutual Information  $I(s; C_k(r))$  (bits)"

        ax.plot(valid_k, y_sem, marker="o", linewidth=2.0, color="purple", label=r"Semantic ($D_{JS}$) clusters")
        ax.plot(valid_k, y_ham, marker="s", linewidth=2.0, color="teal", linestyle="--", label="Hamming clusters")
        ax.axhline(y_ref, color="black", linestyle=":", linewidth=1.5, label=rf"Raw responses $I(s; r) = {mi_raw:.3f}$ bits")

        ax.set_xlabel("Number of Clusters (k)")
        ax.set_ylabel(ylabel)
        ax.set_title(
            title
            if title is not None
            else f"Retained Mutual Information — {self.model_type.upper()} (U={U} unique patterns)"
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()

        self._save_plot_if_requested(
            fig,
            save_path=save_path,
            output_dir=output_dir,
            default_filename=f"egron_{self.model_type}_N{self.n_neurons}_S{self.n_stimuli}_mutual_info_U{U}.png",
        )
        if show:
            plt.show()

        metrics = {
            "I_raw": mi_raw,
            "k_values": valid_k,
            "I_semantic": mi_sem_arr,
            "I_hamming": mi_ham_arr,
            "frac_semantic": mi_sem_arr / mi_raw if mi_raw > 0 else np.zeros_like(mi_sem_arr),
            "frac_hamming": mi_ham_arr / mi_raw if mi_raw > 0 else np.zeros_like(mi_ham_arr),
            "unique_patterns": unique_r,
            "base_semantic_clustering": base_js,
            "base_hamming_clustering": base_ham,
        }
        return fig, metrics

    @torch.no_grad()
    def evaluate_cluster_stimulus_preservation(
        self,
        r_test: torch.Tensor,
        s_test_values: Union[torch.Tensor, np.ndarray],
        n_clusters: int = 100,
        cluster_sample_size: int = 8000,
        assign_all: bool = True,
        min_cluster_size: int = 20,
        linkage_method: str = "average",
        chunk_size: int = 2048,
        seed: int = 42,
        title_prefix: Optional[str] = None,
        output_dir: Optional[str] = str(EGRON_SIM_PLOTS_DIR),
        save_prefix: Optional[str] = None,
        show: bool = True,
    ) -> Dict[str, object]:
        """
        Validate whether Egron's semantic clusters preserve the underlying continuous
        stimulus values both WITHIN clusters and BETWEEN clusters.

        Uses a build-then-assign strategy (when `assign_all=True` and `T > cluster_sample_size`):
            1. Uniformly subsamples `cluster_sample_size` (default 8,000) responses from `r_test`
               and runs hierarchical clustering (`n_clusters=100`) for both Semantic (D_JS)
               and Hamming distance (keeping SciPy's O(B^2) linkage safely within RAM).
            2. Computes the cluster centroids (mean posterior P(s|C_c) for Semantic, mean
               binary word r_bar_c for Hamming) and assigns ALL `T` (e.g. 50,000) test
               responses to their nearest centroid in low-memory chunks.
            3. Produces 3 diagnostic figures:
               - Plot 1 (2 subplots): Within-cluster stimulus spread (sorted mean +/- SD band
                 and distribution of within-cluster SDs vs. Hamming & overall SD, with R^2).
               - Plot 2 (2 histograms): Lowest-variance vs. highest-variance Semantic cluster
                 (among clusters with >= `min_cluster_size` assigned responses).
               - Plot 3 (Between-cluster geometry): Inter-cluster semantic distance
                 D_sem(C_m, C_l) vs. mean stimulus distance |s_bar_m - s_bar_l| across all
                 cluster pairs, with binned mean +/- SD curve and Spearman/Pearson correlations.
        """
        r_all = (
            r_test.to(device=self.device, dtype=torch.float32)
            if isinstance(r_test, torch.Tensor)
            else torch.as_tensor(r_test, dtype=torch.float32, device=self.device)
        )
        s_all_np = (
            s_test_values.detach().cpu().numpy().astype(np.float64)
            if isinstance(s_test_values, torch.Tensor)
            else np.asarray(s_test_values, dtype=np.float64)
        )
        T = r_all.shape[0]
        if s_all_np.shape[0] != T:
            raise ValueError(
                f"s_test_values length ({s_all_np.shape[0]}) must match r_test rows ({T})"
            )

        # --- 1. Uniformly subsample B patterns for O(B^2) hierarchical clustering ---
        B = min(T, int(cluster_sample_size))
        if B < T:
            cpu_gen = torch.Generator(device="cpu").manual_seed(int(seed))
            sub_idx = torch.randperm(T, generator=cpu_gen)[:B]
            r_sub = r_all[sub_idx.to(self.device)]
            s_sub_np = s_all_np[sub_idx.numpy()]
        else:
            r_sub = r_all
            s_sub_np = s_all_np

        k_req = min(int(n_clusters), B)

        # Semantic (D_JS) hierarchical clustering on B samples
        P_sub = self.compute_posterior_s_given_r(r_sub)  # (B, |S|)
        D_js_sub = self.jensen_shannon_distance_matrix(P_sub)  # (B, B)
        res_sem_sub = self.cluster_responses(
            distance_matrix=D_js_sub, n_clusters=k_req, linkage_method=linkage_method
        )
        labels_sem_sub = res_sem_sub["labels"]  # 0-indexed in [0, k_sem - 1]
        k_sem = int(labels_sem_sub.max()) + 1

        # Exact average-linkage inter-cluster semantic distance D_sem(C_m, C_l) on the B-sample tree
        D_js_np = D_js_sub.detach().cpu().numpy().astype(np.float64)
        G = np.zeros((k_sem, B), dtype=np.float64)
        G[labels_sem_sub, np.arange(B)] = 1.0
        sub_counts = G.sum(axis=1, keepdims=True)
        G_norm = np.divide(G, sub_counts, out=np.zeros_like(G), where=sub_counts > 0)
        D_inter_sem = G_norm @ D_js_np @ G_norm.T  # (k_sem, k_sem), values in [0, 1]
        del D_js_sub, D_js_np, G, G_norm

        # Hamming hierarchical clustering on the same B samples
        D_ham_sub = self.compute_hamming_distance_matrix(r_sub)
        res_ham_sub = self.cluster_responses(
            distance_matrix=D_ham_sub, n_clusters=k_req, linkage_method=linkage_method
        )
        labels_ham_sub = res_ham_sub["labels"]
        k_ham = int(labels_ham_sub.max()) + 1
        del D_ham_sub

        # --- 2. Build-then-assign: assign all T patterns to the K learned cluster centroids ---
        eps = 1e-10
        if assign_all and T > B:
            # Semantic centroids: mean posterior P(s | C_c) of shape (k_sem, |S|)
            labels_sem_t = torch.as_tensor(labels_sem_sub, dtype=torch.long, device=self.device)
            centroids_sem = torch.zeros(
                (k_sem, self.n_stimuli), dtype=torch.float32, device=self.device
            )
            counts_sem_t = torch.bincount(labels_sem_t, minlength=k_sem).to(
                dtype=torch.float32, device=self.device
            ).clamp_min(1.0)
            centroids_sem.index_add_(0, labels_sem_t, P_sub)
            centroids_sem = centroids_sem / counts_sem_t.unsqueeze(1)
            centroids_sem = centroids_sem / centroids_sem.sum(dim=1, keepdim=True).clamp_min(eps)
            H_Q = -torch.sum(centroids_sem * torch.log2(centroids_sem + eps), dim=1)  # (k_sem,)

            # Hamming centroids: mean binary pattern r_bar_c of shape (k_ham, N)
            labels_ham_t = torch.as_tensor(labels_ham_sub, dtype=torch.long, device=self.device)
            centroids_ham = torch.zeros(
                (k_ham, self.n_neurons), dtype=torch.float32, device=self.device
            )
            counts_ham_t = torch.bincount(labels_ham_t, minlength=k_ham).to(
                dtype=torch.float32, device=self.device
            ).clamp_min(1.0)
            centroids_ham.index_add_(0, labels_ham_t, r_sub)
            centroids_ham = centroids_ham / counts_ham_t.unsqueeze(1)

            sem_labels_eval = np.empty(T, dtype=np.int64)
            ham_labels_eval = np.empty(T, dtype=np.int64)

            for start in range(0, T, chunk_size):
                end = min(start + chunk_size, T)
                r_chunk = r_all[start:end]  # (C, N)

                # Nearest Semantic centroid by D_JS(P(s|r) || P(s|C_c))
                P_chunk = self.compute_posterior_s_given_r(r_chunk)  # (C, |S|)
                H_P = -torch.sum(P_chunk * torch.log2(P_chunk + eps), dim=1, keepdim=True)  # (C, 1)
                M_chunk = 0.5 * (P_chunk.unsqueeze(1) + centroids_sem.unsqueeze(0))  # (C, k_sem, |S|)
                H_M = -torch.sum(M_chunk * torch.log2(M_chunk + eps), dim=2)  # (C, k_sem)
                djs_to_c = H_M - 0.5 * (H_P + H_Q.unsqueeze(0))
                sem_labels_eval[start:end] = torch.argmin(djs_to_c, dim=1).cpu().numpy()

                # Nearest Hamming centroid by L1 distance sum_i |r_i - r_bar_{c,i}|
                dist_ham = torch.cdist(r_chunk, centroids_ham, p=1.0)  # (C, k_ham)
                ham_labels_eval[start:end] = torch.argmin(dist_ham, dim=1).cpu().numpy()

            s_eval = s_all_np
            n_eval = T
            del P_sub, centroids_sem, centroids_ham
        else:
            sem_labels_eval = labels_sem_sub
            ham_labels_eval = labels_ham_sub
            s_eval = s_sub_np
            n_eval = B
            del P_sub

        # --- 3. Within-cluster stimulus preservation statistics ---
        std_all = float(np.std(s_eval))
        var_all = float(np.var(s_eval))

        def _compute_cluster_stats(labels: np.ndarray, k_total: int) -> Dict[str, np.ndarray]:
            sizes = np.zeros(k_total, dtype=np.int64)
            means = np.full(k_total, np.nan, dtype=np.float64)
            stds = np.full(k_total, np.nan, dtype=np.float64)
            vars_ = np.full(k_total, np.nan, dtype=np.float64)
            for c in range(k_total):
                vals = s_eval[labels == c]
                sizes[c] = vals.size
                if vals.size > 0:
                    means[c] = float(np.mean(vals))
                    stds[c] = float(np.std(vals))
                    vars_[c] = float(np.var(vals))
            valid = sizes > 0
            w = sizes[valid].astype(np.float64) / float(sizes[valid].sum())
            weighted_var = float(np.sum(w * vars_[valid]))
            weighted_std = float(np.sum(w * stds[valid]))
            median_std = float(np.median(stds[valid]))
            r2 = float(1.0 - weighted_var / var_all) if var_all > 0 else 0.0
            return {
                "sizes": sizes,
                "means": means,
                "stds": stds,
                "vars": vars_,
                "valid": valid,
                "weighted_std": weighted_std,
                "median_std": median_std,
                "weighted_var": weighted_var,
                "r2": r2,
            }

        sem_stats = _compute_cluster_stats(sem_labels_eval, k_sem)
        ham_stats = _compute_cluster_stats(ham_labels_eval, k_ham)

        prefix_str = (
            title_prefix
            if title_prefix is not None
            else f"Egron ({self.model_type.upper()}, K={k_req}, B_tree={B}, N_eval={n_eval})"
        )
        file_prefix = (
            save_prefix
            if save_prefix is not None
            else f"egron_{self.model_type}_N{self.n_neurons}_S{self.n_stimuli}_K{k_req}_validation"
        )

        # --- Plot 1: Within-cluster stimulus spread (2 subplots) ---
        fig_within, (ax_band, ax_hist) = plt.subplots(1, 2, figsize=(14.0, 5.2))

        # Left: Sorted cluster mean +/- SD band for Semantic vs. Hamming
        for stats, color, alpha_fill, label_str in [
            (
                ham_stats,
                "teal",
                0.22,
                rf"Hamming clusters ($\bar{{\sigma}}={ham_stats['weighted_std']:.3f}$)",
            ),
            (
                sem_stats,
                "purple",
                0.30,
                rf"Semantic ($D_{{JS}}$) clusters ($\bar{{\sigma}}={sem_stats['weighted_std']:.3f}$)",
            ),
        ]:
            v = stats["valid"]
            m = stats["means"][v]
            sd = stats["stds"][v]
            order_m = np.argsort(m)
            m_s = m[order_m]
            sd_s = sd[order_m]
            x_rank = np.linspace(1, len(m_s), len(m_s))
            ax_band.fill_between(
                x_rank,
                np.clip(m_s - sd_s, 0.0, 1.0),
                np.clip(m_s + sd_s, 0.0, 1.0),
                color=color,
                alpha=alpha_fill,
            )
            ax_band.plot(x_rank, m_s, color=color, linewidth=1.8, label=label_str)

        ax_band.set_xlabel("Cluster Index (sorted by mean stimulus $\\bar{s}_c$)")
        ax_band.set_ylabel("Stimulus $s$ (mean $\\pm$ SD)")
        ax_band.set_ylim(-0.02, 1.02)
        ax_band.set_title("Within-Cluster Stimulus Mean $\\pm$ SD")
        ax_band.grid(True, linestyle="--", alpha=0.35)
        ax_band.legend(loc="upper left", fontsize=9)

        # Right: Distribution of within-cluster SDs vs. overall SD
        sem_sds = sem_stats["stds"][sem_stats["valid"]]
        ham_sds = ham_stats["stds"][ham_stats["valid"]]
        max_sd_plot = max(float(np.max(sem_sds)), float(np.max(ham_sds)), std_all) * 1.08
        bins_sd = np.linspace(0.0, max_sd_plot, 25)
        ax_hist.hist(
            ham_sds,
            bins=bins_sd,
            color="teal",
            alpha=0.45,
            edgecolor="teal",
            label=rf"Hamming ($R^2={ham_stats['r2']:.3f}$, weighted $\sigma={ham_stats['weighted_std']:.3f}$)",
        )
        ax_hist.hist(
            sem_sds,
            bins=bins_sd,
            color="purple",
            alpha=0.55,
            edgecolor="indigo",
            label=rf"Semantic $D_{{JS}}$ ($R^2={sem_stats['r2']:.3f}$, weighted $\sigma={sem_stats['weighted_std']:.3f}$)",
        )
        ax_hist.axvline(
            std_all,
            color="black",
            linestyle="--",
            linewidth=2.0,
            label=rf"Overall Stimulus SD $\sigma_{{all}} = {std_all:.3f}$",
        )
        ax_hist.axvline(sem_stats["weighted_std"], color="purple", linestyle=":", linewidth=1.8)
        ax_hist.axvline(ham_stats["weighted_std"], color="teal", linestyle=":", linewidth=1.8)
        ax_hist.set_xlabel("Within-Cluster Stimulus SD  $\\sigma(s \\mid C_c)$")
        ax_hist.set_ylabel("Number of Clusters")
        ax_hist.set_title("Distribution of Within-Cluster Stimulus Spread")
        ax_hist.grid(True, linestyle="--", alpha=0.35)
        ax_hist.legend(loc="upper left", fontsize=8.5)

        fig_within.suptitle(f"{prefix_str} — Within-Cluster Stimulus Preservation", fontsize=12)
        fig_within.tight_layout(rect=[0, 0, 1, 0.94])
        self._save_plot_if_requested(
            fig_within,
            save_path=f"{file_prefix}_1_within_cluster_spread.png",
            output_dir=output_dir,
            default_filename=f"{file_prefix}_1_within_cluster_spread.png",
        )
        if show:
            plt.show()

        # --- Plot 2: Best (lowest variance) vs. Worst (highest variance) Semantic cluster ---
        eligible = np.where(sem_stats["sizes"] >= int(min_cluster_size))[0]
        if eligible.size == 0:
            eligible = np.where(sem_stats["sizes"] >= 2)[0]
            print(
                f"Warning: No Semantic clusters had size >= {min_cluster_size}; "
                f"falling back to clusters with size >= 2 ({eligible.size} clusters)."
            )
        best_c = int(eligible[np.argmin(sem_stats["vars"][eligible])])
        worst_c = int(eligible[np.argmax(sem_stats["vars"][eligible])])

        fig_bw, (ax_best, ax_worst) = plt.subplots(1, 2, figsize=(12.5, 4.6))
        stim_bins = np.linspace(0.0, 1.0, 26)

        for ax_cur, cid, color, tag in [
            (ax_best, best_c, "purple", "Lowest-Variance (Tightest) Cluster"),
            (ax_worst, worst_c, "crimson", "Highest-Variance (Widest) Cluster"),
        ]:
            s_c = s_eval[sem_labels_eval == cid]
            mu_c = float(np.mean(s_c))
            sd_c = float(np.std(s_c))
            ax_cur.hist(
                s_c,
                bins=stim_bins,
                color=color,
                alpha=0.65,
                edgecolor="black",
                linewidth=0.6,
            )
            ax_cur.axvline(mu_c, color="black", linestyle="--", linewidth=1.8, label=f"Mean = {mu_c:.3f}")
            ax_cur.set_xlim(0.0, 1.0)
            ax_cur.set_xlabel("Stimulus value $s$")
            ax_cur.set_ylabel("Response count")
            ax_cur.set_title(f"{tag}\nCluster #{cid} (n={s_c.size}, $\\bar{{s}}={mu_c:.3f}$, $\\sigma={sd_c:.3f}$)")
            ax_cur.grid(True, linestyle="--", alpha=0.35)
            ax_cur.legend(fontsize=9)

        fig_bw.suptitle(
            f"{prefix_str} — Example Semantic Clusters (size $\\geq$ {min_cluster_size})",
            fontsize=12,
        )
        fig_bw.tight_layout(rect=[0, 0, 1, 0.92])
        self._save_plot_if_requested(
            fig_bw,
            save_path=f"{file_prefix}_2_best_vs_worst_clusters.png",
            output_dir=output_dir,
            default_filename=f"{file_prefix}_2_best_vs_worst_clusters.png",
        )
        if show:
            plt.show()

        # --- Plot 3: Between-cluster geometry (|s_bar_m - s_bar_l| vs. D_sem(C_m, C_l)) ---
        valid_ids = np.where(sem_stats["valid"])[0]
        m_valid = sem_stats["means"][valid_ids]
        D_inter_valid = D_inter_sem[np.ix_(valid_ids, valid_ids)]
        iu, ju = np.triu_indices(valid_ids.size, k=1)
        x_stim_dist = np.abs(m_valid[iu] - m_valid[ju])
        y_sem_dist = D_inter_valid[iu, ju]

        spearman_r = float(spearmanr(x_stim_dist, y_sem_dist).statistic) if x_stim_dist.size > 2 else float("nan")
        pearson_r = (
            float(np.corrcoef(x_stim_dist, y_sem_dist)[0, 1])
            if np.std(x_stim_dist) > 0 and np.std(y_sem_dist) > 0
            else float("nan")
        )

        # Binned mean +/- SD curve across stimulus distance bins in [0, 1]
        n_bins = 15
        bin_edges = np.linspace(0.0, max(float(np.max(x_stim_dist)), 1e-6), n_bins + 1)
        bin_centers, bin_means, bin_stds = [], [], []
        for b_idx in range(n_bins):
            if b_idx < n_bins - 1:
                mask = (x_stim_dist >= bin_edges[b_idx]) & (x_stim_dist < bin_edges[b_idx + 1])
            else:
                mask = (x_stim_dist >= bin_edges[b_idx]) & (x_stim_dist <= bin_edges[b_idx + 1])
            if np.any(mask):
                bin_centers.append(0.5 * (bin_edges[b_idx] + bin_edges[b_idx + 1]))
                bin_means.append(float(np.mean(y_sem_dist[mask])))
                bin_stds.append(float(np.std(y_sem_dist[mask])))

        fig_between, ax_bt = plt.subplots(1, 1, figsize=(7.6, 5.4))
        ax_bt.scatter(
            x_stim_dist,
            y_sem_dist,
            s=10,
            alpha=0.18,
            color="purple",
            edgecolors="none",
            label=f"Cluster pairs (n={x_stim_dist.size})",
        )
        ax_bt.errorbar(
            bin_centers,
            bin_means,
            yerr=bin_stds,
            fmt="-o",
            color="black",
            linewidth=2.0,
            markersize=4.5,
            capsize=3,
            label="Binned mean $\\pm$ SD",
        )
        ax_bt.set_xlim(-0.02, 1.02)
        ax_bt.set_ylim(-0.02, 1.05)
        ax_bt.set_xlabel(r"Mean Stimulus Distance Between Clusters  $|\bar{s}_m - \bar{s}_\ell|$")
        ax_bt.set_ylabel(r"Inter-Cluster Semantic Distance  $D_{\mathrm{sem}}(C_m, C_\ell)$  (bits)")
        ax_bt.set_title(
            f"{prefix_str} — Between-Cluster Geometry\n"
            f"Spearman $\\rho = {spearman_r:.3f}$  |  Pearson $r = {pearson_r:.3f}$"
        )
        ax_bt.grid(True, linestyle="--", alpha=0.35)
        ax_bt.legend(loc="lower right", fontsize=9)
        fig_between.tight_layout()
        self._save_plot_if_requested(
            fig_between,
            save_path=f"{file_prefix}_3_between_cluster_geometry.png",
            output_dir=output_dir,
            default_filename=f"{file_prefix}_3_between_cluster_geometry.png",
        )
        if show:
            plt.show()

        # --- Plot 4: Histogram of number of responses per cluster (Semantic vs. Hamming) ---
        sem_sizes = sem_stats["sizes"][sem_stats["valid"]]
        ham_sizes = ham_stats["sizes"][ham_stats["valid"]]
        max_size_plot = max(int(np.max(sem_sizes)), int(np.max(ham_sizes)), 1)
        size_bins_full = np.linspace(0, max_size_plot, 26)
        size_bins_zoom = np.linspace(0, 1000, 26)  # 25 bins of width 40
        mean_sem_size = float(np.mean(sem_sizes))
        median_sem_size = float(np.median(sem_sizes))
        n_sem_over = int(np.sum(sem_sizes > 1000))
        n_ham_over = int(np.sum(ham_sizes > 1000))

        fig_sizes, (ax_sz_full, ax_sz_zoom) = plt.subplots(1, 2, figsize=(13.6, 4.8))
        for ax_cur, bins_cur, title_suffix in [
            (ax_sz_full, size_bins_full, "Full Range"),
            (ax_sz_zoom, size_bins_zoom, f"Zoom 0–1000 (bin=40; >1000: Sem={n_sem_over}, Ham={n_ham_over})"),
        ]:
            ax_cur.hist(
                ham_sizes,
                bins=bins_cur,
                color="teal",
                alpha=0.45,
                edgecolor="teal",
                label=f"Hamming (mean={np.mean(ham_sizes):.1f}, median={np.median(ham_sizes):.0f})",
            )
            ax_cur.hist(
                sem_sizes,
                bins=bins_cur,
                color="purple",
                alpha=0.55,
                edgecolor="indigo",
                label=f"Semantic $D_{{JS}}$ (mean={mean_sem_size:.1f}, median={median_sem_size:.0f})",
            )
            ax_cur.axvline(
                mean_sem_size,
                color="black",
                linestyle="--",
                linewidth=1.8,
                label=f"Mean Semantic = {mean_sem_size:.1f}",
            )
            ax_cur.axvline(
                median_sem_size,
                color="purple",
                linestyle=":",
                linewidth=1.8,
                label=f"Median Semantic = {median_sem_size:.0f}",
            )
            ax_cur.set_xlabel("Number of Responses in Cluster")
            ax_cur.set_ylabel("Number of Clusters")
            ax_cur.set_title(title_suffix)
            ax_cur.grid(True, linestyle="--", alpha=0.35)
            ax_cur.legend(loc="upper right", fontsize=8)
        ax_sz_zoom.set_xlim(0, 1000)

        fig_sizes.suptitle(f"{prefix_str} — Cluster Size Distribution", fontsize=12)
        fig_sizes.tight_layout(rect=[0, 0, 1, 0.93])
        self._save_plot_if_requested(
            fig_sizes,
            save_path=f"{file_prefix}_4_cluster_size_histogram.png",
            output_dir=output_dir,
            default_filename=f"{file_prefix}_4_cluster_size_histogram.png",
        )
        if show:
            plt.show()

        print(
            f"\n[{prefix_str} — Stimulus Preservation Summary]\n"
            f"  Overall stimulus SD:               {std_all:.4f}\n"
            f"  Semantic clusters (K={int(sem_stats['valid'].sum())}):      "
            f"weighted SD={sem_stats['weighted_std']:.4f} | median SD={sem_stats['median_std']:.4f} | R^2={sem_stats['r2']:.4f}\n"
            f"  Semantic cluster sizes:            "
            f"mean={mean_sem_size:.1f} | median={median_sem_size:.0f} | min={int(np.min(sem_sizes))} | max={int(np.max(sem_sizes))}\n"
            f"  Hamming clusters  (K={int(ham_stats['valid'].sum())}):      "
            f"weighted SD={ham_stats['weighted_std']:.4f} | median SD={ham_stats['median_std']:.4f} | R^2={ham_stats['r2']:.4f}\n"
            f"  Best Semantic cluster (n>={min_cluster_size}):   "
            f"#{best_c} (n={sem_stats['sizes'][best_c]}, mean={sem_stats['means'][best_c]:.3f}, SD={sem_stats['stds'][best_c]:.4f})\n"
            f"  Worst Semantic cluster (n>={min_cluster_size}):  "
            f"#{worst_c} (n={sem_stats['sizes'][worst_c]}, mean={sem_stats['means'][worst_c]:.3f}, SD={sem_stats['stds'][worst_c]:.4f})\n"
            f"  Between-cluster geometry:          "
            f"Spearman rho={spearman_r:.4f} | Pearson r={pearson_r:.4f}"
        )

        return {
            "overall_std": std_all,
            "semantic_stats": sem_stats,
            "hamming_stats": ham_stats,
            "best_cluster_id": best_c,
            "worst_cluster_id": worst_c,
            "spearman_r": spearman_r,
            "pearson_r": pearson_r,
            "D_inter_sem": D_inter_sem,
            "semantic_labels_eval": sem_labels_eval,
            "hamming_labels_eval": ham_labels_eval,
            "figures": {
                "within": fig_within,
                "best_vs_worst": fig_bw,
                "between": fig_between,
                "cluster_sizes": fig_sizes,
            },
        }


