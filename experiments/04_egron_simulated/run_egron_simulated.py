"""
Experiment 04: Egron (Neural Population Code Thesaurus) evaluation and cluster
validation on simulated stimulus-dependent Pairwise Boltzmann populations.
"""

import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
from matplotlib import pyplot as plt

from src.Egron import Egron
from src.DataGeneration import StimulusDependentPWGenerator
from src.eval_utils import compare_rp_and_pairwise_on_dataset
from src.paths import EGRON_SIM_PLOTS_DIR, EGRON_SIM_CHECKPOINTS_DIR

def test_rp_vs_pairwise_on_stimulus_dependent_pw(
    n_neurons: int = 20,
    n_stimuli: int = 50,
    m_train: int = 1000,
    j_stimulus_dependent: bool = True,
    model_n_projections: int = 800,
    indegree: float = 7.0,
    lr: float = 0.05,
    max_iterations: int = 1000,
    seed: int = 42,
    output_dir: str = str(EGRON_SIM_PLOTS_DIR),
    plot_true_thesaurus: bool = False,
    n_thesaurus_patterns: int = 4000,
    n_thesaurus_clusters: int = 100,
    skip_model_training: bool = False,
):
    """
    Compare RPModel (Gibbs) vs PairwiseMEModel (Gibbs) on the marginal population
    distribution produced by `StimulusDependentPWGenerator` across |S| stimuli.
    """
    gen = StimulusDependentPWGenerator(
        n_neurons=n_neurons,
        j_stimulus_dependent=j_stimulus_dependent,
        seed=seed,
    )
    ds = gen.generate_dataset(
        n_stimuli=n_stimuli,
        m_train=m_train,
        m_test=0,
        compute_true_log_z=False,
    )

    # Flatten (|S|, m_train, N) -> (|S| * m_train, N) and shuffle across stimuli
    train_samples = ds["train_data"].reshape(-1, n_neurons)
    perm = torch.randperm(train_samples.shape[0], device=train_samples.device)
    train_samples = train_samples[perm]

    # Exact true marginal P_bar(r) = (1/|S|) * sum_s P(r | s) when N <= 20
    true_probs = None
    true_log_Z = None
    if n_neurons <= 20:
        with torch.no_grad():
            prob_sum = torch.zeros(1 << n_neurons, dtype=torch.float32, device=gen.device)
            lz_list = []
            for s in ds["stimuli"]:
                gen._load_stimulus_into_model(s)
                lz = gen._pw_model.compute_log_partition_function()
                lz_list.append(float(lz.item()))
                prob_sum += gen._pw_model._cached_probs
            true_probs = prob_sum / float(n_stimuli)
            true_log_Z = torch.tensor(lz_list, dtype=torch.float32, device=gen.device)

    if plot_true_thesaurus:
        # Inspect the generated data itself via ground-truth D_JS vs. Hamming (Fig. 3A/B/C)
        r_sub = train_samples[: min(n_thesaurus_patterns, train_samples.shape[0])]
        D_true = gen.compute_ground_truth_djs(r_sub, ds["stimuli"], true_log_Z=true_log_Z)
        helper = Egron(n_neurons=n_neurons, n_stimuli=n_stimuli, model_type="pairwise", device=gen.device)
        helper.plot_semantic_similarity_matrix(
            distance_matrix=D_true,
            r_patterns=r_sub,
            n_clusters=n_thesaurus_clusters,
            include_rate_and_hamming=True,
            title=f"Generated Data Ground Truth (S={n_stimuli}, B={r_sub.shape[0]})",
            output_dir=output_dir,
            save_path=str(EGRON_SIM_PLOTS_DIR / f"true_data_fig3_S{n_stimuli}_B{r_sub.shape[0]}.png"),
        )
        # Ground-truth Retained Mutual Information I(s; C_k(r)) vs. Hamming (Fig. 5)
        r_all = ds["train_data"].reshape(-1, n_neurons)
        s_all = torch.arange(n_stimuli, device=gen.device).repeat_interleave(m_train)
        _, mi_metrics = helper.plot_mutual_information_comparison(
            r_patterns=r_all,
            stim_labels=s_all,
            n_clusters_list=[2, 5, 10, 15, 25, 50, 75, 100, 150, 200],
            normalize=True,
            posterior_fn=lambda ur: gen.compute_ground_truth_posterior(ur, ds["stimuli"], true_log_Z=true_log_Z),
            title=f"Generated Data Ground Truth — Retained MI (S={n_stimuli})",
            output_dir=output_dir,
            save_path=str(EGRON_SIM_PLOTS_DIR / f"true_data_fig5_mi_S{n_stimuli}.png"),
        )
        if skip_model_training:
            return {"generator": gen, "dataset": ds, "D_true": D_true, "mi_metrics": mi_metrics}

    j_tag = "h(s)+J(s)" if j_stimulus_dependent else "h(s)+fixed_J"
    return compare_rp_and_pairwise_on_dataset(
        train_samples=train_samples,
        dataset_label=f"Stimulus-Dependent PW ({j_tag}, S={n_stimuli}, M_s={m_train})",
        save_prefix=f"stim_dep_pw_{'j_dep' if j_stimulus_dependent else 'j_fixed'}_S{n_stimuli}",
        true_probs=true_probs,
        model_n_projections=model_n_projections,
        indegree=indegree,
        lr=lr,
        max_iterations=max_iterations,
        compare_marginals_to_true=True,
        output_dir=output_dir,
    )


def test_egron_on_stimulus_dependent_pw(
    n_neurons: int = 20,
    n_stimuli: int = 50,
    m_train: int = 1000,
    m_test: int = 1000,
    j_stimulus_dependent: bool = True,
    model_type: str = "rp",
    n_projections: int = 800,
    indegree: float = 5.0,
    lr: float = 0.05,
    max_iter: int = 1000,
    n_thesaurus_patterns: int = 4000,
    n_thesaurus_clusters: int = 100,
    mi_clusters_list: list = None,
    seed: int = 42,
    output_dir: str = str(EGRON_SIM_PLOTS_DIR),
    save_dir: str = str(EGRON_SIM_CHECKPOINTS_DIR),
):
    """
    Generate stimulus-dependent data from `StimulusDependentPWGenerator` (with held-out
    test repeats), train an `Egron` model (`"rp"` or `"pairwise"`), evaluate log_Z and
    D_JS accuracy against Ground Truth, and plot Fig. 3 (A/B/C) & Fig. 5 (Retained MI).
    """
    if mi_clusters_list is None:
        mi_clusters_list = [2, 5, 10, 15, 25, 50, 75, 100, 150, 200]

    # 1. Generate stimulus-dependent train & held-out test repeats
    gen = StimulusDependentPWGenerator(
        n_neurons=n_neurons,
        j_stimulus_dependent=j_stimulus_dependent,
        seed=seed,
    )
    ds = gen.generate_dataset(
        n_stimuli=n_stimuli,
        m_train=m_train,
        m_test=m_test,
        compute_true_log_z=True,
    )

    # 2. Initialize and train Egron on `train_data`
    egron = Egron(
        n_neurons=n_neurons,
        n_stimuli=n_stimuli,
        model_type=model_type,
        n_projections=n_projections if model_type == "rp" else None,
        indegree=indegree,
        stimuli=ds["stimuli"],
    )
    if n_neurons <= 20:
        train_hist = egron.train_exact_z(
            ds["train_data"],
            lr=lr,
            max_iter=max_iter,
            stimuli=ds["stimuli"],
            save_dir=save_dir,
            verbose=True,
        )
    else:
        train_hist = egron.train_gibbs(
            ds["train_data"],
            lr=lr,
            max_iter=max_iter,
            stimuli=ds["stimuli"],
            save_dir=save_dir,
            verbose=True,
        )

    # 3. Compare learned log_Z and D_JS against Ground Truth on held-out test patterns
    r_test_flat = ds["test_patterns_flat"]
    s_test_labels = ds["test_stim_labels"]
    perm = torch.randperm(r_test_flat.shape[0], device=r_test_flat.device)
    r_sub = r_test_flat[perm[: min(n_thesaurus_patterns, r_test_flat.shape[0])]]

    with torch.no_grad():
        D_learned = egron.compute_semantic_distance_matrix(r_sub)
        D_true = gen.compute_ground_truth_djs(
            r_sub, ds["stimuli"], true_log_Z=ds["true_log_Z"]
        )
    triu = torch.triu_indices(r_sub.shape[0], r_sub.shape[0], offset=1, device=r_sub.device)
    d_l = D_learned[triu[0], triu[1]].detach().cpu().numpy()
    d_t = D_true[triu[0], triu[1]].detach().cpu().numpy()
    djs_mae = float(np.mean(np.abs(d_l - d_t)))
    djs_corr = float(np.corrcoef(d_l, d_t)[0, 1]) if np.std(d_l) > 0 and np.std(d_t) > 0 else float("nan")
    logz_mae = float(torch.mean(torch.abs(egron.log_Z - ds["true_log_Z"])).item())

    print(
        f"\n[Egron ({model_type.upper()}) Evaluation on Held-Out Test] "
        f"log_Z MAE={logz_mae:.4f} | D_JS MAE={djs_mae:.4f} | D_JS Corr={djs_corr:.4f}"
    )

    # 4. Plot Fig. 3 (A/B/C: Rate, Semantic D_JS, Hamming) on held-out test patterns
    _, clust_res = egron.plot_semantic_similarity_matrix(
        distance_matrix=D_learned,
        r_patterns=r_sub,
        n_clusters=n_thesaurus_clusters,
        include_rate_and_hamming=True,
        title=f"Egron ({model_type.upper()}) on Test Data (S={n_stimuli}, B={r_sub.shape[0]})",
        output_dir=output_dir,
        save_path=str(EGRON_SIM_PLOTS_DIR / f"egron_{model_type}_fig3_S{n_stimuli}_B{r_sub.shape[0]}.png"),
    )

    # 5. Plot Fig. 5 (Retained Mutual Information I(s; C_k(r)) vs. Hamming) on held-out test set
    _, mi_metrics = egron.plot_mutual_information_comparison(
        r_patterns=r_test_flat,
        stim_labels=s_test_labels,
        n_clusters_list=mi_clusters_list,
        normalize=True,
        title=f"Egron ({model_type.upper()}) Retained MI on Test Data (S={n_stimuli})",
        output_dir=output_dir,
        save_path=str(EGRON_SIM_PLOTS_DIR / f"egron_{model_type}_fig5_mi_S{n_stimuli}.png"),
    )

    return {
        "egron": egron,
        "generator": gen,
        "dataset": ds,
        "train_history": train_hist,
        "clustering": clust_res,
        "mi_metrics": mi_metrics,
        "logz_mae": logz_mae,
        "djs_mae": djs_mae,
        "djs_corr": djs_corr,
    }


def validate_egron_clusters_on_stimulus_dependent_pw(
    egron: Egron = None,
    checkpoint_path: str = None,
    model_type: str = "rp",
    n_neurons: int = 20,
    n_stimuli: int = 50,
    m_test: int = 1000,
    j_stimulus_dependent: bool = True,
    n_clusters: int = 100,
    cluster_sample_size: int = 8000,
    assign_all: bool = True,
    min_cluster_size: int = 20,
    seed: int = 42,
    test_seed: int = None,
    output_dir: str = str(EGRON_SIM_PLOTS_DIR),
    show: bool = True,
):
    """
    Validate whether a trained Egron model's semantic clusters preserve the underlying
    continuous stimulus both within clusters and between clusters — without retraining.

    Loads the saved Egron checkpoint (searching both local `Models/Egron` and Google Drive
    `/content/drive/MyDrive/DriveSchneidmannSync/Models/Egron`) if `egron` is not provided,
    reconstructs the exact same `StimulusDependentPWGenerator(..., seed=seed)` used during
    training, draws `n_stimuli * m_test` fresh held-out test samples (default 50,000), and
    runs `egron.evaluate_cluster_stimulus_preservation(...)` using build-then-assign
    (hierarchical clustering on `cluster_sample_size=8000`, then assigning all 50,000).
    """
    import glob

    if egron is None:
        resolved_path = checkpoint_path
        if resolved_path is None:
            pattern = f"egron_{model_type}_N{n_neurons}_S{n_stimuli}*.pt"
            search_dirs = [
                str(EGRON_SIM_CHECKPOINTS_DIR),
                "/content/drive/MyDrive/DriveSchneidmannSync/Models/Egron",
            ]
            matches = []
            for d in search_dirs:
                matches.extend(glob.glob(os.path.join(d, pattern)))
            if not matches:
                raise FileNotFoundError(
                    f"No Egron checkpoint matching {pattern!r} found in {search_dirs}. "
                    "Pass `checkpoint_path=` or an in-memory `egron=` instance."
                )
            # Pick the most recently modified matching checkpoint
            resolved_path = max(matches, key=os.path.getmtime)
        print(f"Loading Egron checkpoint: {resolved_path}")
        egron = Egron.load_model(resolved_path)

    if egron.stimuli is None:
        raise ValueError(
            "Loaded Egron model has `stimuli=None`. Make sure the model was trained/saved "
            "with `stimuli=ds['stimuli']`."
        )

    # 1. Reconstruct the EXACT same ground-truth generator (same tuning curves & J couplings)
    gen = StimulusDependentPWGenerator(
        n_neurons=egron.n_neurons,
        j_stimulus_dependent=j_stimulus_dependent,
        seed=seed,
    )
    # Use a distinct, deterministic seed for test sampling so the 50,000 test samples are
    # guaranteed independent of the training repeats while remaining 100% reproducible.
    sample_seed = int(seed + 1000) if test_seed is None else int(test_seed)
    gen._sample_gen = torch.Generator(device="cpu").manual_seed(sample_seed)

    ds = gen.generate_dataset(
        m_train=0,
        m_test=m_test,
        stimuli=egron.stimuli,
        compute_true_log_z=False,
    )
    r_test_flat = ds["test_patterns_flat"]
    s_test_values = egron.stimuli.to(ds["test_stim_labels"].device)[ds["test_stim_labels"]]

    print(
        f"Generated {r_test_flat.shape[0]} held-out test samples "
        f"(S={egron.n_stimuli}, m_test={m_test}) from exact ground-truth generator (seed={seed})."
    )

    # 2. Run within-cluster and between-cluster stimulus preservation validation
    val_res = egron.evaluate_cluster_stimulus_preservation(
        r_test=r_test_flat,
        s_test_values=s_test_values,
        n_clusters=n_clusters,
        cluster_sample_size=cluster_sample_size,
        assign_all=assign_all,
        min_cluster_size=min_cluster_size,
        seed=seed,
        output_dir=output_dir,
        show=show,
    )

    return {
        "egron": egron,
        "generator": gen,
        "dataset": ds,
        "validation": val_res,
    }


def plot_neuron_stimulus_preference_heatmap(
    n_neurons: int = 20,
    n_stimuli: int = 50,
    m_train: int = 1000,
    m_test: int = 1000,
    j_stimulus_dependent: bool = True,
    split: str = "train",
    seed: int = 42,
    verify_against_checkpoint: bool = True,
    checkpoint_path: str = None,
    model_type: str = "rp",
    sort_neurons_by_peak: bool = False,
    mark_preferred_mu: bool = False,
    output_dir: str = str(EGRON_SIM_PLOTS_DIR),
    save_path: str = None,
    show: bool = True,
):
    """
    Plot an (N x |S|) heatmap of each neuron's empirical average firing rate E[r_i | s]
    for every stimulus, reconstructed from the EXACT same samples given to Egron in
    `test_egron_on_stimulus_dependent_pw(..., seed=seed)`.

    Args:
        n_neurons: Number of neurons N (default 20).
        n_stimuli: Number of stimuli |S| (default 50).
        m_train: Training repeats per stimulus (keep 1000 to match the Egron run).
        m_test: Test repeats per stimulus (keep 1000 to match the Egron run).
        j_stimulus_dependent: Must match the generator setting used for Egron (default True).
        split: Which samples to average over: `"train"` (exact Egron training data),
               `"test"` (exact Egron held-out test data), or `"both"`.
        seed: Generator seed used for Egron (default 42).
        verify_against_checkpoint: If True, checks that reconstructed stimuli match the
                                   saved Egron checkpoint (`max diff < 1e-6`).
        checkpoint_path: Optional explicit path to an Egron `.pt` checkpoint.
        model_type: `"rp"` or `"pairwise"` (used only when auto-locating a checkpoint).
        sort_neurons_by_peak: If True, sort y-axis rows by each neuron's empirical peak stimulus.
        mark_preferred_mu: If True, overlay each neuron's ground-truth preferred stimulus `mu_i`.
        output_dir: Directory where the PNG will be saved.
        save_path: Optional filename inside `output_dir`.
        show: Whether to call `plt.show()`.
    """
    import glob

    split_key = split.strip().lower()
    if split_key not in ("train", "test", "both"):
        raise ValueError(f"split must be 'train', 'test', or 'both', got {split!r}")

    # 1. Reconstruct the exact generator & dataset used by Egron
    gen = StimulusDependentPWGenerator(
        n_neurons=n_neurons,
        j_stimulus_dependent=j_stimulus_dependent,
        seed=seed,
    )
    ds = gen.generate_dataset(
        n_stimuli=n_stimuli,
        m_train=m_train,
        m_test=m_test,
        compute_true_log_z=False,
    )
    stims_np = ds["stimuli"].detach().cpu().numpy()

    # Optional verification against the saved Egron checkpoint
    if verify_against_checkpoint:
        resolved_path = checkpoint_path
        if resolved_path is None:
            sub = "rp" if model_type == "rp" else "pw"
            pattern = f"egron_{sub}_N{n_neurons}_S{n_stimuli}*.pt"
            search_dirs = [
                str(EGRON_SIM_CHECKPOINTS_DIR),
                "/content/drive/MyDrive/DriveSchneidmannSync/Models/Egron",
            ]
            matches = []
            for d in search_dirs:
                matches.extend(glob.glob(os.path.join(d, pattern)))
            if matches:
                resolved_path = max(matches, key=os.path.getmtime)
        if resolved_path is not None and os.path.exists(resolved_path):
            ckpt_egron = Egron.load_model(resolved_path, device=torch.device("cpu"))
            if ckpt_egron.stimuli is not None:
                max_diff = float(
                    (ckpt_egron.stimuli.cpu() - ds["stimuli"].cpu()).abs().max().item()
                )
                print(
                    f"Verified stimuli against checkpoint {resolved_path}: max_diff={max_diff:.2e}"
                )
                if max_diff > 1e-5:
                    raise ValueError(
                        f"Reconstructed stimuli differ from checkpoint stimuli (max_diff={max_diff}). "
                        "Check seed, n_neurons, n_stimuli, and j_stimulus_dependent."
                    )

    # 2. Compute empirical average firing rate per (neuron, stimulus) -> shape (N, |S|)
    if split_key == "train":
        data = ds["train_data"]  # (|S|, m_train, N)
        n_repeats = m_train
    elif split_key == "test":
        data = ds["test_data"]  # (|S|, m_test, N)
        n_repeats = m_test
    else:
        data = torch.cat([ds["train_data"], ds["test_data"]], dim=1)  # (|S|, m_train + m_test, N)
        n_repeats = m_train + m_test

    firing_rates = data.float().mean(dim=1).T.detach().cpu().numpy()  # (N, |S|)

    neuron_order = np.arange(n_neurons)
    if sort_neurons_by_peak:
        peak_stim_idx = np.argmax(firing_rates, axis=1)
        neuron_order = np.argsort(peak_stim_idx, kind="stable")
        firing_rates_plot = firing_rates[neuron_order]
    else:
        firing_rates_plot = firing_rates

    # 3. Plot the (N x |S|) heatmap
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=150)
    im = ax.imshow(
        firing_rates_plot,
        aspect="auto",
        cmap="viridis",
        origin="upper",
        interpolation="nearest",
        vmin=0.0,
        vmax=float(np.max(firing_rates_plot)),
    )

    if mark_preferred_mu:
        mu_ordered = gen.mu.detach().cpu().numpy()[neuron_order]
        closest_col = np.argmin(np.abs(stims_np[None, :] - mu_ordered[:, None]), axis=1)
        ax.scatter(
            closest_col,
            np.arange(n_neurons),
            marker="x",
            s=40,
            linewidths=1.4,
            color="white",
            label=r"Ground-truth preferred $\mu_i$",
        )
        ax.legend(loc="upper right", framealpha=0.85)

    # Axis ticks & labels
    step = max(1, n_stimuli // 10)
    x_ticks = list(range(0, n_stimuli, step))
    if (n_stimuli - 1) not in x_ticks:
        x_ticks.append(n_stimuli - 1)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"{idx}\n({stims_np[idx]:.2f})" for idx in x_ticks], fontsize=9)
    ax.set_xlabel("Stimulus Index  (Stimulus Value $s$)", fontsize=11)

    ax.set_yticks(np.arange(n_neurons))
    ax.set_yticklabels([f"{n_id}" for n_id in neuron_order], fontsize=9)
    ax.set_ylabel("Neuron Index" + (" (sorted by peak)" if sort_neurons_by_peak else ""), fontsize=11)

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"Average Firing Rate  $\mathbb{E}[r_i \mid s]$", fontsize=11)

    j_tag = "h(s)+J(s)" if j_stimulus_dependent else "h(s)+fixed J"
    ax.set_title(
        f"Neuron Stimulus Preference Heatmap ({j_tag}, N={n_neurons}, S={n_stimuli}, "
        f"{split_key} split: {n_repeats} repeats/stimulus)",
        fontsize=12.5,
        pad=10,
    )

    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    if save_path is None:
        save_path = f"neuron_stimulus_preference_heatmap_N{n_neurons}_S{n_stimuli}_{split_key}.png"
    full_save_path = os.path.join(output_dir, save_path)
    fig.savefig(full_save_path, dpi=150, bbox_inches="tight")
    print(f"Saved neuron stimulus preference heatmap to: {full_save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "firing_rates": firing_rates,
        "neuron_order": neuron_order,
        "stimuli": ds["stimuli"],
        "generator": gen,
        "dataset": ds,
        "save_path": full_save_path,
    }


if __name__ == "__main__":
    # Uncomment any experiment below to run:
    # test_rp_vs_pairwise_on_stimulus_dependent_pw()
    # test_egron_on_stimulus_dependent_pw(model_type="rp")
    # validate_egron_clusters_on_stimulus_dependent_pw(model_type="rp")
    pass
