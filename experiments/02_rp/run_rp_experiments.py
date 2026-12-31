"""
Experiment 02: Random Projections (RP) model experiments and RP vs. Pairwise
comparisons on synthetic distributions and V1/V2 neural recordings.
"""

import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch

from src.rp_model import RPModel
from src.pairwise_model import PairwiseMEModel
from src.DataGeneration import (
    Boltzmann3DegreeModel,
    build_3rd_degree_parity_parameters,
    compute_boltzmann_3_degree_probabilities,
    generate_rp_distribution,
    generate_empirical_boltzmann_distribution,
    generate_empirical_boltzmann_distribution_3_degree,
    load_v1_v2_raster,
)
from src.eval_utils import (
    plot_rp_summary,
    compare_rp_and_pairwise_on_dataset,
    evaluate_heldout_log_likelihood,
    plot_rp_vs_pairwise_test_comparison,
    load_trained_models,
)
from src.plotting import plot_spike_count_ll_diff_and_pk
from src.paths import MAT_DATA_DIR, RP_PLOTS_DIR, RP_CHECKPOINTS_DIR

def test_rp_model(
    n_neurons: int = 20,
    true_n_projections: int = 200,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    num_train_samples: int = 2000,
    use_gibbs_train: bool = True,
    progressive_sampling: bool = True,
    lr: float = 0.05,
    max_iterations: int = 1000,
    save_path: str = None,
):
    """
    End-to-end test for RPModel on RP-generated data:
      1. Generates training samples from a ground-truth RPModel.
      2. Trains a fresh RPModel (with independent random projections) using Gibbs or exact Z.
      3. Plots training dynamics, neuron marginals, observed-pattern probabilities, and full distribution.
    """
    print(f"Generating RP data (N={n_neurons}, M_true={true_n_projections}, indegree={indegree}, T={num_train_samples})...")
    train_samples, true_model = generate_rp_distribution(
        n_neurons=n_neurons,
        n_projections=true_n_projections,
        indegree=indegree,
        num_samples=num_train_samples,
        use_gibbs=(n_neurons > 20),
    )

    learned_model = RPModel(
        n_neurons=n_neurons,
        n_projections=model_n_projections,
        indegree=indegree,
    )

    print(f"Training RPModel (M={model_n_projections}, use_gibbs={use_gibbs_train})...")
    if use_gibbs_train:
        loss_hist, marg_dists, eval_iters = learned_model.train_gibbs(
            train_samples,
            lr=lr,
            max_iterations=max_iterations,
            n_chains=2000,
            gibbs_sweeps=2,
            initial_burnin=30,
            n_samples=min(2 * num_train_samples, 40000),
            eval_interval=10,
            patience=2,
            progressive_sampling=progressive_sampling,
        )
    else:
        loss_hist, marg_dists, eval_iters = learned_model.train_exact_z(
            train_samples,
            lr=lr,
            iterations=max_iterations,
            eval_interval=10,
            use_clopper_pearson=True,
        )

    plot_rp_summary(
        learned_model=learned_model,
        train_samples=train_samples,
        loss_history=loss_hist,
        marginal_distances=marg_dists,
        recorded_iterations=eval_iters,
        true_model=true_model,
        save_path=save_path or os.path.join(str(RP_PLOTS_DIR), f"rp_on_rp_data_N{n_neurons}_M{model_n_projections}.png"),
    )
    train_method = f"gibbs_prog{int(progressive_sampling)}" if use_gibbs_train else "exact"
    ckpt_path = build_checkpoint_path(
        save_prefix=f"rp_on_rp_Mtrue{true_n_projections}",
        train_method=train_method,
        n_neurons=n_neurons,
        n_projections=model_n_projections,
        indegree=indegree,
        num_train_samples=num_train_samples,
        lr=lr,
        max_iterations=max_iterations,
    )
    save_trained_models(
        rp_model=learned_model,
        pw_model=None,
        save_path=ckpt_path,
        metadata={
            "dataset": "rp_on_rp_data",
            "train_method": train_method,
            "true_n_projections": true_n_projections,
            "num_train_samples": num_train_samples,
            "lr": lr,
            "max_iterations": max_iterations,
        },
    )
    return learned_model, true_model


def test_rp_vs_pairwise_on_rp_data(
    n_neurons: int = 20,
    true_n_projections: int = 200,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    num_train_samples: int = 2000,
    match_true_projections: bool = False,
    max_iterations: int = 1000,
):
    """Compare RPModel (Gibbs, M=500) vs PairwiseMEModel (Gibbs) on RP-generated data."""
    train_samples, true_model = generate_rp_distribution(
        n_neurons=n_neurons,
        n_projections=true_n_projections,
        indegree=indegree,
        num_samples=num_train_samples,
        use_gibbs=(n_neurons > 20),
    )
    return compare_rp_and_pairwise_on_dataset(
        train_samples=train_samples,
        dataset_label=f"RP-Generated Data (M_true={true_n_projections})",
        save_prefix="rp_data_matched_A" if match_true_projections else "rp_data",
        true_model=true_model,
        model_n_projections=model_n_projections,
        indegree=indegree,
        match_true_projections=match_true_projections,
        max_iterations=max_iterations,
    )


def test_rp_vs_pairwise_on_rp_data_matched_A(
    n_neurons: int = 20,
    true_n_projections: int = 200,
    indegree: float = 5.0,
    num_train_samples: int = 2000,
    max_iterations: int = 1000,
):
    """Compare RPModel (given true_model's A & theta) vs PairwiseMEModel on RP-generated data."""
    return test_rp_vs_pairwise_on_rp_data(
        n_neurons=n_neurons,
        true_n_projections=true_n_projections,
        model_n_projections=true_n_projections,
        indegree=indegree,
        num_train_samples=num_train_samples,
        match_true_projections=True,
        max_iterations=max_iterations,
    )


def test_rp_vs_pairwise_on_pairwise_boltzmann(
    n_neurons: int = 20,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    num_train_samples: int = 2000,
    max_iterations: int = 1000,
):
    """Compare RPModel (Gibbs, M=500) vs PairwiseMEModel (Gibbs) on 2nd-order pairwise Boltzmann data."""
    train_samples, params = generate_empirical_boltzmann_distribution(
        n_neurons=n_neurons, num_samples=num_train_samples
    )
    # Compute exact true probabilities for N <= 20, or Gibbs samples for N > 20
    true_pw = PairwiseMEModel(n_neurons, given_factors=params)
    if n_neurons <= 20:
        with torch.no_grad():
            true_probs = true_pw.get_probabilities(true_pw.all_words_tensor).cpu()
        true_gibbs_samples = None
    else:
        true_probs = None
        with torch.no_grad():
            true_gibbs_samples = true_pw.generate_gibbs_samples_batched(
                n_samples=max(20000, num_train_samples), burnin=100, separation=5, samples_per_batch=10
            ).cpu()

    return compare_rp_and_pairwise_on_dataset(
        train_samples=train_samples,
        dataset_label="Pairwise Boltzmann Data",
        save_prefix="pairwise_boltzmann",
        true_model=true_pw,
        true_probs=true_probs,
        true_gibbs_samples=true_gibbs_samples,
        model_n_projections=model_n_projections,
        indegree=indegree,
        max_iterations=max_iterations,
    )


def test_rp_vs_pairwise_on_3rd_degree_boltzmann(
    n_neurons: int = 20,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    num_train_samples: int = 2000,
    max_iterations: int = 1000,
):
    """Compare RPModel (Gibbs, M=500) vs PairwiseMEModel (Gibbs) on 3rd-degree Boltzmann data."""
    if n_neurons <= 20:
        patterns, true_probs, _ = compute_boltzmann_3_degree_probabilities(n_neurons=n_neurons)
        sampled_indices = torch.multinomial(true_probs, num_samples=num_train_samples, replacement=True)
        train_samples = patterns[sampled_indices]
        true_b3 = None
    else:
        true_b3 = Boltzmann3DegreeModel(n_neurons=n_neurons)
        train_samples = true_b3.sample_gibbs(
            n_samples=num_train_samples, n_chains=500, burnin_sweeps=50, separation_sweeps=3
        )
        true_probs = None

    return compare_rp_and_pairwise_on_dataset(
        train_samples=train_samples,
        dataset_label="3rd-Degree Boltzmann Data",
        save_prefix="3rd_degree_boltzmann",
        true_model=true_b3,
        true_probs=true_probs,
        model_n_projections=model_n_projections,
        indegree=indegree,
        max_iterations=max_iterations,
        compare_marginals_to_true=True,
    )


def test_rp_vs_pairwise_on_mixed_3rd_degree_boltzmann(
    n_neurons: int = 20,
    model_n_projections: int = 800,
    indegree: float = 5.0,
    num_train_samples: int = 2000,
    C: float = 0.8,
    h_base: float = -2.2,
    j_base: float = None,
    max_iterations: int = 1000,
):
    """Compare RPModel (Gibbs) vs PairwiseMEModel (Gibbs) on mixed pairwise + 3rd-order parity Boltzmann data."""
    triplet_clusters = [(i, i + 1, i + 2) for i in range(0, n_neurons - 2, 3)]
    if j_base is None:
        j_base = 0.25 * (9.0 / max(1, n_neurons - 1))

    params_mixed = build_3rd_degree_parity_parameters(
        n_neurons=n_neurons,
        triplet_clusters=triplet_clusters,
        C=C,
        h_base=h_base,
        j_base=j_base,
    )
    if n_neurons <= 20:
        patterns, true_probs, _ = compute_boltzmann_3_degree_probabilities(
            n_neurons=n_neurons,
            parameters=params_mixed,
        )
        sampled_indices = torch.multinomial(true_probs, num_samples=num_train_samples, replacement=True)
        train_samples = patterns[sampled_indices]
        true_b3 = None
    else:
        true_b3 = Boltzmann3DegreeModel(n_neurons=n_neurons, parameters=params_mixed)
        train_samples = true_b3.sample_gibbs(
            n_samples=num_train_samples, n_chains=500, burnin_sweeps=50, separation_sweeps=3
        )
        true_probs = None

    return compare_rp_and_pairwise_on_dataset(
        train_samples=train_samples,
        dataset_label="Mixed 3rd-Degree Boltzmann Data (Pairwise + Parity)",
        save_prefix="mixed_3rd_degree_boltzmann",
        true_model=true_b3,
        true_probs=true_probs,
        model_n_projections=model_n_projections,
        indegree=indegree,
        max_iterations=max_iterations,
        compare_marginals_to_true=True,
    )


def plot_v1_v2_spike_count_comparison_from_checkpoint(
    checkpoint_path: str,
    region: str = None,
    num_train_samples: int = None,
    num_test_samples: int = None,
    gibbs_n_samples: int = 50000,
    mat_path: str = str(MAT_DATA_DIR / "rasters_V1_V2.mat"),
    seed: int = None,
    save_path: str = None,
    show: bool = True,
):
    """
    Load saved RPModel & PairwiseMEModel checkpoints and plot (1) log10 P_PW - log10 P_RP vs K
    and (2) P(K) (log scale) across all held-out test samples (all remaining samples if num_test_samples=None).
    """
    rp_model, pw_model, meta = load_trained_models(checkpoint_path)
    region_key = (region or meta.get("region", "v1")).strip().lower()
    n_train = num_train_samples if num_train_samples is not None else meta.get("num_train_samples", 10000)
    used_seed = seed if seed is not None else meta.get("seed", 42)

    _, test_samples = load_v1_v2_raster(
        region=region_key,
        mat_path=mat_path,
        num_train_samples=n_train,
        num_test_samples=num_test_samples,
        shuffle=True,
        seed=used_seed,
    )
    n = rp_model.n_neurons
    m = rp_model.n_projections
    region_upper = region_key.upper()
    if save_path is None:
        save_path = os.path.join(
            str(RP_PLOTS_DIR),
            f"neural_{region_key}_spike_count_ll_diff_and_pk_N{n}_M{m}.png",
        )

    with torch.no_grad():
        rp_lz = rp_model.log_z
        if rp_lz is None:
            rp_lz = (
                float(rp_model.compute_log_partition_function().item())
                if n <= 20
                else rp_model.estimate_log_z(test_samples[:10000], k=200, M=500)[0]
            )
            rp_model.log_z = rp_lz

        pw_lz = getattr(pw_model, "log_z", None)
        if pw_lz is None:
            pw_lz = (
                float(pw_model.compute_log_partition_function().item())
                if n <= 20
                else pw_model.approximate_z(test_samples[:10000], k=200, M=500)[0]
            )
            pw_model.log_z = pw_lz

        rp_gibbs = rp_model.sample_gibbs(
            n_samples=gibbs_n_samples,
            n_chains=2000,
            burnin_sweeps=50,
            separation_sweeps=3,
        )
        pw_gibbs = pw_model.generate_gibbs_samples_batched(
            n_samples=gibbs_n_samples,
            burnin=50,
            separation=3,
        )

    return plot_spike_count_ll_diff_and_pk(
        test_samples=test_samples.to(rp_model.device),
        rp_gibbs_samples=rp_gibbs,
        pw_gibbs_samples=pw_gibbs,
        get_rp_log_probs_fn=lambda pts: rp_model.log_likelihood(pts.to(rp_model.device), log_z=rp_lz),
        get_pw_log_probs_fn=lambda pts: pw_model.get_energies(pts.to(pw_model.device)) - pw_lz,
        rp_label=f"RP (M={m})",
        pw_label="Pairwise",
        save_path=save_path,
        title=f"Neural Data ({region_upper}): Pairwise vs RP by Spike Count K (N={n}, M={m}, T_test={test_samples.shape[0]:,})",
        show=show,
    )


def evaluate_saved_models_on_v1_v2(
    checkpoint_path: str,
    region: str = None,
    num_train_samples: int = None,
    num_test_samples: int = None,
    mat_path: str = str(MAT_DATA_DIR / "rasters_V1_V2.mat"),
    seed: int = None,
):
    """
    Load saved RPModel & PairwiseMEModel checkpoints and evaluate them on held-out test samples
    (defaults to all remaining samples when num_test_samples=None) without retraining.
    """
    rp_model, pw_model, meta = load_trained_models(checkpoint_path)
    region_key = (region or meta.get("region", "v1")).strip().lower()
    n_train = num_train_samples if num_train_samples is not None else meta.get("num_train_samples", 10000)
    used_seed = seed if seed is not None else meta.get("seed", 42)

    train_samples, test_samples = load_v1_v2_raster(
        region=region_key,
        mat_path=mat_path,
        num_train_samples=n_train,
        num_test_samples=num_test_samples,
        shuffle=True,
        seed=used_seed,
    )
    region_upper = region_key.upper()
    evaluate_heldout_log_likelihood(
        rp_model=rp_model,
        pw_model=pw_model,
        test_samples=test_samples,
        dataset_label=f"{region_upper} Held-Out Test (All Remaining)",
    )
    plot_rp_vs_pairwise_test_comparison(
        rp_model=rp_model,
        pw_model=pw_model,
        test_samples=test_samples,
        train_samples=train_samples,
        dataset_label=f"Neural Data ({region_upper})",
        save_prefix=f"neural_{region_key}_fulltest",
    )
    return rp_model, pw_model


def test_rp_vs_pairwise_on_v1_v2(
    region: str = "v1",
    model_n_projections: int = 2500,
    indegree: float = 5.0,
    num_train_samples: int = 10000,
    num_test_samples: int = 50000,
    max_iterations: int = 1000,
    lr: float = 0.05,
    mat_path: str = str(MAT_DATA_DIR / "rasters_V1_V2.mat"),
    seed: int = 42,
):
    """
    Compare RPModel (Gibbs, M=2500) vs PairwiseMEModel (Gibbs) on a single region ('v1' or 'v2')
    from rasters_V1_V2.mat, with separate training and held-out test evaluation plots per model.
    """
    region_key = region.strip().lower()
    train_samples, test_samples = load_v1_v2_raster(
        region=region_key,
        mat_path=mat_path,
        num_train_samples=num_train_samples,
        num_test_samples=num_test_samples,
        shuffle=True,
        seed=seed,
    )
    region_upper = region_key.upper()
    print(
        f"Loaded {region_upper} raster: N={train_samples.shape[1]}, "
        f"T_train={train_samples.shape[0]}, T_test={test_samples.shape[0] if test_samples is not None else 0}, "
        f"mean firing rate={train_samples.mean().item():.5f}"
    )

    rp_model, pw_model = compare_rp_and_pairwise_on_dataset(
        train_samples=train_samples,
        dataset_label=f"Neural Data ({region_upper})",
        save_prefix=f"neural_{region_key}",
        true_model=None,
        true_probs=None,
        true_gibbs_samples=None,
        model_n_projections=model_n_projections,
        indegree=indegree,
        lr=lr,
        max_iterations=max_iterations,
        extra_metadata={"region": region_key, "seed": seed},
    )

    if test_samples is not None:
        evaluate_heldout_log_likelihood(
            rp_model=rp_model,
            pw_model=pw_model,
            test_samples=test_samples,
            dataset_label=f"{region_upper} Held-Out Test",
        )
        plot_rp_vs_pairwise_test_comparison(
            rp_model=rp_model,
            pw_model=pw_model,
            test_samples=test_samples,
            train_samples=train_samples,
            dataset_label=f"Neural Data ({region_upper})",
            save_prefix=f"neural_{region_key}",
        )

    return rp_model, pw_model


if __name__ == "__main__":
    # Uncomment any experiment below to run:
    # test_rp_model()
    # test_rp_vs_pairwise_on_rp_data(n_neurons=20, n_samples=10000, model_n_projections=800)
    # test_rp_vs_pairwise_on_v1_v2(region="v1")
    pass
