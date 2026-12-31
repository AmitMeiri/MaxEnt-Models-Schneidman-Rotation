"""
Experiment 03: Combined MaxEnt+RP model and Mixture-of-Experts (MoE) experiments
on synthetic distributions and V1/V2 neural recordings.
"""

import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch

from src.combined_model import CombinedMERPModel
from src.moe_model import MoEMaxEntModel
from src.DataGeneration import (
    Boltzmann3DegreeModel,
    build_3rd_degree_parity_parameters,
    generate_rp_distribution,
    generate_empirical_boltzmann_distribution_3_degree,
    load_v1_v2_raster,
)
from src.eval_utils import (
    evaluate_heldout_log_likelihood,
    build_checkpoint_path,
    load_trained_models,
)
from src.plotting import (
    plot_model_evaluation_dashboard,
    plot_single_model_test_dashboard,
    plot_three_model_spike_count_and_pk,
)
from src.paths import (
    MAT_DATA_DIR,
    RP_CHECKPOINTS_DIR,
    COMBINED_MOE_CHECKPOINTS_DIR,
    COMBINED_PLOTS_DIR,
    MOE_PLOTS_DIR,
)

def plot_combined_summary(
    learned_model: CombinedMERPModel,
    train_samples: torch.Tensor,
    loss_history: list,
    marginal_distances: list,
    recorded_iterations: list,
    true_model=None,
    true_probs: torch.Tensor = None,
    true_gibbs_samples: torch.Tensor = None,
    test_samples: torch.Tensor = None,
    save_path: str = None,
    title: str = None,
    max_points: int = 5000,
    show: bool = True,
):
    """
    Unified 5-panel evaluation dashboard for CombinedMERPModel via
    plotting.plot_model_evaluation_dashboard (supports N <= 20 exact Z and N > 20 AIS/Gibbs).
    """
    n = learned_model.n_neurons
    m = learned_model.n_projections

    if save_path is None:
        save_path = os.path.join(str(COMBINED_PLOTS_DIR), f"combined_evaluation_N{n}_M{m}.png")

    eval_samples = (test_samples if test_samples is not None else train_samples).to(learned_model.device)

    with torch.no_grad():
        eval_gibbs_n = max(20000, eval_samples.shape[0]) if n > 20 else max(5000, eval_samples.shape[0])
        model_gibbs_samples = learned_model.sample_gibbs(
            n_samples=eval_gibbs_n,
            n_chains=500,
            burnin_sweeps=50,
            separation_sweeps=3,
        )

        ais_info_str = ""
        if n <= 20:
            learned_log_z = float(learned_model.compute_log_partition_function().item())
            all_words = learned_model.all_words_tensor
        else:
            learned_log_z, se_log_z, _ = learned_model.estimate_log_z(eval_samples, k=200, M=500)
            ais_info_str = f"AIS log(Z): {learned_log_z:.3f} +/- {se_log_z:.3f}"
            all_words = None

        resolved_true_probs = true_probs
        get_true_probs_fn = None
        if n <= 20 and resolved_true_probs is None and true_model is not None:
            true_lz = (
                true_model.log_z
                if getattr(true_model, "log_z", None) is not None
                else float(true_model.compute_log_partition_function().item())
            )
            resolved_true_probs = true_model.get_probabilities(all_words, log_z=true_lz)
        elif n > 20 and true_model is not None:
            if getattr(true_model, "log_z", None) is not None:
                true_lz = true_model.log_z
            elif hasattr(true_model, "estimate_log_z"):
                true_lz = true_model.estimate_log_z(eval_samples, k=200, M=500)[0]
            else:
                true_lz = true_model.approximate_z(eval_samples, k=200, M=500)[0]
                true_model.log_z = true_lz
            get_true_probs_fn = lambda pts: true_model.get_probabilities(pts, log_z=true_lz)
            if true_gibbs_samples is None:
                if hasattr(true_model, "sample_gibbs"):
                    true_gibbs_samples = true_model.sample_gibbs(
                        n_samples=max(20000, eval_samples.shape[0]),
                        n_chains=500,
                        burnin_sweeps=50,
                        separation_sweeps=3,
                    )
                else:
                    true_gibbs_samples = true_model.generate_gibbs_samples_batched(
                        n_samples=max(20000, eval_samples.shape[0]),
                        burnin=100,
                        separation=5,
                        samples_per_batch=10,
                    ).cpu()

    return plot_model_evaluation_dashboard(
        train_samples=eval_samples,
        model_gibbs_samples=model_gibbs_samples,
        loss_history=loss_history,
        marginal_distances=marginal_distances,
        recorded_iterations=recorded_iterations,
        get_model_probs_fn=lambda pts: learned_model.get_probabilities(pts, log_z=learned_log_z),
        get_model_log_probs_fn=lambda pts: learned_model.log_likelihood(pts, log_z=learned_log_z),
        model_info_str=f"Combined PW+RP (N = {n}, PW = {learned_model.num_pw_factors}, M = {m}, indegree = {learned_model.indegree})",
        true_probs=resolved_true_probs,
        true_gibbs_samples=true_gibbs_samples,
        get_true_probs_fn=get_true_probs_fn,
        all_words_tensor=all_words,
        ais_info_str=ais_info_str,
        loss_label="Loss (Surrogate / NLL)",
        dist_label="Max Combined Marginal Distance",
        max_points=max_points,
        save_path=save_path,
        title=title,
        show=show,
    )


def evaluate_combined_on_dataset(
    train_samples: torch.Tensor,
    dataset_label: str,
    save_prefix: str,
    true_model=None,
    true_probs: torch.Tensor = None,
    true_gibbs_samples: torch.Tensor = None,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    lr: float = 0.05,
    max_iterations: int = 1000,
    use_gibbs: bool = True,
    output_dir: str = str(COMBINED_PLOTS_DIR),
    checkpoint_dir: str = str(COMBINED_MOE_CHECKPOINTS_DIR),
):
    """
    Train CombinedMERPModel on `train_samples`, save a config-specific checkpoint,
    plot the 5-panel evaluation dashboard, and print KL & multi-information (I_N, I_comb).
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    n_neurons = train_samples.shape[1]
    num_train_samples = train_samples.shape[0]
    gibbs_n_samples = min(2 * num_train_samples, 40000)

    train_method = "gibbs" if (use_gibbs or n_neurons > 20) else "exact"
    print(
        f"\n[{dataset_label}] Training CombinedMERPModel "
        f"(N={n_neurons}, PW={n_neurons + n_neurons * (n_neurons - 1) // 2}, "
        f"M={model_n_projections}, indegree={indegree}, method={train_method})..."
    )
    combined_model = CombinedMERPModel(
        n_neurons=n_neurons,
        n_projections=model_n_projections,
        indegree=indegree,
    )

    if train_method == "gibbs":
        loss_hist, marg_dists, eval_iters = combined_model.train_gibbs(
            train_samples,
            lr=lr,
            max_iterations=max_iterations,
            n_chains=2000,
            gibbs_sweeps=2,
            initial_burnin=30,
            n_samples=gibbs_n_samples,
            eval_interval=10,
            patience=2,
            progressive_sampling=True,
            max_samples_per_chain=5,
        )
    else:
        loss_hist, marg_dists, eval_iters = combined_model.train_exact_z(
            train_samples,
            lr=lr,
            iterations=max_iterations,
            eval_interval=10,
            use_clopper_pearson=True,
        )

    if true_gibbs_samples is None and n_neurons > 20 and true_model is not None:
        with torch.no_grad():
            true_gibbs_samples = true_model.sample_gibbs(
                n_samples=max(20000, num_train_samples),
                n_chains=500,
                burnin_sweeps=50,
                separation_sweeps=3,
            )

    save_path = os.path.join(output_dir, f"{save_prefix}_combined_N{n_neurons}_M{model_n_projections}.png")
    metrics = plot_combined_summary(
        learned_model=combined_model,
        train_samples=train_samples,
        loss_history=loss_hist,
        marginal_distances=marg_dists,
        recorded_iterations=eval_iters,
        true_model=true_model,
        true_probs=true_probs,
        true_gibbs_samples=true_gibbs_samples,
        save_path=save_path,
        title=f"Combined PW+RP Model on {dataset_label} (N = {n_neurons}, M = {model_n_projections}, indegree = {indegree})",
    )

    # Save unique checkpoint
    ckpt_path = build_checkpoint_path(
        save_prefix=f"{save_prefix}_combined",
        train_method=train_method,
        n_neurons=n_neurons,
        n_projections=model_n_projections,
        indegree=indegree,
        num_train_samples=num_train_samples,
        lr=lr,
        max_iterations=max_iterations,
        checkpoint_dir=checkpoint_dir,
    )
    torch.save(
        {
            "combined_config": {
                "n_neurons": combined_model.n_neurons,
                "n_projections": combined_model.n_projections,
                "indegree": combined_model.indegree,
                "log_z": combined_model.log_z,
            },
            "combined_state_dict": {k: v.detach().cpu() for k, v in combined_model.state_dict().items()},
            "metadata": {
                "dataset_label": dataset_label,
                "save_prefix": save_prefix,
                "train_method": train_method,
                "num_train_samples": num_train_samples,
                "lr": lr,
                "max_iterations": max_iterations,
            },
        },
        ckpt_path,
    )

    # Compute multi-information (I_N, I_comb) and KL
    kl_label = "Exact" if n_neurons <= 20 else "MC/AIS"
    comb_kl = metrics["kl_true_model"]
    i_n = i_comb = None
    with torch.no_grad():
        if n_neurons <= 20:
            all_w = combined_model.all_words_tensor
            p_true = true_probs.to(combined_model.device).float() if true_probs is not None else None
            if p_true is None and true_model is not None:
                t_lz = (
                    true_model.log_z
                    if getattr(true_model, "log_z", None) is not None
                    else float(true_model.compute_log_partition_function().item())
                )
                p_true = true_model.get_probabilities(all_w, log_z=t_lz).to(combined_model.device).float()
            if p_true is not None:
                p_t_cpu = p_true.detach().cpu().float()
                p_c_cpu = combined_model.get_probabilities(all_w).detach().cpu().float()
                all_w_cpu = all_w.detach().cpu().float()

                p_i = torch.sum(p_t_cpu.unsqueeze(1) * all_w_cpu, dim=0).clamp(1e-12, 1.0 - 1e-12)
                s_1 = -torch.sum(p_i * torch.log(p_i) + (1.0 - p_i) * torch.log(1.0 - p_i)).item()
                s_true = -torch.sum(p_t_cpu[p_t_cpu > 1e-12] * torch.log(p_t_cpu[p_t_cpu > 1e-12])).item()
                s_comb = -torch.sum(p_c_cpu[p_c_cpu > 1e-12] * torch.log(p_c_cpu[p_c_cpu > 1e-12])).item()
                i_n = s_1 - s_true
                i_comb = s_1 - s_comb

    print(f"\n=== Combined PW+RP Summary: {dataset_label} (N={n_neurons}, M={model_n_projections}, T={num_train_samples}) ===")
    if comb_kl is not None:
        print(f"  KL(True || Combined) [{kl_label}] = {comb_kl:.6f}")
    print(f"  KL(Data || Combined)              = {metrics['kl_data_model']:.6f}, Train E[log10 P] = {metrics['log10_ll']:.4f}")
    if i_n is not None:
        ic_pct = (100.0 * i_comb / i_n) if abs(i_n) > 1e-12 else 0.0
        print(f"  Multi-Information ({kl_label}): I_N = {i_n:.4f} | I_Combined = {i_comb:.4f} ({ic_pct:.1f}%)")
    print(f"  Saved plot:       {save_path}")
    print(f"  Saved checkpoint: {ckpt_path}")

    return combined_model


def test_combined_on_rp_data(
    n_neurons: int = 20,
    true_n_projections: int = 200,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    num_train_samples: int = 10000,
    max_iterations: int = 1000,
    lr: float = 0.05,
    use_gibbs: bool = True,
):
    """
    Test CombinedMERPModel on data generated from an RPModel without giving it
    the true projection matrix A (unmatched random projections).
    """
    train_samples, true_model = generate_rp_distribution(
        n_neurons=n_neurons,
        n_projections=true_n_projections,
        indegree=indegree,
        num_samples=num_train_samples,
        use_gibbs=(n_neurons > 20),
    )
    return evaluate_combined_on_dataset(
        train_samples=train_samples,
        dataset_label=f"RP-Generated Data (M_true={true_n_projections}, unmatched A)",
        save_prefix=f"rp_data_Mtrue{true_n_projections}",
        true_model=true_model,
        model_n_projections=model_n_projections,
        indegree=indegree,
        lr=lr,
        max_iterations=max_iterations,
        use_gibbs=use_gibbs,
    )


def test_combined_on_mixed_3rd_degree_boltzmann(
    n_neurons: int = 20,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    num_train_samples: int = 10000,
    C: float = 0.8,
    h_base: float = -2.2,
    j_base: float = None,
    max_iterations: int = 1000,
    lr: float = 0.05,
    use_gibbs: bool = True,
):
    """
    Test CombinedMERPModel on the mixed 2nd + 3rd-degree parity Boltzmann distribution
    (the ~70% I_2 regime).
    """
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

    return evaluate_combined_on_dataset(
        train_samples=train_samples,
        dataset_label="Mixed 3rd-Degree Boltzmann Data (~70% I_2)",
        save_prefix="mixed_3rd_degree_boltzmann",
        true_model=true_b3,
        true_probs=true_probs,
        model_n_projections=model_n_projections,
        indegree=indegree,
        lr=lr,
        max_iterations=max_iterations,
        use_gibbs=use_gibbs,
    )


def test_combined_on_v1_v2(
    region: str = "v1",
    model_n_projections: int = 2500,
    indegree: float = 5.0,
    num_train_samples: int = 50000,
    num_test_samples: int = 100000,
    max_iterations: int = 1000,
    lr: float = 0.05,
    mat_path: str = str(MAT_DATA_DIR / "rasters_V1_V2.mat"),
    seed: int = 42,
):
    """
    Train and evaluate CombinedMERPModel on a single neural region ('v1' or 'v2')
    from rasters_V1_V2.mat, saving a unique checkpoint and held-out test dashboard.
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

    combined_model = evaluate_combined_on_dataset(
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
        use_gibbs=True,
    )

    if test_samples is not None:
        with torch.no_grad():
            n = combined_model.n_neurons
            m = combined_model.n_projections
            eval_gibbs_n = 20000 if n > 20 else 5000
            comb_gibbs = combined_model.sample_gibbs(
                n_samples=eval_gibbs_n,
                n_chains=2000,
                burnin_sweeps=50,
                separation_sweeps=3,
            )
            comb_lz = combined_model.log_z
            if comb_lz is None:
                comb_lz = (
                    float(combined_model.compute_log_partition_function().item())
                    if n <= 20
                    else combined_model.estimate_log_z(test_samples[:10000], k=200, M=500)[0]
                )
                combined_model.log_z = comb_lz

            test_path = os.path.join(
                str(COMBINED_PLOTS_DIR),
                f"neural_{region_key}_combined_test_N{n}_M{m}.png",
            )
            test_metrics = plot_single_model_test_dashboard(
                test_samples=test_samples.to(combined_model.device),
                model_gibbs_samples=comb_gibbs,
                get_model_log_probs_fn=lambda pts: combined_model.log_likelihood(
                    pts.to(combined_model.device), log_z=comb_lz
                ),
                model_info_str=f"Combined PW+RP (N = {n}, PW = {combined_model.num_pw_factors}, M = {m}, indegree = {indegree})",
                train_samples=train_samples,
                ais_info_str=f"AIS log(Z): {comb_lz:.3f}" if n > 20 else "",
                save_path=test_path,
                title=f"Combined PW+RP Held-Out Test on Neural Data ({region_upper}) (N = {n}, M = {m})",
            )
            print(
                f"=== {region_upper} Combined Held-Out Test (T_test={test_samples.shape[0]}) ===\n"
                f"  KL(Test || Combined) = {test_metrics['kl_test_model']:.5f}, "
                f"Test E[log10 P] = {test_metrics['log10_ll_test']:.4f}"
            )

    return combined_model


# ==============================================================================
# GATED MIXTURE OF EXPERTS (MoE: PAIRWISE + RP) EVALUATION & BENCHMARKS
# ==============================================================================

def plot_moe_summary(
    moe_model: MoEMaxEntModel,
    eval_samples: torch.Tensor,
    history: dict,
    true_model=None,
    true_probs: torch.Tensor = None,
    true_gibbs_samples: torch.Tensor = None,
    save_path: str = None,
    title: str = None,
    max_points: int = 5000,
    show: bool = True,
):
    """
    Unified 5-panel evaluation dashboard for MoEMaxEntModel via
    plotting.plot_model_evaluation_dashboard (supports N <= 20 exact Z and N > 20 MC/rejection).
    """
    n = moe_model.n_neurons
    m = moe_model.rp_model.n_projections

    if save_path is None:
        save_path = os.path.join(str(MOE_PLOTS_DIR), f"moe_evaluation_N{n}_M{m}.png")
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    eval_samples = eval_samples.to(moe_model.device, dtype=torch.float32)

    with torch.no_grad():
        eval_sample_n = max(20000, eval_samples.shape[0]) if n > 20 else max(10000, eval_samples.shape[0])
        model_samples = moe_model.sample(n_samples=eval_sample_n)

        ais_info_str = ""
        if n <= 20:
            moe_log_z = float(moe_model.compute_log_partition_function().item())
            all_words = moe_model.all_words_tensor
        else:
            if moe_model.log_z is not None:
                moe_log_z = float(moe_model.log_z)
                ais_info_str = f"MC log(Z): {moe_log_z:.3f}"
            else:
                moe_log_z, se_log_z = moe_model.estimate_log_z()
                ais_info_str = f"MC log(Z): {moe_log_z:.3f} +/- {se_log_z:.3f}"
            all_words = None

        mean_g = float(moe_model.gate_probs(eval_samples).mean().item())

        resolved_true_probs = true_probs
        get_true_probs_fn = None
        if n <= 20 and resolved_true_probs is None and true_model is not None:
            true_lz = (
                true_model.log_z
                if getattr(true_model, "log_z", None) is not None
                else float(true_model.compute_log_partition_function().item())
            )
            resolved_true_probs = true_model.get_probabilities(all_words, log_z=true_lz)
        elif n > 20 and true_model is not None:
            if getattr(true_model, "log_z", None) is not None:
                true_lz = true_model.log_z
            elif hasattr(true_model, "estimate_log_z"):
                true_lz = true_model.estimate_log_z(eval_samples, k=200, M=500)[0]
            else:
                true_lz = true_model.approximate_z(eval_samples, k=200, M=500)[0]
                true_model.log_z = true_lz
            get_true_probs_fn = lambda pts: true_model.get_probabilities(pts, log_z=true_lz)
            if true_gibbs_samples is None:
                if hasattr(true_model, "sample_gibbs"):
                    true_gibbs_samples = true_model.sample_gibbs(
                        n_samples=max(20000, eval_samples.shape[0]),
                        n_chains=500,
                        burnin_sweeps=50,
                        separation_sweeps=3,
                    )
                else:
                    true_gibbs_samples = true_model.generate_gibbs_samples_batched(
                        n_samples=max(20000, eval_samples.shape[0]),
                        burnin=100,
                        separation=5,
                        samples_per_batch=10,
                    ).cpu()

    epochs_axis = list(range(1, len(history["train_nll"]) + 1))

    return plot_model_evaluation_dashboard(
        train_samples=eval_samples,
        model_gibbs_samples=model_samples,
        loss_history=history["train_nll"],
        marginal_distances=history["val_nll"],
        recorded_iterations=epochs_axis,
        get_model_probs_fn=lambda pts: moe_model.get_probabilities(pts, log_z=moe_log_z),
        get_model_log_probs_fn=lambda pts: moe_model.log_likelihood(pts, log_z=moe_log_z),
        model_info_str=f"MoE PW+RP (N = {n}, M = {m}, mean g = {mean_g:.3f})",
        true_probs=resolved_true_probs,
        true_gibbs_samples=true_gibbs_samples,
        get_true_probs_fn=get_true_probs_fn,
        all_words_tensor=all_words,
        ais_info_str=ais_info_str,
        loss_label="Gate Train NLL",
        dist_label="Gate Val NLL",
        max_points=max_points,
        save_path=save_path,
        title=title,
        show=show,
    )


def evaluate_moe_on_dataset(
    all_samples: torch.Tensor,
    dataset_label: str,
    save_prefix: str,
    true_model=None,
    true_probs: torch.Tensor = None,
    true_gibbs_samples: torch.Tensor = None,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    n_base_train: int = 10000,
    n_gate_train: int = 4000,
    n_gate_val: int = 2000,
    lr_base: float = 0.05,
    max_iterations: int = 1000,
    hidden_dim: int = 64,
    dropout: float = 0.1,
    gate_lr: float = 1e-3,
    gate_weight_decay: float = 1e-2,
    gate_batch_size: int = 2048,
    gate_epochs: int = 60,
    gate_patience: int = 12,
    show: bool = True,
):
    """
    Trains frozen PairwiseMEModel and RPModel on base_train, trains MoEMaxEntModel
    on held-out gate_train / gate_val, prints comparison metrics on held-out test_samples,
    and generates the unified 5-panel evaluation dashboard.
    """
    n_neurons = all_samples.shape[1]
    total_needed = n_base_train + n_gate_train + n_gate_val
    if all_samples.shape[0] <= total_needed:
        raise ValueError(
            f"Need > {total_needed} samples for disjoint splits, got {all_samples.shape[0]}."
        )

    base_train = all_samples[:n_base_train]
    gate_train = all_samples[n_base_train : n_base_train + n_gate_train]
    gate_val = all_samples[n_base_train + n_gate_train : total_needed]
    test_samples = all_samples[total_needed:]

    print(f"\n{'=' * 75}")
    print(f"MoE (Pairwise + RP) Evaluation: {dataset_label}")
    print(
        f"N={n_neurons}, M={model_n_projections}, indegree={indegree} | "
        f"splits: base={base_train.shape[0]}, gate_train={gate_train.shape[0]}, "
        f"gate_val={gate_val.shape[0]}, test={test_samples.shape[0]}"
    )
    print(f"{'=' * 75}")

    # 1. Train frozen PairwiseMEModel
    pw_model = PairwiseMEModel(n_neurons=n_neurons)
    pw_model.train_mcmc(base_train, lr=lr_base, iterations=max_iterations)

    # 2. Train frozen RPModel
    rp_model = RPModel(
        n_neurons=n_neurons,
        n_projections=model_n_projections,
        indegree=indegree,
    )
    rp_model.train_gibbs(base_train, lr=lr_base, max_iterations=max_iterations)

    with torch.no_grad():
        if n_neurons <= 20:
            log_z_pw = float(pw_model.compute_log_partition_function().item())
            log_z_rp = float(rp_model.compute_log_partition_function().item())
        else:
            log_z_pw, _, _ = pw_model.approximate_z(samples=base_train)
            log_z_rp, _, _ = rp_model.estimate_log_z(samples=base_train)

    # 3. Train MoE gate
    moe_model = MoEMaxEntModel(
        pw_model=pw_model,
        rp_model=rp_model,
        log_z_pw=log_z_pw,
        log_z_rp=log_z_rp,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    history = moe_model.train_gate(
        train_samples=gate_train,
        val_samples=gate_val,
        lr=gate_lr,
        weight_decay=gate_weight_decay,
        batch_size=gate_batch_size,
        epochs=gate_epochs,
        patience=gate_patience,
        verbose=True,
    )

    # 4. Evaluate on held-out test set
    with torch.no_grad():
        tx = test_samples.to(moe_model.device, dtype=torch.float32)
        lp_pw = pw_model.get_energies(tx) - log_z_pw
        lp_rp = rp_model.log_likelihood(tx, log_z=log_z_rp)
        lp_50 = torch.logaddexp(lp_pw, lp_rp) - math.log(2.0)
        lp_moe = moe_model.log_likelihood(tx)

        nll_pw = float((-lp_pw.mean()).item())
        nll_rp = float((-lp_rp.mean()).item())
        nll_50 = float((-lp_50.mean()).item())
        nll_moe = float((-lp_moe.mean()).item())

        g_vals = moe_model.gate_probs(tx)
        mean_g = float(g_vals.mean().item())
        std_g = float(g_vals.std().item())

        print(f"\n--- Held-Out Test Results: {dataset_label} ---")
        print(
            f"Test NLL [nats]: Pairwise={nll_pw:.5f} | RP={nll_rp:.5f} | "
            f"50/50={nll_50:.5f} | MoE={nll_moe:.5f}"
        )
        print(f"Gate g(x) on test: mean={mean_g:.4f} +/- {std_g:.4f} (1=PW, 0=RP)")

        if n_neurons <= 20:
            resolved_tp = true_probs
            if resolved_tp is None and true_model is not None:
                tlz = (
                    true_model.log_z
                    if getattr(true_model, "log_z", None) is not None
                    else float(true_model.compute_log_partition_function().item())
                )
                resolved_tp = true_model.get_probabilities(moe_model.all_words_tensor, log_z=tlz)
            if resolved_tp is not None:
                tp = resolved_tp.to(moe_model.device, dtype=torch.float32)
                mask = tp > 0
                all_w = moe_model.all_words_tensor
                all_lp_pw, all_lp_rp = moe_model._base_log_probs(all_w)
                all_lp_50 = torch.logaddexp(all_lp_pw, all_lp_rp) - math.log(2.0)
                all_lp_moe = moe_model.log_likelihood(all_w)
                log_tp = torch.log(tp[mask])
                kl_pw = float((tp[mask] * (log_tp - all_lp_pw[mask])).sum().item())
                kl_rp = float((tp[mask] * (log_tp - all_lp_rp[mask])).sum().item())
                kl_50 = float((tp[mask] * (log_tp - all_lp_50[mask])).sum().item())
                kl_moe = float((tp[mask] * (log_tp - all_lp_moe[mask])).sum().item())
                print(
                    f"Exact KL(P_true || P_model) [nats]: "
                    f"Pairwise={kl_pw:.5f} | RP={kl_rp:.5f} | 50/50={kl_50:.5f} | MoE={kl_moe:.5f}"
                )

    # 5. Generate unified 5-panel evaluation dashboard
    save_path = os.path.join(
        str(MOE_PLOTS_DIR),
        f"{save_prefix}_moe_N{n_neurons}_M{model_n_projections}.png",
    )
    metrics = plot_moe_summary(
        moe_model=moe_model,
        eval_samples=test_samples,
        history=history,
        true_model=true_model,
        true_probs=true_probs,
        true_gibbs_samples=true_gibbs_samples,
        save_path=save_path,
        title=f"MoE PW+RP on {dataset_label} (N = {n_neurons}, M = {model_n_projections})",
        show=show,
    )

    return {
        "pw_model": pw_model,
        "rp_model": rp_model,
        "moe_model": moe_model,
        "history": history,
        "metrics": metrics,
    }


def test_moe_on_rp_data(
    n_neurons: int = 20,
    true_n_projections: int = 200,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    num_train_samples: int = 10000,
    num_gate_train: int = 4000,
    num_gate_val: int = 2000,
    num_test_samples: int = 6000,
    max_iterations: int = 1000,
    lr: float = 0.05,
    hidden_dim: int = 64,
    show: bool = True,
):
    """
    Test MoEMaxEntModel on data generated from an RPModel (unmatched A).
    """
    total_samples = num_train_samples + num_gate_train + num_gate_val + num_test_samples
    all_samples, true_model = generate_rp_distribution(
        n_neurons=n_neurons,
        n_projections=true_n_projections,
        indegree=indegree,
        num_samples=total_samples,
        use_gibbs=(n_neurons > 20),
    )
    return evaluate_moe_on_dataset(
        all_samples=all_samples,
        dataset_label=f"RP-Generated Data (M_true={true_n_projections}, unmatched A)",
        save_prefix=f"rp_data_Mtrue{true_n_projections}",
        true_model=true_model,
        model_n_projections=model_n_projections,
        indegree=indegree,
        n_base_train=num_train_samples,
        n_gate_train=num_gate_train,
        n_gate_val=num_gate_val,
        lr_base=lr,
        max_iterations=max_iterations,
        hidden_dim=hidden_dim,
        show=show,
    )


def test_moe_on_mixed_3rd_degree_boltzmann(
    n_neurons: int = 20,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    num_train_samples: int = 10000,
    num_gate_train: int = 4000,
    num_gate_val: int = 2000,
    num_test_samples: int = 6000,
    C: float = 0.8,
    h_base: float = -2.2,
    j_base: float = None,
    max_iterations: int = 1000,
    lr: float = 0.05,
    hidden_dim: int = 64,
    show: bool = True,
):
    """
    Test MoEMaxEntModel on the mixed 2nd + 3rd-degree parity Boltzmann distribution
    (the ~70% I_2 regime).
    """
    total_samples = num_train_samples + num_gate_train + num_gate_val + num_test_samples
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
        sampled_indices = torch.multinomial(true_probs, num_samples=total_samples, replacement=True)
        all_samples = patterns[sampled_indices]
        true_b3 = None
    else:
        true_b3 = Boltzmann3DegreeModel(n_neurons=n_neurons, parameters=params_mixed)
        all_samples = true_b3.sample_gibbs(
            n_samples=total_samples, n_chains=500, burnin_sweeps=50, separation_sweeps=3
        )
        true_probs = None

    return evaluate_moe_on_dataset(
        all_samples=all_samples,
        dataset_label="Mixed 3rd-Degree Boltzmann Data (~70% I_2)",
        save_prefix="mixed_3rd_degree_boltzmann",
        true_model=true_b3,
        true_probs=true_probs,
        model_n_projections=model_n_projections,
        indegree=indegree,
        n_base_train=num_train_samples,
        n_gate_train=num_gate_train,
        n_gate_val=num_gate_val,
        lr_base=lr,
        max_iterations=max_iterations,
        hidden_dim=hidden_dim,
        show=show,
    )


def test_moe_from_v1_v2_checkpoint(
    checkpoint_path: str,
    region: str = None,
    num_train_samples: int = None,
    num_gate_train: int = 20000,
    num_gate_val: int = 5000,
    num_test_samples: int = None,
    gibbs_n_samples: int = 50000,
    hidden_dim: int = 64,
    dropout: float = 0.1,
    gate_lr: float = 1e-3,
    gate_weight_decay: float = 1e-2,
    gate_batch_size: int = 2048,
    gate_epochs: int = 60,
    gate_patience: int = 12,
    mat_path: str = str(MAT_DATA_DIR / "rasters_V1_V2.mat"),
    seed: int = None,
    save_checkpoint: bool = True,
    show: bool = True,
):
    """
    Load pre-trained frozen RPModel & PairwiseMEModel from a V1/V2 .pt checkpoint,
    train ONLY the MoE gate on held-out gate splits, save the gate checkpoint, and
    evaluate on held-out test samples using plot_single_model_test_dashboard.
    """
    rp_model, pw_model, meta = load_trained_models(checkpoint_path)
    if pw_model is None:
        raise ValueError(f"Checkpoint {checkpoint_path} does not contain a PairwiseMEModel.")

    region_key = (region or meta.get("region", "v1")).strip().lower()
    region_upper = region_key.upper()
    n_train = num_train_samples if num_train_samples is not None else meta.get("num_train_samples", 10000)
    used_seed = seed if seed is not None else meta.get("seed", 42)
    n = rp_model.n_neurons
    m = rp_model.n_projections

    train_samples, remaining_samples = load_v1_v2_raster(
        region=region_key,
        mat_path=mat_path,
        num_train_samples=n_train,
        num_test_samples=None,
        shuffle=True,
        seed=used_seed,
    )

    needed_gate = num_gate_train + num_gate_val
    if remaining_samples.shape[0] <= needed_gate:
        raise ValueError(
            f"Not enough held-out samples ({remaining_samples.shape[0]}) for gate_train+gate_val={needed_gate}."
        )

    gate_train = remaining_samples[:num_gate_train]
    gate_val = remaining_samples[num_gate_train:needed_gate]
    test_samples = remaining_samples[needed_gate:]
    if num_test_samples is not None:
        test_samples = test_samples[:num_test_samples]

    print(f"\n{'=' * 75}")
    print(f"MoE From Checkpoint ({region_upper}): {checkpoint_path}")
    print(
        f"N={n}, M={m} | base_train={train_samples.shape[0]}, "
        f"gate_train={gate_train.shape[0]}, gate_val={gate_val.shape[0]}, test={test_samples.shape[0]}"
    )
    print(f"Loaded log_z_pw={pw_model.log_z}, log_z_rp={rp_model.log_z}")
    print(f"{'=' * 75}")

    moe_model = MoEMaxEntModel(
        pw_model=pw_model,
        rp_model=rp_model,
        log_z_pw=getattr(pw_model, "log_z", None),
        log_z_rp=getattr(rp_model, "log_z", None),
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    history = moe_model.train_gate(
        train_samples=gate_train,
        val_samples=gate_val,
        lr=gate_lr,
        weight_decay=gate_weight_decay,
        batch_size=gate_batch_size,
        epochs=gate_epochs,
        patience=gate_patience,
        n_mc_samples=gibbs_n_samples,
        verbose=True,
    )

    if save_checkpoint:
        ckpt_dir = str(COMBINED_MOE_CHECKPOINTS_DIR)
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_out = os.path.join(ckpt_dir, f"moe_gate_{region_key}_N{n}_M{m}.pt")
        torch.save(
            {
                "gate_state_dict": moe_model.gate_net.state_dict(),
                "hidden_dim": hidden_dim,
                "dropout": dropout,
                "log_z": moe_model.log_z,
                "log_z_pw": moe_model.log_z_pw,
                "log_z_rp": moe_model.log_z_rp,
                "base_checkpoint_path": checkpoint_path,
                "history": history,
            },
            ckpt_out,
        )
        print(f"Saved MoE gate checkpoint to: {ckpt_out}")

    with torch.no_grad():
        tx = test_samples.to(moe_model.device, dtype=torch.float32)
        lp_pw = pw_model.get_energies(tx) - moe_model.log_z_pw
        lp_rp = rp_model.log_likelihood(tx, log_z=moe_model.log_z_rp)
        lp_50 = torch.logaddexp(lp_pw, lp_rp) - math.log(2.0)
        lp_moe = moe_model.log_likelihood(tx)

        g_vals = moe_model.gate_probs(tx)
        mean_g = float(g_vals.mean().item())
        std_g = float(g_vals.std().item())

        ln10 = math.log(10.0)
        print(f"\n=== {region_upper} MoE Held-Out Test (T_test={test_samples.shape[0]}) ===")
        print(
            f"Test NLL [nats]: Pairwise={float((-lp_pw.mean()).item()):.5f} | "
            f"RP={float((-lp_rp.mean()).item()):.5f} | "
            f"50/50={float((-lp_50.mean()).item()):.5f} | "
            f"MoE={float((-lp_moe.mean()).item()):.5f}"
        )
        print(
            f"Test E[log10 P]: Pairwise={float((lp_pw.mean() / ln10).item()):.4f} | "
            f"RP={float((lp_rp.mean() / ln10).item()):.4f} | "
            f"50/50={float((lp_50.mean() / ln10).item()):.4f} | "
            f"MoE={float((lp_moe.mean() / ln10).item()):.4f}"
        )
        print(f"Gate g(x) on test: mean={mean_g:.4f} +/- {std_g:.4f} (1=PW, 0=RP)")

        moe_samples = moe_model.sample(n_samples=gibbs_n_samples)

    os.makedirs(str(MOE_PLOTS_DIR), exist_ok=True)
    test_path = os.path.join(str(MOE_PLOTS_DIR), f"neural_{region_key}_moe_test_N{n}_M{m}.png")
    test_metrics = plot_single_model_test_dashboard(
        test_samples=test_samples.to(moe_model.device),
        model_gibbs_samples=moe_samples,
        get_model_log_probs_fn=lambda pts: moe_model.log_likelihood(pts.to(moe_model.device)),
        model_info_str=f"MoE PW+RP (N = {n}, M = {m}, mean g = {mean_g:.3f})",
        train_samples=train_samples,
        ais_info_str=f"MC log(Z): {moe_model.log_z:.3f}",
        save_path=test_path,
        title=f"MoE PW+RP Held-Out Test on Neural Data ({region_upper}) (N = {n}, M = {m})",
        show=show,
    )

    return {
        "pw_model": pw_model,
        "rp_model": rp_model,
        "moe_model": moe_model,
        "history": history,
        "test_metrics": test_metrics,
    }


def plot_v1_v2_three_model_comparison_from_checkpoint(
    base_checkpoint_path: str,
    moe_gate_checkpoint_path: str,
    region: str = None,
    num_train_samples: int = None,
    num_gate_train: int = 20000,
    num_gate_val: int = 5000,
    num_test_samples: int = None,
    gibbs_n_samples: int = 50000,
    mat_path: str = str(MAT_DATA_DIR / "rasters_V1_V2.mat"),
    seed: int = None,
    save_path: str = None,
    show: bool = True,
):
    """
    Load saved RP, Pairwise, and MoE gate checkpoints (no retraining) and plot
    the 3-model spike-count LL comparison and P(K) against the held-out test set.
    """
    rp_model, pw_model, meta = load_trained_models(base_checkpoint_path)
    if pw_model is None:
        raise ValueError(f"Checkpoint {base_checkpoint_path} does not contain a PairwiseMEModel.")

    gate_ckpt = torch.load(moe_gate_checkpoint_path, map_location="cpu", weights_only=False)
    moe_model = MoEMaxEntModel(
        pw_model=pw_model,
        rp_model=rp_model,
        log_z_pw=gate_ckpt.get("log_z_pw", getattr(pw_model, "log_z", None)),
        log_z_rp=gate_ckpt.get("log_z_rp", getattr(rp_model, "log_z", None)),
        hidden_dim=gate_ckpt.get("hidden_dim", 64),
        dropout=gate_ckpt.get("dropout", 0.1),
    )
    moe_model.gate_net.load_state_dict(gate_ckpt["gate_state_dict"])
    moe_model.gate_net.to(moe_model.device)
    moe_model.log_z = gate_ckpt.get("log_z", None)

    region_key = (region or meta.get("region", "v1")).strip().lower()
    region_upper = region_key.upper()
    n_train = num_train_samples if num_train_samples is not None else meta.get("num_train_samples", 10000)
    used_seed = seed if seed is not None else meta.get("seed", 42)
    n = rp_model.n_neurons
    m = rp_model.n_projections

    _, remaining_samples = load_v1_v2_raster(
        region=region_key,
        mat_path=mat_path,
        num_train_samples=n_train,
        num_test_samples=None,
        shuffle=True,
        seed=used_seed,
    )
    test_samples = remaining_samples[num_gate_train + num_gate_val :]
    if num_test_samples is not None:
        test_samples = test_samples[:num_test_samples]

    with torch.no_grad():
        rp_gibbs = rp_model.sample_gibbs(
            n_samples=gibbs_n_samples,
            n_chains=500,
            burnin_sweeps=50,
            separation_sweeps=3,
        ).cpu()
        pw_gibbs = pw_model.generate_gibbs_samples_batched(
            n_samples=gibbs_n_samples,
            burnin=100,
            separation=5,
            samples_per_batch=10,
        ).cpu()
        moe_samples = moe_model.sample(
            n_samples=gibbs_n_samples,
            samples_pw=pw_gibbs,
            samples_rp=rp_gibbs,
        ).cpu()

        if moe_model.log_z is None:
            moe_model.estimate_log_z(samples_pw=pw_gibbs, samples_rp=rp_gibbs)

    if save_path is None:
        save_path = os.path.join(
            str(MOE_PLOTS_DIR),
            f"neural_{region_key}_3model_pk_comparison_N{n}_M{m}.png",
        )

    return plot_three_model_spike_count_and_pk(
        test_samples=test_samples,
        rp_gibbs_samples=rp_gibbs,
        pw_gibbs_samples=pw_gibbs,
        moe_samples=moe_samples,
        get_rp_log_probs_fn=lambda pts: rp_model.log_likelihood(pts.to(rp_model.device), log_z=moe_model.log_z_rp),
        get_pw_log_probs_fn=lambda pts: pw_model.get_energies(pts.to(pw_model.device)) - moe_model.log_z_pw,
        get_moe_log_probs_fn=lambda pts: moe_model.log_likelihood(pts.to(moe_model.device)),
        rp_label=f"RP (M={m})",
        pw_label="Pairwise",
        moe_label="MoE (PW+RP)",
        save_path=save_path,
        title=f"Neural Data ({region_upper}): RP vs Pairwise vs MoE (N={n}, M={m}, T_test={test_samples.shape[0]:,})",
        show=show,
    )


def plot_v1_all_models_pk_comparison_from_checkpoints(
    base_checkpoint_path: str = "experiments/02_rp/checkpoints/neural_v1_gibbs_N97_M2500_indeg5_T10000_lr0p05_it1000.pt",
    combined_checkpoint_path: str = "experiments/03_combined_and_moe/checkpoints/neural_v1_combined_gibbs_N97_M2500_indeg5_T50000_lr0p05_it1000.pt",
    moe_gate_checkpoint_path: str = "experiments/03_combined_and_moe/checkpoints/moe_gate_v1_N97_M2500.pt",
    region: str = "v1",
    num_train_samples: int = 10000,
    num_gate_train: int = 20000,
    num_gate_val: int = 5000,
    num_test_samples: int = 250000,
    gibbs_n_samples: int = 250000,
    gibbs_n_chains: int = 2000,
    burnin_sweeps: int = 50,
    separation_sweeps: int = 3,
    sample_chunk: int = 250000,
    mat_path: str = str(MAT_DATA_DIR / "rasters_V1_V2.mat"),
    seed: int = 42,
    save_path: str = None,
    show: bool = True,
):
    """
    Load the saved V1 checkpoints (no retraining) for RP, Pairwise, Combined PW+RP,
    and MoE PW+RP, draw `gibbs_n_samples` from each model on GPU/CPU, and plot
    their Population Synchrony P(K) curves against the exact same held-out test set.
    """
    import time
    import matplotlib.pyplot as plt

    # 1. Load RP + Pairwise (10k train)
    rp_model, pw_model, meta = load_trained_models(base_checkpoint_path)
    if pw_model is None:
        raise ValueError(f"Checkpoint {base_checkpoint_path} does not contain a PairwiseMEModel.")

    # 2. Load Combined PW+RP (pass given_A & theta so connected_projections matches saved A!)
    comb_ckpt = torch.load(combined_checkpoint_path, map_location="cpu", weights_only=False)
    comb_cfg = comb_ckpt["combined_config"]
    comb_sd = comb_ckpt["combined_state_dict"]
    combined_model = CombinedMERPModel(
        n_neurons=comb_cfg["n_neurons"],
        n_projections=comb_cfg["n_projections"],
        indegree=comb_cfg["indegree"],
        given_A=comb_sd["A"],
        theta=comb_sd["theta"],
    )
    combined_model.load_state_dict(comb_sd)
    combined_model.to(combined_model.device)
    combined_model.log_z = comb_cfg.get("log_z", None)
    combined_model.eval()

    # 3. Load MoE gate (10k base + 40k gate = 50k)
    gate_ckpt = torch.load(moe_gate_checkpoint_path, map_location="cpu", weights_only=False)
    moe_model = MoEMaxEntModel(
        pw_model=pw_model,
        rp_model=rp_model,
        log_z_pw=gate_ckpt.get("log_z_pw", getattr(pw_model, "log_z", None)),
        log_z_rp=gate_ckpt.get("log_z_rp", getattr(rp_model, "log_z", None)),
        hidden_dim=gate_ckpt.get("hidden_dim", 64),
        dropout=gate_ckpt.get("dropout", 0.1),
    )
    moe_model.gate_net.load_state_dict(gate_ckpt["gate_state_dict"])
    moe_model.gate_net.to(moe_model.device)
    moe_model.log_z = gate_ckpt.get("log_z", None)
    moe_model.eval()

    # 4. Load exact same held-out test set
    region_key = (region or meta.get("region", "v1")).strip().lower()
    region_upper = region_key.upper()
    n = rp_model.n_neurons
    m = rp_model.n_projections

    _, remaining_samples = load_v1_v2_raster(
        region=region_key,
        mat_path=mat_path,
        num_train_samples=num_train_samples,
        num_test_samples=None,
        shuffle=True,
        seed=seed,
    )
    test_samples = remaining_samples[num_gate_train + num_gate_val :]
    if num_test_samples is not None:
        test_samples = test_samples[:num_test_samples]
    t_test = test_samples.shape[0]
    print(f"Loaded {region_upper} held-out test set: N={n}, T_test={t_test:,} | Sampling S={gibbs_n_samples:,} per model...")

    # 5. Sample from all 4 models in low-VRAM chunks, accumulating ONLY K histograms!
    def _count_k_int(x: torch.Tensor) -> np.ndarray:
        k_vals = x.sum(dim=1).long().cpu().numpy()
        return np.bincount(k_vals, minlength=n + 1)[: n + 1].astype(np.int64)

    def _count_k(x: torch.Tensor) -> np.ndarray:
        counts = _count_k_int(x).astype(np.float64)
        return counts / max(counts.sum(), 1.0)

    p_test = _count_k(test_samples)

    counts_pw = np.zeros(n + 1, dtype=np.int64)
    counts_rp = np.zeros(n + 1, dtype=np.int64)
    counts_comb = np.zeros(n + 1, dtype=np.int64)
    counts_moe = np.zeros(n + 1, dtype=np.int64)

    n_chunks = (gibbs_n_samples + sample_chunk - 1) // sample_chunk
    t_pw = t_rp = t_comb = t_moe = 0.0

    with torch.no_grad():
        done = 0
        for ci in range(n_chunks):
            cur = min(sample_chunk, gibbs_n_samples - done)
            t0 = time.time()
            pw_c = pw_model.generate_gibbs_samples_batched(
                n_samples=cur,
                burnin=burnin_sweeps,
                separation=separation_sweeps,
                samples_per_batch=10,
            ).cpu()
            t_pw += time.time() - t0
            counts_pw += _count_k_int(pw_c)

            t0 = time.time()
            rp_c = rp_model.sample_gibbs(
                n_samples=cur,
                n_chains=gibbs_n_chains,
                burnin_sweeps=burnin_sweeps,
                separation_sweeps=separation_sweeps,
            ).cpu()
            t_rp += time.time() - t0
            counts_rp += _count_k_int(rp_c)

            t0 = time.time()
            comb_c = combined_model.sample_gibbs(
                n_samples=cur,
                n_chains=gibbs_n_chains,
                burnin_sweeps=burnin_sweeps,
                separation_sweeps=separation_sweeps,
            ).cpu()
            t_comb += time.time() - t0
            counts_comb += _count_k_int(comb_c)

            t0 = time.time()
            moe_c = moe_model.sample(
                n_samples=cur,
                samples_pw=pw_c,
                samples_rp=rp_c,
            ).cpu()
            t_moe += time.time() - t0
            counts_moe += _count_k_int(moe_c)

            del pw_c, rp_c, comb_c, moe_c
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            done += cur
            print(f"  Chunk {ci + 1}/{n_chunks}: {done:,}/{gibbs_n_samples:,} done "
                  f"(PW {t_pw:.0f}s | RP {t_rp:.0f}s | Comb {t_comb:.0f}s | MoE {t_moe:.0f}s)")

    p_pw = counts_pw.astype(np.float64) / max(counts_pw.sum(), 1.0)
    p_rp = counts_rp.astype(np.float64) / max(counts_rp.sum(), 1.0)
    p_comb = counts_comb.astype(np.float64) / max(counts_comb.sum(), 1.0)
    p_moe = counts_moe.astype(np.float64) / max(counts_moe.sum(), 1.0)

    # 6. Plot all 5 curves
    k_grid = np.arange(n + 1)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    def _plot_curve(p, label, color, marker, ls, lw=1.7, ms=4.5, zorder=3):
        mask = p > 0
        ax.plot(
            k_grid[mask], p[mask],
            color=color, marker=marker, linestyle=ls, linewidth=lw,
            markersize=ms, label=label, zorder=zorder,
        )

    _plot_curve(p_test, f"Test Data $P(K)$ ($T = {t_test:,}$)", "black", "o", "-", lw=2.0, ms=4.5, zorder=6)
    _plot_curve(p_comb, f"Combined PW+RP (50k train, $S = {gibbs_n_samples:,}$)", "#2ca02c", "D", "-", lw=1.8, ms=4.0, zorder=5)
    _plot_curve(p_moe, f"MoE PW+RP (10k+40k, $S = {gibbs_n_samples:,}$)", "#9467bd", "P", "--", lw=1.8, ms=4.8, zorder=4)
    _plot_curve(p_rp, f"RP ($M={m}$, 10k train, $S = {gibbs_n_samples:,}$)", "#1f77b4", "s", "--", lw=1.6, ms=4.0, zorder=3)
    _plot_curve(p_pw, f"Pairwise (10k train, $S = {gibbs_n_samples:,}$)", "#ff7f0e", "^", ":", lw=1.6, ms=4.5, zorder=2)

    ax.set_yscale("log")
    max_k_obs = int(np.max(np.where((p_test > 0) | (p_comb > 0) | (p_moe > 0) | (p_rp > 0) | (p_pw > 0))[0]))
    ax.set_xlim(-0.5, min(n, max_k_obs + 3))
    min_nonzero = min(p[p > 0].min() for p in [p_test, p_comb, p_moe, p_rp, p_pw])
    ax.set_ylim(min_nonzero * 0.5, max(p_test.max(), p_pw.max()) * 1.6)
    ax.set_xlabel(r"Spike Count $K = \sum_i x_i$", fontsize=12)
    ax.set_ylabel(r"Probability $P(K)$ (log scale)", fontsize=12)
    ax.set_title(
        f"{region_upper} Population Synchrony $P(K)$: Test vs. All Models ($S = {gibbs_n_samples:,}$ samples/model)",
        fontsize=12.5, fontweight="bold",
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.92)
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(
            str(COMBINED_PLOTS_DIR),
            f"neural_{region_key}_pk_all_models_comparison_N{n}_M{m}_S{gibbs_n_samples}.png",
        )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved P(K) all-models comparison plot to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "k": k_grid,
        "p_test": p_test,
        "p_pw": p_pw,
        "p_rp": p_rp,
        "p_comb": p_comb,
        "p_moe": p_moe,
        "save_path": save_path,
    }


def plot_v1_all_models_pk_from_checkpoints(
    base_checkpoint_path: str = str(RP_CHECKPOINTS_DIR / "neural_v1_gibbs_N97_M2500_indeg5_T10000_lr0p05_it1000.pt"),
    combined_checkpoint_path: str = str(COMBINED_MOE_CHECKPOINTS_DIR / "neural_v1_combined_gibbs_N97_M2500_indeg5_T50000_lr0p05_it1000.pt"),
    moe_gate_checkpoint_path: str = str(COMBINED_MOE_CHECKPOINTS_DIR / "moe_gate_v1_N97_M2500.pt"),
    region: str = "v1",
    num_train_samples: int = 10000,
    num_gate_train: int = 20000,
    num_gate_val: int = 5000,
    num_test_samples: int = 250000,
    gibbs_n_samples: int = 250000,
    n_chains: int = 2500,
    burnin_sweeps: int = 50,
    separation_sweeps: int = 3,
    mat_path: str = str(MAT_DATA_DIR / "rasters_V1_V2.mat"),
    seed: int = 42,
    save_path: str = None,
    show: bool = True,
):
    """
    Load the exact saved V1 checkpoints (RP, Pairwise, Combined PW+RP, and MoE gate)
    with NO retraining, draw `gibbs_n_samples` samples from each model using fast
    batched Gibbs/MC sampling, and plot P(K) (log scale) vs. the held-out test set.
    """
    import time
    import matplotlib.pyplot as plt

    t0 = time.time()
    region_key = region.strip().lower()
    region_upper = region_key.upper()

    # 1. Load RP & Pairwise base checkpoint
    rp_model, pw_model, meta = load_trained_models(base_checkpoint_path)
    if pw_model is None:
        raise ValueError(f"Checkpoint {base_checkpoint_path} does not contain a PairwiseMEModel.")
    n = rp_model.n_neurons
    m = rp_model.n_projections

    # 2. Load Combined PW+RP checkpoint
    comb_ckpt = torch.load(combined_checkpoint_path, map_location="cpu", weights_only=False)
    comb_cfg = comb_ckpt["combined_config"]
    combined_model = CombinedMERPModel(
        n_neurons=comb_cfg["n_neurons"],
        n_projections=comb_cfg["n_projections"],
        indegree=comb_cfg["indegree"],
    )
    combined_model.load_state_dict(comb_ckpt["combined_state_dict"])
    combined_model.to(combined_model.device)
    combined_model.log_z = comb_cfg.get("log_z", None)

    # 3. Load MoE gate checkpoint (wrapping the frozen RP & Pairwise models)
    gate_ckpt = torch.load(moe_gate_checkpoint_path, map_location="cpu", weights_only=False)
    moe_model = MoEMaxEntModel(
        pw_model=pw_model,
        rp_model=rp_model,
        log_z_pw=gate_ckpt.get("log_z_pw", getattr(pw_model, "log_z", None)),
        log_z_rp=gate_ckpt.get("log_z_rp", getattr(rp_model, "log_z", None)),
        hidden_dim=gate_ckpt.get("hidden_dim", 64),
        dropout=gate_ckpt.get("dropout", 0.1),
    )
    moe_model.gate_net.load_state_dict(gate_ckpt["gate_state_dict"])
    moe_model.gate_net.to(moe_model.device)
    moe_model.log_z = gate_ckpt.get("log_z", None)

    # 4. Load the exact same held-out test split
    _, remaining_samples = load_v1_v2_raster(
        region=region_key,
        mat_path=mat_path,
        num_train_samples=num_train_samples,
        num_test_samples=None,
        shuffle=True,
        seed=seed,
    )
    test_samples = remaining_samples[num_gate_train + num_gate_val :]
    if num_test_samples is not None:
        test_samples = test_samples[:num_test_samples]
    t_test = int(test_samples.shape[0])
    print(
        f"Loaded all 4 saved {region_upper} models (N={n}, M={m}) and {t_test:,} held-out test samples "
        f"in {time.time() - t0:.1f}s. Drawing {gibbs_n_samples:,} samples per model..."
    )

    # 5. Fast batched Gibbs / MC sampling for each model
    def _sample_rp_like(model, label):
        ts = time.time()
        out = model.sample_gibbs(
            n_samples=gibbs_n_samples,
            n_chains=n_chains,
            burnin_sweeps=burnin_sweeps,
            separation_sweeps=separation_sweeps,
        ).cpu()
        print(f"  [{label}] sampled {out.shape[0]:,} in {time.time() - ts:.1f}s")
        return out

    with torch.no_grad():
        rp_gibbs = _sample_rp_like(rp_model, f"RP M={m}")
        comb_gibbs = _sample_rp_like(combined_model, "Combined PW+RP")

        ts = time.time()
        pw_gibbs = pw_model.generate_gibbs_samples_batched(
            n_samples=gibbs_n_samples,
            burnin=100,
            separation=5,
            samples_per_batch=10,
        ).cpu()
        print(f"  [Pairwise] sampled {pw_gibbs.shape[0]:,} in {time.time() - ts:.1f}s")

        ts = time.time()
        moe_samples = moe_model.sample(
            n_samples=gibbs_n_samples,
            samples_pw=pw_gibbs,
            samples_rp=rp_gibbs,
        ).cpu()
        print(f"  [MoE PW+RP] sampled {moe_samples.shape[0]:,} in {time.time() - ts:.1f}s")

    # 6. Compute empirical P(K) for all 5 curves
    def _pk(samples):
        k_vals = samples.sum(dim=1).long().cpu().numpy()
        counts = np.bincount(k_vals, minlength=n + 1).astype(np.float64)
        return counts / counts.sum(), int(k_vals.max())

    k_grid = np.arange(n + 1)
    pk_test, max_k_test = _pk(test_samples)
    pk_comb, max_k_comb = _pk(comb_gibbs)
    pk_moe, max_k_moe = _pk(moe_samples)
    pk_rp, max_k_rp = _pk(rp_gibbs)
    pk_pw, max_k_pw = _pk(pw_gibbs)

    print(
        f"\nMax observed K (sampling floor 1/S): "
        f"Test={max_k_test} (floor={1/t_test:.2e}) | "
        f"Comb={max_k_comb} | MoE={max_k_moe} | RP={max_k_rp} | PW={max_k_pw} (floor={1/gibbs_n_samples:.2e})"
    )

    # 7. Plot matching the original V1 all-models P(K) style
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    curves = [
        (pk_test, f"Test Data $P(K)$ ($T={t_test:,}$)", "black", "o", "-", 2.0, 4.5, 5),
        (pk_comb, f"Combined PW+RP (50k train, $S={gibbs_n_samples:,}$)", "#2ca02c", "D", "-", 1.8, 4.2, 4),
        (pk_moe, f"MoE PW+RP (10k+40k, $S={gibbs_n_samples:,}$)", "#9467bd", "P", "--", 1.7, 5.0, 3),
        (pk_rp, f"RP ($M={m}$, 10k train, $S={gibbs_n_samples:,}$)", "#1f77b4", "s", "--", 1.6, 4.0, 2),
        (pk_pw, f"Pairwise (10k train, $S={gibbs_n_samples:,}$)", "#ff7f0e", "^", ":", 1.6, 4.5, 1),
    ]
    max_k_plot = max(max_k_test, max_k_comb, max_k_moe, max_k_rp, max_k_pw, 60)
    for pk, label, color, marker, ls, lw, ms, zo in curves:
        ax.plot(k_grid, np.where(pk > 0, pk, np.nan), label=label, color=color, marker=marker,
                linestyle=ls, linewidth=lw, markersize=ms, zorder=zo)
        # Drop vertical stem for zero entries adjacent to nonzero tail so gaps are clear
        nonzero = np.where(pk > 0)[0]
        if nonzero.size > 0:
            ax.vlines(nonzero, 1e-7, pk[nonzero], color=color, alpha=0.12, linewidth=0.8, zorder=0)

    ax.set_yscale("log")
    min_floor = min(1.0 / t_test, 1.0 / gibbs_n_samples)
    ax.set_ylim(min_floor * 0.45, 0.25)
    ax.set_xlim(-0.6, min(n, max_k_plot + 2))
    ax.set_xlabel(r"Spike Count $K = \sum_i x_i$", fontsize=12)
    ax.set_ylabel(r"Probability $P(K)$ (log scale)", fontsize=12)
    ax.set_title(
        f"{region_upper} Population Synchrony $P(K)$: High-Sample Tail Comparison ($S={gibbs_n_samples:,}$/model)",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=9.2, framealpha=0.92)
    plt.tight_layout()

    if save_path is None:
        s_tag = f"{gibbs_n_samples // 1000}k" if gibbs_n_samples >= 1000 else str(gibbs_n_samples)
        save_path = os.path.join(
            str(COMBINED_PLOTS_DIR),
            f"neural_{region_key}_pk_all_models_comparison_N{n}_M{m}_S{s_tag}.png",
        )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved high-sample P(K) comparison to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "k_grid": k_grid,
        "pk_test": pk_test,
        "pk_combined": pk_comb,
        "pk_moe": pk_moe,
        "pk_rp": pk_rp,
        "pk_pairwise": pk_pw,
        "save_path": save_path,
    }


def run_v1_rp_matched_combined_and_pk_comparison(
    base_checkpoint_path: str = str(RP_CHECKPOINTS_DIR / "neural_v1_gibbs_N97_M2500_indeg5_T10000_lr0p05_it1000.pt"),
    combined_checkpoint_path: str = str(COMBINED_MOE_CHECKPOINTS_DIR / "neural_v1_combined_gibbs_N97_M2500_indeg5_T50000_lr0p05_it1000.pt"),
    moe_gate_checkpoint_path: str = str(COMBINED_MOE_CHECKPOINTS_DIR / "moe_gate_v1_N97_M2500.pt"),
    rp_matched_checkpoint_path: str = str(RP_CHECKPOINTS_DIR / "neural_v1_rp_matched_comb_N97_M7253_indeg5_T50000_lr0p05_it1000.pt"),
    region: str = "v1",
    matched_n_projections: int = 7253,   # 4,753 (PW) + 2,500 (RP) = 7,253 params
    indegree: float = 5.0,
    num_train_samples: int = 50000,
    num_train_base: int = 10000,
    num_gate_train: int = 20000,
    num_gate_val: int = 5000,
    num_test_samples: int = 300000,
    lr: float = 0.05,
    max_iterations: int = 1000,
    gibbs_n_samples: int = 250000,
    gibbs_n_chains: int = 2000,
    burnin_sweeps: int = 50,
    separation_sweeps: int = 3,
    sample_chunk: int = 250000,
    mat_path: str = str(MAT_DATA_DIR / "rasters_V1_V2.mat"),
    seed: int = 42,
    load_if_exists: bool = True,
    save_path: str = None,
    show: bool = True,
):
    """
    Parameter- & data-matched control on V1 (N=97):
      1. Train (or load if checkpoint exists) a pure RPModel with M = 7,253 projections
         (exact same parameter count as Combined PW+RP: 4,753 + 2,500 = 7,253) on the
         exact same 50,000 training samples (seed=42) and estimate log Z via AIS.
      2. Evaluate held-out KL(Test || RP_7253) and Test E[log10 P] on the exact same
         held-out test set.
      3. Load the 4 already-saved V1 models (no retraining) and plot P(K) (low-VRAM
         chunked sampling) comparing all 5 models + Test Data.
    """
    import time
    import matplotlib.pyplot as plt
    from src.rp_model import RPModel

    region_key = region.strip().lower()
    region_upper = region_key.upper()

    # 1. Exact same shuffled split (seed=42): first 50k train, then remaining held-out test
    train_50k, test_after_50k = load_v1_v2_raster(
        region=region_key,
        mat_path=mat_path,
        num_train_samples=num_train_samples,
        num_test_samples=None,
        shuffle=True,
        seed=seed,
    )
    _, remaining_after_10k = load_v1_v2_raster(
        region=region_key,
        mat_path=mat_path,
        num_train_samples=num_train_base,
        num_test_samples=None,
        shuffle=True,
        seed=seed,
    )
    offset = max(num_train_samples - num_train_base, num_gate_train + num_gate_val)
    test_samples = remaining_after_10k[offset:]
    if num_test_samples is not None:
        test_samples = test_samples[:num_test_samples]
    n = train_50k.shape[1]
    t_test = test_samples.shape[0]
    print(f"Loaded {region_upper}: N={n}, T_train={train_50k.shape[0]:,}, T_test={t_test:,} (seed={seed})")

    # 2. Train (or load) pure RPModel with M = matched_n_projections on 50k samples
    if load_if_exists and os.path.exists(rp_matched_checkpoint_path):
        print(f"Loading existing matched RP checkpoint: {rp_matched_checkpoint_path}")
        ck = torch.load(rp_matched_checkpoint_path, map_location="cpu", weights_only=False)
        rc = ck["rp_config"]
        rsd = ck["rp_state_dict"]
        rp_matched = RPModel(
            n_neurons=rc["n_neurons"],
            n_projections=rc["n_projections"],
            indegree=rc["indegree"],
            given_A=rsd["A"],
            theta=rsd["theta"],
        )
        rp_matched.load_state_dict(rsd)
        rp_matched.log_z = rc.get("log_z", None)
        rp_matched.to(rp_matched.device)
        rp_matched.eval()
    else:
        print(f"Training pure RPModel (N={n}, M={matched_n_projections}, indegree={indegree}, T={num_train_samples:,}, lr={lr}, iters={max_iterations})...")
        t_start = time.time()
        rp_matched = RPModel(
            n_neurons=n,
            n_projections=matched_n_projections,
            indegree=indegree,
        )
        gibbs_train_n = min(2 * num_train_samples, 40000)
        rp_matched.train_gibbs(
            train_50k,
            lr=lr,
            max_iterations=max_iterations,
            n_chains=2000,
            gibbs_sweeps=2,
            initial_burnin=30,
            n_samples=gibbs_train_n,
            eval_interval=10,
            patience=2,
            progressive_sampling=True,
            max_samples_per_chain=5,
        )
        print(f"  Finished training RP M={matched_n_projections} in {time.time() - t_start:.1f}s")

        # Estimate log Z via AIS
        with torch.no_grad():
            lz_val, se_val, _ = rp_matched.estimate_log_z(train_50k[:10000], k=200, M=500)
            rp_matched.log_z = float(lz_val)
            print(f"  AIS log(Z) = {lz_val:.4f} +/- {se_val:.4f}")

        # Save checkpoint so we never need to retrain
        os.makedirs(os.path.dirname(rp_matched_checkpoint_path), exist_ok=True)
        torch.save(
            {
                "rp_config": {
                    "n_neurons": n,
                    "n_projections": matched_n_projections,
                    "indegree": indegree,
                    "log_z": rp_matched.log_z,
                },
                "rp_state_dict": {k: v.detach().cpu() for k, v in rp_matched.state_dict().items()},
                "metadata": {
                    "region": region_key,
                    "seed": seed,
                    "num_train_samples": num_train_samples,
                    "lr": lr,
                    "max_iterations": max_iterations,
                },
            },
            rp_matched_checkpoint_path,
        )
        print(f"  Saved checkpoint to: {rp_matched_checkpoint_path}")

    # Ensure log_z exists
    if rp_matched.log_z is None:
        with torch.no_grad():
            lz_val, se_val, _ = rp_matched.estimate_log_z(train_50k[:10000], k=200, M=500)
            rp_matched.log_z = float(lz_val)
            print(f"  AIS log(Z) = {lz_val:.4f} +/- {se_val:.4f}")

    # 3. Held-out test metrics for RP_7253 (exact same T_test set)
    with torch.no_grad():
        unique_test, counts_test = torch.unique(test_samples, dim=0, return_counts=True)
        p_emp_test = (counts_test.float() / t_test).cpu()
        log_p_chunks = []
        eval_bs = 16384
        for s0 in range(0, unique_test.shape[0], eval_bs):
            xb = unique_test[s0 : s0 + eval_bs].to(rp_matched.device)
            log_p_chunks.append(rp_matched.log_likelihood(xb, log_z=rp_matched.log_z).cpu())
        log_p_rp_m = torch.cat(log_p_chunks, dim=0)
        kl_test_rp_m = float(torch.sum(p_emp_test * (torch.log(p_emp_test.clamp_min(1e-30)) - log_p_rp_m)).item())
        ll10_test_rp_m = float((torch.sum(p_emp_test * log_p_rp_m).item()) / np.log(10.0))
        print(
            f"\n=== Held-Out Test Metrics: RP M={matched_n_projections} (50k train) ===\n"
            f"  KL(Test || RP_{matched_n_projections}) = {kl_test_rp_m:.5f}\n"
            f"  Test E[log10 P]       = {ll10_test_rp_m:.4f}\n"
            f"  AIS log(Z)            = {rp_matched.log_z:.4f}\n"
        )

    # 4. Load the 4 already-saved V1 models (NO retraining)
    rp_model, pw_model, _ = load_trained_models(base_checkpoint_path)
    if pw_model is None:
        raise ValueError(f"Checkpoint {base_checkpoint_path} does not contain a PairwiseMEModel.")

    # Pass given_A & theta so connected_projections is built from the saved A (CRITICAL for Gibbs!)
    comb_ckpt = torch.load(combined_checkpoint_path, map_location="cpu", weights_only=False)
    comb_cfg = comb_ckpt["combined_config"]
    comb_sd = comb_ckpt["combined_state_dict"]
    combined_model = CombinedMERPModel(
        n_neurons=comb_cfg["n_neurons"],
        n_projections=comb_cfg["n_projections"],
        indegree=comb_cfg["indegree"],
        given_A=comb_sd["A"],
        theta=comb_sd["theta"],
    )
    combined_model.load_state_dict(comb_sd)
    combined_model.to(combined_model.device)
    combined_model.log_z = comb_cfg.get("log_z", None)
    combined_model.eval()

    gate_ckpt = torch.load(moe_gate_checkpoint_path, map_location="cpu", weights_only=False)
    moe_model = MoEMaxEntModel(
        pw_model=pw_model,
        rp_model=rp_model,
        log_z_pw=gate_ckpt.get("log_z_pw", getattr(pw_model, "log_z", None)),
        log_z_rp=gate_ckpt.get("log_z_rp", getattr(rp_model, "log_z", None)),
        hidden_dim=gate_ckpt.get("hidden_dim", 64),
        dropout=gate_ckpt.get("dropout", 0.1),
    )
    moe_model.gate_net.load_state_dict(gate_ckpt["gate_state_dict"])
    moe_model.gate_net.to(moe_model.device)
    moe_model.log_z = gate_ckpt.get("log_z", None)
    moe_model.eval()

    # 5. Low-VRAM chunked sampling from all 5 models (only K histograms kept in RAM)
    def _count_k_int(x: torch.Tensor) -> np.ndarray:
        k_vals = x.sum(dim=1).long().cpu().numpy()
        return np.bincount(k_vals, minlength=n + 1)[: n + 1].astype(np.int64)

    p_test = _count_k_int(test_samples).astype(np.float64) / max(t_test, 1)
    counts_pw = np.zeros(n + 1, dtype=np.int64)
    counts_rp = np.zeros(n + 1, dtype=np.int64)
    counts_rp_m = np.zeros(n + 1, dtype=np.int64)
    counts_comb = np.zeros(n + 1, dtype=np.int64)
    counts_moe = np.zeros(n + 1, dtype=np.int64)

    n_chunks = (gibbs_n_samples + sample_chunk - 1) // sample_chunk
    t_pw = t_rp = t_rp_m = t_comb = t_moe = 0.0
    print(f"Sampling S={gibbs_n_samples:,} per model in {n_chunks} chunk(s) of {sample_chunk:,}...")

    with torch.no_grad():
        done = 0
        for ci in range(n_chunks):
            cur = min(sample_chunk, gibbs_n_samples - done)

            t0 = time.time()
            pw_c = pw_model.generate_gibbs_samples_batched(
                n_samples=cur, burnin=burnin_sweeps, separation=separation_sweeps, samples_per_batch=10
            ).cpu()
            t_pw += time.time() - t0
            counts_pw += _count_k_int(pw_c)

            t0 = time.time()
            rp_c = rp_model.sample_gibbs(
                n_samples=cur, n_chains=gibbs_n_chains, burnin_sweeps=burnin_sweeps, separation_sweeps=separation_sweeps
            ).cpu()
            t_rp += time.time() - t0
            counts_rp += _count_k_int(rp_c)

            t0 = time.time()
            moe_c = moe_model.sample(n_samples=cur, samples_pw=pw_c, samples_rp=rp_c).cpu()
            t_moe += time.time() - t0
            counts_moe += _count_k_int(moe_c)
            del pw_c, rp_c, moe_c

            t0 = time.time()
            comb_c = combined_model.sample_gibbs(
                n_samples=cur, n_chains=gibbs_n_chains, burnin_sweeps=burnin_sweeps, separation_sweeps=separation_sweeps
            ).cpu()
            t_comb += time.time() - t0
            counts_comb += _count_k_int(comb_c)
            del comb_c

            t0 = time.time()
            rpm_c = rp_matched.sample_gibbs(
                n_samples=cur, n_chains=gibbs_n_chains, burnin_sweeps=burnin_sweeps, separation_sweeps=separation_sweeps
            ).cpu()
            t_rp_m += time.time() - t0
            counts_rp_m += _count_k_int(rpm_c)
            del rpm_c

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            done += cur
            print(
                f"  Chunk {ci + 1}/{n_chunks}: {done:,}/{gibbs_n_samples:,} "
                f"(PW {t_pw:.0f}s | RP2.5k {t_rp:.0f}s | RP{matched_n_projections} {t_rp_m:.0f}s | "
                f"Comb {t_comb:.0f}s | MoE {t_moe:.0f}s)"
            )

    p_pw = counts_pw.astype(np.float64) / max(counts_pw.sum(), 1.0)
    p_rp = counts_rp.astype(np.float64) / max(counts_rp.sum(), 1.0)
    p_rp_m = counts_rp_m.astype(np.float64) / max(counts_rp_m.sum(), 1.0)
    p_comb = counts_comb.astype(np.float64) / max(counts_comb.sum(), 1.0)
    p_moe = counts_moe.astype(np.float64) / max(counts_moe.sum(), 1.0)

    # 6. Plot the 4 requested models + Test Data (clean labels without training counts)
    k_grid = np.arange(n + 1)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    def _plot_curve(p, label, color, marker, ls, lw=1.7, ms=4.3, zorder=3):
        mask = p > 0
        ax.plot(
            k_grid[mask], p[mask],
            color=color, marker=marker, linestyle=ls, linewidth=lw,
            markersize=ms, label=label, zorder=zorder,
        )

    _plot_curve(p_test, f"Test Data $P(K)$ ($T = {t_test:,}$)", "black", "o", "-", lw=2.0, ms=4.5, zorder=6)
    _plot_curve(p_comb, "Combined PW+RP", "#2ca02c", "D", "-", lw=1.8, ms=4.0, zorder=5)
    _plot_curve(p_rp_m, f"RP ($M={matched_n_projections:,}$)", "#1f77b4", "s", "--", lw=1.7, ms=4.0, zorder=4)
    _plot_curve(p_moe, "MoE PW+RP", "#9467bd", "P", "--", lw=1.7, ms=4.6, zorder=3)
    _plot_curve(p_pw, "Pairwise", "#ff7f0e", "^", ":", lw=1.6, ms=4.2, zorder=2)

    ax.set_yscale("log")
    all_ps = [p_test, p_comb, p_rp_m, p_moe, p_pw]
    max_k_obs = int(np.max(np.where(np.logical_or.reduce([p > 0 for p in all_ps]))[0]))
    ax.set_xlim(-0.5, min(n, max_k_obs + 3))
    min_nonzero = min(p[p > 0].min() for p in all_ps)
    ax.set_ylim(min_nonzero * 0.5, max(p_test.max(), p_pw.max()) * 1.6)
    ax.set_xlabel(r"Spike Count $K = \sum_i x_i$", fontsize=12)
    ax.set_ylabel(r"Probability $P(K)$ (log scale)", fontsize=12)
    ax.set_title(
        f"{region_upper} Population Synchrony $P(K)$: Test vs. All Models ($S={gibbs_n_samples:,}$ samples/model)",
        fontsize=12.0, fontweight="bold",
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.92)
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(
            str(COMBINED_PLOTS_DIR),
            f"neural_{region_key}_pk_all_models_plus_RP{matched_n_projections}_N{n}_S{gibbs_n_samples}.png",
        )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved P(K) comparison plot to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "kl_test_rp_matched": kl_test_rp_m,
        "ll10_test_rp_matched": ll10_test_rp_m,
        "log_z_rp_matched": rp_matched.log_z,
        "k": k_grid,
        "p_test": p_test,
        "p_pw": p_pw,
        "p_rp": p_rp,
        "p_rp_matched": p_rp_m,
        "p_comb": p_comb,
        "p_moe": p_moe,
        "checkpoint_path": rp_matched_checkpoint_path,
        "save_path": save_path,
    }


if __name__ == "__main__":
    # Uncomment any experiment below to run:
    # test_combined_on_v1_v2(region="v1")
    # test_moe_from_v1_v2_checkpoint(checkpoint_path=str(RP_CHECKPOINTS_DIR / "neural_v1_gibbs_N97_M2500_indeg5_T10000_lr0p05_it1000.pt"))
    pass
