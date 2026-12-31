"""
Shared model evaluation, plotting, and checkpoint utilities for RP vs. Pairwise experiments.
"""

import os
import numpy as np
import torch
from matplotlib import pyplot as plt

from src.pairwise_model import PairwiseMEModel
from src.rp_model import RPModel
from src.plotting import (
    plot_model_evaluation_dashboard,
    plot_single_model_test_dashboard,
    plot_rp_vs_pairwise_probabilities,
)
from src.paths import RP_PLOTS_DIR, RP_CHECKPOINTS_DIR

def plot_rp_summary(
    learned_model: RPModel,
    train_samples: torch.Tensor,
    loss_history: list,
    marginal_distances: list,
    recorded_iterations: list,
    true_model: RPModel = None,
    true_probs: torch.Tensor = None,
    true_gibbs_samples: torch.Tensor = None,
    test_samples: torch.Tensor = None,
    save_path: str = None,
    title: str = None,
    max_points: int = 5000,
    compare_marginals_to_true: bool = False,
    show: bool = True,
):
    """
    Unified 5-panel evaluation dashboard for RPModel via plotting.plot_model_evaluation_dashboard
    (supports both N <= 20 exact Z and N > 20 AIS/Gibbs).
    """
    n = learned_model.n_neurons
    m = learned_model.n_projections

    if save_path is None:
        save_path = os.path.join(str(RP_PLOTS_DIR), f"rp_model_evaluation_N{n}_M{m}.png")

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
            learned_model.log_z = learned_log_z
            ais_info_str = f"AIS log(Z): {learned_log_z:.3f} +/- {se_log_z:.3f}"
            all_words = None

        resolved_true_probs = true_probs
        get_true_probs_fn = None
        if n <= 20 and resolved_true_probs is None and true_model is not None:
            true_lz = (
                true_model.log_z
                if true_model.log_z is not None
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
        model_info_str=f"RP Model (N = {n}, M = {m}, indegree = {learned_model.indegree})",
        true_probs=resolved_true_probs,
        true_gibbs_samples=true_gibbs_samples,
        get_true_probs_fn=get_true_probs_fn,
        all_words_tensor=all_words,
        ais_info_str=ais_info_str,
        loss_label="Loss (Surrogate / NLL)",
        dist_label="Max RP Marginal Distance",
        max_points=max_points,
        compare_marginals_to_true=compare_marginals_to_true,
        save_path=save_path,
        title=title,
        show=show,
    )


def compare_rp_and_pairwise_on_dataset(
    train_samples: torch.Tensor,
    dataset_label: str,
    save_prefix: str,
    true_model: RPModel = None,
    true_probs: torch.Tensor = None,
    true_gibbs_samples: torch.Tensor = None,
    model_n_projections: int = 200,
    indegree: float = 5.0,
    match_true_projections: bool = False,
    lr: float = 0.05,
    max_iterations: int = 1000,
    compare_marginals_to_true: bool = False,
    output_dir: str = str(RP_PLOTS_DIR),
    checkpoint_dir: str = str(RP_CHECKPOINTS_DIR),
    extra_metadata: dict = None,
):
    """
    Trains both RPModel (Gibbs) and PairwiseMEModel (Gibbs) on the exact same training samples,
    saves individual evaluation plots for each model, and prints a side-by-side KL / log10-likelihood comparison.
    """
    os.makedirs(output_dir, exist_ok=True)
    n_neurons = train_samples.shape[1]
    num_train_samples = train_samples.shape[0]

    # --- 1. Train & evaluate RPModel with Gibbs ---
    if match_true_projections and true_model is not None:
        model_n_projections = true_model.n_projections
        given_A = true_model.A
        given_theta = true_model.theta
    else:
        given_A = None
        given_theta = None

    print(f"\n[{dataset_label}] Training RPModel (N={n_neurons}, M={model_n_projections}, indegree={indegree}, match_A={match_true_projections}, Gibbs)...")
    rp_model = RPModel(
        n_neurons=n_neurons,
        n_projections=model_n_projections,
        indegree=indegree,
        theta=given_theta,
        given_A=given_A,
    )
    gibbs_n_samples = min(2 * num_train_samples, 40000)
    rp_loss, rp_dists, rp_iters = rp_model.train_gibbs(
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
    if true_gibbs_samples is None and n_neurons > 20 and true_model is not None:
        with torch.no_grad():
            true_gibbs_samples = true_model.sample_gibbs(
                n_samples=max(20000, num_train_samples),
                n_chains=500,
                burnin_sweeps=50,
                separation_sweeps=3,
            )

    rp_save_path = os.path.join(output_dir, f"{save_prefix}_rp_N{n_neurons}_M{model_n_projections}.png")
    rp_metrics = plot_rp_summary(
        learned_model=rp_model,
        train_samples=train_samples,
        loss_history=rp_loss,
        marginal_distances=rp_dists,
        recorded_iterations=rp_iters,
        true_model=true_model,
        true_probs=true_probs,
        true_gibbs_samples=true_gibbs_samples,
        compare_marginals_to_true=compare_marginals_to_true,
        save_path=rp_save_path,
        title=f"RP Model on {dataset_label} (N = {n_neurons}, M = {model_n_projections}, indegree = {indegree})",
    )

    # --- 2. Train & evaluate PairwiseMEModel with Gibbs on the exact same data ---
    print(f"[{dataset_label}] Training PairwiseMEModel (N={n_neurons}, Gibbs)...")
    pw_model = PairwiseMEModel(n_neurons)
    pw_loss, pw_dists, pw_iters = pw_model.train_mcmc(
        train_samples,
        lr=lr,
        iterations=max_iterations,
        mcmc_n_samples=gibbs_n_samples,
        use_gibbs=True,
        progressive_sampling=True,
    )
    # --- 3. Resolve true distribution (when N <= 20) for KL & Pairwise plot ---
    p_true = None
    pw_kl = None
    if n_neurons <= 20:
        with torch.no_grad():
            patterns = pw_model.all_words_tensor
            p_pw = pw_model.get_probabilities(patterns)
            if true_probs is not None:
                p_true = true_probs.to(pw_model.device).float()
            elif true_model is not None:
                t_lz = true_model.log_z if true_model.log_z is not None else true_model.compute_log_partition_function().item()
                p_true = true_model.get_probabilities(patterns, log_z=t_lz).to(pw_model.device)

            if p_true is not None:
                mask = p_true > 1e-12
                pw_kl = torch.sum(
                    p_true[mask] * (torch.log(p_true[mask]) - torch.log(p_pw[mask].clamp_min(1e-12)))
                ).item()

    pw_save_path = os.path.join(output_dir, f"{save_prefix}_pairwise_N{n_neurons}.png")
    pw_metrics = pw_model.plot_comprehensive_summary(
        train_samples,
        pw_loss,
        pw_dists,
        pw_iters,
        true_params=None,
        save_path=pw_save_path,
        true_probs=p_true,
        true_model=true_model,
        true_gibbs_samples=true_gibbs_samples,
        compare_marginals_to_true=compare_marginals_to_true,
        title=f"Pairwise MaxEnt Model on {dataset_label} (N = {n_neurons}, Gibbs)",
        is_true_distribution=False,
    )

    # --- 3.5. Save trained models checkpoint (unique to dataset, method, and hyperparameters) ---
    train_method = "gibbs_matchA" if match_true_projections else "gibbs"
    ckpt_path = build_checkpoint_path(
        save_prefix=save_prefix,
        train_method=train_method,
        n_neurons=n_neurons,
        n_projections=model_n_projections,
        indegree=indegree,
        num_train_samples=num_train_samples,
        lr=lr,
        max_iterations=max_iterations,
        checkpoint_dir=checkpoint_dir,
    )
    ckpt_meta = {
        "dataset_label": dataset_label,
        "save_prefix": save_prefix,
        "train_method": train_method,
        "match_true_projections": match_true_projections,
        "num_train_samples": num_train_samples,
        "gibbs_n_samples": gibbs_n_samples,
        "lr": lr,
        "max_iterations": max_iterations,
    }
    if extra_metadata:
        ckpt_meta.update(extra_metadata)
    save_trained_models(rp_model=rp_model, pw_model=pw_model, save_path=ckpt_path, metadata=ckpt_meta)

    # --- 3.6. Third separate plot: P_RP(x) vs P_Pairwise(x) on up to 10,000 datapoints (color-coded by K) ---
    with torch.no_grad():
        rp_lz_plot = rp_model.log_z
        if rp_lz_plot is None:
            rp_lz_plot = (
                float(rp_model.compute_log_partition_function().item())
                if n_neurons <= 20
                else rp_model.estimate_log_z(train_samples, k=200, M=500)[0]
            )
            rp_model.log_z = rp_lz_plot
        pw_lz_plot = getattr(pw_model, "log_z", None)
        if pw_lz_plot is None:
            pw_lz_plot = (
                float(pw_model.compute_log_partition_function().item())
                if n_neurons <= 20
                else pw_model.approximate_z(train_samples, k=200, M=500)[0]
            )
            pw_model.log_z = pw_lz_plot

    probs_cmp_path = os.path.join(output_dir, f"{save_prefix}_rp_vs_pairwise_probs_N{n_neurons}_M{model_n_projections}.png")
    plot_rp_vs_pairwise_probabilities(
        samples=train_samples,
        get_rp_log_probs_fn=lambda pts: rp_model.log_likelihood(pts.to(rp_model.device), log_z=rp_lz_plot),
        get_pw_log_probs_fn=lambda pts: pw_model.get_energies(pts.to(pw_model.device)) - pw_lz_plot,
        rp_label=f"RP (M={model_n_projections})",
        pw_label="Pairwise",
        max_points=10000,
        save_path=probs_cmp_path,
        title=f"RP vs Pairwise Probabilities on {dataset_label} (N={n_neurons}, M={model_n_projections})",
    )

    # --- 4. Compute multi-information (I_N, I_2, I_RP) and MC KL for N > 20 ---
    rp_kl_val = rp_metrics["kl_true_model"]
    i_n = i_2 = i_rp = None
    kl_label = "Exact" if n_neurons <= 20 else "MC/AIS"

    with torch.no_grad():
        if n_neurons <= 20 and p_true is not None:
            p_t_cpu = p_true.detach().cpu().float()
            p_pw_cpu = p_pw.detach().cpu().float()
            p_rp_cpu = rp_model.get_probabilities(rp_model.all_words_tensor).detach().cpu().float()
            all_w_cpu = pw_model.all_words_tensor.detach().cpu().float()

            p_i = torch.sum(p_t_cpu.unsqueeze(1) * all_w_cpu, dim=0).clamp(1e-12, 1.0 - 1e-12)
            s_1 = -torch.sum(p_i * torch.log(p_i) + (1.0 - p_i) * torch.log(1.0 - p_i)).item()
            s_true = -torch.sum(p_t_cpu[p_t_cpu > 1e-12] * torch.log(p_t_cpu[p_t_cpu > 1e-12])).item()
            s_pw = -torch.sum(p_pw_cpu[p_pw_cpu > 1e-12] * torch.log(p_pw_cpu[p_pw_cpu > 1e-12])).item()
            s_rp = -torch.sum(p_rp_cpu[p_rp_cpu > 1e-12] * torch.log(p_rp_cpu[p_rp_cpu > 1e-12])).item()

            i_n = s_1 - s_true
            i_2 = s_1 - s_pw
            i_rp = s_1 - s_rp
        elif n_neurons > 20 and true_model is not None and true_gibbs_samples is not None:
            t_s = true_gibbs_samples.float()
            p_i = t_s.mean(dim=0).clamp(1e-12, 1.0 - 1e-12)
            s_1 = -torch.sum(p_i * torch.log(p_i) + (1.0 - p_i) * torch.log(1.0 - p_i)).item()

            true_lz = getattr(true_model, "log_z", None)
            if true_lz is None:
                true_lz = (
                    true_model.estimate_log_z(train_samples, k=200, M=500)[0]
                    if hasattr(true_model, "estimate_log_z")
                    else true_model.approximate_z(train_samples, k=200, M=500)[0]
                )
            log_p_true = torch.log(true_model.get_probabilities(t_s, log_z=true_lz).cpu().clamp_min(1e-30))
            s_true = -log_p_true.mean().item()

            log_p_rp_on_true = rp_model.log_likelihood(t_s.to(rp_model.device)).cpu()
            rp_kl_val = (log_p_true - log_p_rp_on_true).mean().item()

            pw_lz = getattr(pw_model, "log_z", None)
            if pw_lz is None:
                pw_lz = pw_model.approximate_z(train_samples, k=200, M=500)[0]
            log_p_pw_on_true = torch.log(pw_model.get_probabilities(t_s, log_z=pw_lz).cpu().clamp_min(1e-30))
            pw_kl = (log_p_true - log_p_pw_on_true).mean().item()

            s_pw_samples = pw_model.generate_gibbs_samples_batched(n_samples=5000, burnin=30, separation=2)
            s_pw = -torch.log(pw_model.get_probabilities(s_pw_samples, log_z=pw_lz).cpu().clamp_min(1e-30)).mean().item()

            s_rp_samples = rp_model.sample_gibbs(n_samples=5000, n_chains=500, burnin_sweeps=30, separation_sweeps=2)
            s_rp = -rp_model.log_likelihood(s_rp_samples).cpu().mean().item()

            i_n = s_1 - s_true
            i_2 = s_1 - s_pw
            i_rp = s_1 - s_rp

    print(f"\n=== Comparison Summary: {dataset_label} (N={n_neurons}, T={num_train_samples}) ===")
    if rp_kl_val is not None or pw_kl is not None:
        print(f"  RP Model (M={model_n_projections}):       KL(True || RP) [{kl_label}]       = {rp_kl_val}")
        print(f"  Pairwise Model:          KL(True || Pairwise) [{kl_label}] = {pw_kl}")
    else:
        print(
            f"  RP Model (M={model_n_projections}):       KL(Data || RP) = {rp_metrics['kl_data_model']:.5f}, "
            f"Train E[log10 P] = {rp_metrics['log10_ll']:.4f}"
        )
        print(
            f"  Pairwise Model:          KL(Data || Pairwise) = {pw_metrics['kl_data_model']:.5f}, "
            f"Train E[log10 P] = {pw_metrics['log10_ll']:.4f}"
        )
    if i_n is not None:
        i2_pct = (100.0 * i_2 / i_n) if abs(i_n) > 1e-12 else 0.0
        irp_pct = (100.0 * i_rp / i_n) if abs(i_n) > 1e-12 else 0.0
        print(f"  Multi-Information ({kl_label}): I_N = {i_n:.4f} | I_2 = {i_2:.4f} ({i2_pct:.1f}%) | I_RP = {i_rp:.4f} ({irp_pct:.1f}%)")
    print(f"  Saved RP plot:           {rp_save_path}")
    print(f"  Saved Pairwise plot:     {pw_save_path}")
    print(f"  Saved P_RP vs P_PW plot: {probs_cmp_path}")
    print(f"  Saved Checkpoint:        {ckpt_path}")

    return rp_model, pw_model


def evaluate_heldout_log_likelihood(
    rp_model: RPModel,
    pw_model: PairwiseMEModel,
    test_samples: torch.Tensor,
    dataset_label: str = "Held-out Test",
):
    """
    Evaluate and print held-out E[log10 P] and KL(Test || Model) for both trained models
    using their estimated log_z (AIS for N > 20, exact for N <= 20).
    """
    if test_samples is None or test_samples.shape[0] == 0:
        return None

    with torch.no_grad():
        unique_test, counts = torch.unique(test_samples, dim=0, return_counts=True)
        p_test = (counts.float() / test_samples.shape[0]).cpu()

        rp_lz = rp_model.log_z
        if rp_lz is None:
            rp_lz = (
                float(rp_model.compute_log_partition_function().item())
                if rp_model.n_neurons <= 20
                else rp_model.estimate_log_z(test_samples, k=200, M=500)[0]
            )
        log_p_rp = rp_model.log_likelihood(unique_test.to(rp_model.device), log_z=rp_lz).cpu()
        rp_kl_test = torch.sum(p_test * (torch.log(p_test.clamp_min(1e-30)) - log_p_rp)).item()
        rp_ll_test = (torch.sum(p_test * log_p_rp).item()) / np.log(10.0)

        pw_lz = getattr(pw_model, "log_z", None)
        if pw_lz is None:
            pw_lz = (
                float(pw_model.compute_log_partition_function().item())
                if pw_model.size <= 20
                else pw_model.approximate_z(test_samples, k=200, M=500)[0]
            )
        u_pw = unique_test.to(pw_model.device)
        log_p_pw = (pw_model.get_energies(u_pw) - pw_lz).cpu()
        pw_kl_test = torch.sum(p_test * (torch.log(p_test.clamp_min(1e-30)) - log_p_pw)).item()
        pw_ll_test = (torch.sum(p_test * log_p_pw).item()) / np.log(10.0)

    print(f"\n=== {dataset_label} Evaluation (T_test={test_samples.shape[0]}, unique={unique_test.shape[0]}) ===")
    print(f"  RP Model (M={rp_model.n_projections}):       KL(Test || RP) = {rp_kl_test:.5f}, Test E[log10 P] = {rp_ll_test:.4f}")
    print(f"  Pairwise Model:          KL(Test || Pairwise) = {pw_kl_test:.5f}, Test E[log10 P] = {pw_ll_test:.4f}")

    return {
        "rp_kl_test": rp_kl_test,
        "rp_log10_ll_test": rp_ll_test,
        "pw_kl_test": pw_kl_test,
        "pw_log10_ll_test": pw_ll_test,
    }


def plot_rp_vs_pairwise_test_comparison(
    rp_model: RPModel,
    pw_model: PairwiseMEModel,
    test_samples: torch.Tensor,
    train_samples: torch.Tensor = None,
    dataset_label: str = "Held-Out Test",
    save_prefix: str = "neural_v1",
    output_dir: str = str(RP_PLOTS_DIR),
    show: bool = True,
):
    """
    Generate separate held-out test evaluation dashboards for RPModel and PairwiseMEModel
    on test_samples (one image per model).
    """
    if test_samples is None or test_samples.shape[0] == 0:
        return None

    os.makedirs(output_dir, exist_ok=True)
    n = rp_model.n_neurons
    m = rp_model.n_projections

    with torch.no_grad():
        eval_gibbs_n = 20000 if n > 20 else 5000
        rp_gibbs = rp_model.sample_gibbs(
            n_samples=eval_gibbs_n,
            n_chains=500,
            burnin_sweeps=50,
            separation_sweeps=3,
        )
        pw_gibbs = pw_model.generate_gibbs_samples_batched(
            n_samples=eval_gibbs_n,
            burnin=50,
            separation=3,
        )

        rp_lz = rp_model.log_z
        if rp_lz is None:
            rp_lz = (
                float(rp_model.compute_log_partition_function().item())
                if n <= 20
                else rp_model.estimate_log_z(test_samples, k=200, M=500)[0]
            )
            rp_model.log_z = rp_lz

        pw_lz = getattr(pw_model, "log_z", None)
        if pw_lz is None:
            pw_lz = (
                float(pw_model.compute_log_partition_function().item())
                if n <= 20
                else pw_model.approximate_z(test_samples, k=200, M=500)[0]
            )
            pw_model.log_z = pw_lz

    rp_test_path = os.path.join(output_dir, f"{save_prefix}_rp_test_N{n}_M{m}.png")
    rp_test_metrics = plot_single_model_test_dashboard(
        test_samples=test_samples.to(rp_model.device),
        model_gibbs_samples=rp_gibbs,
        get_model_log_probs_fn=lambda pts: rp_model.log_likelihood(pts.to(rp_model.device), log_z=rp_lz),
        model_info_str=f"RP Model (N = {n}, M = {m}, indegree = {rp_model.indegree})",
        train_samples=train_samples,
        ais_info_str=f"AIS log(Z): {rp_lz:.3f}" if n > 20 else "",
        save_path=rp_test_path,
        title=f"RP Model Held-Out Test on {dataset_label} (N = {n}, M = {m})",
        show=show,
    )

    num_pw_params = n + (n * (n - 1) // 2)
    pw_test_path = os.path.join(output_dir, f"{save_prefix}_pairwise_test_N{n}.png")
    pw_test_metrics = plot_single_model_test_dashboard(
        test_samples=test_samples.to(pw_model.device),
        model_gibbs_samples=pw_gibbs,
        get_model_log_probs_fn=lambda pts: pw_model.get_energies(pts.to(pw_model.device)) - pw_lz,
        model_info_str=f"Pairwise MaxEnt (N = {n}, params = {num_pw_params})",
        train_samples=train_samples,
        ais_info_str=f"AIS log(Z): {pw_lz:.3f}" if n > 20 else "",
        save_path=pw_test_path,
        title=f"Pairwise MaxEnt Held-Out Test on {dataset_label} (N = {n})",
        show=show,
    )

    test_probs_cmp_path = os.path.join(output_dir, f"{save_prefix}_test_rp_vs_pairwise_probs_N{n}_M{m}.png")
    probs_cmp_metrics = plot_rp_vs_pairwise_probabilities(
        samples=test_samples,
        get_rp_log_probs_fn=lambda pts: rp_model.log_likelihood(pts.to(rp_model.device), log_z=rp_lz),
        get_pw_log_probs_fn=lambda pts: pw_model.get_energies(pts.to(pw_model.device)) - pw_lz,
        rp_label=f"RP (M={m})",
        pw_label="Pairwise",
        max_points=10000,
        save_path=test_probs_cmp_path,
        title=f"RP vs Pairwise Held-Out Test Probabilities on {dataset_label} (N={n}, M={m})",
        show=show,
    )

    return {"rp": rp_test_metrics, "pairwise": pw_test_metrics, "rp_vs_pairwise": probs_cmp_metrics}


def build_checkpoint_path(
    save_prefix: str,
    train_method: str,
    n_neurons: int,
    n_projections: int,
    indegree: float,
    num_train_samples: int,
    lr: float,
    max_iterations: int,
    checkpoint_dir: str = str(RP_CHECKPOINTS_DIR),
) -> str:
    """Build a descriptive checkpoint path encoding dataset, training method, and key settings to avoid overwrites."""
    indeg_str = f"{indegree:g}".replace(".", "p")
    lr_str = f"{lr:g}".replace(".", "p")
    fname = (
        f"{save_prefix}_{train_method}_N{n_neurons}_M{n_projections}"
        f"_indeg{indeg_str}_T{num_train_samples}_lr{lr_str}_it{max_iterations}.pt"
    )
    return os.path.join(checkpoint_dir, fname)


def save_trained_models(
    rp_model: RPModel,
    pw_model: PairwiseMEModel = None,
    save_path: str = None,
    metadata: dict = None,
):
    """Save trained RPModel (and optional PairwiseMEModel) weights, buffers (A, theta), and log_z to a .pt checkpoint."""
    parent_dir = os.path.dirname(save_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    checkpoint = {
        "rp_config": {
            "n_neurons": rp_model.n_neurons,
            "n_projections": rp_model.n_projections,
            "indegree": rp_model.indegree,
            "log_z": rp_model.log_z,
        },
        "rp_state_dict": {k: v.detach().cpu() for k, v in rp_model.state_dict().items()},
        "pw_config": (
            {
                "n_neurons": pw_model.size,
                "log_z": getattr(pw_model, "log_z", None),
            }
            if pw_model is not None
            else None
        ),
        "pw_state_dict": (
            {k: v.detach().cpu() for k, v in pw_model.state_dict().items()}
            if pw_model is not None
            else None
        ),
        "metadata": metadata or {},
    }
    torch.save(checkpoint, save_path)
    print(f"Saved trained models checkpoint to {save_path}")


def load_trained_models(checkpoint_path: str):
    """Load trained RPModel (and optional PairwiseMEModel) from a .pt checkpoint onto the active device."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    rp_cfg = ckpt["rp_config"]
    rp_sd = ckpt["rp_state_dict"]
    rp_model = RPModel(
        n_neurons=rp_cfg["n_neurons"],
        n_projections=rp_cfg["n_projections"],
        indegree=rp_cfg["indegree"],
        given_lambdas=rp_sd["lambdas"],
        theta=rp_sd["theta"],
        given_A=rp_sd["A"],
    )
    rp_model.log_z = rp_cfg.get("log_z", None)

    pw_model = None
    if ckpt.get("pw_config") is not None and ckpt.get("pw_state_dict") is not None:
        pw_cfg = ckpt["pw_config"]
        pw_sd = ckpt["pw_state_dict"]
        pw_model = PairwiseMEModel(
            pw_cfg["n_neurons"],
            given_factors=pw_sd["factors"],
        )
        pw_model.log_z = pw_cfg.get("log_z", None)

    return rp_model, pw_model, ckpt.get("metadata", {})
