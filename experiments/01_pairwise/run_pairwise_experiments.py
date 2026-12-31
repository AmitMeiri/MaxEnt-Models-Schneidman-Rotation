"""
Experiment 01: Pairwise MaxEnt model experiments (basic simulations, higher-order,
insufficient samples, and MCMC/Gibbs smart sampling).
"""

import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import itertools
import numpy as np
import torch
from matplotlib import pyplot as plt

from src.pairwise_model import PairwiseMEModel
from src.plotting import (
    plot_pattern_counts,
    plot_parameter_comparison,
    plot_undersampled_probabilities_comparison,
    plot_undersampled_parameter_comparison,
    plot_synchronous_spike_count,
)
from src.DataGeneration import (
    Boltzmann3DegreeModel,
    default_boltzmann_3_degree_parameters,
    compute_boltzmann_3_degree_probabilities,
    build_3rd_degree_parity_parameters,
    generate_true_pairwise_bernouli_distribution,
    generate_empiricial_pairewise_bernouli_distirbution,
    generate_true_boltzmann_distribution_3_degree,
    generate_empirical_boltzmann_distribution_3_degree,
    generate_true_boltzmann_distribution,
    generate_empirical_boltzmann_distribution,
    generate_true_xor_distribution,
    generate_empirical_xor_distribution,
)
from src.paths import (
    PAIRWISE_BASIC_PLOTS_DIR,
    PAIRWISE_HIGHER_ORDER_PLOTS_DIR,
    PAIRWISE_INSUFFICIENT_PLOTS_DIR,
    PAIRWISE_SMART_SAMPLING_PLOTS_DIR,
)

def train_and_plot(samples, save_path=None, empirical_samples=None, title=None, is_true_distribution=None,
                   regularized_train=False,
                   use_mcmc=False,
                   use_gibbs=False,
                   progressive_sampling=False,
                   non_zero_init=False):
    """
    Train the PairwiseMEModel on the provided spike raster tensor and plot the training progress and results.
    
    Args:
        spike_raster_tensor (torch.Tensor): A tensor of shape (num_samples, num_neurons) representing the spike raster data.
    
    Outputs:
        - A plot of the training loss (NLL) over iterations.
        - A plot of the maximal distance between empirical and model marginals over iterations.
        - A plot of the empirical and model marginal distributions for each neuron if neurons <= 4.
        - A plot of the empirical and model pairwise marginal distributions for each neuron pair if neurons <= 4.
        - The KL divergence between the empirical and model distributions.
        - The mutual infromation I2/In ratio of the empirical distribution 
    """
    # Create an instance of the PairwiseMEModel class
    true_samples = None
    if empirical_samples is not None:
        true_samples = samples
        samples = empirical_samples
        is_true = False
    else:
        is_true = is_true_distribution if is_true_distribution is not None else True
    
    model = PairwiseMEModel(samples.shape[1], non_zero_init=non_zero_init)

    # Train the model using gradient descent
    if use_mcmc:
        loss_hist, marg_dists, eval_iters = model.train_mcmc(samples, use_gibbs=use_gibbs, progressive_sampling=progressive_sampling)
    elif regularized_train:
        loss_hist, marg_dists, eval_iters = model.train_regularized(samples)
    else:
        loss_hist, marg_dists, eval_iters = model.train(samples)

    # Plot performances analysis:
    default_title = title
    if default_title is None and true_samples is None:
        default_title = (
            f"Pairwise MaxEnt Model Evaluation (N = {model.size})\n"
            f"Trained on {'true pure' if is_true else 'empirical'} distribution"
        )

    # Format save_path to always include neuron count suffix _{n_neurons}
    n_neurons = samples.shape[1]
    formatted_save_path = save_path
    if formatted_save_path:
        import os
        base, ext = os.path.splitext(formatted_save_path)
        ext = ext if ext else ".png"
        if not base.endswith(f"_{n_neurons}"):
            formatted_save_path = f"{base}_{n_neurons}{ext}"

    model.plot_comprehensive_summary(
        samples, loss_hist, marg_dists, 
        eval_iters, true_params=None,
        save_path=str(PAIRWISE_BASIC_PLOTS_DIR / "comprehensive_model_evaluation.png") if formatted_save_path is None else formatted_save_path,
        true_samples=true_samples, title=default_title,
        is_true_distribution=is_true
    )

    # Plot the training progress
    # model.plot_training_progress(loss_hist, marg_dists, eval_iters)

    # model.plot_statistics_comparison(spike_raster_tensor)

    # print("KL Divergence between the model's distribution and the samples\n",
    #       model.compute_kl_divergence(spike_raster_tensor))

    # explained_information = model.compute_explained_information(spike_raster_tensor)
    # I_2, I_N = explained_information["I_2"], explained_information["I_N"]
    # print("I2/IN of the data, i.e. fraction of information explained:\n",
    #       "I_2 =", I_2, " I_N = ", I_N, "\nI_2/I_N=", I_2/I_N,
    #       "\nI_N-I_2 =", I_N-I_2)
    
    return model

def train_empirical_and_plot(samples_empirical_distribution, samples_true_distribution,
                             progressive_sampling=False, non_zero_init=False, save_path=None, title=None, regularization=False,
                             use_mcmc=False, use_gibbs=False):
    """
    Trains and plots the empirical data
    """

    return train_and_plot(samples_true_distribution, empirical_samples=samples_empirical_distribution,
                          non_zero_init=non_zero_init, save_path=save_path, title=title,
                          progressive_sampling=progressive_sampling, regularized_train=regularization, use_mcmc=use_mcmc, use_gibbs=use_gibbs)


def test_model_on_boltzmann():
    """
    Tests the boltamzann model on a distirbution originated from a true
    boltzmann.
    """
    # --- Testing on Boltzmann generated distribution ---
    samples_true_distribution, true_parameters = generate_true_boltzmann_distribution(
        n_neurons=20, num_samples=10 * (2 ** 20))  # Generate a large number of samples to approximate the true distribution

    # plot_pattern_counts(samples_true_distribution)
    
    # samples_empirical_distribution, true_parameters = generate_empirical_boltzmann_distribution_3_degree(
    #     n_neurons=10, num_samples=20000, parameters=true_parameters) 
    print( "Original distribution Boltzman parameters:\n", true_parameters, "\n")

    # train the model and compare
    # empirical_model = train_empirical_and_plot(samples_empirical_distribution, samples_true_distribution,
    #                                            save_path=str(PAIRWISE_BASIC_PLOTS_DIR / "analysis_empirical_boltzman_model.png"))
    true_model = train_and_plot(samples_true_distribution,
                                save_path=str(PAIRWISE_BASIC_PLOTS_DIR / "analysis_true_boltzman_model_20_gibbs.png"),
                                use_mcmc=True, use_gibbs=True, progressive_sampling=True)
    print("True model parameters:\n", true_model.factors)
    # print("Empirical model parameters:\n", empirical_model.factors)

    # Repeat the trainig of empirical moddel, now with regularization / stopping condition regarding the std
    # empirical_reg_model = train_empirical_and_plot(samples_empirical_distribution, samples_true_distribution,
    #                                                save_path=str(PAIRWISE_BASIC_PLOTS_DIR / "analysis_emp_boltzman_model_reg.png"),
    #                                                regularization=True)

    # Compute and compare KL divergence to the true distribution
    # kl_unreg_true = empirical_model.compute_kl_divergence(samples_true_distribution)
    # kl_reg_true = empirical_reg_model.compute_kl_divergence(samples_true_distribution)
    # kl_reg_emp = empirical_reg_model.compute_kl_divergence(samples_empirical_distribution)
    kl_reg_true_dist = true_model.compute_kl_divergence(samples_true_distribution)
    print(f"KL(True || True Model): {kl_reg_true_dist:.5f}")
    # print(f"KL(True || Empirical Model regularized):   {kl_reg_true:.5f}")
    # print(f"KL(Empirical Data || Empirical Model regularized):   {kl_reg_emp:.5f}\n")

    # plot_parameter_comparison(true_parameters, empirical_model.factors, samples_true_distribution.shape[1],
    #                           trained_data="empirical unregularized data")
    # plot_parameter_comparison(true_parameters, empirical_reg_model.factors, samples_empirical_distribution.shape[1],
    #                           trained_data="empirical regularized data")
    plot_parameter_comparison(true_parameters, true_model.factors, samples_true_distribution.shape[1],
                              trained_data="true data",
                              save_path=str(PAIRWISE_INSUFFICIENT_PLOTS_DIR / "3rd_order_param_compar.png"))

    # Approximate Z and compare it to the real one (exact enumeration is only supported for n_neurons <= 20)
    M_ais = 500
    log_Z_approx, se_log_Z, ess_w = true_model.approximate_z(
        samples_true_distribution, M=M_ais
    )
    print(f"Approximate log(Z): {log_Z_approx:.5f} (SE: {se_log_Z:.5f}, ESS: {ess_w:.2f}, ESS ratio: {ess_w / M_ais:.1%})")
    if samples_true_distribution.shape[1] <= 20:
        # Compare to the exact log(Z) computed from the learned parameters
        true_log_z = true_model.compute_log_partition_function().item()
        print(f"True log(Z): {true_log_z:.5f}")
        diff = log_Z_approx - true_log_z
        z_score = abs(diff) / se_log_Z if se_log_Z > 0 else float("inf")
        print(f"Difference (approx - true): {diff:.5f} | Relative error: {diff / true_log_z:.5%}")
        print(f"z-score: {z_score:.2f} (in 95% CI: {z_score <= 1.96}), ESS ratio: {ess_w / M_ais:.1%}")

    # # Assess model via Synchronous Spike Count P(K) using MCMC samples
    # mcmc_eval_samples = true_model.generate_mcmc_samples_batched(
    #     n_samples=10000, burnin=300, separation=10, samples_per_batch=5
    # )
    # plot_synchronous_spike_count(
    #     observed_samples=samples_true_distribution,
    #     model_samples=mcmc_eval_samples,
    #     label_observed="True Distribution",
    #     label_model="Learned Model (MCMC)",
    #     save_path=str(PAIRWISE_BASIC_PLOTS_DIR / "synchronous_spike_count_boltzmann.png")
    # )

    # Calculate 3rd-degree marginals for the true distribution
    # n_neurons = samples_true_distribution.shape[1]
    # triplet_indices = torch.tensor(list(itertools.combinations(range(n_neurons), 3)), device=samples_true_distribution.device)
    # true_triplets = samples_true_distribution[:, triplet_indices[:, 0]] * \
    #     samples_true_distribution[:, triplet_indices[:, 1]] * samples_true_distribution[:, triplet_indices[:, 2]]
    # triplet_corr_true = true_triplets.mean(dim=0)

    # # Calculate model's predicted 3rd-degree marginals
    # learned_triplets = true_model.get_3rd_order_marginals()

    # # Plot 3rd-degree marginals comparison
    # plot_parameter_comparison(
    #     true_params=triplet_corr_true,
    #     learned_params=learned_triplets,
    #     n_neurons=n_neurons,
    #     trained_data="true Boltzmann distribution",
    #     save_path=str(PAIRWISE_HIGHER_ORDER_PLOTS_DIR / "3rd_order_marginals_boltzmann.png"),
    #     compare_marginals=True
    # )

    # Verify theoretical parameter compensation using the information-geometric projection formula
    # verify_triplet_compensation(true_parameters, empirical_model.factors, samples_empirical_distribution,
    #                             samples_true_distribution.shape[1])


def verify_triplet_compensation(true_parameters: torch.Tensor, learned_parameters: torch.Tensor,
                                samples: torch.Tensor, n_neurons: int):
    """
    Verifies theoretical parameter compensation when fitting a pairwise model
    to a 3rd-degree Boltzmann distribution using the Information-Geometric
    (Fisher-Information / Susceptibility) projection:
        Delta theta_pred = [Cov(f, f)]^{-1} * Cov(f, E_3)
        theta_pred = theta_true + Delta theta_pred
    where f(x) = [x_1, ..., x_N, x_1*x_2, ..., x_{N-1}*x_N]^T is the pairwise feature vector
    and E_3(x) = sum_{i<j<k} K_{ijk} x_i x_j x_k is the 3rd-degree energy contribution.
    """
    num_pairs = n_neurons * (n_neurons - 1) // 2
    num_triplets = n_neurons * (n_neurons - 1) * (n_neurons - 2) // 6

    if true_parameters.numel() < n_neurons + num_pairs + num_triplets:
        print("True parameters do not contain 3rd-degree terms. Skipping compensation verification.")
        return

    h_true = true_parameters[:n_neurons].detach().cpu()
    j_true = true_parameters[n_neurons : n_neurons + num_pairs].detach().cpu()
    k_true = true_parameters[n_neurons + num_pairs : n_neurons + num_pairs + num_triplets].detach().cpu()

    h_learned = learned_parameters[:n_neurons].detach().cpu()
    j_learned = learned_parameters[n_neurons : n_neurons + num_pairs].detach().cpu()

    pair_combos = list(itertools.combinations(range(n_neurons), 2))
    triplet_combos = list(itertools.combinations(range(n_neurons), 3))

    X = samples.detach().cpu()  # shape (M, N)
    M = X.shape[0]

    # Build pairwise feature matrix f(x): shape (M, N + num_pairs)
    pairs_tensor = torch.zeros((M, num_pairs), dtype=torch.float32)
    for idx, (i, j) in enumerate(pair_combos):
        pairs_tensor[:, idx] = X[:, i] * X[:, j]
    features = torch.cat([X.float(), pairs_tensor], dim=1)

    # Compute 3rd-degree energy E_3(x) for each sample
    E3 = torch.zeros(M, dtype=torch.float32)
    for idx, (i, j, k) in enumerate(triplet_combos):
        E3 += k_true[idx] * (X[:, i] * X[:, j] * X[:, k])

    # Center features and E_3 to compute covariances
    features_c = features - features.mean(dim=0, keepdim=True)
    E3_c = E3 - E3.mean()

    # Cov(f, f) [Fisher Information Matrix / Susceptibility] and Cov(f, E_3)
    C_ff = (features_c.T @ features_c) / M + 1e-5 * torch.eye(features.shape[1])
    C_fE3 = (features_c.T @ E3_c) / M

    # Solve: Delta theta_pred = C_ff^{-1} @ C_fE3
    delta_theta_pred = torch.linalg.solve(C_ff, C_fE3)

    delta_h_pred = delta_theta_pred[:n_neurons]
    delta_j_pred = delta_theta_pred[n_neurons:]

    h_pred = h_true + delta_h_pred
    j_pred = j_true + delta_j_pred

    corr_j = np.corrcoef(j_learned.numpy(), j_pred.numpy())[0, 1]
    corr_h = np.corrcoef(h_learned.numpy(), h_pred.numpy())[0, 1]

    print("\n" + "=" * 70)
    print(f"VERIFICATION OF FISHER-INFORMATION PROJECTION FORMULA (N = {n_neurons})")
    print("=" * 70)
    print("Formula: Delta theta = [Cov(f, f)]^{-1} * Cov(f, E_3)")
    print("----------------------------------------------------------------------")
    print("1. Pairwise Couplings J_ij:")
    print(f"   True J mean:                     {j_true.mean():.4f}")
    print(f"   Learned J mean:                  {j_learned.mean():.4f}")
    print(f"   Predicted J mean:                {j_pred.mean():.4f}")
    print(f"   Observed mean Delta J:           +{(j_learned - j_true).mean():.4f}")
    print(f"   Predicted mean Delta J:          +{(delta_j_pred).mean():.4f}")
    print(f"   Mean Absolute Prediction Error:  {torch.mean(torch.abs(j_learned - j_pred)):.4f}")
    print(f"   Correlation r(J_learned, J_pred): {corr_j:.4f}")

    print("\n2. Biases h_i:")
    print(f"   True h mean:                     {h_true.mean():.4f}")
    print(f"   Learned h mean:                  {h_learned.mean():.4f}")
    print(f"   Predicted h mean:                {h_pred.mean():.4f}")
    print(f"   Observed mean Delta h:           {(h_learned - h_true).mean():.4f}")
    print(f"   Predicted mean Delta h:          {(delta_h_pred).mean():.4f}")
    print(f"   Mean Absolute Prediction Error:  {torch.mean(torch.abs(h_learned - h_pred)):.4f}")
    print(f"   Correlation r(h_learned, h_pred): {corr_h:.4f}")
    print("=" * 70 + "\n")

    # Plot Learned vs Predicted with exact y = x line
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

    # Subplot 1: J
    ax1.scatter(j_pred, j_learned, color="tab:orange", alpha=0.85, s=55, label=r"Couplings ($J_{ij}$)")
    lims_j = [min(j_pred.min(), j_learned.min()) - 0.04, max(j_pred.max(), j_learned.max()) + 0.04]
    ax1.plot(lims_j, lims_j, "--", color="gray", linewidth=1.5, label="$y = x$")
    ax1.set_xlim(lims_j)
    ax1.set_ylim(lims_j)
    ax1.set_xlabel(r"Predicted $J_{ij}^{\mathrm{pred}} = J_{ij}^{\mathrm{true}} + \Delta J_{ij}^{\mathrm{proj}}$", fontsize=11)
    ax1.set_ylabel(r"Learned $J_{ij}^{\mathrm{learned}}$", fontsize=11)
    ax1.set_title(rf"$J_{{ij}}$ Projection Prediction ($r = {corr_j:.3f}$)", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    # Subplot 2: h
    ax2.scatter(h_pred, h_learned, color="tab:blue", alpha=0.85, s=65, label=r"Biases ($h_i$)")
    lims_h = [min(h_pred.min(), h_learned.min()) - 0.08, max(h_pred.max(), h_learned.max()) + 0.08]
    ax2.plot(lims_h, lims_h, "--", color="gray", linewidth=1.5, label="$y = x$")
    ax2.set_xlim(lims_h)
    ax2.set_ylim(lims_h)
    ax2.set_xlabel(r"Predicted $h_i^{\mathrm{pred}} = h_i^{\mathrm{true}} + \Delta h_i^{\mathrm{proj}}$", fontsize=11)
    ax2.set_ylabel(r"Learned $h_i^{\mathrm{learned}}$", fontsize=11)
    ax2.set_title(rf"$h_i$ Projection Prediction ($r = {corr_h:.3f}$)", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(str(PAIRWISE_HIGHER_ORDER_PLOTS_DIR / f"triplet_compensation_projection_check_{n_neurons}.png"), dpi=300)
    plt.show()


def test_model_on_bernouli():
    """
    Tests the boltzmann model on the bernouli generated correlated distribution
    """
    # --- Testing on bernouli generated distribution ---
    samples_true_distribution, true_parameters = generate_true_pairwise_bernouli_distribution(
        n_neurons=3, num_samples=1024)
    samples_empirical_distribution, true_parameters = generate_empiricial_pairewise_bernouli_distirbution(
        n_neurons=3, num_samples=1024) 
    # print("Plotting the pattern counts for the generated spike raster tensor...")
    # plot_pattern_counts(spike_raster_tensor)
    # train the model and compare
    empirical_model = train_empirical_and_plot(samples_empirical_distribution, samples_true_distribution,
                                               save_path=str(PAIRWISE_BASIC_PLOTS_DIR / "analysis_empirical_bernouli_model.png"),
                                               title="Pairwise MaxEnt Model Evaluation\nTrained on empirical data")
    true_model = train_and_plot(samples_true_distribution,
                                save_path=str(PAIRWISE_BASIC_PLOTS_DIR / "analysis_true_bernouli_model.png"))
    print("True model parameters:", true_model.factors)
    print("Empirical model parameters:", empirical_model.factors)

    # Repeat the trainig of empirical moddel, now with regularization / stopping condition regarding the std
    empirical_reg_model = train_empirical_and_plot(samples_empirical_distribution, samples_true_distribution,
                                                    save_path=str(PAIRWISE_BASIC_PLOTS_DIR / "analysis_emp_bernouli_model_reg.png"),
                                                    regularization=True)
    print("Empirical regularized model parameters:", empirical_reg_model.factors)

    # Compute and compare KL divergence to the true distribution
    kl_unreg_true = empirical_model.compute_kl_divergence(samples_true_distribution)
    kl_reg_true = empirical_reg_model.compute_kl_divergence(samples_true_distribution)
    kl_reg_emp = empirical_reg_model.compute_kl_divergence(samples_empirical_distribution)
    print(f"KL(True || Empirical Model unregularized): {kl_unreg_true:.5f}")
    print(f"KL(True || Empirical Model regularized):   {kl_reg_true:.5f}")
    print(f"KL(Empirical Data || Empirical Model regularized):   {kl_reg_emp:.5f}\n")


def test_model_on_xor():
    """
    Tests the model on a generated XOR distribution.
    """
    # --- Testing on bernouli generated distribution ---
    samples_true_distribution, true_probs = generate_true_xor_distribution(n_neurons=3, num_samples=1024,
                                                                           bernouli=0.5)
    # samples_empirical_distribution, empirical_probs = generate_empirical_xor_distribution(
    #     n_neurons=3, num_samples=1024) 
    print("Plotting the pattern counts for the generated XOR spike raster tensor...")
    plot_pattern_counts(samples_true_distribution)
    # Train the model and compare
    # empirical_model = train_empirical_and_plot(samples_empirical_distribution, samples_true_distribution,
    #                                            save_path=str(PAIRWISE_BASIC_PLOTS_DIR / "analysis_empirical_xor_model.png"),
    #                                            title="Pairwise MaxEnt Model Evaluation\nTrained on empirical data")
    true_model = train_and_plot(samples_true_distribution,
                                save_path=str(PAIRWISE_BASIC_PLOTS_DIR / "analysis_true_xor_model.png"))
    print("True model parameters:", true_model.factors)


def test_higher_order():
    """
    Tests the pairwise model's performance on data generated with strong,
    distinct 3rd-degree correlations that a 2nd-degree model cannot replicate.
    
    We evaluate two separate regimes (both trained with regularization):
      1. Pure 3rd-Degree Dominance (Parity / Spin Triplets):
         Constructs parity-based 3-body clusters with zero baseline pairwise correlation.
         Because all pairwise marginals <x_i x_j> are completely uncoupled, the pairwise
         model essentially fits an independent model, explaining almost 0% of the
         multi-information (I_2 / I_N ≈ 0%).
      2. Mixed 2nd & 3rd-Degree (Baseline Pairwise + Triplet Clusters):
         Combines baseline pairwise couplings with strong triplet clusters.
         The pairwise model successfully captures the 2nd-order correlation structure,
         but hits an information ceiling, explaining only ~50% of the total correlation
         (I_2 / I_N ≈ 50%), leaving the remaining ~50% unexplained.
    """
    folder_to_save = str(PAIRWISE_HIGHER_ORDER_PLOTS_DIR)
    n_neurons = 10
    num_samples = 25000

    # Part 1: Pure 3rd-Degree Dominance (Expected I_2 / I_N ≈ 0%)
    print("\n" + "=" * 75)
    print("TESTING 3RD-DEGREE CORRELATIONS: REGIME 1 (PURE TRIPLET DOMINANCE)")
    print("=" * 75)
    print("Setting pure parity triplets: C = 0.9, h_base = 0.0, j_base = 0.0")
    print("Hypothesis: Pairwise model will fail completely to capture the structure (I_2 / I_N ~ 0%)...\n")

    # Generate parameters using the parity construction
    params_pure = build_3rd_degree_parity_parameters(
        n_neurons=n_neurons,
        triplet_clusters=[(0, 1, 2), (3, 4, 5), (6, 7, 8)],
        C=0.9,
        h_base=0.0,
        j_base=0.0
    )

    # Generate samples from the 3rd-degree Boltzmann distribution
    samples_true_pure, _ = generate_true_boltzmann_distribution_3_degree(
        n_neurons=n_neurons, num_samples=num_samples, parameters=params_pure
    )

    plot_pattern_counts(samples_true_pure)
    # samples_emp_pure, _ = generate_empirical_boltzmann_distribution_3_degree(
    #     n_neurons=n_neurons, num_samples=num_samples, parameters=params_pure
    # )

    # Train regularized pairwise model on distribution's samples
    print("Training regularized pairwise model on Pure 3rd-degree data...")
    model_pure_reg = train_and_plot(
        samples_true_pure,
        save_path=os.path.join(folder_to_save, "analysis_pure_3rd_degree_boltzmann_reg.png"),
        title="Pairwise ME Model on Pure 3rd-Degree Distribution\n(Regularized - Expected I_2/I_N ~ 0%)",
        regularized_train=True,
        non_zero_init=True
    )

    # compare models' parameters to the true parameters
    plot_parameter_comparison(
        params_pure,
        model_pure_reg.factors,
        n_neurons,
        trained_data="pure 3rd-degree distribution",
        save_path=os.path.join(folder_to_save, "boltzmann_param_comparison_pure_3rd_degree.png")
    )

    kl_pure = model_pure_reg.compute_kl_divergence(samples_true_pure)
    print(f"--> Pure 3rd-Degree KL(True || Model): {kl_pure:.5f}\n")

    patterns_pure, true_probs_pure, _ = compute_boltzmann_3_degree_probabilities(
        n_neurons=n_neurons, parameters=params_pure
    )
    plot_synchronous_spike_count(
        observed_probs=true_probs_pure,
        model_probs=model_pure_reg.get_probabilities(patterns_pure),
        patterns=patterns_pure,
        label_observed="True Distribution (Exact)",
        label_model="Learned Model (Exact)",
        save_path=os.path.join(folder_to_save, "synchronous_spike_count_boltzmann_true_3d.png")
    )

    # # Part 2: Mixed 2nd & 3rd-Degree (Expected I_2 / I_N ≈ 50%)
    # print("\n" + "=" * 75)
    # print("TESTING 3RD-DEGREE CORRELATIONS: REGIME 2 (MIXED 2ND & 3RD DEGREE)")
    # print("=" * 75)
    # print("Setting mixed baseline + triplet clusters: C = 0.8, h_base = -1.5, j_base = 0.35")
    # print("Hypothesis: Pairwise model captures pairwise baseline but plateaus at ~50%...\n")

    # # Generate mixed parameters (baseline pairwise + triplet clusters)
    # params_mixed = build_3rd_degree_parity_parameters(
    #     n_neurons=n_neurons,
    #     triplet_clusters=[(0, 1, 2), (3, 4, 5), (6, 7, 8)],
    #     C=0.8,
    #     h_base=-1.5,
    #     j_base=0.35
    # )

    # # Generate samples from the mixed 3rd-degree Boltzmann distribution
    # samples_true_mixed, _ = generate_true_boltzmann_distribution_3_degree(
    #     n_neurons=n_neurons, num_samples=num_samples, parameters=params_mixed
    # )
    # plot_pattern_counts(samples_true_mixed)
    # # samples_emp_mixed, _ = generate_empirical_boltzmann_distribution_3_degree(
    # #     n_neurons=n_neurons, num_samples=num_samples, parameters=params_mixed
    # # )

    # # Train regularized pairwise model on distribution's samples
    # print("Training regularized pairwise model on Mixed 2nd+3rd-degree data...")
    # model_mixed_reg = train_and_plot(
    #     samples_true_mixed,
    #     save_path=os.path.join(folder_to_save, "analysis_mixed_3rd_degree_boltzmann_reg.png"),
    #     title="Pairwise ME Model on Mixed 2nd & 3rd-Degree Distribution\n(Regularized - Expected I_2/I_N ~ 50%)",
    #     regularized_train=True
    # )

    # # compare models' parameters to the true parameters
    # plot_parameter_comparison(
    #     params_mixed,
    #     model_mixed_reg.factors,
    #     n_neurons,
    #     trained_data="mixed 2nd+3rd-degree distribution",
    #     save_path=os.path.join(folder_to_save, "boltzmann_param_comparison_mixed_3rd_degree.png")
    # )

    # kl_mixed = model_mixed_reg.compute_kl_divergence(samples_true_mixed)
    # print(f"--> Mixed 2nd+3rd-Degree KL(True || Model): {kl_mixed:.5f}\n")

    # # Assess model via exact Synchronous Spike Count P(K)
    # patterns_mixed, true_probs_mixed, _ = compute_boltzmann_3_degree_probabilities(
    #     n_neurons=n_neurons, parameters=params_mixed
    # )
    # plot_synchronous_spike_count(
    #     observed_probs=true_probs_mixed,
    #     model_probs=model_mixed_reg.get_probabilities(patterns_mixed),
    #     patterns=patterns_mixed,
    #     label_observed="True Distribution (Exact)",
    #     label_model="Learned Model (Exact)",
    #     save_path=os.path.join(folder_to_save, "synchronous_spike_count_boltzmann_mixed.png")
    # )

    # ----- another sction to comment

    # # calculate the 3rd degree correlation for true distribution:
    # # for the pure 3d distribution
    # triplet_indices = torch.tensor(list(itertools.combinations(range(n_neurons), 3)), device=samples_true_pure.device)
    # true_triplets_pure_3d = samples_true_pure[:, triplet_indices[:, 0]] * \
    #     samples_true_pure[:, triplet_indices[:, 1]] * samples_true_pure[:, triplet_indices[:, 2]]
    # triplet_corr_true_pure_3d = true_triplets_pure_3d.mean(dim=0)

    # # for the mixed 3d distribution
    # true_triplets_mixed_3d = samples_true_mixed[:, triplet_indices[:, 0]] * \
    #     samples_true_mixed[:, triplet_indices[:, 1]] * samples_true_mixed[:, triplet_indices[:, 2]]
    # triplet_corr_true_mixed_3d = true_triplets_mixed_3d.mean(dim=0)

    # # Calculate the learned model's 3rd degree correlation for both pure and mixed distributions
    # learned_triplets_pure_3d = model_pure_reg.get_3rd_order_marginals()
    # learned_triplets_mixed_3d = model_mixed_reg.get_3rd_order_marginals()

    # # plot the results for pure 3rd degree distribution vs the model's:
    # plot_parameter_comparison(
    #     true_params=triplet_corr_true_pure_3d,
    #     learned_params=learned_triplets_pure_3d,
    #     n_neurons=n_neurons,
    #     trained_data="pure 3rd-degree distribution",
    #     save_path=os.path.join(folder_to_save, "3rd_order_marginals_pure_3rd_degree.png"),
    #     compare_marginals=True
    # )

    # # plot the results for mixed 3rd degree distribution vs the model's:
    # plot_parameter_comparison(
    #     true_params=triplet_corr_true_mixed_3d,
    #     learned_params=learned_triplets_mixed_3d,
    #     n_neurons=n_neurons,
    #     trained_data="mixed 2nd+3rd-degree distribution",
    #     save_path=os.path.join(folder_to_save, "3rd_order_marginals_mixed_3rd_degree.png"),
    #     compare_marginals=True
    # )


def test_undersampled_model(n_neurons=10, num_samples=300,
                            n_iterations=1, use_3rd_degree=False):
    """
    Tests pairwise models when their training data is clearly insufficient
    for capturing the full distribution.
    Training data is sampled from a Boltzmann distribution (2nd or 3rd degree),
    but the number of samples is intentionally set to be much smaller than 2^N.
    """
    save_folder = str(PAIRWISE_INSUFFICIENT_PLOTS_DIR)
    os.makedirs(save_folder, exist_ok=True)

    # Generate the true distribution samples and true parameters
    if use_3rd_degree:
        samples_true_distribution, true_parameters = generate_true_boltzmann_distribution_3_degree(
            n_neurons=n_neurons, num_samples=(10 * (2 ** n_neurons))
        )
        all_patterns, true_probs, _ = compute_boltzmann_3_degree_probabilities(
            n_neurons=n_neurons, parameters=true_parameters
        )
    else:
        samples_true_distribution, true_parameters = generate_true_boltzmann_distribution(
            n_neurons=n_neurons, num_samples=(10 * (2 ** n_neurons))
        )
        # Compute the exact true pattern probabilities P_true(x) for all 2^N states (2nd-degree)
        B = torch.zeros((n_neurons, n_neurons), dtype=true_parameters.dtype)
        B[torch.arange(n_neurons), torch.arange(n_neurons)] = true_parameters[:n_neurons]
        num_pairs = n_neurons * (n_neurons - 1) // 2
        if num_pairs > 0:
            upper_triangle_indices = torch.triu_indices(n_neurons, n_neurons, offset=1)
            B[upper_triangle_indices[0], upper_triangle_indices[1]] = true_parameters[n_neurons:]
        all_patterns = torch.tensor(list(itertools.product([0, 1], repeat=n_neurons)), dtype=true_parameters.dtype)
        energies_true = torch.einsum('bi,ij,bj->b', all_patterns, B, all_patterns)
        true_probs = torch.softmax(energies_true, dim=0)

    kl_divergences = []
    models = []

    for i in range(n_iterations):
        # Sample an undersampled empirical dataset directly from exact true_probs
        sampled_indices = torch.multinomial(true_probs, num_samples=num_samples, replacement=True)
        samples_i = all_patterns[sampled_indices]
        # Train a pairwise model on this undersampled data and evaluate against the true distribution
        model_i = train_empirical_and_plot(
            samples_i,
            samples_true_distribution,
            save_path=os.path.join(save_folder, f"undersampled_model_{i+1}.png"),
            title=f"Pairwise Model on Undersampled Data\n(Iteration {i+1}, Samples = {num_samples})",
            regularization=True
        )
        models.append(model_i)
        # compute KL divergence to the true distribution and save in a list
        kl_i = model_i.compute_kl_divergence(samples_true_distribution) 
        kl_divergences.append(kl_i)
        print(f"Iteration {i+1} KL(True || Model): {kl_i:.5f}")

        if i == 0:
            plot_synchronous_spike_count(
                observed_probs=true_probs,
                model_probs=model_i.get_probabilities(all_patterns),
                patterns=all_patterns,
                label_observed="True Distribution (Exact)",
                label_model=f"Undersampled Model (Iter 1, Samples={num_samples})",
                save_path=os.path.join(save_folder, "synchronous_spike_count_undersampled_iter1.png")
            )

    # Compute Ensemble Model KL divergence
    p_models = [torch.softmax(m.get_energies(m.all_words_tensor), dim=0) for m in models]
    p_ensemble = torch.stack(p_models).mean(dim=0)
    p_true_nonzero = true_probs[true_probs > 0]
    p_ens_nonzero = p_ensemble[true_probs > 0]
    kl_ensemble = torch.sum(p_true_nonzero * torch.log(p_true_nonzero / p_ens_nonzero)).item()

    print("\n" + "=" * 60)
    print("UNDERSAMPLING EVALUATION SUMMARY:")
    print(f"Average Individual Model KL: {np.mean(kl_divergences):.5f} +/- {np.std(kl_divergences):.5f}")
    print(f"Ensemble Average Model KL:   {kl_ensemble:.5f}")
    print("=" * 60 + "\n")

    # 1. Plot pattern probabilities comparison (color-coded iterations + black ensemble mean & std vs true)
    # plot_undersampled_probabilities_comparison(
    #     models=models,
    #     true_probs=true_probs,
    #     save_path=os.path.join(save_folder, "undersampled_probabilities_comparison.png")
    # )

    # 2. Plot parameter comparison with mean and std margins vs true parameters
    plot_undersampled_parameter_comparison(
        true_params=true_parameters,
        models=models,
        n_neurons=n_neurons,
        save_path=os.path.join(save_folder, "undersampled_parameter_comparison.png")
    )

    # create a new model that its parameters are the mean of the learned parameters from all models
    mean_factors = torch.mean(torch.stack([m.factors for m in models]), dim=0)
    mean_model = PairwiseMEModel(n_neurons=n_neurons, given_factors=mean_factors)
    kl_mean_model = mean_model.compute_kl_divergence(samples_true_distribution)
    print(f"Mean Model KL(True || Mean Model): {kl_mean_model:.5f}")
    # plot the mean model's performance against the true distribution probabilities
    plot_undersampled_probabilities_comparison(
        models=[mean_model],
        true_probs=true_probs,
        save_path=os.path.join(save_folder, "mean_model_probabilities_comparison.png")
    )


def test_mcmc_samples(model=None, n_neurons=20, num_samples=5000, burn_in=500, thinning=10):
    """
    Generates samples from the given pairwise model using MCMC (Gibbs sampling).
    
    Args:
        model: An instance of PairwiseMEModel.
        num_samples: Total number of samples to generate after burn-in and thinning.
        burn_in: Number of initial samples to discard (burn-in period).
        thinning: Interval for thinning the chain (keep every 'thinning'-th sample).
    Returns:
        samples: A tensor of shape (num_samples, n_neurons) containing the generated samples.
    """
    if model is None:
        # Create a default model using a boltzmann distribution with random parameters
        samples, params = generate_true_boltzmann_distribution(
            n_neurons=n_neurons, num_samples=10)
        model = PairwiseMEModel(n_neurons=n_neurons, given_factors=params)

    # Generate samples using MCMC with flipping bits as the proposal distribution
    samples = model.generate_mcmc_samples_batched(n_samples=num_samples, burnin=burn_in, separation=thinning)

    print("Generated MCMC samples shape:", samples.shape)
    # Compute means and pairwise correlations of the generated samples
    # i.e. <x_i> and <x_i x_j> (strict upper triangle)
    mcmc_marginals = model.get_empirical_marginals(samples)

    # compute original model's means and correlations
    original_marginals = model.get_marginals()

    # calculate MSE between the generated samples' marginals and the original model's marginals
    # both are 1D tensors: [:n_neurons] are means, [n_neurons:] are pairwise correlations
    mse_means = torch.mean((mcmc_marginals[:n_neurons] - original_marginals[:n_neurons]) ** 2).item()
    mse_correlations = torch.mean((mcmc_marginals[n_neurons:] - original_marginals[n_neurons:]) ** 2).item()
    print(f"MSE of Means: {mse_means:.6f}, MSE of Correlations: {mse_correlations:.6f}")
    # print also the root to get the RMSE grasp
    rmse_means = np.sqrt(mse_means)
    rmse_correlations = np.sqrt(mse_correlations)
    print(f"RMSE of Means: {rmse_means:.6f}, RMSE of Correlations: {rmse_correlations:.6f}")
    # print the ratio of means and correlations of the generated samples vs the original model's marginals
    ratio_means = torch.mean(mcmc_marginals[:n_neurons] / original_marginals[:n_neurons]).item()
    ratio_correlations = torch.mean(mcmc_marginals[n_neurons:] / original_marginals[n_neurons:]).item()
    print(f"Ratio of Means: {ratio_means:.6f}, Ratio of Correlations: {ratio_correlations:.6f}")

    # Plot the means and correlations of the generated samples vs the true model's means and correlations
    plot_parameter_comparison(
        true_params=original_marginals,
        learned_params=mcmc_marginals,
        n_neurons=n_neurons,
        trained_data=f"MCMC Samples\n[{num_samples} samples, burn-in={burn_in}, thinning={thinning}]",
        save_path=str(PAIRWISE_SMART_SAMPLING_PLOTS_DIR / "mcmc_samples_marginals_comparison.png"),
        compare_marginals=True
    )

    return samples



def test_gibbs_samples(model=None, n_neurons=20, num_samples=5000, burn_in=500, thinning=10):
    """
    Generates samples from the given pairwise model using Gibbs sampling.
    
    """
    if model is None:
        # Create a default model using a boltzmann distribution with random parameters
        samples, params = generate_true_boltzmann_distribution(
            n_neurons=n_neurons, num_samples=10)
        model = PairwiseMEModel(n_neurons=n_neurons, given_factors=params)

    # Generate samples using Gibbs sampling
    samples = model.generate_gibbs_samples_batched(n_samples=num_samples)

    print("Generated Gibbs samples shape:", samples.shape)
    # Compute means and pairwise correlations of the generated samples
    # i.e. <x_i> and <x_i x_j> (strict upper triangle)
    mcmc_marginals = model.get_empirical_marginals(samples)

    # compute original model's means and correlations
    original_marginals = model.get_marginals()

    # calculate MSE between the generated samples' marginals and the original model's marginals
    # both are 1D tensors: [:n_neurons] are means, [n_neurons:] are pairwise correlations
    mse_means = torch.mean((mcmc_marginals[:n_neurons] - original_marginals[:n_neurons]) ** 2).item()
    mse_correlations = torch.mean((mcmc_marginals[n_neurons:] - original_marginals[n_neurons:]) ** 2).item()
    print(f"MSE of Means: {mse_means:.6f}, MSE of Correlations: {mse_correlations:.6f}")
    # print also the root to get the RMSE grasp
    rmse_means = np.sqrt(mse_means)
    rmse_correlations = np.sqrt(mse_correlations)
    print(f"RMSE of Means: {rmse_means:.6f}, RMSE of Correlations: {rmse_correlations:.6f}")
    # print the ratio of means and correlations of the generated samples vs the original model's marginals
    ratio_means = torch.mean(mcmc_marginals[:n_neurons] / original_marginals[:n_neurons]).item()
    ratio_correlations = torch.mean(mcmc_marginals[n_neurons:] / original_marginals[n_neurons:]).item()
    print(f"Ratio of Means: {ratio_means:.6f}, Ratio of Correlations: {ratio_correlations:.6f}")

    # Plot the means and correlations of the generated samples vs the true model's means and correlations
    plot_parameter_comparison(
        true_params=original_marginals,
        learned_params=mcmc_marginals,
        n_neurons=n_neurons,
        trained_data=f"Gibbs Samples\n[{num_samples} samples]",
        save_path=str(PAIRWISE_SMART_SAMPLING_PLOTS_DIR / "gibbs_samples_marginals_comparison.png"),
        compare_marginals=True
    )

    return samples


if __name__ == "__main__":
    # Uncomment any experiment below to run:
    # test_model_on_boltzmann()
    # test_model_on_bernouli()
    # test_model_on_xor()
    # test_higher_order()
    # test_undersampled_model()
    # test_mcmc_samples()
    # test_gibbs_samples()
    pass
