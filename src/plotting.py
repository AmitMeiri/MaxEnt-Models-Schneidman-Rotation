"""
Plotting and visualization functions for Pairwise MaxEnt Models.
"""
import itertools
import os
import numpy as np
import torch
from matplotlib import pyplot as plt


def plot_pattern_counts(spike_raster, log_scale=False, save_folder=None):
    """
    Plots the count of each unique binary pattern in the spike raster.
    
    spike_raster: torch.Tensor or np.ndarray of shape (num_samples, n_neurons)
    log_scale: bool, whether to plot the y-axis on a log scale
    """
    if isinstance(spike_raster, torch.Tensor):
        spike_raster = spike_raster.detach().cpu().numpy()
        
    spike_raster = spike_raster.astype(int)
    n_samples, n_neurons = spike_raster.shape

    fig, ax = plt.subplots(figsize=(11, 5.5))

    if n_neurons >= 10:
        # Avoid overlapping categorical strings and overlapping bar annotations for large N.
        # Use integer state indices (0 to 2^N - 1)
        num_states = 2 ** n_neurons
        powers_of_two = 2 ** np.arange(n_neurons - 1, -1, -1)
        state_indices = spike_raster @ powers_of_two
        counts_full = np.bincount(state_indices, minlength=num_states)
        x_indices = np.arange(num_states)

        # Plot full distribution over states without overlapping bar borders
        ax.bar(x_indices, counts_full, width=1.0, color='teal', alpha=0.75, edgecolor='none')
        ax.set_xlabel(f'Binary State Integer Index (0 to $2^{{{n_neurons}}} - 1 = {num_states - 1}$)', fontsize=12)
        ax.set_xlim(-5, num_states + 5)

        # Highlight top 3 most frequent states with clean callouts
        top_indices = np.argsort(counts_full)[::-1][:3]
        for idx in top_indices:
            if counts_full[idx] > 0:
                bin_str = np.binary_repr(idx, width=n_neurons)
                ax.annotate(f'#{idx} ({bin_str}): {counts_full[idx]}',
                            xy=(idx, counts_full[idx]),
                            xytext=(0, 10),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8.5,
                            fontweight='semibold', color='darkslategray',
                            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="teal", alpha=0.85),
                            arrowprops=dict(arrowstyle="->", color="teal", lw=0.8))
    else:
        # For small N (< 10), readable categorical bar chart with string patterns
        pattern_strings = [''.join(map(str, row)) for row in spike_raster]
        unique_patterns, counts = np.unique(pattern_strings, return_counts=True)
        sort_order = np.argsort(unique_patterns)
        unique_patterns = unique_patterns[sort_order]
        counts = counts[sort_order]

        bars = ax.bar(unique_patterns, counts, color='teal', edgecolor='black', alpha=0.85)
        ax.set_xlabel('Binary Pattern (x0 x1 ... xn-1)', fontsize=12)

        # Annotate counts on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    ax.set_ylabel('Sample Count' + (' (Log Scale)' if log_scale else ''), fontsize=12)
    ax.set_title(f'Pattern Count Distribution in Spike Raster ($N = {n_neurons}$, Samples = {n_samples})', fontsize=13)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    if log_scale:
        ax.set_yscale('log')

    fig.tight_layout()

    if save_folder is not None:
        os.makedirs(save_folder, exist_ok=True)
        save_filename = os.path.join(save_folder, f"pattern_counts_N{n_neurons}_{n_samples}.png")
        plt.savefig(save_filename, dpi=300)
        print(f"Pattern counts plot saved to: {save_filename}")

    plt.show()


def plot_parameter_comparison(true_params: torch.Tensor, learned_params: torch.Tensor, n_neurons: int,
    trained_data="true distribution", save_path=None, compare_marginals=False, order=None):
    """
    Plots a scatter comparison between true and learned 1D parameter or marginal tensors,
    with a y=x reference line.
    
    Supports:
      - 2nd-order (default): Biases / Means and Pairwise Couplings / Correlations.
      - Pure 3rd-order: Triplet Couplings or Triplet Correlations (<x_i x_j x_k>).
      - Full 3-order (1st + 2nd + 3rd): Means, Pairs, and Triplets together.
    Auto-detects the order based on tensor length if order is None.
    """
    # Detach tensors from computation graph and convert to 1D numpy arrays
    true_np = true_params.detach().cpu().numpy().flatten()
    learned_np = learned_params.detach().cpu().numpy().flatten()

    num_pairs = n_neurons * (n_neurons - 1) // 2
    num_triplets = n_neurons * (n_neurons - 1) * (n_neurons - 2) // 6
    total_3rd = n_neurons + num_pairs + num_triplets
    total_2nd = n_neurons + num_pairs

    # Determine whether we are plotting pure 3rd-order, all 3 orders, or standard 2nd-order
    is_pure_3rd = (order == 3 or order == "3rd") or (
        order is None and len(true_np) == num_triplets and len(learned_np) == num_triplets
    )
    is_full_3rd = (order == "all") or (
        order is None and len(true_np) == total_3rd and len(learned_np) == total_3rd
    )

    groups = []
    if is_pure_3rd:
        label = r"Triplet Correlations ($\langle x_i x_j x_k \rangle$)" if compare_marginals else r"Triplet Interactions ($K_{ijk}$)"
        groups.append((true_np, learned_np, "tab:green", label, "^", 55))
        xlabel = r"True 3rd-Order Marginals ($\langle x_i x_j x_k \rangle$)" if compare_marginals else "True Triplet Parameters"
        ylabel = r"Model 3rd-Order Marginals ($\langle x_i x_j x_k \rangle$)" if compare_marginals else "Learned Triplet Parameters"
        title = f"Model vs. True 3rd-Order Marginals (N = {n_neurons})\n({trained_data})" if compare_marginals else f"Learned vs. True Triplet Parameters (N = {n_neurons})\n({trained_data})"
        save_prefix = "3rd_order_marginals_comparison" if compare_marginals else "3rd_order_param_comparison"
        plot_kind = "3rd-order comparison"
    elif is_full_3rd:
        h_true, h_learned = true_np[:n_neurons], learned_np[:n_neurons]
        j_true = true_np[n_neurons : n_neurons + num_pairs]
        j_learned = learned_np[n_neurons : n_neurons + num_pairs]
        k_true = true_np[n_neurons + num_pairs : total_3rd]
        k_learned = learned_np[n_neurons + num_pairs : total_3rd]

        label_h = r"Means ($\langle x_i \rangle$)" if compare_marginals else r"Biases ($h_i$)"
        label_j = r"Pairwise Correlations ($\langle x_i x_j \rangle$)" if compare_marginals else r"Couplings ($J_{ij}$)"
        label_k = r"Triplet Correlations ($\langle x_i x_j x_k \rangle$)" if compare_marginals else r"Triplets ($K_{ijk}$)"

        groups.append((h_true, h_learned, "tab:blue", label_h, "o", 50))
        groups.append((j_true, j_learned, "tab:orange", label_j, "s", 45))
        groups.append((k_true, k_learned, "tab:green", label_k, "^", 40))

        xlabel = "True Marginals" if compare_marginals else "True Parameters"
        ylabel = "Model Marginals" if compare_marginals else "Learned Parameters"
        title = f"Model vs. True Marginals (1st, 2nd & 3rd Order, N = {n_neurons})\n({trained_data})" if compare_marginals else f"Learned vs. True Parameters (N = {n_neurons})\n({trained_data})"
        save_prefix = "all_marginals_comparison" if compare_marginals else "all_param_comparison"
        plot_kind = "Full order comparison"
    else:
        # Standard 2nd-order (or 1st + 2nd)
        h_true, h_learned = true_np[:n_neurons], learned_np[:n_neurons]
        j_true = true_np[n_neurons : n_neurons + num_pairs]
        j_learned = learned_np[n_neurons : n_neurons + num_pairs]

        first_label = r"Means ($\langle x_i \rangle$)" if compare_marginals else r"Biases ($h_i$)"
        second_label = r"Pairwise Correlations ($\langle x_i x_j \rangle$)" if compare_marginals else r"Couplings ($J_{ij}$)"

        groups.append((h_true, h_learned, "tab:blue", first_label, "o", 60))
        groups.append((j_true, j_learned, "tab:orange", second_label, "s", 60))

        xlabel = "True Marginals" if compare_marginals else "True Parameters"
        ylabel = "Empirical / Model Marginals" if compare_marginals else "Learned Parameters"
        title = f"Empirical vs. True Marginals (N = {n_neurons})\n({trained_data})" if compare_marginals else f"Learned vs. True Parameters (N = {n_neurons})\n({trained_data})"
        save_prefix = "marginals_comparison" if compare_marginals else "boltzman_param_comparison"
        plot_kind = "Marginals comparison" if compare_marginals else "Parameter comparison"

    fig, ax = plt.subplots(figsize=(6.5, 6))

    # Scatter plot for each group
    for x_vals, y_vals, col, grp_label, marker, sz in groups:
        ax.scatter(
            x_vals,
            y_vals,
            color=col,
            label=grp_label,
            marker=marker,
            alpha=0.85,
            s=sz,
            zorder=3,
        )

    # Determine bounds for the y = x reference line from all plotted values
    all_x = np.concatenate([g[0] for g in groups])
    all_y = np.concatenate([g[1] for g in groups])
    all_vals = np.concatenate([all_x, all_y])
    min_val, max_val = all_vals.min(), all_vals.max()
    margin = 0.1 * (max_val - min_val) if max_val > min_val else 0.5
    lims = [min_val - margin, max_val + margin]

    # Plot y = x line
    ax.plot(
        lims,
        lims,
        linestyle="--",
        color="gray",
        linewidth=1.5,
        label="$y = x$",
        zorder=2,
    )

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    plt.tight_layout()
    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"{plot_kind} plot saved to: {save_path}")
    else:
        from src.paths import PAIRWISE_BASIC_PLOTS_DIR
        PAIRWISE_BASIC_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        tag = trained_data.replace(" ", "_").replace("/", "_")
        save_filename = str(PAIRWISE_BASIC_PLOTS_DIR / f"{save_prefix}_{tag}_{n_neurons}.png")
        plt.savefig(save_filename, dpi=300)
        print(f"{plot_kind} plot saved to: {save_filename}")
    plt.show()


def plot_undersampled_probabilities_comparison(models, true_probs, save_path=None):
    """
    Plots model-predicted state probabilities P_model(x) (y-axis) vs true probabilities
    P_true(x) (x-axis) for all 2^N binary states across multiple undersampled training iterations.
    
    Each model iteration is plotted with semi-transparent color-coded circles so overlap
    does not hide density. The ensemble mean of probabilities across iterations is plotted
    in black with standard deviation error bars.
    """
    if isinstance(true_probs, torch.Tensor):
        true_probs_np = true_probs.detach().cpu().numpy()
    else:
        true_probs_np = np.asarray(true_probs)

    num_models = len(models)
    all_model_probs = []

    fig, ax = plt.subplots(figsize=(8, 7.5))

    # Color palette for individual iterations
    cmap = plt.colormaps["tab10"] if hasattr(plt, "colormaps") else plt.cm.get_cmap("tab10")

    for idx, model in enumerate(models):
        with torch.no_grad():
            energies = model.get_energies(model.all_words_tensor)
            p_model = torch.softmax(energies, dim=0).detach().cpu().numpy()
        all_model_probs.append(p_model)

        ax.scatter(
            true_probs_np,
            p_model,
            color=cmap(idx % 10),
            alpha=0.20,
            s=20,
            edgecolors="none",
            label=f"Iteration {idx + 1}",
            zorder=3
        )

    all_model_probs = np.array(all_model_probs)  # shape (num_models, 2^N)
    mean_probs = np.mean(all_model_probs, axis=0)
    std_probs = np.std(all_model_probs, axis=0)

    # Plot error bars for std margins in semi-transparent black
    ax.errorbar(
        true_probs_np,
        mean_probs,
        yerr=std_probs,
        fmt="none",
        ecolor="black",
        elinewidth=0.5,
        capsize=0,
        alpha=0.20,
        zorder=4
    )

    # Plot ensemble mean in semi-transparent black triangles
    ax.scatter(
        true_probs_np,
        mean_probs,
        color="black",
        s=30,
        marker="^",
        alpha=0.35,
        edgecolors="none",
        label=r"Ensemble Mean ($\bar{P}_{\mathrm{model}} \pm \mathrm{Std}$)",
        zorder=5
    )

    # Reference y = x line
    valid_true = true_probs_np[true_probs_np > 0]
    valid_mean = mean_probs[mean_probs > 0]
    min_val = min(valid_true.min(), valid_mean.min())
    max_val = max(true_probs_np.max(), mean_probs.max())
    lims = [min_val * 0.5, max_val * 2.0]

    ax.plot(lims, lims, linestyle="--", color="gray", linewidth=1.5, label="$y = x$", zorder=2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(r"True Probability $P_{\mathrm{true}}(x)$ (log scale)", fontsize=11)
    ax.set_ylabel(r"Model Predicted Probability $P_{\mathrm{model}}(x)$ (log scale)", fontsize=11)
    ax.set_title(
        f"Undersampled Models vs. True Pattern Probabilities\n({num_models} Iterations, $2^{{{models[0].size}}} = {len(true_probs_np)}$ States)",
        fontsize=12,
        fontweight="bold"
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    plt.tight_layout()
    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Probabilities comparison plot saved to: {save_path}")
    plt.show()


def plot_undersampled_parameter_comparison(true_params, models, n_neurons, save_path=None):
    """
    Plots the mean and standard deviation of learned parameters (h and J) across
    undersampled training iterations against the true parameters, with a y = x reference line.
    """
    if isinstance(true_params, torch.Tensor):
        true_np = true_params.detach().cpu().numpy().flatten()
    else:
        true_np = np.asarray(true_params).flatten()

    num_pairs = n_neurons * (n_neurons - 1) // 2
    h_true = true_np[:n_neurons]
    j_true = true_np[n_neurons : n_neurons + num_pairs]

    # Collect learned parameters from all models
    all_factors = np.array([m.factors.detach().cpu().numpy().flatten() for m in models])
    mean_factors = np.mean(all_factors, axis=0)
    std_factors = np.std(all_factors, axis=0)

    h_mean = mean_factors[:n_neurons]
    h_std = std_factors[:n_neurons]
    j_mean = mean_factors[n_neurons : n_neurons + num_pairs]
    j_std = std_factors[n_neurons : n_neurons + num_pairs]

    fig, ax = plt.subplots(figsize=(6.5, 6.5))

    # Plot biases h with error bars
    ax.errorbar(
        h_true,
        h_mean,
        yerr=h_std,
        fmt="o",
        color="tab:blue",
        ecolor="tab:blue",
        elinewidth=1.2,
        capsize=3.5,
        capthick=1.0,
        label=r"Biases ($h_i$) Mean $\pm$ Std",
        alpha=0.9,
        markersize=6.5,
        zorder=3
    )

    # Plot couplings J with error bars
    ax.errorbar(
        j_true,
        j_mean,
        yerr=j_std,
        fmt="s",
        color="tab:orange",
        ecolor="tab:orange",
        elinewidth=1.2,
        capsize=3.5,
        capthick=1.0,
        label=r"Couplings ($J_{ij}$) Mean $\pm$ Std",
        alpha=0.9,
        markersize=6,
        zorder=3
    )

    # Determine bounds for the y = x reference line
    all_vals_x = np.concatenate([h_true, j_true])
    all_vals_y = np.concatenate([h_mean - h_std, h_mean + h_std, j_mean - j_std, j_mean + j_std])
    min_val = min(all_vals_x.min(), all_vals_y.min())
    max_val = max(all_vals_x.max(), all_vals_y.max())
    margin = 0.1 * (max_val - min_val) if max_val > min_val else 0.5
    lims = [min_val - margin, max_val + margin]

    ax.plot(lims, lims, linestyle="--", color="gray", linewidth=1.5, label="$y = x$", zorder=2)

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("True Parameters", fontsize=11)
    ax.set_ylabel(r"Learned Parameters (Mean $\pm$ Std)", fontsize=11)
    ax.set_title(
        rf"Learned vs. True Parameters (Mean $\pm$ Std over {len(models)} Runs, N = {n_neurons})",
        fontsize=12,
        fontweight="bold"
    )
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", fontsize=9.5)

    plt.tight_layout()
    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Parameter comparison plot saved to: {save_path}")
    plt.show()


def plot_synchronous_spike_count(observed_samples=None, model_samples=None,
                                 observed_probs=None, model_probs=None,
                                 patterns=None,
                                 label_observed="Observed Data",
                                 label_model="Model (MCMC)",
                                 log_scale=True,
                                 save_path=None,
                                 title=None):
    """
    Compares the synchronous spike count distribution P(K) between two distributions,
    where K is the number of simultaneously active neurons.

    Supports either:
      - Sample-based: pass `observed_samples` and `model_samples` (e.g. MCMC).
      - Exact probability-based: pass `observed_probs` and/or `model_probs` along with
        `patterns` (or `observed_samples` / `model_samples` containing the 2^N patterns).
      - Mixed (e.g. exact `observed_probs` + `patterns` vs MCMC `model_samples`).

    Returns:
        p_obs: np.ndarray of shape (n_neurons + 1,) with observed P(K).
        p_model: np.ndarray of shape (n_neurons + 1,) with model P(K).
        tv_distance: Total Variation distance 0.5 * sum(|P_obs(K) - P_model(K)|).
    """
    def _to_pk(samples, probs=None, fallback_patterns=None):
        pts = samples if samples is not None else fallback_patterns
        if pts is None:
            raise ValueError("Must provide samples or `patterns` when passing probabilities.")
        arr = pts.detach().cpu().numpy() if isinstance(pts, torch.Tensor) else np.asarray(pts)
        # Convert {-1, +1} Ising spins to {0, 1} if needed; otherwise sum {0, 1} directly
        if arr.min() < 0:
            arr = (arr + 1.0) / 2.0
        k_counts = np.round(arr.sum(axis=1)).astype(int)
        n_neurons_local = arr.shape[1]

        if probs is not None:
            weights = probs.detach().cpu().numpy() if isinstance(probs, torch.Tensor) else np.asarray(probs)
            pk = np.bincount(k_counts, weights=weights, minlength=n_neurons_local + 1)
        else:
            pk = np.bincount(k_counts, minlength=n_neurons_local + 1).astype(float)

        return pk / pk.sum(), n_neurons_local

    p_obs, n_obs = _to_pk(observed_samples, probs=observed_probs, fallback_patterns=patterns)
    p_model, n_mod = _to_pk(model_samples, probs=model_probs, fallback_patterns=patterns)
    if n_obs != n_mod:
        raise ValueError(f"Distributions must have the same number of neurons, got {n_obs} and {n_mod}.")

    n_neurons = n_obs

    # Quantitative comparison scores on P(K)
    tv_distance = 0.5 * np.sum(np.abs(p_obs - p_model))
    eps = 1e-12
    mask = p_obs > 0
    kl_pk = np.sum(p_obs[mask] * np.log(p_obs[mask] / np.maximum(p_model[mask], eps)))

    k_vals = np.arange(n_neurons + 1)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Plot MCMC model as a translucent histogram + dashed curve, and observed data as a solid curve
    ax.bar(k_vals, p_model, width=0.7, color="tab:orange", alpha=0.25, edgecolor="tab:orange",
           linewidth=1.0, label=f"{label_model} (Histogram)")
    ax.plot(k_vals, p_model, linestyle="--", marker="s", color="tab:orange", markersize=5,
            linewidth=1.8, label=f"{label_model} (Curve)")
    ax.plot(k_vals, p_obs, linestyle="-", marker="o", color="tab:blue", markersize=6,
            linewidth=2.2, label=label_observed, zorder=4)

    if log_scale:
        ax.set_yscale("log")
        # Set sensible lower y-limit based on smallest positive probability
        pos_vals = np.concatenate([p_obs[p_obs > 0], p_model[p_model > 0]])
        if pos_vals.size > 0:
            ax.set_ylim(bottom=max(pos_vals.min() * 0.5, 1e-7))

    ax.set_xticks(k_vals if n_neurons <= 25 else np.linspace(0, n_neurons, 11, dtype=int))
    ax.set_xlabel("Simultaneous Spikes $K$", fontsize=11)
    ax.set_ylabel(r"$P(K)$" + (" (log scale)" if log_scale else ""), fontsize=11)

    default_title = f"Synchronous Spike Count Distribution $P(K)$ (N = {n_neurons})"
    ax.set_title(
        f"{title if title else default_title}\n"
        f"TV Distance = {tv_distance:.5f}  |  $D_{{KL}}(P_{{obs}} \\parallel P_{{model}})$ = {kl_pk:.5f}",
        fontsize=12,
        fontweight="bold"
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=9.5)

    plt.tight_layout()
    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Synchronous spike count P(K) plot saved to: {save_path}")
    plt.show()

    return p_obs, p_model, tv_distance


def _sample_pairs_and_means(samples_a: torch.Tensor, samples_b: torch.Tensor, max_pairs: int = 5000):
    """Compute 1st-order means <x_i> and (up to max_pairs randomly sampled) 2nd-order pairs <x_i x_j>."""
    xa = samples_a.float()
    xb = samples_b.float()
    n = xa.shape[1]

    means_a = xa.mean(dim=0).cpu().numpy()
    means_b = xb.mean(dim=0).cpu().numpy()

    num_pairs = n * (n - 1) // 2
    if num_pairs == 0:
        return means_a, means_b, np.array([]), np.array([])

    if num_pairs > max_pairs:
        # Randomly sample unique pairs (i < j) directly without computing full N x N matrix if huge
        sampled = set()
        while len(sampled) < max_pairs:
            i, j = sorted(np.random.choice(n, size=2, replace=False).tolist())
            sampled.add((i, j))
        pair_idx = torch.tensor(sorted(sampled), dtype=torch.long, device=xa.device)
        chunk_a = max(1, 5_000_000 // max(1, xa.shape[0]))
        pairs_a = np.concatenate([
            (xa[:, pair_idx[s : s + chunk_a, 0]] * xa[:, pair_idx[s : s + chunk_a, 1]]).mean(dim=0).cpu().numpy()
            for s in range(0, pair_idx.shape[0], chunk_a)
        ])
        pair_idx_b = pair_idx.to(xb.device)
        chunk_b = max(1, 5_000_000 // max(1, xb.shape[0]))
        pairs_b = np.concatenate([
            (xb[:, pair_idx_b[s : s + chunk_b, 0]] * xb[:, pair_idx_b[s : s + chunk_b, 1]]).mean(dim=0).cpu().numpy()
            for s in range(0, pair_idx_b.shape[0], chunk_b)
        ])
    else:
        upper_a = torch.triu_indices(n, n, offset=1, device=xa.device)
        pairs_a = ((xa.T @ xa) / xa.shape[0])[upper_a[0], upper_a[1]].cpu().numpy()
        upper_b = torch.triu_indices(n, n, offset=1, device=xb.device)
        pairs_b = ((xb.T @ xb) / xb.shape[0])[upper_b[0], upper_b[1]].cpu().numpy()

    return means_a, means_b, pairs_a, pairs_b


def _sample_triplets(samples_a: torch.Tensor, samples_b: torch.Tensor, max_triplets: int = 5000):
    """Compute (up to max_triplets randomly sampled) 3rd-order correlations <x_i x_j x_k>."""
    xa = samples_a.float()
    xb = samples_b.float()
    n = xa.shape[1]

    num_triplets = n * (n - 1) * (n - 2) // 6
    if num_triplets == 0:
        return np.array([]), np.array([])

    if num_triplets > max_triplets:
        sampled = set()
        while len(sampled) < max_triplets:
            i, j, k = sorted(np.random.choice(n, size=3, replace=False).tolist())
            sampled.add((i, j, k))
        tri_list = sorted(sampled)
    else:
        tri_list = list(itertools.combinations(range(n), 3))

    t_idx_a = torch.tensor(tri_list, dtype=torch.long, device=xa.device)
    chunk_a = max(1, 5_000_000 // max(1, xa.shape[0]))
    tri_a = np.concatenate([
        (xa[:, t_idx_a[s : s + chunk_a, 0]] * xa[:, t_idx_a[s : s + chunk_a, 1]] * xa[:, t_idx_a[s : s + chunk_a, 2]]).mean(dim=0).cpu().numpy()
        for s in range(0, t_idx_a.shape[0], chunk_a)
    ])

    t_idx_b = t_idx_a.to(xb.device)
    chunk_b = max(1, 5_000_000 // max(1, xb.shape[0]))
    tri_b = np.concatenate([
        (xb[:, t_idx_b[s : s + chunk_b, 0]] * xb[:, t_idx_b[s : s + chunk_b, 1]] * xb[:, t_idx_b[s : s + chunk_b, 2]]).mean(dim=0).cpu().numpy()
        for s in range(0, t_idx_b.shape[0], chunk_b)
    ])

    return tri_a, tri_b


def _exact_marginals_from_probs(
    all_words_tensor: torch.Tensor,
    true_probs: torch.Tensor,
    model_gibbs_samples: torch.Tensor,
    max_points: int = 5000,
    chunk_size: int = 65536,
):
    """Compute exact 1st, 2nd, and (up to max_points) 3rd-order marginals from true_probs vs. model Gibbs samples."""
    aw = all_words_tensor.float()
    pt = true_probs.to(aw.device).float()
    xb = model_gibbs_samples.to(aw.device).float()
    n = aw.shape[1]

    true_means = (pt.unsqueeze(1) * aw).sum(dim=0).cpu().numpy()
    model_means = xb.mean(dim=0).cpu().numpy()

    num_pairs = n * (n - 1) // 2
    if num_pairs == 0:
        true_pairs = model_pairs = np.array([])
    elif num_pairs > max_points:
        sampled = set()
        while len(sampled) < max_points:
            i, j = sorted(np.random.choice(n, size=2, replace=False).tolist())
            sampled.add((i, j))
        p_idx = torch.tensor(sorted(sampled), dtype=torch.long, device=aw.device)
        true_pairs = ((aw[:, p_idx[:, 0]] * aw[:, p_idx[:, 1]]) * pt.unsqueeze(1)).sum(dim=0).cpu().numpy()
        model_pairs = (xb[:, p_idx[:, 0]] * xb[:, p_idx[:, 1]]).mean(dim=0).cpu().numpy()
    else:
        u_idx = torch.triu_indices(n, n, offset=1, device=aw.device)
        true_pairs = ((aw * pt.unsqueeze(1)).T @ aw)[u_idx[0], u_idx[1]].cpu().numpy()
        model_pairs = ((xb.T @ xb) / xb.shape[0])[u_idx[0], u_idx[1]].cpu().numpy()

    num_triplets = n * (n - 1) * (n - 2) // 6
    if num_triplets == 0:
        true_tri = model_tri = np.array([])
    else:
        if num_triplets > max_points:
            sampled = set()
            while len(sampled) < max_points:
                i, j, k = sorted(np.random.choice(n, size=3, replace=False).tolist())
                sampled.add((i, j, k))
            tri_list = sorted(sampled)
        else:
            tri_list = list(itertools.combinations(range(n), 3))
        t_idx = torch.tensor(tri_list, dtype=torch.long, device=aw.device)
        ii, jj, kk = t_idx[:, 0], t_idx[:, 1], t_idx[:, 2]
        tri_sum = torch.zeros(len(tri_list), dtype=torch.float32, device=aw.device)
        for start in range(0, aw.shape[0], chunk_size):
            ac = aw[start : start + chunk_size]
            pc = pt[start : start + chunk_size].unsqueeze(1)
            tri_sum += ((ac[:, ii] * ac[:, jj] * ac[:, kk]) * pc).sum(dim=0)
        true_tri = tri_sum.cpu().numpy()
        model_tri = (xb[:, ii] * xb[:, jj] * xb[:, kk]).mean(dim=0).cpu().numpy()

    return true_means, model_means, true_pairs, model_pairs, true_tri, model_tri


def plot_model_evaluation_dashboard(
    train_samples: torch.Tensor,
    model_gibbs_samples: torch.Tensor,
    loss_history: list,
    marginal_distances: list,
    recorded_iterations: list,
    get_model_probs_fn,
    get_model_log_probs_fn,
    model_info_str: str,
    true_probs: torch.Tensor = None,
    true_gibbs_samples: torch.Tensor = None,
    get_true_probs_fn=None,
    all_words_tensor: torch.Tensor = None,
    ais_info_str: str = "",
    loss_label: str = "Loss",
    dist_label: str = "Max Marginal Distance",
    max_points: int = 5000,
    compare_marginals_to_true: bool = False,
    save_path: str = None,
    title: str = None,
    show: bool = True,
):
    """
    Unified 2x3 evaluation dashboard for both RPModel and PairwiseMEModel (supports any N).

    Panels:
      1 (Top-Left):     Training Dynamics (Loss & Max Marginal Distance).
      2 (Top-Middle):   1st & 2nd Order Marginals (<x_i> and <x_i x_j>, Data vs. Model).
      3 (Top-Right):    3rd-Order Correlations (<x_i x_j x_k>, Data vs. Model).
      4 (Bottom-Left):  Population Synchrony Distribution P(K) (Data vs. Model).
      5 (Bottom-Right): Pattern Probabilities (Log-Log):
                        - True vs. Model (if true_probs or get_true_probs_fn is provided),
                        - Empirical Observed Data vs. Model (only patterns with P_emp > 0, if no true source).

    Any panel with more than `max_points` (default 5000) points randomly subsamples `max_points`
    points *before* computing expensive per-point statistics/probabilities.
    """
    n = train_samples.shape[1]

    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    with torch.no_grad():
        # Unique observed training patterns (for KL(Data || Model), E[log10 P], and Panel 5 fallback)
        unique_patterns, counts = torch.unique(train_samples, dim=0, return_counts=True)
        p_emp_unique = counts.float() / train_samples.shape[0]

        log_p_model_unique = get_model_log_probs_fn(unique_patterns).detach().cpu()
        p_emp_cpu = p_emp_unique.detach().cpu()

        # Exact KL(Data || Model) = sum_{x in observed} P_emp(x) * (log P_emp(x) - log P_model(x))
        kl_data = torch.sum(p_emp_cpu * (torch.log(p_emp_cpu.clamp_min(1e-30)) - log_p_model_unique)).item()
        model_log10_ll = (torch.sum(p_emp_cpu * log_p_model_unique).item()) / np.log(10.0)

        # Exact KL(True || Model) when N <= 20 and full true_probs + all_words_tensor are provided
        kl_true = None
        true_log10_ll = None
        p_model_all = None
        if n <= 20 and true_probs is not None and all_words_tensor is not None:
            p_true_cpu = true_probs.detach().cpu().float()
            p_model_all = get_model_probs_fn(all_words_tensor).detach().cpu().float()
            mask_kl = p_true_cpu > 1e-12
            kl_true = torch.sum(
                p_true_cpu[mask_kl]
                * (torch.log(p_true_cpu[mask_kl]) - torch.log(p_model_all[mask_kl].clamp_min(1e-12)))
            ).item()

            powers = (2 ** torch.arange(n - 1, -1, -1, device=unique_patterns.device)).to(unique_patterns.dtype)
            u_idx = torch.matmul(unique_patterns, powers).long().cpu()
            true_log10_ll = torch.sum(p_emp_cpu * torch.log10(p_true_cpu[u_idx].clamp_min(1e-30))).item()
        elif get_true_probs_fn is not None:
            p_true_obs_all = get_true_probs_fn(unique_patterns).detach().cpu().float()
            true_log10_ll = torch.sum(p_emp_cpu * torch.log10(p_true_obs_all.clamp_min(1e-30))).item()

    # Build suptitle with model parameters + KL(True || Model) and/or KL(Data || Model)
    header_line = title if title else model_info_str
    if title and model_info_str and model_info_str not in title:
        header_line = f"{title}  [{model_info_str}]"

    metrics_parts = []
    if kl_true is not None:
        metrics_parts.append(f"KL(True || Model): {kl_true:.5f}")
    metrics_parts.append(f"KL(Data || Model): {kl_data:.5f}")
    ll_str = f"Train E[log10 P]: {model_log10_ll:.3f}"
    if true_log10_ll is not None:
        ll_str += f" (True: {true_log10_ll:.3f})"
    metrics_parts.append(ll_str)
    if ais_info_str:
        metrics_parts.append(ais_info_str)

    fig = plt.figure(figsize=(20, 11.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.08], hspace=0.36, wspace=0.28)
    fig.subplots_adjust(top=0.88)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1:])

    fig.suptitle(
        f"{header_line}\n" + "  |  ".join(metrics_parts),
        fontsize=12,
        fontweight="bold",
        y=0.965,
    )

    # --- Panel 1 (Top-Left): Training Dynamics ---
    loss_x = (
        recorded_iterations
        if len(loss_history) == len(recorded_iterations)
        else list(range(1, len(loss_history) + 1))
    )
    color_loss = "tab:purple"
    ax1.set_xlabel("Iterations", fontsize=11)
    ax1.set_ylabel(loss_label, color=color_loss, fontsize=11)
    l1 = ax1.plot(loss_x, loss_history, color=color_loss, lw=1.8, label=loss_label) if len(loss_history) > 0 else []
    ax1.tick_params(axis="y", labelcolor=color_loss)
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)

    ax1_twin = ax1.twinx()
    color_dist = "tab:orange"
    ax1_twin.set_ylabel(f"{dist_label} (log scale)", color=color_dist, fontsize=11)
    l2 = ax1_twin.plot(
        recorded_iterations,
        marginal_distances,
        color=color_dist,
        marker="o",
        markersize=3.5,
        lw=1.2,
        label=dist_label,
    ) if len(marginal_distances) > 0 else []
    ax1_twin.tick_params(axis="y", labelcolor=color_dist)
    ax1_twin.set_yscale("log")

    lines = l1 + l2
    if lines:
        ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, fontsize=9)
    ax1.set_title("1. Training Dynamics", fontsize=11, fontweight="bold")

    # --- Panel 2 & 3: 1st, 2nd & 3rd Order Marginals (True vs Model or Train vs Model) ---
    if compare_marginals_to_true and n <= 20 and true_probs is not None and all_words_tensor is not None:
        data_means, model_means, data_pairs, model_pairs, data_tri, model_tri = _exact_marginals_from_probs(
            all_words_tensor, true_probs, model_gibbs_samples, max_points=max_points
        )
        ref_xlabel_2 = "True Statistics (Exact)"
        ref_xlabel_3 = r"True 3rd-Order (Exact, $\langle x_i x_j x_k \rangle$)"
    elif compare_marginals_to_true and true_gibbs_samples is not None:
        data_means, model_means, data_pairs, model_pairs = _sample_pairs_and_means(
            true_gibbs_samples, model_gibbs_samples, max_pairs=max_points
        )
        data_tri, model_tri = _sample_triplets(true_gibbs_samples, model_gibbs_samples, max_triplets=max_points)
        ref_xlabel_2 = "True Statistics (Gibbs)"
        ref_xlabel_3 = r"True 3rd-Order (Gibbs, $\langle x_i x_j x_k \rangle$)"
    else:
        data_means, model_means, data_pairs, model_pairs = _sample_pairs_and_means(
            train_samples, model_gibbs_samples, max_pairs=max_points
        )
        data_tri, model_tri = _sample_triplets(train_samples, model_gibbs_samples, max_triplets=max_points)
        ref_xlabel_2 = "Data Statistics (Train)"
        ref_xlabel_3 = r"Data 3rd-Order ($\langle x_i x_j x_k \rangle$)"

    ax2.scatter(data_means, model_means, color="tab:blue", alpha=0.85, s=55, label=r"Means ($\langle x_i \rangle$)", zorder=3)
    if len(data_pairs) > 0:
        ax2.scatter(
            data_pairs, model_pairs, color="tab:orange", alpha=0.55, s=30, marker="s",
            label=rf"Pairs ($\langle x_i x_j \rangle$, $n={len(data_pairs)}$)", zorder=3
        )
    all_m = np.concatenate([data_means, model_means, data_pairs, model_pairs])
    m_min, m_max = all_m.min(), all_m.max()
    m_pad = 0.05 * (m_max - m_min) if m_max > m_min else 0.05
    lims = [max(0.0, m_min - m_pad), min(1.0, m_max + m_pad)]
    ax2.plot(lims, lims, linestyle="--", color="gray", lw=1.5, label="$y = x$", zorder=2)
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel(ref_xlabel_2, fontsize=11)
    ax2.set_ylabel("Model Statistics (Gibbs)", fontsize=11)
    ax2.set_title("2. 1st & 2nd Order Marginals", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(frameon=True, fontsize=9)

    # --- Panel 3 (Top-Right): 3rd-Order Correlations ---
    if len(data_tri) > 0:
        ax3.scatter(
            data_tri, model_tri, color="tab:purple", alpha=0.45, s=22, edgecolors="none",
            label=rf"Triplets ($\langle x_i x_j x_k \rangle$, $n={len(data_tri)}$)", zorder=3
        )
        t_all = np.concatenate([data_tri, model_tri])
        t_min, t_max = t_all.min(), t_all.max()
        t_pad = 0.05 * (t_max - t_min) if t_max > t_min else 0.05
        t_lims = [max(0.0, t_min - t_pad), min(1.0, t_max + t_pad)]
        ax3.plot(t_lims, t_lims, linestyle="--", color="gray", lw=1.5, label="$y = x$", zorder=2)
        ax3.set_xlim(t_lims)
        ax3.set_ylim(t_lims)
        ax3.set_aspect("equal", adjustable="box")
        if len(data_tri) > 1 and np.std(data_tri) > 1e-12 and np.std(model_tri) > 1e-12:
            r_tri = np.corrcoef(data_tri, model_tri)[0, 1]
            r2_tri_str = f"{r_tri ** 2:.4f}"
        else:
            r2_tri_str = "N/A"
        ax3.text(
            0.04, 0.92, rf"$R^2 = {r2_tri_str}$", transform=ax3.transAxes,
            fontsize=10.5, fontweight="bold", verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="gray", alpha=0.85),
        )
    ax3.set_xlabel(ref_xlabel_3, fontsize=11)
    ax3.set_ylabel("Model 3rd-Order (Gibbs)", fontsize=11)
    ax3.set_title("3. 3rd-Order Correlations", fontsize=11, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="lower right", frameon=True, fontsize=9)

    # --- Panel 4 (Bottom-Left): Population Synchrony P(K) ---
    k_data = train_samples.sum(dim=1).long().cpu().numpy()
    pk_data = np.bincount(k_data, minlength=n + 1) / len(k_data)
    ks = np.arange(n + 1)

    pk_list = [pk_data[pk_data > 0]]
    k_all = all_words_tensor.sum(dim=1).long().cpu() if (n <= 20 and all_words_tensor is not None) else None

    if n <= 20 and true_probs is not None and k_all is not None:
        pk_true = torch.bincount(k_all, weights=true_probs.detach().cpu().float(), minlength=n + 1).numpy()
        ax4.plot(ks, pk_true, "k-", lw=2.0, alpha=0.8, label="True $P(K)$ (Exact)", zorder=4)
        pk_list.append(pk_true[pk_true > 0])
    elif n > 20 and true_gibbs_samples is not None:
        k_true_g = true_gibbs_samples.sum(dim=1).long().cpu().numpy()
        pk_true_g = np.bincount(k_true_g, minlength=n + 1) / len(k_true_g)
        ax4.plot(ks, pk_true_g, "k-", lw=2.0, alpha=0.8, label="True $P(K)$ (Gibbs)", zorder=4)
        pk_list.append(pk_true_g[pk_true_g > 0])

    if n <= 20 and p_model_all is not None and k_all is not None:
        pk_model = torch.bincount(k_all, weights=p_model_all, minlength=n + 1).numpy()
        model_pk_label = "Model $P(K)$ (Exact)"
    else:
        k_model = model_gibbs_samples.sum(dim=1).long().cpu().numpy()
        pk_model = np.bincount(k_model, minlength=n + 1) / len(k_model)
        model_pk_label = "Model $P(K)$ (Gibbs)"

    pk_list.append(pk_model[pk_model > 0])
    ax4.plot(ks, pk_data, "o-", color="tab:blue", lw=1.6, markersize=4.0, alpha=0.85, label="Data $P(K)$")
    ax4.plot(ks, pk_model, "s--", color="tab:orange", lw=1.8, markersize=4.5, label=model_pk_label)
    ax4.set_yscale("log")
    pos_pk = np.concatenate(pk_list)
    if pos_pk.size > 0:
        ax4.set_ylim(bottom=max(pos_pk.min() * 0.5, 1e-6))
    ax4.set_xlabel("Simultaneous Active Neurons $K$", fontsize=11)
    ax4.set_ylabel("Probability $P(K)$ (log scale)", fontsize=11)
    ax4.set_title(f"4. Population Synchrony $P(K)$ (N = {n})", fontsize=11, fontweight="bold")
    ax4.grid(True, which="both", linestyle=":", alpha=0.5)
    ax4.legend(frameon=True, fontsize=9)

    # --- Panel 5 (Bottom-Middle+Right): Pattern Probabilities (True vs Model, or Observed Data vs Model) ---
    with torch.no_grad():
        if n <= 20 and true_probs is not None and p_model_all is not None:
            target_np = true_probs.detach().cpu().numpy()
            model_np = p_model_all.numpy()
            mask_p = (target_np > 0) & (model_np > 0)
            x_plot, y_plot = target_np[mask_p], model_np[mask_p]
            if len(x_plot) > max_points:
                rand_idx = np.random.choice(len(x_plot), size=max_points, replace=False)
                x_plot, y_plot = x_plot[rand_idx], y_plot[rand_idx]
            p_xlabel = r"True Probability $P_{\mathrm{true}}(x)$ (log scale)"
            p_title = f"5. Model vs. True Pattern Probabilities (Log-Log, $n={len(x_plot)}$ of $2^{{{n}}}$)"
            scatter_color = "tab:blue"
        elif get_true_probs_fn is not None:
            # N > 20 with known true_model: randomly subsample up to max_points unique observed patterns first
            num_u = unique_patterns.shape[0]
            if num_u > max_points:
                rand_idx = np.random.choice(num_u, size=max_points, replace=False)
                sub_patterns = unique_patterns[rand_idx]
            else:
                sub_patterns = unique_patterns
            x_np = get_true_probs_fn(sub_patterns).detach().cpu().numpy()
            y_np = get_model_probs_fn(sub_patterns).detach().cpu().numpy()
            mask_p = (x_np > 0) & (y_np > 0)
            x_plot, y_plot = x_np[mask_p], y_np[mask_p]
            p_xlabel = r"True Probability $P_{\mathrm{true}}(x)$ (AIS, log scale)"
            p_title = f"5. Model vs. True Probabilities on Data Patterns (Log-Log, $n={len(x_plot)}$)"
            scatter_color = "tab:blue"
        else:
            # Unknown source (real/external data): only patterns observed in data (P_emp > 0), subsampled to max_points
            num_u = unique_patterns.shape[0]
            if num_u > max_points:
                rand_idx = np.random.choice(num_u, size=max_points, replace=False)
                sub_patterns = unique_patterns[rand_idx]
                x_np = p_emp_cpu[rand_idx].numpy()
            else:
                sub_patterns = unique_patterns
                x_np = p_emp_cpu.numpy()
            y_np = get_model_probs_fn(sub_patterns).detach().cpu().numpy()
            mask_p = (x_np > 0) & (y_np > 0)
            x_plot, y_plot = x_np[mask_p], y_np[mask_p]
            p_xlabel = r"Empirical Data Probability $P_{\mathrm{emp}}(x)$ (log scale)"
            p_title = f"5. Model vs. Observed Data Probabilities ($P_{{\\mathrm{{emp}}}} > 0$, $n={len(x_plot)}$)"
            scatter_color = "tab:green"

    if len(x_plot) > 0:
        ax5.scatter(x_plot, y_plot, color=scatter_color, alpha=0.4, s=16, edgecolors="none",
                    label=f"Patterns ($n={len(x_plot)}$)", zorder=3)
        ax5.set_xscale("log")
        ax5.set_yscale("log")
        if len(x_plot) > 1 and np.std(np.log10(x_plot)) > 1e-12 and np.std(np.log10(y_plot)) > 1e-12:
            r_p = np.corrcoef(np.log10(x_plot), np.log10(y_plot))[0, 1]
            r2_p_str = f"{r_p ** 2:.4f}"
        else:
            r2_p_str = "N/A"
        p_lims = [min(x_plot.min(), y_plot.min()) * 0.4, max(x_plot.max(), y_plot.max()) * 2.0]
        ax5.plot(p_lims, p_lims, linestyle="--", color="gray", lw=1.5, label="$y = x$", zorder=2)
        ax5.set_xlim(p_lims)
        ax5.set_ylim(p_lims)
        ax5.text(
            0.03, 0.92, rf"$R^2 = {r2_p_str}$ (log scale)", transform=ax5.transAxes,
            fontsize=10.5, fontweight="bold", verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="gray", alpha=0.85),
        )
    ax5.set_xlabel(p_xlabel, fontsize=11)
    ax5.set_ylabel(r"Model Probability $P_{\mathrm{model}}(x)$ (log scale)", fontsize=11)
    ax5.set_title(p_title, fontsize=11, fontweight="bold")
    ax5.grid(True, which="both", linestyle=":", alpha=0.5)
    ax5.legend(loc="lower right", frameon=True, fontsize=9.5)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved evaluation dashboard to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "kl_true_model": kl_true,
        "kl_data_model": kl_data,
        "log10_ll": model_log10_ll,
    }


def plot_single_model_test_dashboard(
    test_samples: torch.Tensor,
    model_gibbs_samples: torch.Tensor,
    get_model_log_probs_fn,
    model_info_str: str,
    train_samples: torch.Tensor = None,
    ais_info_str: str = "",
    max_points: int = 5000,
    compare_marginals_to_true: bool = False,
    save_path: str = None,
    title: str = None,
    show: bool = True,
):
    """
    Single-model 2x2 held-out test evaluation dashboard.

    Panels:
      1 (Top-Left):     Test 1st & 2nd Order Marginals (Test Data vs Model)
      2 (Top-Right):    Test 3rd-Order Correlations (Test Data vs Model)
      3 (Bottom-Left):  Test Population Synchrony P(K) (Test Data vs Model)
      4 (Bottom-Right): Test Pattern Probabilities P_test(x) vs P_model(x) (Log-Log)
    """
    n = test_samples.shape[1]

    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    with torch.no_grad():
        unique_test, counts = torch.unique(test_samples, dim=0, return_counts=True)
        p_test_unique = (counts.float() / test_samples.shape[0]).detach().cpu()
        log_p_model_unique = get_model_log_probs_fn(unique_test).detach().cpu()

        kl_test = torch.sum(p_test_unique * (torch.log(p_test_unique.clamp_min(1e-30)) - log_p_model_unique)).item()
        ll_test = (torch.sum(p_test_unique * log_p_model_unique).item()) / np.log(10.0)

        ll_train = None
        if train_samples is not None:
            u_tr, c_tr = torch.unique(train_samples, dim=0, return_counts=True)
            p_tr = (c_tr.float() / train_samples.shape[0]).detach().cpu()
            ll_train = (torch.sum(p_tr * get_model_log_probs_fn(u_tr).detach().cpu()).item()) / np.log(10.0)

    header_line = title if title else model_info_str
    if title and model_info_str and model_info_str not in title:
        header_line = f"{title}  [{model_info_str}]"

    metrics_parts = [f"KL(Test || Model): {kl_test:.5f}", f"Test E[log10 P]: {ll_test:.4f}"]
    if ll_train is not None:
        metrics_parts.append(f"Train E[log10 P]: {ll_train:.4f}")
    if ais_info_str:
        metrics_parts.append(ais_info_str)

    fig = plt.figure(figsize=(15, 11.5))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.28)
    fig.subplots_adjust(top=0.88)
    ax2 = fig.add_subplot(gs[0, 0])
    ax3 = fig.add_subplot(gs[0, 1])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])

    fig.suptitle(f"{header_line}\n" + "  |  ".join(metrics_parts), fontsize=12, fontweight="bold", y=0.965)

    # --- Panel 1: 1st & 2nd Order Marginals (Test Data vs Model) ---
    data_means, model_means, data_pairs, model_pairs = _sample_pairs_and_means(
        test_samples, model_gibbs_samples, max_pairs=max_points
    )
    ax2.scatter(data_means, model_means, color="tab:blue", alpha=0.85, s=55, label=r"Means ($\langle x_i \rangle$)", zorder=3)
    if len(data_pairs) > 0:
        ax2.scatter(
            data_pairs, model_pairs, color="tab:orange", alpha=0.55, s=30, marker="s",
            label=rf"Pairs ($\langle x_i x_j \rangle$, $n={len(data_pairs)}$)", zorder=3
        )
    all_m = np.concatenate([data_means, model_means, data_pairs, model_pairs])
    m_min, m_max = all_m.min(), all_m.max()
    m_pad = 0.05 * (m_max - m_min) if m_max > m_min else 0.05
    lims = [max(0.0, m_min - m_pad), min(1.0, m_max + m_pad)]
    ax2.plot(lims, lims, linestyle="--", color="gray", lw=1.5, label="$y = x$", zorder=2)
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel("Test Data Statistics", fontsize=11)
    ax2.set_ylabel("Model Statistics (Gibbs)", fontsize=11)
    ax2.set_title("1. Test 1st & 2nd Order Marginals", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(frameon=True, fontsize=9)

    # --- Panel 3: 3rd-Order Correlations (Test Data vs Model) ---
    data_tri, model_tri = _sample_triplets(test_samples, model_gibbs_samples, max_triplets=max_points)
    if len(data_tri) > 0:
        ax3.scatter(
            data_tri, model_tri, color="tab:purple", alpha=0.45, s=22, edgecolors="none",
            label=rf"Triplets ($\langle x_i x_j x_k \rangle$, $n={len(data_tri)}$)", zorder=3
        )
        t_all = np.concatenate([data_tri, model_tri])
        t_min, t_max = t_all.min(), t_all.max()
        t_pad = 0.05 * (t_max - t_min) if t_max > t_min else 0.05
        t_lims = [max(0.0, t_min - t_pad), min(1.0, t_max + t_pad)]
        ax3.plot(t_lims, t_lims, linestyle="--", color="gray", lw=1.5, label="$y = x$", zorder=2)
        ax3.set_xlim(t_lims)
        ax3.set_ylim(t_lims)
        ax3.set_aspect("equal", adjustable="box")
        if len(data_tri) > 1 and np.std(data_tri) > 1e-12 and np.std(model_tri) > 1e-12:
            r_tri = np.corrcoef(data_tri, model_tri)[0, 1]
            r2_tri_str = f"{r_tri ** 2:.4f}"
        else:
            r2_tri_str = "N/A"
        ax3.text(
            0.04, 0.92, rf"$R^2 = {r2_tri_str}$", transform=ax3.transAxes,
            fontsize=10.5, fontweight="bold", verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="gray", alpha=0.85),
        )
    ax3.set_xlabel(r"Test Data 3rd-Order ($\langle x_i x_j x_k \rangle$)", fontsize=11)
    ax3.set_ylabel("Model 3rd-Order (Gibbs)", fontsize=11)
    ax3.set_title("2. Test 3rd-Order Correlations", fontsize=11, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="lower right", frameon=True, fontsize=9)

    # --- Panel 4: Population Synchrony P(K) ---
    ks = np.arange(n + 1)
    pk_test = np.bincount(test_samples.sum(dim=1).long().cpu().numpy(), minlength=n + 1) / test_samples.shape[0]
    pk_model = np.bincount(model_gibbs_samples.sum(dim=1).long().cpu().numpy(), minlength=n + 1) / model_gibbs_samples.shape[0]
    ax4.plot(ks, pk_test, "o-", color="tab:blue", lw=1.6, markersize=4.0, alpha=0.85, label="Test Data $P(K)$")
    ax4.plot(ks, pk_model, "s--", color="tab:orange", lw=1.8, markersize=4.5, label="Model $P(K)$ (Gibbs)")
    ax4.set_yscale("log")
    pos_pk = np.concatenate([pk_test[pk_test > 0], pk_model[pk_model > 0]])
    if pos_pk.size > 0:
        ax4.set_ylim(bottom=max(pos_pk.min() * 0.5, 1e-6))
    ax4.set_xlabel("Simultaneous Active Neurons $K$", fontsize=11)
    ax4.set_ylabel("Probability $P(K)$ (log scale)", fontsize=11)
    ax4.set_title(f"3. Test Population Synchrony $P(K)$ (N = {n})", fontsize=11, fontweight="bold")
    ax4.grid(True, which="both", linestyle=":", alpha=0.5)
    ax4.legend(frameon=True, fontsize=9)

    # --- Panel 4: Held-Out Pattern Probabilities (Log-Log, color-coded by K) ---
    k_unique = unique_test.sum(dim=1).long().cpu().numpy()
    num_u = unique_test.shape[0]
    if num_u > max_points:
        rand_idx = np.random.choice(num_u, size=max_points, replace=False)
        x_np = p_test_unique[rand_idx].numpy()
        y_np = np.exp(log_p_model_unique[rand_idx].numpy().astype(np.float64))
        k_np = k_unique[rand_idx]
    else:
        x_np = p_test_unique.numpy()
        y_np = np.exp(log_p_model_unique.numpy().astype(np.float64))
        k_np = k_unique
    mask_p = np.isfinite(x_np) & np.isfinite(y_np) & (x_np > 0) & (y_np > 0)
    x_plot, y_plot, k_plot = x_np[mask_p], y_np[mask_p], k_np[mask_p]
    if len(x_plot) > 0:
        order = np.argsort(k_plot)
        sc = ax5.scatter(
            x_plot[order], y_plot[order], c=k_plot[order], cmap="viridis",
            alpha=0.55, s=16, edgecolors="none",
            label=f"Test Patterns ($n={len(x_plot)}$)", zorder=3,
        )
        cbar = fig.colorbar(sc, ax=ax5, pad=0.02)
        cbar.set_label("Active Neurons $K = \\sum_i x_i$", fontsize=10)
        ax5.set_xscale("log")
        ax5.set_yscale("log")
        if len(x_plot) > 1 and np.std(np.log10(x_plot)) > 1e-12 and np.std(np.log10(y_plot)) > 1e-12:
            r_p = np.corrcoef(np.log10(x_plot), np.log10(y_plot))[0, 1]
            r2_p_str = f"{r_p ** 2:.4f}"
        else:
            r2_p_str = "N/A"
        p_lims = [min(x_plot.min(), y_plot.min()) * 0.4, max(x_plot.max(), y_plot.max()) * 2.0]
        ax5.plot(p_lims, p_lims, linestyle="--", color="gray", lw=1.5, label="$y = x$", zorder=2)
        ax5.set_xlim(p_lims)
        ax5.set_ylim(p_lims)
        ax5.text(
            0.03, 0.92, rf"$R^2 = {r2_p_str}$ (log scale)", transform=ax5.transAxes,
            fontsize=10.5, fontweight="bold", verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="gray", alpha=0.85),
        )
    ax5.set_xlabel(r"Test Empirical Probability $P_{\mathrm{test}}(x)$ (log scale)", fontsize=11)
    ax5.set_ylabel(r"Model Probability $P_{\mathrm{model}}(x)$ (log scale)", fontsize=11)
    ax5.set_title(f"4. Model vs. Test Data Probabilities ($P_{{\\mathrm{{test}}}} > 0$, $n={len(x_plot)}$)", fontsize=11, fontweight="bold")
    ax5.grid(True, which="both", linestyle=":", alpha=0.5)
    ax5.legend(loc="lower right", frameon=True, fontsize=9.5)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved single-model test dashboard to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "kl_test_model": kl_test,
        "log10_ll_test": ll_test,
        "log10_ll_train": ll_train,
    }


def plot_test_comparison_dashboard(
    test_samples: torch.Tensor,
    rp_gibbs_samples: torch.Tensor,
    pw_gibbs_samples: torch.Tensor,
    get_rp_log_probs_fn,
    get_pw_log_probs_fn,
    rp_label: str = "RP Model",
    pw_label: str = "Pairwise Model",
    train_samples: torch.Tensor = None,
    max_points: int = 5000,
    compare_marginals_to_true: bool = False,
    save_path: str = None,
    title: str = None,
    show: bool = True,
):
    """
    Side-by-side 2x3 evaluation dashboard comparing RPModel vs PairwiseMEModel
    on a held-out test set of raw/empirical data.

    Panels:
      1 (Top-Left):     1st & 2nd Order Marginals (Test Data vs RP & Pairwise)
      2 (Top-Middle):   3rd-Order Correlations (Test Data vs RP & Pairwise)
      3 (Top-Right):    Population Synchrony P(K) (Test Data vs RP & Pairwise)
      4 (Bottom-Left):  Held-Out Pattern Probabilities P_test(x) vs P_model(x) (Log-Log)
      5 (Bottom-Mid):   Held-Out Log10-Likelihood Distribution & Summary Metrics
      6 (Bottom-Right): Per-Sample Log10 P_RP(x) - Log10 P_PW(x) vs Synchrony K
    """
    n = test_samples.shape[1]

    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    with torch.no_grad():
        unique_test, counts = torch.unique(test_samples, dim=0, return_counts=True)
        p_test_unique = (counts.float() / test_samples.shape[0]).detach().cpu()

        log_p_rp_unique = get_rp_log_probs_fn(unique_test).detach().cpu()
        log_p_pw_unique = get_pw_log_probs_fn(unique_test).detach().cpu()

        rp_kl_test = torch.sum(p_test_unique * (torch.log(p_test_unique.clamp_min(1e-30)) - log_p_rp_unique)).item()
        pw_kl_test = torch.sum(p_test_unique * (torch.log(p_test_unique.clamp_min(1e-30)) - log_p_pw_unique)).item()

        rp_ll_test = (torch.sum(p_test_unique * log_p_rp_unique).item()) / np.log(10.0)
        pw_ll_test = (torch.sum(p_test_unique * log_p_pw_unique).item()) / np.log(10.0)

        # Subsample test points for per-sample log10 likelihood panels
        if test_samples.shape[0] > max_points:
            sub_idx = torch.randperm(test_samples.shape[0])[:max_points]
            test_sub = test_samples[sub_idx]
        else:
            test_sub = test_samples
        rp_log10_pts = (get_rp_log_probs_fn(test_sub).detach().cpu().numpy()) / np.log(10.0)
        pw_log10_pts = (get_pw_log_probs_fn(test_sub).detach().cpu().numpy()) / np.log(10.0)
        k_sub = test_sub.sum(dim=1).long().cpu().numpy()

        rp_ll_train = pw_ll_train = None
        if train_samples is not None:
            u_tr, c_tr = torch.unique(train_samples, dim=0, return_counts=True)
            p_tr = (c_tr.float() / train_samples.shape[0]).detach().cpu()
            rp_ll_train = (torch.sum(p_tr * get_rp_log_probs_fn(u_tr).detach().cpu()).item()) / np.log(10.0)
            pw_ll_train = (torch.sum(p_tr * get_pw_log_probs_fn(u_tr).detach().cpu()).item()) / np.log(10.0)

    fig = plt.figure(figsize=(20, 11.5))
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.28)
    fig.subplots_adjust(top=0.87)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    header = title if title else f"Held-Out Test Set Comparison (N = {n}, T_test = {test_samples.shape[0]})"
    metrics_line = (
        f"{rp_label}: KL(Test||M)={rp_kl_test:.4f}, E[log10 P]={rp_ll_test:.4f}  |  "
        f"{pw_label}: KL(Test||M)={pw_kl_test:.4f}, E[log10 P]={pw_ll_test:.4f}"
    )
    fig.suptitle(f"{header}\n{metrics_line}", fontsize=12, fontweight="bold", y=0.96)

    # --- Panel 1: 1st & 2nd Order Marginals (Test Data vs RP & Pairwise) ---
    d_m_rp, rp_m, d_p_rp, rp_p = _sample_pairs_and_means(test_samples, rp_gibbs_samples, max_pairs=max_points)
    d_m_pw, pw_m, d_p_pw, pw_p = _sample_pairs_and_means(test_samples, pw_gibbs_samples, max_pairs=max_points)

    ax1.scatter(d_m_rp, rp_m, color="tab:blue", alpha=0.8, s=45, label=f"{rp_label} Means", zorder=3)
    ax1.scatter(d_m_pw, pw_m, color="tab:orange", alpha=0.65, s=45, marker="^", label=f"{pw_label} Means", zorder=3)
    if len(d_p_rp) > 0:
        ax1.scatter(d_p_rp, rp_p, color="tab:cyan", alpha=0.35, s=18, marker="s", label=f"{rp_label} Pairs", zorder=2)
        ax1.scatter(d_p_pw, pw_p, color="tab:red", alpha=0.3, s=18, marker="x", label=f"{pw_label} Pairs", zorder=2)

    all_m = np.concatenate([d_m_rp, rp_m, pw_m, d_p_rp, rp_p, pw_p])
    m_min, m_max = all_m.min(), all_m.max()
    m_pad = 0.05 * (m_max - m_min) if m_max > m_min else 0.05
    lims = [max(0.0, m_min - m_pad), min(1.0, m_max + m_pad)]
    ax1.plot(lims, lims, "--", color="gray", lw=1.4, label="$y = x$", zorder=1)
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("Test Data Marginals", fontsize=11)
    ax1.set_ylabel("Model Marginals (Gibbs)", fontsize=11)
    ax1.set_title("1. Test 1st & 2nd Order Marginals", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(frameon=True, fontsize=8)

    # --- Panel 2: 3rd-Order Correlations (Test Data vs RP & Pairwise) ---
    d_t_rp, rp_t = _sample_triplets(test_samples, rp_gibbs_samples, max_triplets=max_points)
    d_t_pw, pw_t = _sample_triplets(test_samples, pw_gibbs_samples, max_triplets=max_points)
    if len(d_t_rp) > 0:
        r2_rp = np.corrcoef(d_t_rp, rp_t)[0, 1] ** 2 if np.std(d_t_rp) > 1e-12 and np.std(rp_t) > 1e-12 else float("nan")
        r2_pw = np.corrcoef(d_t_pw, pw_t)[0, 1] ** 2 if np.std(d_t_pw) > 1e-12 and np.std(pw_t) > 1e-12 else float("nan")
        ax2.scatter(d_t_rp, rp_t, color="tab:blue", alpha=0.35, s=18, edgecolors="none",
                    label=f"{rp_label} ($R^2={r2_rp:.3f}$)", zorder=3)
        ax2.scatter(d_t_pw, pw_t, color="tab:orange", alpha=0.35, s=18, marker="^", edgecolors="none",
                    label=f"{pw_label} ($R^2={r2_pw:.3f}$)", zorder=3)
        t_all = np.concatenate([d_t_rp, rp_t, d_t_pw, pw_t])
        t_min, t_max = t_all.min(), t_all.max()
        t_pad = 0.05 * (t_max - t_min) if t_max > t_min else 0.05
        t_lims = [max(0.0, t_min - t_pad), min(1.0, t_max + t_pad)]
        ax2.plot(t_lims, t_lims, "--", color="gray", lw=1.4, label="$y = x$", zorder=2)
        ax2.set_xlim(t_lims)
        ax2.set_ylim(t_lims)
        ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel(r"Test Data 3rd-Order ($\langle x_i x_j x_k \rangle$)", fontsize=11)
    ax2.set_ylabel("Model 3rd-Order (Gibbs)", fontsize=11)
    ax2.set_title("2. Test 3rd-Order Correlations", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)

    # --- Panel 3: Population Synchrony P(K) ---
    ks = np.arange(n + 1)
    pk_test = np.bincount(test_samples.sum(dim=1).long().cpu().numpy(), minlength=n + 1) / test_samples.shape[0]
    pk_rp = np.bincount(rp_gibbs_samples.sum(dim=1).long().cpu().numpy(), minlength=n + 1) / rp_gibbs_samples.shape[0]
    pk_pw = np.bincount(pw_gibbs_samples.sum(dim=1).long().cpu().numpy(), minlength=n + 1) / pw_gibbs_samples.shape[0]

    ax3.plot(ks, pk_test, "ko-", lw=1.8, markersize=3.5, label="Test Data $P(K)$", zorder=4)
    ax3.plot(ks, pk_rp, "s--", color="tab:blue", lw=1.6, markersize=3.5, alpha=0.9, label=f"{rp_label} $P(K)$", zorder=3)
    ax3.plot(ks, pk_pw, "^:", color="tab:orange", lw=1.6, markersize=3.8, alpha=0.9, label=f"{pw_label} $P(K)$", zorder=3)
    ax3.set_yscale("log")
    pos_pk = np.concatenate([pk_test[pk_test > 0], pk_rp[pk_rp > 0], pk_pw[pk_pw > 0]])
    if pos_pk.size > 0:
        ax3.set_ylim(bottom=max(pos_pk.min() * 0.5, 1e-6))
    ax3.set_xlabel("Simultaneous Active Neurons $K$", fontsize=11)
    ax3.set_ylabel("Probability $P(K)$ (log scale)", fontsize=11)
    ax3.set_title(f"3. Test Population Synchrony $P(K)$", fontsize=11, fontweight="bold")
    ax3.grid(True, which="both", linestyle=":", alpha=0.5)
    ax3.legend(frameon=True, fontsize=8.5)

    # --- Panel 4: Held-Out Pattern Probabilities (Log-Log) ---
    num_u = unique_test.shape[0]
    if num_u > max_points:
        r_idx = np.random.choice(num_u, size=max_points, replace=False)
        x_emp = p_test_unique[r_idx].numpy()
        y_rp = np.exp(log_p_rp_unique[r_idx].numpy())
        y_pw = np.exp(log_p_pw_unique[r_idx].numpy())
    else:
        x_emp = p_test_unique.numpy()
        y_rp = np.exp(log_p_rp_unique.numpy())
        y_pw = np.exp(log_p_pw_unique.numpy())

    mask_rp = (x_emp > 0) & (y_rp > 0)
    mask_pw = (x_emp > 0) & (y_pw > 0)
    if np.any(mask_rp):
        ax4.scatter(x_emp[mask_rp], y_rp[mask_rp], color="tab:blue", alpha=0.35, s=14, edgecolors="none", label=rp_label, zorder=3)
    if np.any(mask_pw):
        ax4.scatter(x_emp[mask_pw], y_pw[mask_pw], color="tab:orange", alpha=0.35, s=14, marker="^", edgecolors="none", label=pw_label, zorder=3)
    all_p = np.concatenate([x_emp[mask_rp], y_rp[mask_rp], y_pw[mask_pw]]) if (np.any(mask_rp) or np.any(mask_pw)) else np.array([])
    if all_p.size > 0:
        ax4.set_xscale("log")
        ax4.set_yscale("log")
        p_lims = [all_p.min() * 0.4, all_p.max() * 2.0]
        ax4.plot(p_lims, p_lims, "--", color="gray", lw=1.4, label="$y = x$", zorder=2)
        ax4.set_xlim(p_lims)
        ax4.set_ylim(p_lims)
    ax4.set_xlabel(r"Test Empirical Probability $P_{\mathrm{test}}(x)$", fontsize=11)
    ax4.set_ylabel(r"Model Probability $P_{\mathrm{model}}(x)$", fontsize=11)
    ax4.set_title(f"4. Test Pattern Probabilities ($n={min(num_u, max_points)}$)", fontsize=11, fontweight="bold")
    ax4.grid(True, which="both", linestyle=":", alpha=0.5)
    ax4.legend(loc="lower right", frameon=True, fontsize=8.5)

    # --- Panel 5: Held-Out Log10-Likelihood Distribution ---
    bins = np.linspace(min(rp_log10_pts.min(), pw_log10_pts.min()), max(rp_log10_pts.max(), pw_log10_pts.max()), 40)
    ax5.hist(rp_log10_pts, bins=bins, density=True, alpha=0.45, color="tab:blue", label=f"{rp_label} ($\\mu={rp_ll_test:.3f}$)")
    ax5.hist(pw_log10_pts, bins=bins, density=True, alpha=0.45, color="tab:orange", label=f"{pw_label} ($\\mu={pw_ll_test:.3f}$)")
    ax5.axvline(rp_ll_test, color="tab:blue", linestyle="--", lw=1.8)
    ax5.axvline(pw_ll_test, color="tab:orange", linestyle="--", lw=1.8)
    if rp_ll_train is not None and pw_ll_train is not None:
        ax5.text(
            0.03, 0.94,
            f"Train E[log10 P]:\n  RP: {rp_ll_train:.4f}\n  PW: {pw_ll_train:.4f}",
            transform=ax5.transAxes, fontsize=8.5, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.85),
        )
    ax5.set_xlabel(r"Per-Sample $\log_{10} P_{\mathrm{model}}(x)$", fontsize=11)
    ax5.set_ylabel("Density", fontsize=11)
    ax5.set_title("5. Test Log-Likelihood Distribution", fontsize=11, fontweight="bold")
    ax5.grid(True, linestyle=":", alpha=0.5)
    ax5.legend(loc="upper right", frameon=True, fontsize=8.5)

    # --- Panel 6: Per-Sample Log10 Likelihood Difference vs Synchrony K ---
    delta_ll = rp_log10_pts - pw_log10_pts
    rp_win_pct = 100.0 * np.mean(delta_ll > 0)
    ax6.scatter(k_sub, delta_ll, color="tab:purple", alpha=0.3, s=14, edgecolors="none", zorder=3)
    ax6.axhline(0.0, color="gray", linestyle="--", lw=1.4, zorder=2)
    ax6.axhline(np.mean(delta_ll), color="tab:purple", linestyle="-", lw=1.6,
                label=f"Mean $\\Delta={np.mean(delta_ll):+.4f}$ (RP higher: {rp_win_pct:.1f}%)", zorder=4)
    ax6.set_xlabel("Simultaneous Active Neurons $K$", fontsize=11)
    ax6.set_ylabel(r"$\log_{10} P_{\mathrm{RP}}(x) - \log_{10} P_{\mathrm{PW}}(x)$", fontsize=11)
    ax6.set_title("6. Per-Sample Advantage (RP vs Pairwise)", fontsize=11, fontweight="bold")
    ax6.grid(True, linestyle=":", alpha=0.5)
    ax6.legend(loc="best", frameon=True, fontsize=8.5)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved test comparison dashboard to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "rp_kl_test": rp_kl_test,
        "pw_kl_test": pw_kl_test,
        "rp_log10_ll_test": rp_ll_test,
        "pw_log10_ll_test": pw_ll_test,
        "rp_win_pct": rp_win_pct,
    }


def plot_rp_vs_pairwise_probabilities(
    samples: torch.Tensor,
    get_rp_log_probs_fn,
    get_pw_log_probs_fn,
    rp_label: str = "RP Model",
    pw_label: str = "Pairwise Model",
    max_points: int = 10000,
    save_path: str = None,
    title: str = None,
    show: bool = True,
):
    """
    Separate scatter plot comparing P_RP(x) vs P_Pairwise(x) on up to `max_points` (default 10,000)
    sampled datapoints using each model's exact or AIS-approximated log(Z),
    color-coded by the number of firing neurons K = sum(x_i) in each pattern.
    """
    if samples is None or samples.shape[0] == 0:
        return None

    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    with torch.no_grad():
        total_n = samples.shape[0]
        if total_n > max_points:
            idx = torch.randperm(total_n)[:max_points]
            sub_samples = samples[idx]
        else:
            sub_samples = samples

        # Use float64 before exp to avoid float32 underflow on rare high-N patterns
        log_p_rp = get_rp_log_probs_fn(sub_samples).detach().cpu().numpy().astype(np.float64)
        log_p_pw = get_pw_log_probs_fn(sub_samples).detach().cpu().numpy().astype(np.float64)
        k_vals = sub_samples.sum(dim=1).long().cpu().numpy()

        p_rp = np.exp(log_p_rp)
        p_pw = np.exp(log_p_pw)
        log10_rp = log_p_rp / np.log(10.0)
        log10_pw = log_p_pw / np.log(10.0)

    mask = np.isfinite(p_rp) & np.isfinite(p_pw) & (p_rp > 0) & (p_pw > 0)
    x_plot = p_pw[mask]
    y_plot = p_rp[mask]
    k_plot = k_vals[mask]
    delta_log10 = log10_rp[mask] - log10_pw[mask]

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    if len(x_plot) > 0:
        # Sort by K so rarer high-K points are drawn on top and remain visible
        order = np.argsort(k_plot)
        sc = ax.scatter(
            x_plot[order],
            y_plot[order],
            c=k_plot[order],
            cmap="viridis",
            alpha=0.55,
            s=14,
            edgecolors="none",
            zorder=3,
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("Active Neurons $K = \\sum_i x_i$", fontsize=11)

        ax.set_xscale("log")
        ax.set_yscale("log")
        p_min = min(x_plot.min(), y_plot.min()) * 0.4
        p_max = max(x_plot.max(), y_plot.max()) * 2.0
        if p_min > 0 and p_max > p_min:
            ax.plot([p_min, p_max], [p_min, p_max], linestyle="--", color="gray", lw=1.6, label="$P_{\\mathrm{RP}} = P_{\\mathrm{PW}}$", zorder=4)
            ax.set_xlim(p_min, p_max)
            ax.set_ylim(p_min, p_max)
            ax.set_aspect("equal", adjustable="box")

        if len(x_plot) > 1 and np.std(log10_pw[mask]) > 1e-12 and np.std(log10_rp[mask]) > 1e-12:
            r_val = np.corrcoef(log10_pw[mask], log10_rp[mask])[0, 1]
            r2_str = f"{r_val ** 2:.4f}"
        else:
            r2_str = "N/A"
        rp_win_pct = 100.0 * float(np.mean(delta_log10 > 0))
        mean_delta = float(np.mean(delta_log10))
        ax.text(
            0.03,
            0.97,
            f"$R^2 = {r2_str}$ (log scale)\n"
            f"Mean $\\Delta \\log_{{10}} P$ (RP - PW) = {mean_delta:+.4f}\n"
            f"$P_{{\\mathrm{{RP}}}} > P_{{\\mathrm{{PW}}}}$: {rp_win_pct:.1f}% ($n={len(x_plot)}$)",
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.88),
        )
    else:
        rp_win_pct = float("nan")
        mean_delta = float("nan")

    ax.set_xlabel(f"{pw_label} Probability $P_{{\\mathrm{{PW}}}}(x)$ (log scale)", fontsize=11)
    ax.set_ylabel(f"{rp_label} Probability $P_{{\\mathrm{{RP}}}}(x)$ (log scale)", fontsize=11)
    ax.set_title(
        title if title else f"{rp_label} vs. {pw_label} Pattern Probabilities (N={samples.shape[1]}, n={len(x_plot)})",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved RP vs Pairwise probability comparison plot to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "n_plotted": int(len(x_plot)),
        "rp_win_pct": rp_win_pct,
        "mean_delta_log10_p": mean_delta,
    }


def plot_spike_count_ll_diff_and_pk(
    test_samples: torch.Tensor,
    rp_gibbs_samples: torch.Tensor,
    pw_gibbs_samples: torch.Tensor,
    get_rp_log_probs_fn,
    get_pw_log_probs_fn,
    rp_label: str = "RP Model",
    pw_label: str = "Pairwise Model",
    chunk_size: int = 50000,
    save_path: str = None,
    title: str = None,
    show: bool = True,
):
    """
    Two-panel figure sharing spike count K = sum(x_i):
      Top:    log10 P_PW(x) - log10 P_RP(x) (mean +/- 1 SD across held-out test samples at each K).
      Bottom: Population synchrony P(K) (log scale) for Test Data, RP Model (Gibbs), and Pairwise Model (Gibbs).
    """
    if test_samples is None or test_samples.shape[0] == 0:
        return None

    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    n = test_samples.shape[1]
    t_test = test_samples.shape[0]

    with torch.no_grad():
        log10_rp_parts = []
        log10_pw_parts = []
        ln10 = np.log(10.0)
        for start in range(0, t_test, chunk_size):
            batch = test_samples[start : start + chunk_size]
            lp_rp = get_rp_log_probs_fn(batch).detach().cpu().numpy().astype(np.float64) / ln10
            lp_pw = get_pw_log_probs_fn(batch).detach().cpu().numpy().astype(np.float64) / ln10
            log10_rp_parts.append(lp_rp)
            log10_pw_parts.append(lp_pw)

        log10_rp = np.concatenate(log10_rp_parts)
        log10_pw = np.concatenate(log10_pw_parts)
        delta_pw_minus_rp = log10_pw - log10_rp
        k_test = test_samples.sum(dim=1).long().cpu().numpy()

    ks_present = np.sort(np.unique(k_test))
    mean_diff = np.array([delta_pw_minus_rp[k_test == k].mean() for k in ks_present])
    std_diff = np.array([
        delta_pw_minus_rp[k_test == k].std() if np.sum(k_test == k) > 1 else 0.0
        for k in ks_present
    ])

    ks_all = np.arange(n + 1)
    pk_test = np.bincount(k_test, minlength=n + 1) / t_test
    pk_rp = np.bincount(rp_gibbs_samples.sum(dim=1).long().cpu().numpy(), minlength=n + 1) / rp_gibbs_samples.shape[0]
    pk_pw = np.bincount(pw_gibbs_samples.sum(dim=1).long().cpu().numpy(), minlength=n + 1) / pw_gibbs_samples.shape[0]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11, 9.5), sharex=True, gridspec_kw={"hspace": 0.16})

    # --- Top Panel: log10 P_PW - log10 P_RP vs K ---
    ax_top.fill_between(
        ks_present,
        mean_diff - std_diff,
        mean_diff + std_diff,
        color="tab:purple",
        alpha=0.22,
        label=r"$\pm 1$ SD across test samples",
    )
    ax_top.plot(
        ks_present,
        mean_diff,
        "o-",
        color="tab:purple",
        lw=2.0,
        markersize=3.8,
        label=r"Test patterns: Mean $\log_{10} P_{\mathrm{PW}}(x) - \log_{10} P_{\mathrm{RP}}(x)$",
    )
    mask_pk_both = (pk_rp > 0) & (pk_pw > 0)
    if np.any(mask_pk_both):
        ks_pk_both = ks_all[mask_pk_both]
        diff_pk_log10 = np.log10(pk_pw[mask_pk_both]) - np.log10(pk_rp[mask_pk_both])
        ax_top.plot(
            ks_pk_both,
            diff_pk_log10,
            "s--",
            color="tab:green",
            lw=1.8,
            markersize=3.5,
            alpha=0.9,
            label=r"All states (total $P(K)$): $\log_{10} P_{\mathrm{PW}}(K) - \log_{10} P_{\mathrm{RP}}(K)$",
        )
    ax_top.axhline(0.0, color="gray", linestyle="--", lw=1.4, label="Parity ($P_{\\mathrm{PW}} = P_{\\mathrm{RP}}$)")
    overall_mean = float(np.mean(delta_pw_minus_rp))
    ax_top.text(
        0.02,
        0.06,
        f"Overall mean (PW - RP): {overall_mean:+.4f}  (< 0 means RP higher)",
        transform=ax_top.transAxes,
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.88),
    )
    ax_top.set_ylabel(r"$\log_{10} P_{\mathrm{PW}}(x) - \log_{10} P_{\mathrm{RP}}(x)$", fontsize=11)
    ax_top.set_title(
        title if title else f"Held-Out Spike-Count Comparison (N = {n}, T_test = {t_test:,})",
        fontsize=12,
        fontweight="bold",
    )
    ax_top.grid(True, linestyle=":", alpha=0.55)
    ax_top.legend(loc="lower left", bbox_to_anchor=(0.01, 0.14), frameon=True, fontsize=9)

    # --- Bottom Panel: P(K) on log scale ---
    ax_bot.plot(ks_all, pk_test, "ko-", lw=1.8, markersize=3.5, alpha=0.9, label=f"Test Data $P(K)$ ($T={t_test:,}$)", zorder=4)
    ax_bot.plot(ks_all, pk_rp, "s--", color="tab:blue", lw=1.7, markersize=3.5, alpha=0.9, label=f"{rp_label} $P(K)$ (Gibbs)", zorder=3)
    ax_bot.plot(ks_all, pk_pw, "^:", color="tab:orange", lw=1.7, markersize=3.8, alpha=0.9, label=f"{pw_label} $P(K)$ (Gibbs)", zorder=3)
    ax_bot.set_yscale("log")
    pos_pk = np.concatenate([pk_test[pk_test > 0], pk_rp[pk_rp > 0], pk_pw[pk_pw > 0]])
    if pos_pk.size > 0:
        ax_bot.set_ylim(bottom=max(pos_pk.min() * 0.5, 1e-6))
    ax_bot.set_xlim(-0.5, min(n, max(int(ks_present.max()) + 5, 60)))
    ax_bot.set_xlabel("Spike Count $K = \\sum_i x_i$", fontsize=11)
    ax_bot.set_ylabel("Probability $P(K)$ (log scale)", fontsize=11)
    ax_bot.set_title("Population Synchrony Distribution $P(K)$", fontsize=11, fontweight="bold")
    ax_bot.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_bot.legend(loc="upper right", frameon=True, fontsize=9.5)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved spike-count LL-diff and P(K) plot to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "overall_mean_log10_pw_minus_rp": overall_mean,
        "max_k_test": int(ks_present.max()),
    }


def plot_three_model_spike_count_and_pk(
    test_samples: torch.Tensor,
    rp_gibbs_samples: torch.Tensor,
    pw_gibbs_samples: torch.Tensor,
    moe_samples: torch.Tensor,
    get_rp_log_probs_fn,
    get_pw_log_probs_fn,
    get_moe_log_probs_fn,
    rp_label: str = "RP Model",
    pw_label: str = "Pairwise Model",
    moe_label: str = "MoE (PW+RP)",
    chunk_size: int = 50000,
    save_path: str = None,
    title: str = None,
    show: bool = True,
):
    """
    Two-panel figure sharing spike count K = sum(x_i) comparing RP, Pairwise, and MoE:
      Top:    Mean log10 P_MoE(x) - log10 P_RP(x) (+/- 1 SD) and Mean log10 P_PW(x) - log10 P_RP(x)
              across held-out test samples at each K (RP = 0 parity baseline).
      Bottom: Population synchrony P(K) (log scale) for Test Data, RP, Pairwise, and MoE.
    """
    if test_samples is None or test_samples.shape[0] == 0:
        return None

    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    n = test_samples.shape[1]
    t_test = test_samples.shape[0]

    with torch.no_grad():
        log10_rp_parts, log10_pw_parts, log10_moe_parts = [], [], []
        ln10 = np.log(10.0)
        for start in range(0, t_test, chunk_size):
            batch = test_samples[start : start + chunk_size]
            log10_rp_parts.append(get_rp_log_probs_fn(batch).detach().cpu().numpy().astype(np.float64) / ln10)
            log10_pw_parts.append(get_pw_log_probs_fn(batch).detach().cpu().numpy().astype(np.float64) / ln10)
            log10_moe_parts.append(get_moe_log_probs_fn(batch).detach().cpu().numpy().astype(np.float64) / ln10)

        log10_rp = np.concatenate(log10_rp_parts)
        log10_pw = np.concatenate(log10_pw_parts)
        log10_moe = np.concatenate(log10_moe_parts)

        delta_moe_minus_rp = log10_moe - log10_rp
        delta_pw_minus_rp = log10_pw - log10_rp
        k_test = test_samples.sum(dim=1).long().cpu().numpy()

    ks_present = np.sort(np.unique(k_test))
    mean_moe_diff = np.array([delta_moe_minus_rp[k_test == k].mean() for k in ks_present])
    std_moe_diff = np.array([
        delta_moe_minus_rp[k_test == k].std() if np.sum(k_test == k) > 1 else 0.0
        for k in ks_present
    ])
    mean_pw_diff = np.array([delta_pw_minus_rp[k_test == k].mean() for k in ks_present])
    win_rate_moe = np.array([100.0 * np.mean(delta_moe_minus_rp[k_test == k] > 0) for k in ks_present])
    overall_win_rate = float(100.0 * np.mean(delta_moe_minus_rp > 0))

    ks_all = np.arange(n + 1)
    pk_test = np.bincount(k_test, minlength=n + 1) / t_test
    pk_rp = np.bincount(rp_gibbs_samples.sum(dim=1).long().cpu().numpy(), minlength=n + 1) / rp_gibbs_samples.shape[0]
    pk_pw = np.bincount(pw_gibbs_samples.sum(dim=1).long().cpu().numpy(), minlength=n + 1) / pw_gibbs_samples.shape[0]
    pk_moe = np.bincount(moe_samples.sum(dim=1).long().cpu().numpy(), minlength=n + 1) / moe_samples.shape[0]

    fig, (ax_top, ax_mid, ax_bot) = plt.subplots(
        3, 1, figsize=(11.5, 13.0), sharex=True, gridspec_kw={"hspace": 0.18}
    )

    # --- Top Panel: log10 P - log10 P_RP vs K (Full Scale) ---
    ax_top.fill_between(
        ks_present,
        mean_moe_diff - std_moe_diff,
        mean_moe_diff + std_moe_diff,
        color="tab:green",
        alpha=0.18,
        label=r"MoE - RP ($\pm 1$ SD)",
    )
    ax_top.plot(
        ks_present,
        mean_moe_diff,
        "o-",
        color="tab:green",
        lw=2.2,
        markersize=3.8,
        label=r"Mean $\log_{10} P_{\mathrm{MoE}}(x) - \log_{10} P_{\mathrm{RP}}(x)$",
    )
    ax_top.plot(
        ks_present,
        mean_pw_diff,
        "^--",
        color="tab:orange",
        lw=1.7,
        markersize=3.4,
        alpha=0.9,
        label=r"Mean $\log_{10} P_{\mathrm{PW}}(x) - \log_{10} P_{\mathrm{RP}}(x)$",
    )
    ax_top.axhline(0.0, color="tab:blue", linestyle="--", lw=1.4, label="RP Baseline (0)")

    overall_moe = float(np.mean(delta_moe_minus_rp))
    overall_pw = float(np.mean(delta_pw_minus_rp))
    ax_top.text(
        0.02,
        0.06,
        f"Overall mean vs RP: MoE={overall_moe:+.4f} | PW={overall_pw:+.4f}  (> 0 beats RP)",
        transform=ax_top.transAxes,
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.88),
    )
    ax_top.set_ylabel(r"$\log_{10} P(x) - \log_{10} P_{\mathrm{RP}}(x)$", fontsize=11)
    ax_top.set_title(
        title if title else f"3-Model Held-Out Spike-Count Comparison (N = {n}, T_test = {t_test:,})",
        fontsize=12,
        fontweight="bold",
    )
    ax_top.grid(True, linestyle=":", alpha=0.55)
    ax_top.legend(loc="lower left", bbox_to_anchor=(0.01, 0.14), frameon=True, fontsize=9)

    # --- Middle Panel: Zoomed MoE - RP Only ([-0.1, +0.2]) + Win Rate (%) ---
    ax_mid.fill_between(
        ks_present,
        mean_moe_diff - std_moe_diff,
        mean_moe_diff + std_moe_diff,
        color="tab:green",
        alpha=0.18,
        label=r"MoE - RP ($\pm 1$ SD)",
    )
    ax_mid.plot(
        ks_present,
        mean_moe_diff,
        "o-",
        color="tab:green",
        lw=2.2,
        markersize=4.0,
        label=r"Mean $\log_{10} P_{\mathrm{MoE}}(x) - \log_{10} P_{\mathrm{RP}}(x)$",
    )
    ax_mid.axhline(0.0, color="tab:blue", linestyle="--", lw=1.4, label="RP Baseline (0)")
    ax_mid.set_ylim(-0.1, 0.2)
    ax_mid.set_ylabel(r"$\log_{10} P_{\mathrm{MoE}} - \log_{10} P_{\mathrm{RP}}$", fontsize=11, color="tab:green")
    ax_mid.tick_params(axis="y", labelcolor="tab:green")
    ax_mid.set_title(
        f"Zoomed MoE vs RP Gain & Per-K Win Rate (Overall Win Rate: {overall_win_rate:.1f}%)",
        fontsize=11,
        fontweight="bold",
    )
    ax_mid.grid(True, linestyle=":", alpha=0.55)

    ax_mid_r = ax_mid.twinx()
    ax_mid_r.plot(
        ks_present,
        win_rate_moe,
        "s:",
        color="tab:purple",
        lw=1.8,
        markersize=3.6,
        alpha=0.88,
        label="% Samples where MoE > RP",
    )
    ax_mid_r.axhline(50.0, color="tab:purple", linestyle=":", lw=1.0, alpha=0.55)
    ax_mid_r.set_ylim(0.0, 105.0)
    ax_mid_r.set_ylabel("% Samples MoE > RP", fontsize=10.5, color="tab:purple")
    ax_mid_r.tick_params(axis="y", labelcolor="tab:purple")

    lines_l, labels_l = ax_mid.get_legend_handles_labels()
    lines_r, labels_r = ax_mid_r.get_legend_handles_labels()
    ax_mid.legend(lines_l + lines_r, labels_l + labels_r, loc="upper right", frameon=True, fontsize=8.8)

    # --- Bottom Panel: P(K) on log scale ---
    ax_bot.plot(ks_all, pk_test, "ko-", lw=2.0, markersize=3.5, alpha=0.9, label=f"Test Data $P(K)$ ($T={t_test:,}$)", zorder=5)
    ax_bot.plot(ks_all, pk_moe, "d-", color="tab:green", lw=2.0, markersize=3.8, alpha=0.95, label=f"{moe_label} $P(K)$", zorder=4)
    ax_bot.plot(ks_all, pk_rp, "s--", color="tab:blue", lw=1.6, markersize=3.4, alpha=0.85, label=f"{rp_label} $P(K)$ (Gibbs)", zorder=3)
    ax_bot.plot(ks_all, pk_pw, "^:", color="tab:orange", lw=1.6, markersize=3.6, alpha=0.85, label=f"{pw_label} $P(K)$ (Gibbs)", zorder=3)
    ax_bot.set_yscale("log")
    pos_pk = np.concatenate([pk_test[pk_test > 0], pk_moe[pk_moe > 0], pk_rp[pk_rp > 0], pk_pw[pk_pw > 0]])
    if pos_pk.size > 0:
        ax_bot.set_ylim(bottom=max(pos_pk.min() * 0.5, 1e-6))
    ax_bot.set_xlim(-0.5, min(n, max(int(ks_present.max()) + 5, 60)))
    ax_bot.set_xlabel("Spike Count $K = \\sum_i x_i$", fontsize=11)
    ax_bot.set_ylabel("Probability $P(K)$ (log scale)", fontsize=11)
    ax_bot.set_title("Population Synchrony Distribution $P(K)$ — All 3 Models vs. Test Data", fontsize=11, fontweight="bold")
    ax_bot.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_bot.legend(loc="upper right", frameon=True, fontsize=9.5)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved 3-model spike-count and P(K) plot to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "overall_mean_log10_moe_minus_rp": overall_moe,
        "overall_mean_log10_pw_minus_rp": overall_pw,
        "overall_win_rate_moe_over_rp_pct": overall_win_rate,
        "max_k_test": int(ks_present.max()),
    }
