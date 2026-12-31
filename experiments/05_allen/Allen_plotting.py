"""
Plotting utilities for the Allen Brain Observatory Neuropixels experiments
(drifting gratings, cross-validation, and natural movie).
"""

import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.paths import ALLEN_EGRON_DIR


def plot_neural_activity_heatmap(
    data_by_stim,
    save_path,
    title,
    xlabel,
    section_boundaries=None,
    section_centers=None,
    section_labels=None,
    section_frames=None,
    show=True,
):
    """Plot and save mean neural firing probability (N x |S|) across movie time-bins."""
    activity_heatmap = data_by_stim.mean(axis=1).T
    n_neurons = activity_heatmap.shape[0]
    has_frames = section_frames is not None and len(section_frames) > 0

    if has_frames:
        n_sec = len(section_frames)
        fig = plt.figure(figsize=(12, 6.0))
        gs = fig.add_gridspec(
            2,
            n_sec + 1,
            height_ratios=[4.0, 1.15],
            width_ratios=[1.0] * n_sec + [0.05],
            hspace=0.35,
            wspace=0.12,
        )
        ax = fig.add_subplot(gs[0, :n_sec])
        cax = fig.add_subplot(gs[0, n_sec])
    else:
        fig, ax = plt.subplots(figsize=(12, 4.5))
        cax = None

    im = ax.imshow(activity_heatmap, aspect="auto", cmap="viridis", interpolation="nearest")
    if section_boundaries is not None:
        for b in section_boundaries:
            ax.axvline(b - 0.5, color="white", linestyle="--", linewidth=0.8, alpha=0.8)
    if section_centers is not None and section_labels is not None:
        ax.set_xticks(section_centers)
        ax.set_xticklabels(section_labels, fontsize=9)
    if n_neurons <= 30:
        ax.set_yticks(np.arange(n_neurons))
    else:
        from matplotlib.ticker import MaxNLocator

        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Neuron index")
    ax.set_title(title)

    if cax is not None:
        fig.colorbar(im, cax=cax, label="P(spike)")
    else:
        fig.colorbar(im, ax=ax, label="P(spike)")

    if has_frames:
        for i, frame_item in enumerate(section_frames):
            fax = fig.add_subplot(gs[1, i])
            if isinstance(frame_item, (str, Path)):
                frame_img = plt.imread(str(frame_item)) if Path(frame_item).exists() else None
            else:
                frame_img = frame_item
            if frame_img is not None:
                fax.imshow(
                    frame_img,
                    cmap="gray",
                    vmin=0,
                    vmax=255 if frame_img.dtype == np.uint8 else 1.0,
                )
            if section_labels is not None and i < len(section_labels):
                fax.set_title(section_labels[i], fontsize=8, pad=3)
            fax.set_xticks([])
            fax.set_yticks([])

    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return activity_heatmap


def plot_receptive_fields_heatmap(
    session_id,
    recording_site,
    selected_unit_ids,
    save_path,
    title,
    bg_frame_path=None,
    bg_frame_index=(1, 0),
    show=True,
):
    """Load RF metadata and a background frame, then plot and save a 2D Gaussian RF density heatmap."""
    session_dir = ALLEN_EGRON_DIR / f"session_{session_id}"
    legend_df = pd.read_csv(session_dir / "units_legend.csv")
    area_legend = legend_df[legend_df["area"] == recording_site].set_index("unit_id")
    unit_meta = area_legend.loc[selected_unit_ids].reset_index()

    if bg_frame_path is not None and Path(bg_frame_path).exists():
        bg_arr = np.load(bg_frame_path)
        bg_frame = bg_arr[bg_frame_index] if bg_frame_index is not None else bg_arr
    else:
        bg_frame = np.full((304, 608), 128, dtype=np.uint8)

    az_grid = np.linspace(-10.0, 100.0, 220)
    el_grid = np.linspace(-45.0, 55.0, 200)
    AZ, EL = np.meshgrid(az_grid, el_grid)
    rf_density = np.zeros_like(AZ, dtype=np.float64)

    valid_rf = unit_meta.dropna(subset=["azimuth_rf", "elevation_rf"])
    for _, row in valid_rf.iterrows():
        az_c = float(row["azimuth_rf"])
        el_c = float(row["elevation_rf"])
        area_val = float(row["area_rf"]) if pd.notna(row.get("area_rf", np.nan)) else 200.0
        sigma = np.sqrt(max(area_val, 50.0) / np.pi) / 2.0
        rf_density += np.exp(-((AZ - az_c) ** 2 + (EL - el_c) ** 2) / (2.0 * sigma ** 2))

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.imshow(bg_frame, cmap="gray", extent=[-10, 100, -45, 55], origin="upper", alpha=0.8)
    hm = ax.imshow(rf_density, cmap="hot", extent=[-10, 100, -45, 55], origin="lower", alpha=0.55)
    ax.scatter(
        valid_rf["azimuth_rf"],
        valid_rf["elevation_rf"],
        s=30,
        c="cyan",
        edgecolors="black",
        linewidths=0.6,
        zorder=5,
    )
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    ax.set_title(title)
    fig.colorbar(hm, ax=ax, label="RF density")
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)
    return rf_density


def plot_average_spiking_per_neuron(data_by_stim, bin_tag, save_path, title, show=True):
    """Plot and save mean spiking probability per neuron across all time-bins and repeats."""
    mean_spiking = data_by_stim.mean(axis=(0, 1))
    n_neurons = len(mean_spiking)
    fig, ax = plt.subplots(figsize=(max(7.0, n_neurons * 0.25), 4.0))
    ax.bar(np.arange(n_neurons), mean_spiking, color="steelblue", edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Neuron index")
    ax.set_ylabel(f"Mean spiking probability per {bin_tag} bin")
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)
    return mean_spiking


def plot_similarity_matrices_three_panel(
    egron,
    base_js,
    base_ham,
    r_patterns,
    n_clusters,
    save_path=None,
    title=None,
    cmap="Purples_r",
    show=True,
):
    """
    Plot a 3-panel similarity matrix figure (with matching spike rasters underneath)
    by slicing precomputed semantic (D_JS) and Hamming linkage trees at `n_clusters`:
      - Left:   D_JS ordered by population spike count.
      - Middle: D_JS ordered by semantic (D_JS) hierarchical clusters.
      - Right:  Hamming distance ordered by Hamming hierarchical clusters.
    """
    R_np = (
        r_patterns.detach().cpu().numpy()
        if isinstance(r_patterns, torch.Tensor)
        else np.asarray(r_patterns)
    )
    B, N = R_np.shape
    k_cut = min(int(n_clusters), B)

    sem_cut = egron.cluster_responses(
        distance_matrix=base_js["distance_matrix"],
        n_clusters=k_cut,
        linkage_method="average",
        linkage_matrix=base_js["linkage_matrix"],
    )
    ham_cut = egron.cluster_responses(
        distance_matrix=base_ham["distance_matrix"],
        n_clusters=k_cut,
        linkage_method="average",
        linkage_matrix=base_ham["linkage_matrix"],
    )

    spike_counts = R_np.sum(axis=1)
    tie_perm = np.random.default_rng(0).permutation(B)
    rate_order = tie_perm[np.argsort(spike_counts[tie_perm], kind="stable")]
    D_rate_sorted = base_js["distance_matrix"][np.ix_(rate_order, rate_order)]
    rate_boundaries = np.where(np.diff(spike_counts[rate_order]) > 0)[0] + 1
    sem_boundaries = np.cumsum(sem_cut["cluster_sizes"])[:-1]
    ham_boundaries = np.cumsum(ham_cut["cluster_sizes"])[:-1]

    panel_specs = [
        (
            "A. Population rate similarity",
            D_rate_sorted,
            rate_order,
            rate_boundaries,
            0.0,
            1.0,
            r"$D_{JS}$ (bits)",
        ),
        (
            f"B. Semantic similarity ($D_{{JS}}$, {k_cut} cl.)",
            sem_cut["sorted_distance_matrix"],
            sem_cut["order"],
            sem_boundaries,
            0.0,
            1.0,
            r"$D_{JS}$ (bits)",
        ),
        (
            f"C. Hamming similarity (Hamming order, {k_cut} cl.)",
            ham_cut["sorted_distance_matrix"],
            ham_cut["order"],
            ham_boundaries,
            0.0,
            float(N),
            "Hamming distance",
        ),
    ]

    fig = plt.figure(figsize=(18.0, 6.2))
    outer_gs = fig.add_gridspec(1, 3, wspace=0.28)

    for col_idx, (panel_title, mat, ord_idx, bounds, vmin, vmax, cbar_label) in enumerate(panel_specs):
        sub_gs = outer_gs[0, col_idx].subgridspec(2, 1, height_ratios=[4.2, 1.0], hspace=0.14)
        ax_mat = fig.add_subplot(sub_gs[0, 0])
        ax_ras = fig.add_subplot(sub_gs[1, 0], sharex=ax_mat)

        im = ax_mat.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
        ax_mat.set_title(panel_title, fontsize=11)
        if col_idx == 0:
            ax_mat.set_ylabel("Response ID")
        fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.03, label=cbar_label)

        raster = R_np[ord_idx].T
        ax_ras.imshow(raster, cmap="binary", aspect="auto", interpolation="nearest")
        for b in bounds:
            ax_ras.axvline(x=b - 0.5, color="royalblue", linewidth=0.5, alpha=0.55)
        ax_ras.set_xlabel("Response ID")
        if col_idx == 0:
            ax_ras.set_ylabel("Cell ID")

    if title is not None:
        fig.suptitle(title, fontsize=13, y=0.98)

    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return sem_cut, ham_cut


def plot_gratings_condition_ordered_similarity(
    egron,
    test_data,
    n_bins,
    cond_labels,
    save_path=None,
    title=None,
    cmap="Purples_r",
    show=True,
):
    """
    Plot two side-by-side Egron semantic distance (D_JS) panels ordered by grating
    condition and time-bin within each condition:
      - Left:  All individual test trials (|S|*M_test x |S|*M_test) with spike raster.
      - Right: Trial-averaged D_JS per stimulus time-bin (|S| x |S|) with mean PSTH heatmap.
    """
    n_stimuli, n_test_repeats, n_neurons = test_data.shape
    n_conds = len(cond_labels)
    r_ordered = test_data.reshape(-1, n_neurons)
    r_tensor = torch.as_tensor(r_ordered, dtype=torch.float32, device=egron.device)

    unique_r, inv_idx = torch.unique(r_tensor, dim=0, return_inverse=True)
    with torch.no_grad():
        D_unique = egron.compute_semantic_distance_matrix(unique_r).detach().cpu().numpy()
    inv_np = inv_idx.detach().cpu().numpy()
    D_ordered = D_unique[np.ix_(inv_np, inv_np)]
    D_stim_avg = D_ordered.reshape(n_stimuli, n_test_repeats, n_stimuli, n_test_repeats).mean(axis=(1, 3))

    fig = plt.figure(figsize=(15.0, 7.6))
    outer_gs = fig.add_gridspec(1, 2, wspace=0.25)

    sub_left = outer_gs[0, 0].subgridspec(2, 1, height_ratios=[4.2, 1.0], hspace=0.14)
    ax_m1 = fig.add_subplot(sub_left[0, 0])
    ax_r1 = fig.add_subplot(sub_left[1, 0], sharex=ax_m1)

    block_len = n_bins * n_test_repeats
    bounds_1 = [c_i * block_len for c_i in range(1, n_conds)]
    centers_1 = [(c_i + 0.5) * block_len for c_i in range(n_conds)]

    im1 = ax_m1.imshow(D_ordered, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest")
    for b in bounds_1:
        ax_m1.axvline(b - 0.5, color="cyan", linestyle="--", linewidth=0.9, alpha=0.85)
        ax_m1.axhline(b - 0.5, color="cyan", linestyle="--", linewidth=0.9, alpha=0.85)
    ax_m1.set_yticks(centers_1)
    ax_m1.set_yticklabels(cond_labels, fontsize=9)
    ax_m1.set_ylabel("Grating condition (time-ordered)")
    ax_m1.set_title("A. All test trials")
    fig.colorbar(im1, ax=ax_m1, fraction=0.046, pad=0.03, label=r"$D_{JS}$ (bits)")

    ax_r1.imshow(r_ordered.T, cmap="binary", aspect="auto", interpolation="nearest")
    for b in bounds_1:
        ax_r1.axvline(b - 0.5, color="royalblue", linewidth=0.8, alpha=0.75)
    ax_r1.set_xticks(centers_1)
    ax_r1.set_xticklabels(cond_labels, fontsize=9)
    ax_r1.set_xlabel("Grating condition (all test trials)")
    ax_r1.set_ylabel("Cell ID")

    sub_right = outer_gs[0, 1].subgridspec(2, 1, height_ratios=[4.2, 1.0], hspace=0.14)
    ax_m2 = fig.add_subplot(sub_right[0, 0])
    ax_r2 = fig.add_subplot(sub_right[1, 0], sharex=ax_m2)

    bounds_2 = [c_i * n_bins for c_i in range(1, n_conds)]
    centers_2 = [(c_i + 0.5) * n_bins for c_i in range(n_conds)]

    im2 = ax_m2.imshow(D_stim_avg, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest")
    for b in bounds_2:
        ax_m2.axvline(b - 0.5, color="cyan", linestyle="--", linewidth=0.9, alpha=0.85)
        ax_m2.axhline(b - 0.5, color="cyan", linestyle="--", linewidth=0.9, alpha=0.85)
    ax_m2.set_yticks(centers_2)
    ax_m2.set_yticklabels(cond_labels, fontsize=9)
    ax_m2.set_title(f"B. Averaged over {n_test_repeats} test repeats per bin ({n_stimuli}x{n_stimuli})")
    fig.colorbar(im2, ax=ax_m2, fraction=0.046, pad=0.03, label=r"Mean $D_{JS}$ (bits)")

    psth_test = test_data.mean(axis=1).T
    ax_r2.imshow(psth_test, cmap="viridis", aspect="auto", interpolation="nearest")
    for b in bounds_2:
        ax_r2.axvline(b - 0.5, color="white", linestyle="--", linewidth=0.8, alpha=0.85)
    ax_r2.set_xticks(centers_2)
    ax_r2.set_xticklabels(cond_labels, fontsize=9)
    ax_r2.set_xlabel("Grating condition (time-bins)")
    ax_r2.set_ylabel("Cell ID")

    if title is not None:
        fig.suptitle(title, fontsize=13, y=0.98)

    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return D_ordered, D_stim_avg


def plot_cluster_condition_distribution(
    egron,
    base_js,
    test_data,
    n_bins,
    cond_labels,
    n_clusters,
    min_trials=10,
    save_path=None,
    title=None,
    show=True,
):
    """
    Plot a stacked bar chart showing the empirical distribution of grating conditions
    inside each Egron semantic cluster (cut from `base_js` at `n_clusters`).
    """
    n_stimuli, n_test_repeats, n_neurons = test_data.shape
    n_conds = len(cond_labels)
    r_flat = test_data.reshape(-1, n_neurons)
    r_tensor = torch.as_tensor(r_flat, dtype=torch.float32, device=egron.device)

    unique_r, inv_idx = torch.unique(r_tensor, dim=0, return_inverse=True)
    k_cut = min(int(n_clusters), int(unique_r.shape[0]))

    sem_cut = egron.cluster_responses(
        distance_matrix=base_js["distance_matrix"],
        n_clusters=k_cut,
        linkage_method="average",
        linkage_matrix=base_js["linkage_matrix"],
    )
    inv_np = inv_idx.detach().cpu().numpy()
    trial_clusters = sem_cut["labels"][inv_np]
    trial_conds = np.repeat(np.arange(n_conds), n_bins * n_test_repeats)

    k_actual = int(trial_clusters.max()) + 1
    counts_mat = np.zeros((k_actual, n_conds), dtype=np.int64)
    np.add.at(counts_mat, (trial_clusters, trial_conds), 1)

    totals = counts_mat.sum(axis=1)
    nonempty = totals > 0
    counts_all = counts_mat[nonempty]
    totals_all = totals[nonempty]
    props_all = counts_all / totals_all[:, None]

    def _sort_by_dom_and_purity(c_mat, p_mat, t_arr):
        dom = np.argmax(p_mat, axis=1)
        pur = np.max(p_mat, axis=1)
        order = np.lexsort((-pur, dom))
        return c_mat[order], p_mat[order], t_arr[order]

    counts_all_s, props_all_s, totals_all_s = _sort_by_dom_and_purity(counts_all, props_all, totals_all)

    keep = totals_all >= max(1, int(min_trials))
    if np.any(keep):
        counts_filt_s, props_filt_s, totals_filt_s = _sort_by_dom_and_purity(
            counts_all[keep], props_all[keep], totals_all[keep]
        )
    else:
        counts_filt_s, props_filt_s, totals_filt_s = counts_all_s, props_all_s, totals_all_s

    colors = plt.get_cmap("tab10")(np.arange(n_conds))
    fig, (ax_all, ax_filt) = plt.subplots(
        2,
        1,
        figsize=(max(10.0, len(totals_all_s) * 0.30), 8.6),
        gridspec_kw={"hspace": 0.38},
    )

    def _draw_panel(ax, p_sorted, t_sorted, panel_title, xlabel_text, add_legend=False):
        n_show = len(t_sorted)
        x = np.arange(n_show)
        bottom = np.zeros(n_show, dtype=np.float64)
        for c_i in range(n_conds):
            ax.bar(
                x,
                p_sorted[:, c_i],
                bottom=bottom,
                color=colors[c_i],
                edgecolor="white",
                linewidth=0.4,
                label=cond_labels[c_i],
            )
            bottom += p_sorted[:, c_i]
        for i, n_tot in enumerate(t_sorted):
            ax.text(
                i,
                1.015,
                str(int(n_tot)),
                ha="center",
                va="bottom",
                fontsize=7 if n_show > 25 else 8,
                rotation=90 if n_show > 25 else 0,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([str(i) for i in range(n_show)], fontsize=8)
        ax.set_ylim(0.0, 1.18)
        ax.set_ylabel("Fraction of test trials")
        ax.set_xlabel(xlabel_text)
        ax.set_title(panel_title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        if add_legend:
            ax.legend(title="Condition", bbox_to_anchor=(1.01, 1.0), loc="upper left")

    _draw_panel(
        ax_all,
        props_all_s,
        totals_all_s,
        panel_title=f"A. All non-empty clusters ({len(totals_all_s)} clusters, {int(totals_all_s.sum())} test bins)",
        xlabel_text="Semantic cluster (grouped by dominant condition, sorted by purity; count n above bar)",
        add_legend=True,
    )
    _draw_panel(
        ax_filt,
        props_filt_s,
        totals_filt_s,
        panel_title=(
            f"B. Filtered clusters with n >= {min_trials} "
            f"({len(totals_filt_s)}/{len(totals_all_s)} clusters, {int(totals_filt_s.sum())}/{int(totals_all_s.sum())} test bins)"
        ),
        xlabel_text="Filtered semantic cluster (grouped by dominant condition, sorted by purity; count n above bar)",
        add_legend=False,
    )

    if title is not None:
        fig.suptitle(title, fontsize=13, y=0.99)

    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return counts_filt_s, props_filt_s


def plot_cv_mutual_information_curve(
    k_grid,
    mi_sem_folds,
    mi_raw_folds,
    elbow_ks,
    elbow_mis,
    save_path=None,
    title=None,
    show=True,
):
    """
    Plot aggregated cross-validated Retained Mutual Information I(s; C_k(r)) in bits
    for Semantic (D_JS) clustering across folds.
    """
    k_arr = np.asarray(k_grid, dtype=np.float64)
    sem_mat = np.asarray(mi_sem_folds, dtype=np.float64)
    raw_arr = np.asarray(mi_raw_folds, dtype=np.float64)

    sem_mean = sem_mat.mean(axis=0)
    sem_std = sem_mat.std(axis=0)
    raw_mean = float(raw_arr.mean())
    raw_std = float(raw_arr.std())
    ek_mean = float(np.mean(elbow_ks))
    ek_std = float(np.std(elbow_ks))
    emi_mean = float(np.mean(elbow_mis))
    emi_std = float(np.std(elbow_mis))

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    for i in range(sem_mat.shape[0]):
        ax.plot(
            k_arr,
            sem_mat[i],
            color="purple",
            alpha=0.22,
            linewidth=1.0,
            label="Individual folds" if i == 0 else None,
        )

    ax.plot(
        k_arr,
        sem_mean,
        color="purple",
        linewidth=2.3,
        label=r"Semantic $D_{JS}$ (mean $\pm$ std)",
    )
    ax.fill_between(
        k_arr,
        np.maximum(0.0, sem_mean - sem_std),
        sem_mean + sem_std,
        color="purple",
        alpha=0.20,
    )

    ax.axhline(
        raw_mean,
        color="steelblue",
        linestyle="--",
        linewidth=1.6,
        label=fr"Raw $I(s; r)$ = {raw_mean:.3f} $\pm$ {raw_std:.3f} bits",
    )
    ax.axhspan(
        max(0.0, raw_mean - raw_std),
        raw_mean + raw_std,
        color="steelblue",
        alpha=0.10,
    )

    ax.errorbar(
        [ek_mean],
        [emi_mean],
        xerr=[ek_std],
        yerr=[emi_std],
        fmt="o",
        color="darkorange",
        ecolor="darkorange",
        elinewidth=1.4,
        capsize=4,
        markersize=7,
        zorder=6,
        label=fr"Elbow: $K$ = {ek_mean:.1f} $\pm$ {ek_std:.1f}, MI = {emi_mean:.3f} $\pm$ {emi_std:.3f} bits",
    )

    ax.set_xlabel("Number of clusters $k$")
    ax.set_ylabel(r"Retained Mutual Information $I(s; C_k(r))$ (bits)")
    ax.set_title(title if title is not None else "Cross-Validated Retained Mutual Information")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_cv_condition_decoder(
    cond_labels,
    acc_full_folds,
    acc_sem_folds,
    cm_sem_norm_folds,
    elbow_ks,
    save_path=None,
    title=None,
    show=True,
):
    """
    Plot aggregated cross-validated condition decoder results across folds:
      - Left: Accuracy bar chart (mean ± std %) for Chance, Semantic D_JS, and Full Egron.
      - Right: Row-normalized confusion matrix showing mean% ± std% per cell.
    """
    n_conds = len(cond_labels)
    chance_pct = 100.0 / n_conds

    acc_sem_pct = np.asarray(acc_sem_folds, dtype=np.float64) * 100.0
    acc_full_pct = np.asarray(acc_full_folds, dtype=np.float64) * 100.0
    ek_mean = float(np.mean(elbow_ks))
    ek_std = float(np.std(elbow_ks))

    cm_stack = np.asarray(cm_sem_norm_folds, dtype=np.float64)
    cm_mean = cm_stack.mean(axis=0)
    cm_std = cm_stack.std(axis=0)

    fig, (ax_bar, ax_cm) = plt.subplots(1, 2, figsize=(11.8, 5.0))

    bar_labels = [
        "Chance",
        f"Semantic $D_{{JS}}$\n(K={ek_mean:.1f}±{ek_std:.1f})",
        "Full Egron\n(unclustered)",
    ]
    bar_means = [chance_pct, float(acc_sem_pct.mean()), float(acc_full_pct.mean())]
    bar_stds = [0.0, float(acc_sem_pct.std()), float(acc_full_pct.std())]
    bar_colors = ["lightgray", "purple", "steelblue"]

    x = np.arange(len(bar_labels))
    bars = ax_bar.bar(
        x,
        bar_means,
        yerr=bar_stds,
        capsize=5,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.6,
        error_kw={"elinewidth": 1.3, "ecolor": "black"},
    )
    ax_bar.axhline(chance_pct, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    for b, m, s in zip(bars, bar_means, bar_stds):
        lbl = f"{m:.1f}%" if s == 0.0 else f"{m:.1f}%\n±{s:.1f}%"
        ax_bar.text(
            b.get_x() + b.get_width() / 2.0,
            m + s + 1.8,
            lbl,
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(bar_labels, fontsize=9)
    ax_bar.set_ylim(0.0, 112.0)
    ax_bar.set_ylabel("Decoding accuracy (%)")
    ax_bar.set_title("Condition Decoding Accuracy (mean ± std)")
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.35)

    im = ax_cm.imshow(cm_mean, cmap="Purples", vmin=0.0, vmax=1.0)
    ax_cm.set_xticks(np.arange(n_conds))
    ax_cm.set_yticks(np.arange(n_conds))
    ax_cm.set_xticklabels(cond_labels, fontsize=8.5, rotation=20, ha="right")
    ax_cm.set_yticklabels(cond_labels, fontsize=8.5)
    ax_cm.set_xlabel("Predicted condition")
    ax_cm.set_ylabel("True condition")
    ax_cm.set_title(
        f"Semantic $D_{{JS}}$ ({acc_sem_pct.mean():.1f}% ± {acc_sem_pct.std():.1f}%)"
    )
    for i in range(n_conds):
        for j in range(n_conds):
            txt_color = "white" if cm_mean[i, j] > 0.55 else "black"
            ax_cm.text(
                j,
                i,
                f"{100.0 * cm_mean[i, j]:.1f}%\n±{100.0 * cm_std[i, j]:.1f}%",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.2,
            )
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04, label="Mean row fraction")

    if title is not None:
        fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_movie_frame_decoder(
    decoder_specs,
    true_frames,
    n_stimuli,
    bin_sec=1.0 / 30.0,
    x_offset=0,
    show_diagonal=True,
    show_accuracy_bars=True,
    save_path=None,
    title=None,
    show=True,
):
    """
    Plot single-frame movie decoding & reconstruction across decoders ordered from
    fewest clusters -> increasing clusters -> Full Egron (unclustered):
      - Row 1: Decoded frame vs. true frame scatter + test median & IQR (25-75%) curve.
      - Row 2 (when `show_accuracy_bars=True`): Grouped accuracy bar chart comparing
        Exact (0 fr), ±3 frames, ±5 frames, and ±10 frames against chance.

    Args:
        decoder_specs: List of `(label, color, metrics_dict)` tuples already ordered
            from smallest K -> largest K -> Full Egron.
        true_frames: 1D array of true frame indices for each test trial.
        n_stimuli: Number of distinct movie frames in the decoded stimulus set (|S|).
        bin_sec: Bin width in seconds (used for millisecond tolerance labels).
        x_offset: Optional offset added to true frame numbers on the x-axis (e.g. 450
            when evaluating the unseen second half of the 30 s movie).
        show_diagonal: Whether to draw the ideal `y = x` diagonal.
        show_accuracy_bars: Whether to include the bottom accuracy bar chart.
    """
    n_dec = len(decoder_specs)
    true_x_trials = np.asarray(true_frames) + int(x_offset)
    frames_x = np.arange(n_stimuli) + int(x_offset)

    if show_accuracy_bars:
        fig = plt.figure(figsize=(5.4 * n_dec, 8.8))
        gs = fig.add_gridspec(2, n_dec, height_ratios=[1.45, 1.05], hspace=0.40, wspace=0.24)
    else:
        fig = plt.figure(figsize=(5.4 * n_dec, 5.2))
        gs = fig.add_gridspec(1, n_dec, wspace=0.24)

    # Row 1: Single-frame reconstruction scatter + median/IQR curve per decoder
    for col_idx, (lbl, color, m) in enumerate(decoder_specs):
        ax = fig.add_subplot(gs[0, col_idx])
        ax.scatter(
            true_x_trials,
            m["preds"],
            s=4,
            alpha=0.14,
            color=color,
            edgecolors="none",
            rasterized=True,
        )
        ax.fill_between(
            frames_x,
            m["q25_recon"],
            m["q75_recon"],
            color=color,
            alpha=0.22,
            label="Test IQR (25–75%)",
        )
        ax.plot(frames_x, m["median_recon"], color=color, linewidth=1.6, label="Test median")
        if show_diagonal:
            ax.plot(
                [frames_x[0], frames_x[-1]],
                [0, n_stimuli - 1],
                "k--",
                linewidth=1.1,
                alpha=0.75,
                label="Ideal (y=x)",
            )
        ax.set_xlim(frames_x[0], frames_x[-1])
        ax.set_ylim(0, n_stimuli - 1)
        ax.set_xlabel("True movie frame" if x_offset == 0 else "Unseen movie frame (second 15 s)")
        if col_idx == 0:
            ax.set_ylabel(
                "Decoded movie frame" if x_offset == 0 else "Decoded frame (trained 0–449 space)"
            )
        short_lbl = lbl.replace("\n", " ")
        if show_accuracy_bars:
            ax.set_title(
                f"{short_lbl}\n"
                f"Exact={100*m['exact_acc']:.1f}% | ±3fr={100*m['acc_tol3']:.1f}% | "
                f"±10fr={100*m['acc_tol10']:.1f}% | r={m['pearson_r']:.2f}",
                fontsize=9.2,
            )
        else:
            ax.set_title(f"{short_lbl}\nMAE={m['mae_frames']:.1f} fr | r={m['pearson_r']:.2f}", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.3)
        if col_idx == 0:
            ax.legend(loc="upper left", fontsize=8)

    # Row 2: Accuracy summary bar chart (Exact, ±3 fr, ±5 fr, ±10 fr)
    if show_accuracy_bars:
        ax_bar = fig.add_subplot(gs[1, :])
        x = np.arange(n_dec)
        width = 0.19
        exact_vals = [100.0 * m["exact_acc"] for _, _, m in decoder_specs]
        tol3_vals = [100.0 * m["acc_tol3"] for _, _, m in decoder_specs]
        tol5_vals = [100.0 * m["acc_tol5"] for _, _, m in decoder_specs]
        tol10_vals = [100.0 * m["acc_tol10"] for _, _, m in decoder_specs]

        bar_groups = [
            (x - 1.5 * width, exact_vals, "Exact frame (0 fr)", "steelblue"),
            (x - 0.5 * width, tol3_vals, f"Within ±3 frames (±{3*bin_sec*1000:.0f} ms)", "purple"),
            (x + 0.5 * width, tol5_vals, f"Within ±5 frames (±{5*bin_sec*1000:.0f} ms)", "darkorange"),
            (x + 1.5 * width, tol10_vals, f"Within ±10 frames (±{10*bin_sec*1000:.0f} ms)", "teal"),
        ]

        for pos, vals, b_lbl, b_col in bar_groups:
            bars = ax_bar.bar(pos, vals, width, label=b_lbl, color=b_col, edgecolor="black", linewidth=0.5)
            for bar in bars:
                h = bar.get_height()
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.9,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                )

        chance_exact = 100.0 / n_stimuli
        ax_bar.axhline(
            chance_exact,
            color="gray",
            linestyle="--",
            linewidth=1.0,
            alpha=0.7,
            label=f"Exact chance ({chance_exact:.2f}%)",
        )
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([lbl for lbl, _, _ in decoder_specs], fontsize=9.5)
        ax_bar.set_ylim(0, min(105.0, max(tol10_vals + [10.0]) + 15.0))
        ax_bar.set_ylabel("Single-frame decoding accuracy (%)")
        ax_bar.set_title("Single-Frame Movie Decoding Accuracy Comparison (Held-Out Test Set)")
        ax_bar.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_bar.legend(loc="upper left", ncol=3, fontsize=8.5)

    if title is not None:
        fig.suptitle(title, fontsize=13, y=0.995)

    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_movie_submodels_comparison(
    model_entries,
    area_title,
    bin_sec=1.0 / 30.0,
    fixed_k=200,
    save_path=None,
    show=True,
):
    """
    Plot a 2-subplot bar chart comparing Egron submodels (e.g. Independent, Pairwise, RP)
    on held-out natural movie single-frame decoding:
      - Left:  Within ±5 frames (±167 ms)
      - Right: Within ±10 frames (±333 ms)
    Each model group shows 3 bars:
      - Purple: Semantic D_JS clusters at that model's Elbow K
      - Orange: Semantic D_JS clusters at `fixed_k` (default K=200)
      - Blue:   Full Egron (unclustered)

    Each entry in `model_entries` is a dict with keys:
      - "label": str (e.g. "INDEPENDENT", "PAIRWISE", "RP (M=500)")
      - "elbow_k": int
      - "mi_elbow_pct": float (0..100)
      - "mi_fixed_pct": float (0..100)
      - "acc_tol5_elbow": float (0..1)
      - "acc_tol5_fixed": float (0..1)
      - "acc_tol5_full": float (0..1)
      - "acc_tol10_elbow": float (0..1)
      - "acc_tol10_fixed": float (0..1)
      - "acc_tol10_full": float (0..1)
    """
    n_models = len(model_entries)
    x = np.arange(n_models)
    width = 0.25

    x_labels = [
        (
            f"{e['label']}\n"
            f"(K={e['elbow_k']}: {e['mi_elbow_pct']:.1f}% MI |\n"
            f"K={fixed_k}: {e['mi_fixed_pct']:.1f}% MI)"
        )
        for e in model_entries
    ]

    all_vals_pct = []
    for e in model_entries:
        all_vals_pct.extend([
            100.0 * e["acc_tol5_elbow"],
            100.0 * e["acc_tol5_fixed"],
            100.0 * e["acc_tol5_full"],
            100.0 * e["acc_tol10_elbow"],
            100.0 * e["acc_tol10_fixed"],
            100.0 * e["acc_tol10_full"],
        ])
    y_max = min(105.0, max(all_vals_pct + [10.0]) + 13.0)

    fig_w = max(11.5, 2.75 * n_models * 2.0)
    fig, (ax5, ax10) = plt.subplots(1, 2, figsize=(fig_w, 5.6), sharey=True)

    panel_specs = [
        (
            ax5,
            f"Within ±5 frames (±{5 * bin_sec * 1000:.0f} ms)",
            "acc_tol5_elbow",
            "acc_tol5_fixed",
            "acc_tol5_full",
        ),
        (
            ax10,
            f"Within ±10 frames (±{10 * bin_sec * 1000:.0f} ms)",
            "acc_tol10_elbow",
            "acc_tol10_fixed",
            "acc_tol10_full",
        ),
    ]

    for idx_p, (ax, p_title, k_el, k_fx, k_fu) in enumerate(panel_specs):
        v_el = [100.0 * e[k_el] for e in model_entries]
        v_fx = [100.0 * e[k_fx] for e in model_entries]
        v_fu = [100.0 * e[k_fu] for e in model_entries]

        b1 = ax.bar(
            x - width,
            v_el,
            width,
            label="Semantic ($D_{JS}$) Elbow",
            color="#800080",
            edgecolor="black",
            linewidth=0.65,
        )
        b2 = ax.bar(
            x,
            v_fx,
            width,
            label=f"Semantic ($D_{{JS}}$) K={fixed_k}",
            color="darkorange",
            edgecolor="black",
            linewidth=0.65,
        )
        b3 = ax.bar(
            x + width,
            v_fu,
            width,
            label="Full Egron (unclustered)",
            color="steelblue",
            edgecolor="black",
            linewidth=0.65,
        )

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.9,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.3)
        ax.set_ylim(0.0, y_max)
        ax.set_title(p_title, fontsize=11.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        if idx_p == 0:
            ax.set_ylabel("Single-frame decoding accuracy (%)", fontsize=10.5)
            ax.legend(loc="upper left", fontsize=8.8)

    fig.suptitle(area_title, fontsize=13.5, y=1.01)
    fig.tight_layout()
    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_movie_reconstruction_grid(
    model_results,
    true_frames,
    n_stimuli,
    area_title,
    fixed_k=200,
    save_path=None,
    show=True,
):
    """
    Plot a 2 x N_models single-frame movie reconstruction grid for one brain area:
      - Row 1: Semantic D_JS clusters at `fixed_k` (default K=200, orange)
      - Row 2: Full Egron unclustered Bayes decoder (steelblue)
      - Columns: One column per submodel (e.g. Independent, Pairwise, RP M=500)

    Each entry in `model_results` is a dict:
      - "label": str (column header, e.g. "INDEPENDENT", "PAIRWISE", "RP (M=500)")
      - "fixed": metrics dict (preds, median_recon, q25_recon, q75_recon, exact_acc, acc_tol5, acc_tol10, pearson_r)
      - "full":  metrics dict (same keys)
    """
    n_cols = len(model_results)
    frames_x = np.arange(n_stimuli)
    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(5.3 * n_cols, 8.6),
        sharex=True,
        sharey=True,
        gridspec_kw={"hspace": 0.28, "wspace": 0.16},
    )
    if n_cols == 1:
        axes = axes[:, None]

    row_specs = [
        ("fixed", f"Semantic $D_{{JS}}$ (K={fixed_k})", "darkorange"),
        ("full", "Full Egron (unclustered)", "steelblue"),
    ]

    for row_idx, (key, row_label, color) in enumerate(row_specs):
        for col_idx, entry in enumerate(model_results):
            ax = axes[row_idx, col_idx]
            m = entry[key]

            ax.scatter(
                true_frames,
                m["preds"],
                s=4,
                alpha=0.14,
                color=color,
                edgecolors="none",
                rasterized=True,
            )
            ax.fill_between(
                frames_x,
                m["q25_recon"],
                m["q75_recon"],
                color=color,
                alpha=0.22,
                label="Test IQR (25–75%)",
            )
            ax.plot(frames_x, m["median_recon"], color=color, linewidth=1.6, label="Test median")
            ax.plot(
                [0, n_stimuli - 1],
                [0, n_stimuli - 1],
                "k--",
                linewidth=1.1,
                alpha=0.75,
                label="Ideal (y=x)",
            )

            ax.set_xlim(0, n_stimuli - 1)
            ax.set_ylim(0, n_stimuli - 1)
            ax.grid(True, linestyle="--", alpha=0.3)

            stats_str = (
                f"Exact={100*m['exact_acc']:.1f}% | ±5fr={100*m['acc_tol5']:.1f}% | "
                f"±10fr={100*m['acc_tol10']:.1f}% | r={m['pearson_r']:.2f}"
            )
            if row_idx == 0:
                ax.set_title(f"{entry['label']}\n{stats_str}", fontsize=10.0, fontweight="bold")
            else:
                ax.set_title(stats_str, fontsize=9.3)

            if row_idx == 1:
                ax.set_xlabel("True movie frame", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(f"{row_label}\nDecoded movie frame", fontsize=10)
                ax.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(area_title, fontsize=13.5, y=0.995)
    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_movie_area_neuron_comparison(
    entries,
    title,
    bin_sec=1.0 / 30.0,
    fixed_k=200,
    divider_after=None,
    save_path=None,
    show=True,
):
    """
    Plot a 2-subplot bar chart comparing brain areas / neuron counts (e.g. LGd N=74 vs
    V1 N=74 vs V1 N=140) across submodels (e.g. Independent and RP M=500) for:
      - Left:  Within ±5 frames (±167 ms)
      - Right: Within ±10 frames (±333 ms)
    Shows 2 bars per group: Semantic D_JS (K=fixed_k, orange) and Full Egron (blue).
    """
    n_groups = len(entries)
    x = np.arange(n_groups, dtype=np.float64)
    if divider_after is not None and 0 < divider_after < n_groups:
        # Add a small visual gap between Independent and RP groups
        x[divider_after:] += 0.45

    width = 0.34
    x_labels = [
        f"{e['label']}\n(K={fixed_k}: {e['mi_fixed_pct']:.1f}% MI)"
        for e in entries
    ]

    all_vals = []
    for e in entries:
        all_vals.extend([
            100.0 * e["acc_tol5_fixed"],
            100.0 * e["acc_tol5_full"],
            100.0 * e["acc_tol10_fixed"],
            100.0 * e["acc_tol10_full"],
        ])
    y_max = min(105.0, max(all_vals + [10.0]) + 13.0)

    fig, (ax5, ax10) = plt.subplots(1, 2, figsize=(max(13.5, 1.35 * n_groups * 2), 5.8), sharey=True)
    panels = [
        (ax5, f"Within ±5 frames (±{5 * bin_sec * 1000:.0f} ms)", "acc_tol5_fixed", "acc_tol5_full"),
        (ax10, f"Within ±10 frames (±{10 * bin_sec * 1000:.0f} ms)", "acc_tol10_fixed", "acc_tol10_full"),
    ]

    for idx_p, (ax, p_title, k_fx, k_fu) in enumerate(panels):
        v_fx = [100.0 * e[k_fx] for e in entries]
        v_fu = [100.0 * e[k_fu] for e in entries]

        b1 = ax.bar(
            x - width / 2,
            v_fx,
            width,
            label=f"Semantic ($D_{{JS}}$) K={fixed_k}",
            color="darkorange",
            edgecolor="black",
            linewidth=0.65,
        )
        b2 = ax.bar(
            x + width / 2,
            v_fu,
            width,
            label="Full Egron (unclustered)",
            color="steelblue",
            edgecolor="black",
            linewidth=0.65,
        )

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.9,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                )

        if divider_after is not None and 0 < divider_after < n_groups:
            div_x = 0.5 * (x[divider_after - 1] + x[divider_after])
            ax.axvline(div_x, color="gray", linestyle="--", linewidth=1.1, alpha=0.65)

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.2)
        ax.set_ylim(0.0, y_max)
        ax.set_title(p_title, fontsize=11.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        if idx_p == 0:
            ax.set_ylabel("Single-frame decoding accuracy (%)", fontsize=10.5)
            ax.legend(loc="upper left", fontsize=9.0)

    fig.suptitle(title, fontsize=13.5, y=1.01)
    fig.tight_layout()
    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_gratings_submodels_comparison(
    area_panels,
    title,
    fixed_k=150,
    chance_pct=25.0,
    save_path=None,
    show=True,
):
    """
    Plot a side-by-side bar chart comparing Egron submodels (Independent, Pairwise, RP)
    on drifting gratings condition decoding across brain areas (e.g. LGd N=74 and V1 N=140).

    Each item in `area_panels` is a tuple `(panel_title, model_entries)`, where each entry
    in `model_entries` is a dict with:
      - "label": str (e.g. "INDEPENDENT", "PAIRWISE", "RP (M=500)")
      - "elbow_k": int
      - "mi_elbow_pct": float (0..100)
      - "mi_fixed_pct": float (0..100)
      - "acc_elbow": float (0..1)
      - "acc_fixed": float (0..1)
      - "acc_full": float (0..1)
    """
    n_panels = len(area_panels)
    width = 0.25
    all_vals = [chance_pct]
    for _, entries in area_panels:
        for e in entries:
            all_vals.extend([
                100.0 * e["acc_elbow"],
                100.0 * e["acc_fixed"],
                100.0 * e["acc_full"],
            ])
    y_max = min(105.0, max(all_vals) + 14.0)

    fig, axes = plt.subplots(1, n_panels, figsize=(6.4 * n_panels, 5.8), sharey=True)
    if n_panels == 1:
        axes = [axes]

    for idx_p, (ax, (p_title, entries)) in enumerate(zip(axes, area_panels)):
        x = np.arange(len(entries), dtype=np.float64)
        v_el = [100.0 * e["acc_elbow"] for e in entries]
        v_fx = [100.0 * e["acc_fixed"] for e in entries]
        v_fu = [100.0 * e["acc_full"] for e in entries]

        b1 = ax.bar(
            x - width, v_el, width,
            label="Semantic ($D_{JS}$) Elbow",
            color="#800080", edgecolor="black", linewidth=0.65,
        )
        b2 = ax.bar(
            x, v_fx, width,
            label=f"Semantic ($D_{{JS}}$) K={fixed_k}",
            color="darkorange", edgecolor="black", linewidth=0.65,
        )
        b3 = ax.bar(
            x + width, v_fu, width,
            label="Full Egron (unclustered)",
            color="steelblue", edgecolor="black", linewidth=0.65,
        )

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.0,
                    f"{h:.1f}%",
                    ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold",
                )

        ax.axhline(
            chance_pct, color="gray", linestyle="--", linewidth=1.1, alpha=0.8,
            label=f"Chance ({chance_pct:.0f}%)",
        )
        x_labels = [
            (
                f"{e['label']}\n"
                f"(K={e['elbow_k']}: {e['mi_elbow_pct']:.1f}% MI |\n"
                f"K={fixed_k}: {e['mi_fixed_pct']:.1f}% MI)"
            )
            for e in entries
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_ylim(0.0, y_max)
        ax.set_title(p_title, fontsize=11.8, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        if idx_p == 0:
            ax.set_ylabel("Condition decoding accuracy (%)", fontsize=10.5)
            ax.legend(loc="upper left", fontsize=8.6)

    fig.suptitle(title, fontsize=13.5, y=1.01)
    fig.tight_layout()
    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_condition_mutual_information_curve(
    k_values,
    mi_cond_semantic,
    mi_cond_raw,
    mi_cond_hamming=None,
    H_cond=2.0,
    normalize=True,
    title=None,
    figsize=(7.5, 5.0),
    save_path=None,
    show=True,
):
    """
    Plot Retained Condition Mutual Information I(cond(s); C_k(r)) / I(cond(s); r)
    (or raw bits when `normalize=False`) vs. number of clusters k for Semantic (D_JS)
    and Hamming clusters, matching the style of `Egron.plot_mutual_information_comparison`.
    """
    k_arr = np.asarray(k_values, dtype=np.int64)
    sem_arr = np.asarray(mi_cond_semantic, dtype=np.float64)
    ham_arr = (
        np.asarray(mi_cond_hamming, dtype=np.float64)
        if mi_cond_hamming is not None
        else None
    )

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    if normalize and mi_cond_raw > 0:
        y_sem = sem_arr / mi_cond_raw
        y_ham = ham_arr / mi_cond_raw if ham_arr is not None else None
        y_ref = 1.0
        ylabel = r"Fraction of Condition Info Retained  $I(\mathrm{cond}(s); C_k(r)) / I(\mathrm{cond}(s); r)$"
    else:
        y_sem = sem_arr
        y_ham = ham_arr
        y_ref = mi_cond_raw
        ylabel = r"Condition Mutual Information  $I(\mathrm{cond}(s); C_k(r))$  (bits)"

    ax.plot(
        k_arr,
        y_sem,
        marker="o",
        linewidth=2.0,
        color="purple",
        label=r"Semantic ($D_{JS}$) clusters",
    )
    if y_ham is not None:
        ax.plot(
            k_arr,
            y_ham,
            marker="s",
            linewidth=2.0,
            color="teal",
            linestyle="--",
            label="Hamming clusters",
        )
    ax.axhline(
        y_ref,
        color="black",
        linestyle=":",
        linewidth=1.5,
        label=rf"Raw responses $I(\mathrm{{cond}}; r) = {mi_cond_raw:.3f}$ bits ($H={H_cond:.2f}$)",
    )

    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel(ylabel)
    if normalize:
        ax.set_ylim(-0.03, 1.06)
    ax.set_title(
        title
        if title is not None
        else "Retained Condition Mutual Information"
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="center right")
    fig.tight_layout()

    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig



def sort_by_profile_similarity(d_mat, linkage_method="average"):
    """
    Order stimuli by pairwise Pearson correlation between their rows in a square
    dissimilarity matrix `d_mat` (|S| x |S|), using hierarchical agglomerative
    clustering leaf order on distance `1 - corr`.

    Returns:
        dict with keys: `order`, `corr_matrix`, `profile_distance`, `linkage_matrix`.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    d_np = np.asarray(d_mat, dtype=np.float64)
    # Center and normalize rows safely
    row_means = d_np.mean(axis=1, keepdims=True)
    centered = d_np - row_means
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = centered / safe_norms
    corr = unit @ unit.T
    corr = 0.5 * (corr + corr.T)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    prof_dist = np.maximum(0.0, 1.0 - corr)
    np.fill_diagonal(prof_dist, 0.0)
    Z = linkage(squareform(prof_dist, checks=False), method=linkage_method)
    order = leaves_list(Z)
    return {
        "order": order,
        "corr_matrix": corr,
        "profile_distance": prof_dist,
        "linkage_matrix": Z,
    }


def plot_encoding_djs_profile_sorted(
    model_panels,
    psth_matrix,
    bin_sec=1.0 / 30.0,
    title=None,
    cmap="Purples_r",
    linkage_method="average",
    save_path=None,
    show=True,
):
    """
    Reorder each stimulus-by-stimulus encoding D_JS matrix independently by
    Pearson-correlation similarity between its rows (via hierarchical clustering
    leaf order), and plot side-by-side panels with:
      - Top:    Reordered D_JS matrix (|S| x |S|).
      - Middle: Thin color strip showing original movie time (0 .. T_sec) for each sorted frame.
      - Bottom: Mean neural activity (PSTH) heatmap reordered to match.

    Returns:
        dict mapping panel_title -> result dict from `sort_by_profile_similarity`.
    """
    n_cols = len(model_panels)
    n_stimuli = int(model_panels[0][1].shape[0])
    total_sec = n_stimuli * float(bin_sec)

    fig = plt.figure(figsize=(7.6 * n_cols, 8.2))
    outer_gs = fig.add_gridspec(1, n_cols, wspace=0.30)

    results = {}
    for col_idx, (panel_title, d_mat) in enumerate(model_panels):
        d_np = np.asarray(d_mat, dtype=np.float64)
        sort_res = sort_by_profile_similarity(d_np, linkage_method=linkage_method)
        order = sort_res["order"]
        results[panel_title] = sort_res

        d_sorted = d_np[np.ix_(order, order)]
        time_sec_ordered = (order * float(bin_sec))[None, :]  # (1, |S|)
        psth_sorted = psth_matrix[:, order]

        sub_gs = outer_gs[0, col_idx].subgridspec(
            3, 1, height_ratios=[4.4, 0.24, 1.05], hspace=0.10
        )
        ax_mat = fig.add_subplot(sub_gs[0, 0])
        ax_time = fig.add_subplot(sub_gs[1, 0], sharex=ax_mat)
        ax_psth = fig.add_subplot(sub_gs[2, 0], sharex=ax_mat)

        im_d = ax_mat.imshow(
            d_sorted, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest"
        )
        ax_mat.set_title(panel_title, fontsize=11.5, fontweight="bold")
        ax_mat.tick_params(axis="x", labelbottom=False)
        if col_idx == 0:
            ax_mat.set_ylabel("Sorted frame index")
        fig.colorbar(
            im_d,
            ax=ax_mat,
            fraction=0.046,
            pad=0.03,
            label=r"$D_{JS}(P(r|s_i) \parallel P(r|s_j))$ (bits)",
        )

        im_t = ax_time.imshow(
            time_sec_ordered,
            cmap="turbo",
            vmin=0.0,
            vmax=total_sec,
            aspect="auto",
            interpolation="nearest",
        )
        ax_time.set_yticks([])
        ax_time.tick_params(axis="x", labelbottom=False)
        if col_idx == 0:
            ax_time.set_ylabel("Time", fontsize=8.5, rotation=0, ha="right", va="center", labelpad=6)
        cbar_t = fig.colorbar(
            im_t,
            ax=ax_time,
            fraction=0.046,
            pad=0.03,
            ticks=[0.0, total_sec / 2.0, total_sec],
        )
        cbar_t.ax.tick_params(labelsize=7.5)
        cbar_t.set_label("Orig. s", fontsize=8)

        ax_psth.imshow(psth_sorted, cmap="viridis", aspect="auto", interpolation="nearest")
        ax_psth.set_xlabel("Sorted frame index (by $D_{JS}$ row Pearson corr.)")
        if col_idx == 0:
            ax_psth.set_ylabel("Cell ID")

    if title is not None:
        fig.suptitle(title, fontsize=13.5, y=0.98)

    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return results


def plot_raw_mi_condition_vs_stimulus(
    entries,
    title=None,
    save_path=None,
    show=True,
):
    """
    Compare raw-response full mutual information about grating condition I(cond(s); r)
    against full stimulus I(s; r) = I(cond, time; r), highlighting their chain-rule
    difference I(time; r | cond) = I(s; r) - I(cond; r).

    Args:
        entries: List of dicts, each with keys:
            - "label": str (e.g. "VISp N=140\nRP")
            - "I_cond_raw": float (bits)
            - "I_stim_raw": float (bits)
            - "H_cond": float (bits, e.g. 2.0)
            - "H_stim": float (bits, e.g. log2(200) = 7.644)
    """
    n_entries = len(entries)
    labels = [e["label"] for e in entries]
    i_cond = np.array([float(e["I_cond_raw"]) for e in entries], dtype=np.float64)
    i_stim = np.array([float(e["I_stim_raw"]) for e in entries], dtype=np.float64)
    i_time_given_cond = np.maximum(0.0, i_stim - i_cond)
    h_cond = np.array([float(e.get("H_cond", 2.0)) for e in entries], dtype=np.float64)
    h_stim = np.array([float(e.get("H_stim", np.log2(200.0))) for e in entries], dtype=np.float64)

    x = np.arange(n_entries, dtype=np.float64)
    width = 0.34

    fig, ax_bits = plt.subplots(
        1, 1, figsize=(max(6.2, 2.2 * n_entries + 2.2), 5.0)
    )

    # Absolute MI in bits — I(cond; r) vs decomposed I(s; r) = I(cond; r) + I(t; r | cond)
    ax_bits.bar(
        x - width / 2,
        i_cond,
        width,
        color="#7b2cbf",
        edgecolor="black",
        linewidth=0.7,
        label=r"Condition MI: $I(\mathrm{cond}; r)$",
    )
    ax_bits.bar(
        x + width / 2,
        i_cond,
        width,
        color="#7b2cbf",
        alpha=0.45,
        edgecolor="black",
        linewidth=0.7,
    )
    ax_bits.bar(
        x + width / 2,
        i_time_given_cond,
        width,
        bottom=i_cond,
        color="#2a9d8f",
        edgecolor="black",
        linewidth=0.7,
        label=r"Within-cond time/phase MI: $I(t; r \mid \mathrm{cond})$",
    )

    h_cond_ref = float(np.median(h_cond))
    ax_bits.axhline(
        h_cond_ref,
        color="#7b2cbf",
        linestyle="--",
        linewidth=1.2,
        alpha=0.75,
        label=rf"Condition entropy ceiling $H(\mathrm{{cond}}) = {h_cond_ref:.2f}$ bits",
    )

    for idx in range(n_entries):
        ax_bits.text(
            x[idx] - width / 2,
            i_cond[idx] + 0.08,
            f"{i_cond[idx]:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#4a148c",
        )
        ax_bits.text(
            x[idx] + width / 2,
            i_stim[idx] + 0.08,
            f"{i_stim[idx]:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1b4332",
        )
        if i_time_given_cond[idx] > 0.35:
            ax_bits.text(
                x[idx] + width / 2,
                i_cond[idx] + 0.5 * i_time_given_cond[idx],
                f"+{i_time_given_cond[idx]:.2f}",
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="white",
            )

    ax_bits.set_xticks(x)
    ax_bits.set_xticklabels(labels, fontsize=9.2)
    ax_bits.set_ylim(0.0, max(float(i_stim.max()) * 1.24, h_cond_ref * 1.25))
    ax_bits.set_ylabel("Mutual Information (bits)")
    ax_bits.set_title(
        title
        if title is not None
        else r"Raw MI: $I(\mathrm{cond}; r)$ vs. $I(s; r) = I(\mathrm{cond}; r) + I(t; r \mid \mathrm{cond})$"
    )
    ax_bits.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_bits.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()

    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig



def sort_by_profile_similarity(d_mat, linkage_method="average"):
    """
    Order stimuli by pairwise Pearson correlation between their rows in a square
    dissimilarity matrix `d_mat` (|S| x |S|), using hierarchical agglomerative
    clustering leaf order on distance `1 - corr`.

    Returns:
        dict with keys: `order`, `corr_matrix`, `profile_distance`, `linkage_matrix`.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    d_np = np.asarray(d_mat, dtype=np.float64)
    # Center and normalize rows safely
    row_means = d_np.mean(axis=1, keepdims=True)
    centered = d_np - row_means
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = centered / safe_norms
    corr = unit @ unit.T
    corr = 0.5 * (corr + corr.T)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    prof_dist = np.maximum(0.0, 1.0 - corr)
    np.fill_diagonal(prof_dist, 0.0)
    Z = linkage(squareform(prof_dist, checks=False), method=linkage_method)
    order = leaves_list(Z)
    return {
        "order": order,
        "corr_matrix": corr,
        "profile_distance": prof_dist,
        "linkage_matrix": Z,
    }


def plot_encoding_djs_profile_sorted(
    model_panels,
    psth_matrix,
    bin_sec=1.0 / 30.0,
    title=None,
    cmap="Purples_r",
    linkage_method="average",
    save_path=None,
    show=True,
):
    """
    Reorder each stimulus-by-stimulus encoding D_JS matrix independently by
    Pearson-correlation similarity between its rows (via hierarchical clustering
    leaf order), and plot side-by-side panels with:
      - Top:    Reordered D_JS matrix (|S| x |S|).
      - Middle: Thin color strip showing original movie time (0 .. T_sec) for each sorted frame.
      - Bottom: Mean neural activity (PSTH) heatmap reordered to match.

    Returns:
        dict mapping panel_title -> result dict from `sort_by_profile_similarity`.
    """
    n_cols = len(model_panels)
    n_stimuli = int(model_panels[0][1].shape[0])
    total_sec = n_stimuli * float(bin_sec)

    fig = plt.figure(figsize=(7.6 * n_cols, 8.2))
    outer_gs = fig.add_gridspec(1, n_cols, wspace=0.30)

    results = {}
    for col_idx, (panel_title, d_mat) in enumerate(model_panels):
        d_np = np.asarray(d_mat, dtype=np.float64)
        sort_res = sort_by_profile_similarity(d_np, linkage_method=linkage_method)
        order = sort_res["order"]
        results[panel_title] = sort_res

        d_sorted = d_np[np.ix_(order, order)]
        time_sec_ordered = (order * float(bin_sec))[None, :]  # (1, |S|)
        psth_sorted = psth_matrix[:, order]

        sub_gs = outer_gs[0, col_idx].subgridspec(
            3, 1, height_ratios=[4.4, 0.24, 1.05], hspace=0.10
        )
        ax_mat = fig.add_subplot(sub_gs[0, 0])
        ax_time = fig.add_subplot(sub_gs[1, 0], sharex=ax_mat)
        ax_psth = fig.add_subplot(sub_gs[2, 0], sharex=ax_mat)

        im_d = ax_mat.imshow(
            d_sorted, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest"
        )
        ax_mat.set_title(panel_title, fontsize=11.5, fontweight="bold")
        ax_mat.tick_params(axis="x", labelbottom=False)
        if col_idx == 0:
            ax_mat.set_ylabel("Sorted frame index")
        fig.colorbar(
            im_d,
            ax=ax_mat,
            fraction=0.046,
            pad=0.03,
            label=r"$D_{JS}(P(r|s_i) \parallel P(r|s_j))$ (bits)",
        )

        im_t = ax_time.imshow(
            time_sec_ordered,
            cmap="turbo",
            vmin=0.0,
            vmax=total_sec,
            aspect="auto",
            interpolation="nearest",
        )
        ax_time.set_yticks([])
        ax_time.tick_params(axis="x", labelbottom=False)
        if col_idx == 0:
            ax_time.set_ylabel("Time", fontsize=8.5, rotation=0, ha="right", va="center", labelpad=6)
        cbar_t = fig.colorbar(
            im_t,
            ax=ax_time,
            fraction=0.046,
            pad=0.03,
            ticks=[0.0, total_sec / 2.0, total_sec],
        )
        cbar_t.ax.tick_params(labelsize=7.5)
        cbar_t.set_label("Orig. s", fontsize=8)

        ax_psth.imshow(psth_sorted, cmap="viridis", aspect="auto", interpolation="nearest")
        ax_psth.set_xlabel("Sorted frame index (by $D_{JS}$ row Pearson corr.)")
        if col_idx == 0:
            ax_psth.set_ylabel("Cell ID")

    if title is not None:
        fig.suptitle(title, fontsize=13.5, y=0.98)

    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return results


def plot_encoding_djs_time_ordered(
    model_panels,
    psth_matrix,
    bin_sec=1.0 / 30.0,
    title=None,
    cmap="Purples_r",
    save_path=None,
    show=True,
):
    """
    Plot time-ordered stimulus-by-stimulus encoding similarity matrices
    D_JS(P(r | s_i) || P(r | s_j)) side-by-side (e.g., RP and Independent) for one
    brain area, with the mean neural activity (PSTH) heatmap aligned underneath.

    Args:
        model_panels: List of `(panel_title, D_js_matrix)` tuples where `D_js_matrix`
            has shape `(|S|, |S|)` ordered by movie frame time `0 .. |S|-1`.
        psth_matrix: Array of shape `(N, |S|)` giving mean firing probability per neuron
            across movie repeats (aligned with columns `0 .. |S|-1`).
        bin_sec: Frame/bin width in seconds (default 1/30 s = 33.3 ms).
    """
    n_cols = len(model_panels)
    n_stimuli = int(model_panels[0][1].shape[0])
    total_sec = n_stimuli * float(bin_sec)

    # Choose clean second ticks (e.g. 0, 3, 6, 9, 12, 15 s for 15 s movie)
    step_sec = 3.0 if total_sec <= 20.0 else 5.0
    tick_secs = np.arange(0.0, total_sec + 1e-6, step_sec)
    tick_pos = np.clip(tick_secs / float(bin_sec), 0.0, n_stimuli - 1)
    tick_lbls = [f"{s:.0f}s" for s in tick_secs]

    fig = plt.figure(figsize=(7.2 * n_cols, 7.6))
    outer_gs = fig.add_gridspec(1, n_cols, wspace=0.26)

    for col_idx, (panel_title, d_mat) in enumerate(model_panels):
        d_np = np.asarray(d_mat, dtype=np.float64)
        sub_gs = outer_gs[0, col_idx].subgridspec(2, 1, height_ratios=[4.2, 1.05], hspace=0.14)
        ax_mat = fig.add_subplot(sub_gs[0, 0])
        ax_psth = fig.add_subplot(sub_gs[1, 0], sharex=ax_mat)

        im = ax_mat.imshow(
            d_np, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest"
        )
        ax_mat.set_title(panel_title, fontsize=11.5, fontweight="bold")
        ax_mat.set_yticks(tick_pos)
        ax_mat.set_yticklabels(tick_lbls, fontsize=9)
        ax_mat.set_xticks(tick_pos)
        ax_mat.tick_params(axis="x", labelbottom=False)
        if col_idx == 0:
            ax_mat.set_ylabel("Movie time (s)")
        fig.colorbar(
            im,
            ax=ax_mat,
            fraction=0.046,
            pad=0.03,
            label=r"$D_{JS}(P(r|s_i) \parallel P(r|s_j))$ (bits)",
        )

        ax_psth.imshow(psth_matrix, cmap="viridis", aspect="auto", interpolation="nearest")
        ax_psth.set_xticks(tick_pos)
        ax_psth.set_xticklabels(tick_lbls, fontsize=9)
        ax_psth.set_xlabel("Movie time (s)")
        if col_idx == 0:
            ax_psth.set_ylabel("Cell ID")

    if title is not None:
        fig.suptitle(title, fontsize=13.5, y=0.98)

    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig


def sort_by_profile_similarity(d_mat, linkage_method="average"):
    """
    Order stimuli by pairwise Pearson correlation between their rows in a square
    dissimilarity matrix `d_mat` (|S| x |S|), using hierarchical agglomerative
    clustering leaf order on distance `1 - corr`.

    Returns:
        dict with keys: `order`, `corr_matrix`, `profile_distance`, `linkage_matrix`.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    d_np = np.asarray(d_mat, dtype=np.float64)
    # Center and normalize rows safely
    row_means = d_np.mean(axis=1, keepdims=True)
    centered = d_np - row_means
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = centered / safe_norms
    corr = unit @ unit.T
    corr = 0.5 * (corr + corr.T)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    prof_dist = np.maximum(0.0, 1.0 - corr)
    np.fill_diagonal(prof_dist, 0.0)
    Z = linkage(squareform(prof_dist, checks=False), method=linkage_method)
    order = leaves_list(Z)
    return {
        "order": order,
        "corr_matrix": corr,
        "profile_distance": prof_dist,
        "linkage_matrix": Z,
    }


def plot_encoding_djs_profile_sorted(
    model_panels,
    psth_matrix,
    bin_sec=1.0 / 30.0,
    title=None,
    cmap="Purples_r",
    linkage_method="average",
    save_path=None,
    show=True,
):
    """
    Reorder each stimulus-by-stimulus encoding D_JS matrix independently by
    Pearson-correlation similarity between its rows (via hierarchical clustering
    leaf order), and plot side-by-side panels with:
      - Top:    Reordered D_JS matrix (|S| x |S|).
      - Middle: Thin color strip showing original movie time (0 .. T_sec) for each sorted frame.
      - Bottom: Mean neural activity (PSTH) heatmap reordered to match.

    Returns:
        dict mapping panel_title -> result dict from `sort_by_profile_similarity`.
    """
    n_cols = len(model_panels)
    n_stimuli = int(model_panels[0][1].shape[0])
    total_sec = n_stimuli * float(bin_sec)

    fig = plt.figure(figsize=(7.6 * n_cols, 8.2))
    outer_gs = fig.add_gridspec(1, n_cols, wspace=0.30)

    results = {}
    for col_idx, (panel_title, d_mat) in enumerate(model_panels):
        d_np = np.asarray(d_mat, dtype=np.float64)
        sort_res = sort_by_profile_similarity(d_np, linkage_method=linkage_method)
        order = sort_res["order"]
        results[panel_title] = sort_res

        d_sorted = d_np[np.ix_(order, order)]
        time_sec_ordered = (order * float(bin_sec))[None, :]  # (1, |S|)
        psth_sorted = psth_matrix[:, order]

        sub_gs = outer_gs[0, col_idx].subgridspec(
            3, 1, height_ratios=[4.4, 0.24, 1.05], hspace=0.10
        )
        ax_mat = fig.add_subplot(sub_gs[0, 0])
        ax_time = fig.add_subplot(sub_gs[1, 0], sharex=ax_mat)
        ax_psth = fig.add_subplot(sub_gs[2, 0], sharex=ax_mat)

        im_d = ax_mat.imshow(
            d_sorted, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest"
        )
        ax_mat.set_title(panel_title, fontsize=11.5, fontweight="bold")
        ax_mat.tick_params(axis="x", labelbottom=False)
        if col_idx == 0:
            ax_mat.set_ylabel("Sorted frame index")
        fig.colorbar(
            im_d,
            ax=ax_mat,
            fraction=0.046,
            pad=0.03,
            label=r"$D_{JS}(P(r|s_i) \parallel P(r|s_j))$ (bits)",
        )

        im_t = ax_time.imshow(
            time_sec_ordered,
            cmap="turbo",
            vmin=0.0,
            vmax=total_sec,
            aspect="auto",
            interpolation="nearest",
        )
        ax_time.set_yticks([])
        ax_time.tick_params(axis="x", labelbottom=False)
        if col_idx == 0:
            ax_time.set_ylabel("Time", fontsize=8.5, rotation=0, ha="right", va="center", labelpad=6)
        cbar_t = fig.colorbar(
            im_t,
            ax=ax_time,
            fraction=0.046,
            pad=0.03,
            ticks=[0.0, total_sec / 2.0, total_sec],
        )
        cbar_t.ax.tick_params(labelsize=7.5)
        cbar_t.set_label("Orig. s", fontsize=8)

        ax_psth.imshow(psth_sorted, cmap="viridis", aspect="auto", interpolation="nearest")
        ax_psth.set_xlabel("Sorted frame index (by $D_{JS}$ row Pearson corr.)")
        if col_idx == 0:
            ax_psth.set_ylabel("Cell ID")

    if title is not None:
        fig.suptitle(title, fontsize=13.5, y=0.98)

    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return results
