"""
Experiments with a thesaurus Egron model on the Allen Brain Observatory
Visual Coding Neuropixels dataset (functional_connectivity cohort).

The dataset contains neural recordings from primary visual cortex (VISp) and
thalamus (LGd) in response to two repeated visual stimuli: a natural movie
(natural_movie_1) and drifting gratings (drifting_gratings_75_repeats).
"""

import json
import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.Egron import Egron
from src.paths import (
    ALLEN_ECEPHYS_CACHE_DIR,
    ALLEN_EGRON_DIR,
    ALLEN_RUNS_DIR,
    EXP_ALLEN_DIR,
)

if str(EXP_ALLEN_DIR) not in sys.path:
    sys.path.append(str(EXP_ALLEN_DIR))
from Allen_plotting import (
    plot_average_spiking_per_neuron,
    plot_cluster_condition_distribution,
    plot_condition_mutual_information_curve,
    plot_cv_condition_decoder,
    plot_cv_mutual_information_curve,
    plot_gratings_condition_ordered_similarity,
    plot_movie_frame_decoder,
    plot_movie_reconstruction_grid,
    plot_movie_submodels_comparison,
    plot_neural_activity_heatmap,
    plot_raw_mi_condition_vs_stimulus,
    plot_receptive_fields_heatmap,
    plot_similarity_matrices_three_panel,
)
from preprocessing.extract_allen_for_egron import bin_gratings, load_unit_spikes


def _validate_experiment_args(recording_site, egron_submodels, bin_size):
    """Validate common experiment arguments and resolve bin tag and bin width in seconds."""
    if recording_site not in ("VISp", "LGd"):
        raise ValueError(f"recording_site must be 'VISp' or 'LGd', got {recording_site!r}")
    if egron_submodels not in ("rp", "pairwise", "independent"):
        raise ValueError(
            f"egron_submodels must be 'rp', 'pairwise', or 'independent', got {egron_submodels!r}"
        )

    if np.isclose(bin_size, 33.3, atol=0.5):
        return "33ms", 1.0 / 30.0
    if np.isclose(bin_size, 20.0, atol=0.5):
        return "20ms", 0.020
    raise ValueError(f"bin_size must be 33.3 or 20 ms, got {bin_size}")


def _select_and_save_neuron_subset(session_dir, recording_site, n_neurons):
    """
    Select `n_neurons` reliable, visually-driven neurons covering the screen using
    split-half reliability and farthest-point sampling in RF space (reusing
    `preprocessing/select_20_neurons.py`), and save the subset gratings .npz and legend.
    """
    from preprocessing.select_20_neurons import (
        farthest_point_select,
        split_half_reliability,
    )

    legend = pd.read_csv(session_dir / "units_legend.csv")
    legend_area = legend[legend["area"] == recording_site].reset_index(drop=True)
    nm = np.load(session_dir / f"{recording_site}_natural_movie.npz")
    dg = dict(np.load(session_dir / f"{recording_site}_drifting_gratings.npz", allow_pickle=True))

    rel_frame = split_half_reliability(nm["counts_frame"])
    p_fire_frame = nm["binary_frame"].mean(axis=(0, 1))
    legend_area["movie_rel_frame"] = np.round(rel_frame, 4)
    legend_area["p_fire_frame"] = np.round(p_fire_frame, 4)

    valid_rf = (
        legend_area["azimuth_rf"].notna()
        & legend_area["elevation_rf"].notna()
        & (legend_area["p_value_rf"] < 0.05)
        & (legend_area["movie_rel_frame"] > 0.15)
        & (legend_area["p_fire_frame"] >= 0.02)
        & (legend_area["p_fire_frame"] <= 0.65)
    )
    cand_idx = np.where(valid_rf.values)[0]

    if len(cand_idx) < max(n_neurons + 10, 30):
        valid_rf = (
            legend_area["azimuth_rf"].notna()
            & legend_area["elevation_rf"].notna()
            & (legend_area["p_value_rf"] < 0.10)
            & (legend_area["p_fire_frame"] >= 0.02)
        )
        cand_idx = np.where(valid_rf.values)[0]

    if len(cand_idx) < n_neurons:
        cand_idx = np.where(
            legend_area["azimuth_rf"].notna() & legend_area["elevation_rf"].notna()
        )[0]

    if len(cand_idx) >= n_neurons:
        max_pool = max(45, int(round(n_neurons * 1.8)))
        if len(cand_idx) > max_pool:
            order = np.argsort(rel_frame[cand_idx])[::-1][:max_pool]
            cand_idx = cand_idx[order]
        coords = legend_area.loc[cand_idx, ["azimuth_rf", "elevation_rf"]].values.astype(float)
        scores = rel_frame[cand_idx]
        picked_idx = cand_idx[farthest_point_select(coords, scores, k=n_neurons)]
    else:
        # Fallback if fewer than n_neurons have valid RF coordinates
        remaining = np.setdiff1d(np.argsort(rel_frame)[::-1], cand_idx, assume_unique=False)
        picked_idx = np.concatenate([cand_idx, remaining[: n_neurons - len(cand_idx)]])

    sub = legend_area.iloc[picked_idx].copy()
    sub["orig_area_idx"] = picked_idx
    sub = sub.sort_values(["azimuth_rf", "elevation_rf"], na_position="last").reset_index(drop=True)
    final_idx = sub["orig_area_idx"].values

    subset_npz_path = session_dir / f"{recording_site}_top{n_neurons}_fullscreen_drifting_gratings.npz"
    subset_legend_path = session_dir / f"{recording_site}_top{n_neurons}_fullscreen_legend.csv"
    sub.to_csv(subset_legend_path, index=False)

    subset_data = {
        "trial_counts": dg["trial_counts"][:, final_idx],
        "evoked_250ms_counts": dg["evoked_250ms_counts"][:, final_idx],
        "evoked_250ms_binary": dg["evoked_250ms_binary"][:, final_idx],
        "binned_33ms_counts": dg["binned_33ms_counts"][:, :, final_idx],
        "binned_33ms_binary": dg["binned_33ms_binary"][:, :, final_idx],
        "condition_ids": dg["condition_ids"],
        "condition_labels": dg["condition_labels"],
        "unit_ids": dg["unit_ids"][final_idx],
        "azimuth_rf": sub["azimuth_rf"].values,
        "elevation_rf": sub["elevation_rf"].values,
    }
    if "binned_20ms_counts" in dg and "binned_20ms_binary" in dg:
        subset_data["binned_20ms_counts"] = dg["binned_20ms_counts"][:, :, final_idx]
        subset_data["binned_20ms_binary"] = dg["binned_20ms_binary"][:, :, final_idx]

    np.savez_compressed(subset_npz_path, **subset_data)
    return subset_npz_path


def _load_or_preprocess_gratings(
    session_id,
    recording_site,
    n_neurons,
    bin_tag,
    bin_sec,
    selected_condition_ids=None,
    trial_duration_sec=None,
):
    """
    Load preprocessed binary drifting gratings responses for `(recording_site, n_neurons, bin_tag)`.
    Creates and caches the neuron subset or re-bins from NWB if not yet on disk.
    Optionally filters to `selected_condition_ids` and the first `trial_duration_sec` seconds.
    Returns `(data_by_stim, unit_ids, unique_conds, n_bins)` where `data_by_stim` has shape
    `(|S|, n_repeats, N)`.
    """
    session_dir = ALLEN_EGRON_DIR / f"session_{session_id}"
    full_npz_path = session_dir / f"{recording_site}_drifting_gratings.npz"
    if not full_npz_path.exists():
        raise FileNotFoundError(f"Preprocessed gratings file not found: {full_npz_path}")

    full_unit_count = int(np.load(full_npz_path)["unit_ids"].shape[0])
    if n_neurons >= full_unit_count:
        npz_path = full_npz_path
    else:
        subset_npz_path = session_dir / f"{recording_site}_top{n_neurons}_fullscreen_drifting_gratings.npz"
        if not subset_npz_path.exists():
            subset_npz_path = _select_and_save_neuron_subset(session_dir, recording_site, n_neurons)
        npz_path = subset_npz_path

    raw_npz = dict(np.load(npz_path, allow_pickle=True))
    unit_ids = raw_npz["unit_ids"]
    condition_ids = raw_npz["condition_ids"]

    bin_key = f"binned_{bin_tag}_binary"
    counts_key = f"binned_{bin_tag}_counts"
    if bin_key not in raw_npz:
        nwb_path = ALLEN_ECEPHYS_CACHE_DIR / f"session_{session_id}" / f"session_{session_id}.nwb"
        dg_df = pd.read_csv(session_dir / "gratings_stimulus_legend.csv")
        with h5py.File(nwb_path, "r") as nwb_file:
            spikes = load_unit_spikes(nwb_file, unit_ids)
        _, _, binned_counts, _ = bin_gratings(spikes, unit_ids, dg_df, bin_sec=bin_sec)
        raw_npz[counts_key] = binned_counts
        raw_npz[bin_key] = (binned_counts >= 1).astype(np.uint8)
        np.savez_compressed(npz_path, **raw_npz)

    binned_binary = raw_npz[bin_key]
    if trial_duration_sec is not None:
        max_bins = max(1, int(round(float(trial_duration_sec) / bin_sec)))
        binned_binary = binned_binary[:, : min(max_bins, binned_binary.shape[1]), :]

    all_conds = np.sort(np.unique(condition_ids))
    if selected_condition_ids is not None:
        unique_conds = np.array([cid for cid in selected_condition_ids if cid in all_conds], dtype=all_conds.dtype)
        if len(unique_conds) == 0:
            raise ValueError(f"None of condition_ids={selected_condition_ids} exist in {all_conds.tolist()}")
    else:
        unique_conds = all_conds

    n_conds = len(unique_conds)
    n_bins = binned_binary.shape[1]
    cond_blocks = [binned_binary[condition_ids == cid] for cid in unique_conds]
    n_repeats = min(block.shape[0] for block in cond_blocks)
    by_cond = np.stack([block[:n_repeats] for block in cond_blocks], axis=0)
    data_by_stim = by_cond.transpose(0, 2, 1, 3).reshape(n_conds * n_bins, n_repeats, binned_binary.shape[2])

    return data_by_stim, unit_ids, unique_conds, n_bins


def _load_or_preprocess_natural_movie(
    session_id,
    recording_site,
    n_neurons,
    bin_tag,
    bin_sec,
    movie_duration_sec=None,
):
    """
    Load preprocessed binary natural movie responses for `(recording_site, n_neurons, bin_tag)`.
    Reuses `<AREA>_top{n}_fullscreen_legend.csv` when available so the exact same neuron subset
    is shared with drifting gratings, creating and caching `<AREA>_top{n}_fullscreen_natural_movie.npz`
    if it does not yet exist. Optionally slices the first `movie_duration_sec` seconds.

    Returns `(data_by_stim, unit_ids, n_bins)` where `data_by_stim` has shape `(|S|, n_repeats, N)`.
    """
    session_dir = ALLEN_EGRON_DIR / f"session_{session_id}"
    full_npz_path = session_dir / f"{recording_site}_natural_movie.npz"
    if not full_npz_path.exists():
        raise FileNotFoundError(f"Preprocessed natural movie file not found: {full_npz_path}")

    full_npz = dict(np.load(full_npz_path, allow_pickle=True))
    full_unit_ids = full_npz["unit_ids"]
    full_unit_count = int(full_unit_ids.shape[0])

    if n_neurons >= full_unit_count:
        raw_npz = full_npz
    else:
        subset_npz_path = session_dir / f"{recording_site}_top{n_neurons}_fullscreen_natural_movie.npz"
        if not subset_npz_path.exists():
            subset_legend_path = session_dir / f"{recording_site}_top{n_neurons}_fullscreen_legend.csv"
            if not subset_legend_path.exists():
                _select_and_save_neuron_subset(session_dir, recording_site, n_neurons)
            sub_legend = pd.read_csv(subset_legend_path)
            id_to_col = {int(uid): idx for idx, uid in enumerate(full_unit_ids)}
            final_idx = np.array([id_to_col[int(uid)] for uid in sub_legend["unit_id"].values], dtype=np.int64)

            subset_data = {
                "counts_frame": full_npz["counts_frame"][:, :, final_idx],
                "binary_frame": full_npz["binary_frame"][:, :, final_idx],
                "counts_20ms": full_npz["counts_20ms"][:, :, final_idx],
                "binary_20ms": full_npz["binary_20ms"][:, :, final_idx],
                "unit_ids": full_unit_ids[final_idx],
                "repeat_starts": full_npz["repeat_starts"],
                "azimuth_rf": sub_legend["azimuth_rf"].values,
                "elevation_rf": sub_legend["elevation_rf"].values,
            }
            np.savez_compressed(subset_npz_path, **subset_data)
            raw_npz = subset_data
        else:
            raw_npz = dict(np.load(subset_npz_path, allow_pickle=True))

    unit_ids = raw_npz["unit_ids"]
    bin_key = "binary_frame" if bin_tag == "33ms" else f"binary_{bin_tag}"
    if bin_key not in raw_npz:
        raise KeyError(
            f"Key {bin_key!r} not found in natural movie npz (available: {list(raw_npz.keys())})"
        )

    data_by_stim = raw_npz[bin_key]  # (|S|, n_repeats, N)
    if movie_duration_sec is not None:
        max_bins = max(1, int(round(float(movie_duration_sec) / bin_sec)))
        data_by_stim = data_by_stim[: min(max_bins, data_by_stim.shape[0]), :, :]

    n_bins = int(data_by_stim.shape[0])
    return data_by_stim, unit_ids, n_bins


def run_egron_clustering_validation(
    egron,
    test_data,
    stimuli_ids,
    run_dir,
    save_path,
    title,
    max_k_cap=None,
    elbow_max_k=None,
    show=True,
):
    """
    Run Egron (D_JS) and Hamming hierarchical clustering via
    `egron.plot_mutual_information_comparison`, save both linkage trees up to |S|,
    and compute the Egron elbow point from the retained mutual information curve.
    return a dict of the linkage trees, MI curves, and elbow point
    which also includes the calculated distance matrices for both Egron and Hamming clustering,
    which are in base_js["distance_matrix"] and base_ham["distance_matrix"] respectively.
    """
    n_stimuli = len(stimuli_ids)
    n_neurons = test_data.shape[2]
    r_test_flat = torch.as_tensor(
        test_data.reshape(-1, n_neurons), dtype=torch.float32, device=egron.device
    )
    s_test_labels = np.repeat(stimuli_ids, test_data.shape[1])

    unique_count = int(torch.unique(r_test_flat, dim=0).shape[0])
    # Always inspect reasonably past |S|, especially when |S| is small
    default_target = max(int(round(1.5 * n_stimuli)), n_stimuli + 25)
    max_k_target = max(default_target, int(max_k_cap)) if max_k_cap is not None else default_target
    max_k = min(max_k_target, unique_count)
    k_grid = np.unique(
        np.concatenate([
            np.arange(2, min(20, max_k) + 1),
            np.geomspace(min(20, max_k), max_k, num=25).round().astype(int),
        ])
    )
    k_values = [int(k) for k in k_grid if 1 <= k <= max_k]

    _, metrics = egron.plot_mutual_information_comparison(
        r_patterns=r_test_flat,
        stim_labels=s_test_labels,
        n_clusters_list=k_values,
        normalize=True,
        title=title,
        save_path=str(save_path),
        output_dir=None,
        show=show,
    )

    base_js = metrics["base_semantic_clustering"]
    base_ham = metrics["base_hamming_clustering"]
    np.save(run_dir / "egron_linkage_tree.npy", base_js["linkage_matrix"])
    np.save(run_dir / "hamming_linkage_tree.npy", base_ham["linkage_matrix"])

    k_arr = np.asarray(metrics["k_values"], dtype=np.float64)
    mi_sem = metrics["I_semantic"]
    # Compute the elbow on the curve up to `elbow_max_k` (defaults to |S|)
    elbow_upper = float(elbow_max_k) if elbow_max_k is not None else float(n_stimuli)
    elbow_mask = k_arr <= elbow_upper
    k_elbow_arr = k_arr[elbow_mask] if np.sum(elbow_mask) >= 3 else k_arr
    mi_elbow_arr = mi_sem[elbow_mask] if np.sum(elbow_mask) >= 3 else mi_sem
    k_norm = (k_elbow_arr - k_elbow_arr[0]) / max(k_elbow_arr[-1] - k_elbow_arr[0], 1e-12)
    mi_norm = (mi_elbow_arr - mi_elbow_arr[0]) / max(mi_elbow_arr[-1] - mi_elbow_arr[0], 1e-12)
    elbow_idx = int(np.argmax(mi_norm - k_norm))

    return {
        "base_js": base_js,
        "base_ham": base_ham,
        "unique_patterns": metrics["unique_patterns"],
        "k_values": metrics["k_values"],
        "mi_semantic": mi_sem,
        "mi_hamming": metrics["I_hamming"],
        "mi_raw": metrics["I_raw"],
        "elbow_k": int(k_elbow_arr[elbow_idx]),
        "elbow_mi": float(mi_elbow_arr[elbow_idx]),
    }


def run_condition_mi_validation(
    egron,
    test_data,
    n_bins,
    n_conds,
    run_dir=None,
    base_js=None,
    base_ham=None,
    k_values=None,
    label=None,
    title_suffix="",
    save_dir=None,
    show=True,
):
    """
    Compute condition-level mutual information I(cond(s); r) and retained
    cluster mutual information I(cond(s); C_k(r)) for Semantic (D_JS) and
    Hamming clusters, alongside full stimulus MI I(s; r) and the within-condition
    temporal/phase information gap I(t; r | cond) = I(s; r) - I(cond; r).

    Reuses precomputed linkage trees from `base_js`/`base_ham` or saved
    `egron_linkage_tree.npy` / `hamming_linkage_tree.npy` in `run_dir` when
    available, and generates two plots when `save_dir` is provided (or `show=True`):
      1. `condition_mutual_information_curve.png`: Retained I(cond(s); C_k(r)) / I(cond(s); r) vs. k.
      2. `raw_mi_condition_vs_stimulus.png`: Raw I(cond(s); r) vs. I(s; r) decomposition.
    """
    from scipy.cluster.hierarchy import fcluster

    n_stimuli, n_test_repeats, n_neurons = test_data.shape
    if n_stimuli != n_conds * n_bins:
        raise ValueError(
            f"Expected n_stimuli == n_conds * n_bins ({n_conds} * {n_bins}), got {n_stimuli}"
        )

    r_test_flat = torch.as_tensor(
        test_data.reshape(-1, n_neurons), dtype=torch.float32, device=egron.device
    )
    unique_r, _, counts = torch.unique(
        r_test_flat, dim=0, return_inverse=True, return_counts=True
    )
    U = int(unique_r.shape[0])
    counts_np = counts.detach().cpu().numpy().astype(np.float64)
    total_trials = float(counts_np.sum())
    weights_np = counts_np / total_trials

    # Posterior P(s | r) and marginalized condition posterior P(cond | r) = sum_t P(s=(cond, t) | r)
    with torch.no_grad():
        P_s_t = egron.compute_posterior_s_given_r(unique_r)
    P_s_np = P_s_t.detach().cpu().numpy().astype(np.float64)
    P_c_np = P_s_np.reshape(U, n_conds, n_bins).sum(axis=2)

    # Prior entropies (exact for balanced test repeats)
    H_stim = float(np.log2(n_stimuli))
    H_cond = float(np.log2(n_conds))

    eps = 1e-12
    H_s_given_r = -np.sum(P_s_np * np.log2(P_s_np + eps), axis=1)
    H_c_given_r = -np.sum(P_c_np * np.log2(P_c_np + eps), axis=1)

    I_stim_raw = max(0.0, H_stim - float(np.sum(weights_np * H_s_given_r)))
    I_cond_raw = max(0.0, H_cond - float(np.sum(weights_np * H_c_given_r)))
    I_time_given_cond_raw = max(0.0, I_stim_raw - I_cond_raw)

    # Default k grid matches `run_egron_clustering_validation`
    if k_values is None:
        max_k_target = max(int(round(1.5 * n_stimuli)), n_stimuli + 25)
        max_k = min(max_k_target, U)
        k_grid = np.unique(
            np.concatenate([
                np.arange(2, min(20, max_k) + 1),
                np.geomspace(min(20, max_k), max_k, num=25).round().astype(int),
            ])
        )
        valid_k = [int(k) for k in k_grid if 1 <= k <= max_k]
    else:
        valid_k = sorted({min(int(k), U) for k in k_values if int(k) >= 1})

    # Resolve or build Semantic (D_JS) and Hamming linkage trees
    Z_js = None
    if base_js is not None and "linkage_matrix" in base_js:
        Z_js = np.asarray(base_js["linkage_matrix"], dtype=np.float64)
    elif run_dir is not None and (Path(run_dir) / "egron_linkage_tree.npy").exists():
        cand = np.load(Path(run_dir) / "egron_linkage_tree.npy")
        if cand.shape[0] + 1 == U:
            Z_js = cand
    if Z_js is None:
        with torch.no_grad():
            D_js = egron.jensen_shannon_distance_matrix(P_s_t)
        Z_js = egron.cluster_responses(
            distance_matrix=D_js, n_clusters=valid_k[-1], linkage_method="average"
        )["linkage_matrix"]
        del D_js

    Z_ham = None
    if base_ham is not None and "linkage_matrix" in base_ham:
        Z_ham = np.asarray(base_ham["linkage_matrix"], dtype=np.float64)
    elif run_dir is not None and (Path(run_dir) / "hamming_linkage_tree.npy").exists():
        cand = np.load(Path(run_dir) / "hamming_linkage_tree.npy")
        if cand.shape[0] + 1 == U:
            Z_ham = cand
    if Z_ham is None:
        with torch.no_grad():
            D_ham = egron.compute_hamming_distance_matrix(unique_r)
        Z_ham = egron.cluster_responses(
            distance_matrix=D_ham, n_clusters=valid_k[-1], linkage_method="average"
        )["linkage_matrix"]
        del D_ham

    weighted_P_c = P_c_np * counts_np[:, None]
    weighted_P_s = P_s_np * counts_np[:, None]

    def _cluster_mi(Z_mat, k_val, weighted_P, H_prior):
        c_labels = fcluster(Z_mat, t=k_val, criterion="maxclust") - 1
        k_actual = int(c_labels.max()) + 1
        c_mass = np.bincount(c_labels, weights=counts_np, minlength=k_actual)
        sum_P = np.zeros((k_actual, weighted_P.shape[1]), dtype=np.float64)
        np.add.at(sum_P, c_labels, weighted_P)
        valid_c = c_mass > 0
        P_cl = sum_P[valid_c] / c_mass[valid_c, None]
        H_cl = -np.sum(P_cl * np.log2(P_cl + eps), axis=1)
        mean_H = float(np.sum((c_mass[valid_c] / total_trials) * H_cl))
        return max(0.0, H_prior - mean_H)

    mi_cond_sem = np.array(
        [_cluster_mi(Z_js, k, weighted_P_c, H_cond) for k in valid_k], dtype=np.float64
    )
    mi_cond_ham = np.array(
        [_cluster_mi(Z_ham, k, weighted_P_c, H_cond) for k in valid_k], dtype=np.float64
    )
    mi_stim_sem = np.array(
        [_cluster_mi(Z_js, k, weighted_P_s, H_stim) for k in valid_k], dtype=np.float64
    )
    mi_stim_ham = np.array(
        [_cluster_mi(Z_ham, k, weighted_P_s, H_stim) for k in valid_k], dtype=np.float64
    )

    # Elbow on the condition MI curve up to k = |S|
    k_arr = np.asarray(valid_k, dtype=np.float64)
    elbow_mask = k_arr <= n_stimuli
    k_el = k_arr[elbow_mask] if np.sum(elbow_mask) >= 2 else k_arr
    m_el = mi_cond_sem[elbow_mask] if np.sum(elbow_mask) >= 2 else mi_cond_sem
    k_norm = (k_el - k_el[0]) / max(k_el[-1] - k_el[0], 1e-12)
    m_norm = (m_el - m_el[0]) / max(m_el[-1] - m_el[0], 1e-12)
    el_idx = int(np.argmax(m_norm - k_norm))
    elbow_cond_k = int(k_el[el_idx])
    elbow_cond_mi = float(m_el[el_idx])

    curve_path = Path(save_dir) / "condition_mutual_information_curve.png" if save_dir is not None else None
    raw_cmp_path = Path(save_dir) / "raw_mi_condition_vs_stimulus.png" if save_dir is not None else None

    if curve_path is not None or show:
        curve_title = (
            f"Retained Condition Mutual Information — {title_suffix}"
            if title_suffix
            else "Retained Condition Mutual Information"
        )
        plot_condition_mutual_information_curve(
            k_values=valid_k,
            mi_cond_semantic=mi_cond_sem,
            mi_cond_raw=I_cond_raw,
            mi_cond_hamming=mi_cond_ham,
            H_cond=H_cond,
            normalize=True,
            title=curve_title,
            save_path=curve_path,
            show=show,
        )

    if raw_cmp_path is not None or show:
        entry_label = label if label is not None else (title_suffix or egron.model_type.upper())
        raw_title = (
            f"Raw Mutual Information: Condition vs. Full Stimulus — {title_suffix}"
            if title_suffix
            else "Raw Mutual Information: Condition vs. Full Stimulus"
        )
        plot_raw_mi_condition_vs_stimulus(
            entries=[{
                "label": entry_label,
                "I_cond_raw": I_cond_raw,
                "I_stim_raw": I_stim_raw,
                "H_cond": H_cond,
                "H_stim": H_stim,
            }],
            title=raw_title,
            save_path=raw_cmp_path,
            show=show,
        )

    return {
        "k_values": valid_k,
        "H_cond": H_cond,
        "H_stim": H_stim,
        "I_cond_raw": I_cond_raw,
        "I_stim_raw": I_stim_raw,
        "I_time_given_cond_raw": I_time_given_cond_raw,
        "mi_cond_semantic": mi_cond_sem,
        "mi_cond_hamming": mi_cond_ham,
        "frac_cond_semantic": mi_cond_sem / I_cond_raw if I_cond_raw > 0 else np.zeros_like(mi_cond_sem),
        "frac_cond_hamming": mi_cond_ham / I_cond_raw if I_cond_raw > 0 else np.zeros_like(mi_cond_ham),
        "mi_stim_semantic": mi_stim_sem,
        "mi_stim_hamming": mi_stim_ham,
        "elbow_cond_k": elbow_cond_k,
        "elbow_cond_mi": elbow_cond_mi,
        "unique_count": U,
    }


def validate_gratings_condition_mi(
    n_neurons=140,
    bin_size=20,
    recording_site="VISp",
    egron_submodels="rp",
    session_id=779839471,
    condition_ids=(1, 3, 5, 7),
    trial_duration_sec=1.0,
    seed=42,
    show=True,
):
    """
    Standalone validation entry point for already-trained Allen drifting gratings
    models: loads the saved Egron checkpoint and linkage trees, reconstructs the
    exact held-out test split, computes I(cond(s); r) and I(cond(s); C_k(r)) vs.
    I(s; r), and saves both plots in the run's `plots/` directory.
    """
    bin_tag, bin_sec = _validate_experiment_args(recording_site, egron_submodels, bin_size)
    data_by_stim, _, unique_conds, n_bins = _load_or_preprocess_gratings(
        session_id=session_id,
        recording_site=recording_site,
        n_neurons=n_neurons,
        bin_tag=bin_tag,
        bin_sec=bin_sec,
        selected_condition_ids=condition_ids,
        trial_duration_sec=trial_duration_sec,
    )
    _, n_repeats, actual_n_neurons = data_by_stim.shape
    n_conds = len(unique_conds)

    dur_tag = f"{trial_duration_sec:g}s" if trial_duration_sec is not None else "full"
    run_name = (
        f"gratings_s{session_id}_{recording_site}_N{actual_n_neurons}"
        f"_{bin_tag}_C{n_conds}_{dur_tag}_{egron_submodels}"
    )
    run_dir = ALLEN_RUNS_DIR / run_name
    ckpt_dir = run_dir / "checkpoints"
    plots_dir = run_dir / "plots"

    ckpts = sorted(ckpt_dir.glob("egron_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No trained Egron checkpoint found in {ckpt_dir}")
    ckpt_path = ckpts[0]
    egron = Egron.load_model(str(ckpt_path))

    rng = np.random.default_rng(seed)
    repeat_perm = rng.permutation(n_repeats)
    n_train = int(round(0.8 * n_repeats))
    test_data = data_by_stim[:, np.sort(repeat_perm[n_train:]), :]

    title_suffix = f"{recording_site} ({egron_submodels.upper()}, N={actual_n_neurons})"
    res = run_condition_mi_validation(
        egron=egron,
        test_data=test_data,
        n_bins=n_bins,
        n_conds=n_conds,
        run_dir=run_dir,
        label=f"{recording_site} N={actual_n_neurons}\n{egron_submodels.upper()}",
        title_suffix=title_suffix,
        save_dir=plots_dir,
        show=show,
    )
    print(
        f"[{title_suffix}] "
        f"I(cond; r) = {res['I_cond_raw']:.3f} / {res['H_cond']:.2f} bits "
        f"({100.0 * res['I_cond_raw'] / res['H_cond']:.1f}%) | "
        f"I(s; r) = {res['I_stim_raw']:.3f} / {res['H_stim']:.2f} bits | "
        f"I(t; r | cond) = {res['I_time_given_cond_raw']:.3f} bits "
        f"({100.0 * res['I_time_given_cond_raw'] / max(res['I_stim_raw'], 1e-12):.1f}% of I(s; r)) | "
        f"Cond Elbow K={res['elbow_cond_k']} ({100.0 * res['elbow_cond_mi'] / max(res['I_cond_raw'], 1e-12):.1f}% retained)"
    )
    res["run_dir"] = run_dir
    res["checkpoint_path"] = ckpt_path
    return res


def evaluate_cluster_condition_decoder(
    egron,
    test_data,
    n_bins,
    cond_labels,
    base_js,
    n_clusters,
    base_ham=None,
    save_path=None,
    title=None,
    show=True,
):
    """
    Decode each test response's grating condition from its semantic cluster C_k(r)
    (using only the trained Egron model's P(s | r), zero leakage of test labels),
    and compare against the unclustered Egron Bayes decoder (and Hamming clusters
    when `base_ham` is provided). Plots an accuracy comparison bar chart and
    row-normalized confusion matrix(es).
    """
    n_stimuli, n_test_repeats, n_neurons = test_data.shape
    n_conds = len(cond_labels)
    r_flat = test_data.reshape(-1, n_neurons)
    r_tensor = torch.as_tensor(r_flat, dtype=torch.float32, device=egron.device)
    true_conds = np.repeat(np.arange(n_conds), n_bins * n_test_repeats)

    unique_r, inv_idx, counts = torch.unique(
        r_tensor, dim=0, return_inverse=True, return_counts=True
    )
    inv_np = inv_idx.detach().cpu().numpy()
    counts_np = counts.detach().cpu().numpy().astype(np.float64)
    k_cut = min(int(n_clusters), int(unique_r.shape[0]))

    # Compute P(c | r) = sum_{t in c} P(s=(c, t) | r) from trained Egron model
    with torch.no_grad():
        P_s_unique = egron.compute_posterior_s_given_r(unique_r).detach().cpu().numpy().astype(np.float64)
    P_c_unique = P_s_unique.reshape(unique_r.shape[0], n_conds, n_bins).sum(axis=2)  # (U, n_conds)

    # Unclustered Egron Bayes decoder (ceiling)
    pred_full = np.argmax(P_c_unique, axis=1)[inv_np]
    acc_full = float(np.mean(pred_full == true_conds))

    def _decode_from_tree(base_res):
        cut = egron.cluster_responses(
            distance_matrix=base_res["distance_matrix"],
            n_clusters=k_cut,
            linkage_method="average",
            linkage_matrix=base_res["linkage_matrix"],
        )
        labels_u = cut["labels"]
        k_actual = int(labels_u.max()) + 1
        sum_P_c = np.zeros((k_actual, n_conds), dtype=np.float64)
        np.add.at(sum_P_c, labels_u, P_c_unique * counts_np[:, None])
        pred_cluster_c = np.argmax(sum_P_c, axis=1)
        preds = pred_cluster_c[labels_u[inv_np]]
        acc = float(np.mean(preds == true_conds))

        cm = np.zeros((n_conds, n_conds), dtype=np.int64)
        np.add.at(cm, (true_conds, preds), 1)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        return acc, cm, cm_norm, preds

    acc_sem, cm_sem, cm_sem_norm, pred_sem = _decode_from_tree(base_js)
    has_ham = base_ham is not None
    if has_ham:
        acc_ham, cm_ham, cm_ham_norm, pred_ham = _decode_from_tree(base_ham)
    else:
        acc_ham, cm_ham, cm_ham_norm, pred_ham = None, None, None, None

    chance_acc = 1.0 / n_conds
    n_panels = 3 if has_ham else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.8 * n_panels, 4.9))
    if n_panels == 1:
        axes = [axes]

    # Panel 1: Accuracy bar chart
    ax_bar = axes[0]
    bar_labels = ["Chance"]
    bar_vals = [chance_acc * 100.0]
    bar_colors = ["lightgray"]
    if has_ham:
        bar_labels.append(f"Hamming\n(K={k_cut})")
        bar_vals.append(acc_ham * 100.0)
        bar_colors.append("teal")
    bar_labels.extend([f"Semantic D_JS\n(K={k_cut})", "Full Egron\n(unclustered)"])
    bar_vals.extend([acc_sem * 100.0, acc_full * 100.0])
    bar_colors.extend(["purple", "steelblue"])

    bars = ax_bar.bar(np.arange(len(bar_labels)), bar_vals, color=bar_colors, edgecolor="black", linewidth=0.6)
    ax_bar.axhline(chance_acc * 100.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    for b, val in zip(bars, bar_vals):
        ax_bar.text(
            b.get_x() + b.get_width() / 2.0,
            val + 1.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax_bar.set_xticks(np.arange(len(bar_labels)))
    ax_bar.set_xticklabels(bar_labels, fontsize=9)
    ax_bar.set_ylim(0.0, 108.0)
    ax_bar.set_ylabel("Decoding accuracy (%)")
    ax_bar.set_title("Condition Decoding Accuracy")
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.35)

    def _draw_cm(ax, cm_raw, cm_n, panel_title, cmap_name):
        im = ax.imshow(cm_n, cmap=cmap_name, vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(n_conds))
        ax.set_yticks(np.arange(n_conds))
        ax.set_xticklabels(cond_labels, fontsize=8.5, rotation=20, ha="right")
        ax.set_yticklabels(cond_labels, fontsize=8.5)
        ax.set_xlabel("Predicted condition")
        ax.set_ylabel("True condition")
        ax.set_title(panel_title)
        for i in range(n_conds):
            for j in range(n_conds):
                txt_color = "white" if cm_n[i, j] > 0.55 else "black"
                ax.text(
                    j, i,
                    f"{100.0 * cm_n[i, j]:.1f}%\n({int(cm_raw[i, j])})",
                    ha="center", va="center", color=txt_color, fontsize=8.5,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row fraction")

    _draw_cm(axes[1], cm_sem, cm_sem_norm, f"Semantic D_JS (K={k_cut}, {100.0 * acc_sem:.1f}%)", "Purples")
    if has_ham:
        _draw_cm(axes[2], cm_ham, cm_ham_norm, f"Hamming (K={k_cut}, {100.0 * acc_ham:.1f}%)", "BuGn")

    if title is not None:
        fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    if save_path is not None:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    summary = (
        f"Condition Decoder (K={k_cut}): "
        f"Full Egron={100.0 * acc_full:.1f}% | Semantic D_JS={100.0 * acc_sem:.1f}%"
    )
    if has_ham:
        summary += f" | Hamming={100.0 * acc_ham:.1f}%"
    summary += f" (chance={100.0 * chance_acc:.1f}%)"
    print(summary)

    return {
        "accuracy_full": acc_full,
        "accuracy_semantic": acc_sem,
        "accuracy_hamming": acc_ham,
        "confusion_matrix_semantic": cm_sem,
        "confusion_matrix_semantic_norm": cm_sem_norm,
        "confusion_matrix_hamming": cm_ham,
        "confusion_matrix_hamming_norm": cm_ham_norm,
        "pred_full": pred_full,
        "pred_semantic": pred_sem,
        "pred_hamming": pred_ham,
    }


def run_allen_gratings(
    n_neurons=20,
    bin_size=20,
    recording_site="VISp",
    egron_submodels="rp",
    session_id=779839471,
    condition_ids=(1, 3, 5, 7),
    trial_duration_sec=1.0,
    n_projections=500,
    indegree=7.0,
    theta=None,
    lr=0.05,
    max_iter=1000,
    seed=42,
    load_if_exists=True,
):
    """
    Run the Allen Brain Observatory experiment on the drifting gratings stimulus.

    The drifting gratings stimulus consists of 8 grating conditions
    (4 orientations: 0, 45, 90, 135 deg x 2 contrasts: 0.1 and 0.8; fixed
    temporal frequency 2.0 Hz and spatial frequency 0.04 cpd; 2.0 s duration
    with 1.0 s gray inter-trial interval), repeated 75 times each in a
    randomized interleaved order (600 trials total).
    Low-contrast conditions are (0, 2, 4, 6); high-contrast conditions are (1, 3, 5, 7).

    Each time-bin within each selected grating condition is treated as a distinct
    stimulus s (|S| = n_selected_conditions * n_bins_per_trial) with 75 repeats.

    Args:
        n_neurons (int): Number of neurons to use. Uses or creates a cached
            fullscreen RF-covered subset of the `n_neurons` most reliable units;
            uses all available units if `n_neurons` exceeds the dataset size.
        bin_size (float): Time-bin width in milliseconds. Must be 33.3 or 20.
        recording_site (str): Brain area to analyze ('VISp' or 'LGd').
        egron_submodels (str): Encoding submodel type for Egron ('rp' or 'pairwise').
        session_id (int): Allen ecephys session ID (e.g., 779839471 or 794812542).
        condition_ids (tuple/list or None): Which grating condition IDs (0..7) to include.
            Defaults to (1, 3, 5, 7) (high contrast 0.8 only). Pass None for all 8.
        trial_duration_sec (float or None): Duration from trial onset in seconds to keep
            per grating trial. Defaults to 1.0 (first second). Pass None for the full 2.0 s.
        n_projections (int): Number of random projections M (used when egron_submodels='rp').
        indegree (float): Mean in-degree of the RP projection matrix A.
        theta (float or None): Activation threshold for RP projections (None uses default).
        lr (float): Learning rate for Egron training.
        max_iter (int): Maximum training iterations per stimulus.
        seed (int): Random seed for the 80/20 repeat split.
        load_if_exists (bool): If True and a matching trained checkpoint already exists
            in the run folder, load it instead of retraining.

    Returns:
        dict: Trained Egron model, saved output paths, linkage trees, and MI metrics.
    """
    bin_tag, bin_sec = _validate_experiment_args(recording_site, egron_submodels, bin_size)

    # load the data
    # if there isn't already a preprocessed version of the data for the bin size,
    # preprocess the data and save it to disk. we use the binary count - either a neuron
    # fired or not in the bin.
    data_by_stim, selected_unit_ids, unique_conds, n_bins = _load_or_preprocess_gratings(
        session_id=session_id,
        recording_site=recording_site,
        n_neurons=n_neurons,
        bin_tag=bin_tag,
        bin_sec=bin_sec,
        selected_condition_ids=condition_ids,
        trial_duration_sec=trial_duration_sec,
    )
    n_stimuli, n_repeats, actual_n_neurons = data_by_stim.shape
    n_conds = len(unique_conds)

    dur_tag = f"{trial_duration_sec:g}s" if trial_duration_sec is not None else "full"
    run_name = (
        f"gratings_s{session_id}_{recording_site}_N{actual_n_neurons}"
        f"_{bin_tag}_C{n_conds}_{dur_tag}_{egron_submodels}"
    )
    run_dir = ALLEN_RUNS_DIR / run_name
    plots_dir = run_dir / "plots"
    ckpt_dir = run_dir / "checkpoints"
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # split to train and test sets [80/20]
    rng = np.random.default_rng(seed)
    repeat_perm = rng.permutation(n_repeats)
    n_train = int(round(0.8 * n_repeats))
    train_data = data_by_stim[:, np.sort(repeat_perm[:n_train]), :]
    test_data = data_by_stim[:, np.sort(repeat_perm[n_train:]), :]

    # analyze the data and save it and plot it
    # 1. a heat-map matrix of the neural activity 
    # for each neuron over the movie time-bins/frames (they are repeated)
    session_dir = ALLEN_EGRON_DIR / f"session_{session_id}"
    dg_legend = pd.read_csv(session_dir / "gratings_stimulus_legend.csv")
    cond_meta = dg_legend.drop_duplicates("condition_id").set_index("condition_id")
    cond_labels = [
        f"c{int(c)} ({int(round(float(cond_meta.loc[int(c), 'orientation'])))}°)"
        for c in unique_conds
    ]
    cond_frame_paths = [
        ALLEN_EGRON_DIR / "rf_frames" / f"gratings_cond_{int(c)}.png"
        for c in unique_conds
    ]
    activity_heatmap = plot_neural_activity_heatmap(
        data_by_stim=data_by_stim,
        save_path=plots_dir / "neural_activity_heatmap.png",
        title=f"Mean Neural Activity Across Repeats ({recording_site}, N={actual_n_neurons})",
        xlabel=f"Stimulus time-bins ({n_conds} conditions x {n_bins} bins @ {bin_tag})",
        section_boundaries=[c_i * n_bins for c_i in range(1, n_conds)],
        section_centers=[(c_i + 0.5) * n_bins for c_i in range(n_conds)],
        section_labels=cond_labels,
        section_frames=cond_frame_paths,
    )
    np.save(run_dir / "neural_activity_heatmap.npy", activity_heatmap)

    # 2. a heat-map over a frame showing the receptive fields of the neurons in the recording site (VISp or LGd)
    rf_density = plot_receptive_fields_heatmap(
        session_id=session_id,
        recording_site=recording_site,
        selected_unit_ids=selected_unit_ids,
        save_path=plots_dir / "receptive_fields_heatmap.png",
        title=f"Receptive Field Coverage over Grating Frame ({recording_site}, N={actual_n_neurons})",
        bg_frame_path=ALLEN_EGRON_DIR / "rf_frames" / "gratings_bg_frame.npy",
        bg_frame_index=None,
    )
    np.save(run_dir / "rf_heatmap.npy", rf_density)

    # 3. a plot of average spiking of neurons across entire movie [i.e. one number for each neuron]
    mean_spiking = plot_average_spiking_per_neuron(
        data_by_stim=data_by_stim,
        bin_tag=bin_tag,
        save_path=plots_dir / "average_spiking_per_neuron.png",
        title=f"Average Spiking Across Gratings Movie ({recording_site}, N={actual_n_neurons})",
    )
    np.save(run_dir / "mean_spiking_per_neuron.npy", mean_spiking)

    # TODO i need to think of something else to plot about the data before Egron

    # build an Egron model with the data and train it and save it as usual.
    # define its parameters and use either exact or approximate inference depending on number of neurons used.
    stimuli_ids = np.arange(n_stimuli, dtype=np.int64)
    egron = Egron(
        n_neurons=actual_n_neurons,
        n_stimuli=n_stimuli,
        model_type=egron_submodels,
        n_projections=n_projections if egron_submodels == "rp" else None,
        indegree=indegree,
        theta=theta,
        stimuli=stimuli_ids,
    )
    train_tensor = torch.as_tensor(train_data, dtype=torch.float32)
    expected_ckpt = ckpt_dir / egron._default_checkpoint_filename()

    if load_if_exists and expected_ckpt.exists():
        print(f"Loading existing Egron checkpoint: {expected_ckpt}")
        egron = Egron.load_model(str(expected_ckpt))
        train_history = {"loaded_from": str(expected_ckpt)}
    elif egron_submodels == "independent":
        train_history = egron.train_independent(
            train_tensor,
            laplace_alpha=0.5,
            stimuli=stimuli_ids,
            save_dir=str(ckpt_dir),
            verbose=True,
        )
    elif actual_n_neurons <= 20:
        train_history = egron.train_exact_z(
            train_tensor,
            lr=lr,
            max_iter=max_iter,
            stimuli=stimuli_ids,
            save_dir=str(ckpt_dir),
            verbose=True,
        )
    else:
        train_history = egron.train_gibbs(
            train_tensor,
            lr=lr,
            max_iter=max_iter,
            compute_ais_after=True,
            stimuli=stimuli_ids,
            save_dir=str(ckpt_dir),
            verbose=True,
        )

    # validating the egron model:
    # First, run the clustering algorithm on the data using the egron, and save the linkage tree so we can reach up to |S|
    # Then, run the clustering algorithm on the hamming distance matrix of the data.
    # plot the validations:
    # 1. plot the mutual information curve for the egron model and the hamming distance matrix
    val_results = run_egron_clustering_validation(
        egron=egron,
        test_data=test_data,
        stimuli_ids=stimuli_ids,
        run_dir=run_dir,
        save_path=plots_dir / "mutual_information_curve.png",
        title=f"Retained Mutual Information — {recording_site} ({egron_submodels.upper()}, N={actual_n_neurons})",
    )
    # TODO

    # 2. print the "elbow" point of the mutual information curve for the egron model
    # the elbow point is the number of clusters k where the retained mutual information I(s; C_k) is maximized relative to the number of clusters k.
    elbow_k = val_results["elbow_k"]
    elbow_mi = val_results["elbow_mi"]
    mi_raw = val_results["mi_raw"]
    elbow_frac = (elbow_mi / mi_raw) if mi_raw > 0 else 0.0
    print(
        f"Elbow point (Egron {egron_submodels.upper()}): "
        f"k={elbow_k} | I(s; C_k)={elbow_mi:.4f} bits ({100.0 * elbow_frac:.1f}% of raw MI)"
    )

    # 3. plot the similarity matrices for the egron model and the hamming distance matrix
    # and the matrix of the D_js when spikes are ordered by spike count.
    # use the number of clusters k at the elbow point
    plot_similarity_matrices_three_panel(
        egron=egron,
        base_js=val_results["base_js"],
        base_ham=val_results["base_ham"],
        r_patterns=val_results["unique_patterns"],
        n_clusters=elbow_k,
        save_path=plots_dir / f"similarity_matrices_K{elbow_k}.png",
        title=(
            f"Similarity Matrices — {recording_site} "
            f"({egron_submodels.upper()}, N={actual_n_neurons}, K={elbow_k})"
        ),
        show=True,
    )

    # 4. specific for graitings:
    # plot the similarity matrix for the egron, 
    # but order the spikes by the grating condition and the time-bin within the condition.
    plot_gratings_condition_ordered_similarity(
        egron=egron,
        test_data=test_data,
        n_bins=n_bins,
        cond_labels=cond_labels,
        save_path=plots_dir / "gratings_condition_ordered_similarity.png",
        title=(
            f"Egron $D_{{JS}}$ by Grating Condition & Time-Bin — "
            f"{recording_site} ({egron_submodels.upper()}, N={actual_n_neurons})"
        ),
        show=True,
    )

    # 5. specifically for gratings
    # plot a histogram bar chart for conditions.
    plot_cluster_condition_distribution(
        egron=egron,
        base_js=val_results["base_js"],
        test_data=test_data,
        n_bins=n_bins,
        cond_labels=cond_labels,
        n_clusters=elbow_k,
        save_path=plots_dir / f"cluster_condition_distribution_K{elbow_k}.png",
        title=(
            f"Grating Condition Distribution per Semantic Cluster — "
            f"{recording_site} ({egron_submodels.upper()}, N={actual_n_neurons}, K={elbow_k})"
        ),
        show=True,
    )

    # 6. decode grating condition from semantic clusters (vs full Egron)
    decoder_results = evaluate_cluster_condition_decoder(
        egron=egron,
        test_data=test_data,
        n_bins=n_bins,
        cond_labels=cond_labels,
        base_js=val_results["base_js"],
        base_ham=None,
        n_clusters=elbow_k,
        save_path=plots_dir / f"cluster_condition_decoder_K{elbow_k}.png",
        title=(
            f"Grating Condition Decoder — "
            f"{recording_site} ({egron_submodels.upper()}, N={actual_n_neurons}, K={elbow_k})"
        ),
        show=True,
    )

    # 7. condition-level retained MI I(cond(s); C_k(r)) & raw I(cond; r) vs I(s; r)
    cond_mi_results = run_condition_mi_validation(
        egron=egron,
        test_data=test_data,
        n_bins=n_bins,
        n_conds=n_conds,
        run_dir=run_dir,
        base_js=val_results["base_js"],
        base_ham=val_results["base_ham"],
        k_values=val_results["k_values"],
        label=f"{recording_site} N={actual_n_neurons}\n{egron_submodels.upper()}",
        title_suffix=f"{recording_site} ({egron_submodels.upper()}, N={actual_n_neurons})",
        save_dir=plots_dir,
        show=True,
    )

    return {
        "egron": egron,
        "train_history": train_history,
        "run_dir": run_dir,
        "decoder_results": decoder_results,
        "cond_mi_results": cond_mi_results,
        **val_results,
    }


def run_allen_gratings_by_condition(
    n_neurons=140,
    bin_size=20,
    recording_site="VISp",
    egron_submodels="rp",
    session_id=779839471,
    condition_ids=(1, 3, 5, 7),
    trial_duration_sec=1.0,
    n_projections=500,
    indegree=7.0,
    theta=None,
    lr=0.05,
    max_iter=1000,
    seed=42,
    load_if_exists=True,
    show=True,
):
    """
    Condition-level Allen drifting gratings Egron experiment (Tomer's idea):
    Instead of treating each `(condition, time-bin)` as a separate stimulus
    (`|S| = 4 * 50 = 200` submodels with 60 training repeats each), each grating
    condition is treated as a single stimulus (`|S| = 4` submodels), pooling all
    time-bins within each condition (`60 trials * 50 bins = 3,000` training
    samples per submodel).

    The 80/20 train/test split is still performed strictly at the trial (repeat)
    level so there is zero temporal leakage between train and test. Then runs
    the full Egron validation suite:
      1. Retained MI curve I(cond; C_k(r)) / I(cond; r) vs. Hamming
      2. Elbow point & 3-panel similarity matrices (Rate, Semantic D_JS, Hamming)
      3. Condition & time-ordered D_JS similarity matrix (across trials and bins)
      4. Cluster condition purity bar chart
      5. Grating condition decoder (Chance vs. Hamming vs. Semantic D_JS vs. Full Egron)
         at both `K = elbow_k` and `K = n_conds` (when different).
    """
    bin_tag, bin_sec = _validate_experiment_args(recording_site, egron_submodels, bin_size)

    data_by_stim, selected_unit_ids, unique_conds, n_bins = _load_or_preprocess_gratings(
        session_id=session_id,
        recording_site=recording_site,
        n_neurons=n_neurons,
        bin_tag=bin_tag,
        bin_sec=bin_sec,
        selected_condition_ids=condition_ids,
        trial_duration_sec=trial_duration_sec,
    )
    _, n_repeats, actual_n_neurons = data_by_stim.shape
    n_conds = len(unique_conds)

    dur_tag = f"{trial_duration_sec:g}s" if trial_duration_sec is not None else "full"
    m_tag = f"_M{int(n_projections)}" if (egron_submodels == "rp" and int(n_projections) != 500) else ""
    run_name = (
        f"gratings_cond_s{session_id}_{recording_site}_N{actual_n_neurons}"
        f"_{bin_tag}_C{n_conds}_{dur_tag}_{egron_submodels}{m_tag}"
    )
    run_dir = ALLEN_RUNS_DIR / run_name
    plots_dir = run_dir / "plots"
    ckpt_dir = run_dir / "checkpoints"
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Split strictly at the trial/repeat level (80/20) to match `run_allen_gratings`
    rng = np.random.default_rng(seed)
    repeat_perm = rng.permutation(n_repeats)
    n_train = int(round(0.8 * n_repeats))
    train_idx = np.sort(repeat_perm[:n_train])
    test_idx = np.sort(repeat_perm[n_train:])

    # Keep bin-resolved test view (n_conds * n_bins, n_test_trials, N) for time-ordered plot
    test_data_by_bin = data_by_stim[:, test_idx, :]

    # Pool all time-bins within each condition -> (n_conds, n_bins * n_trials, N)
    by_cond_bin = data_by_stim.reshape(n_conds, n_bins, n_repeats, actual_n_neurons)
    train_data = by_cond_bin[:, :, train_idx, :].reshape(
        n_conds, n_bins * len(train_idx), actual_n_neurons
    )
    test_data = by_cond_bin[:, :, test_idx, :].reshape(
        n_conds, n_bins * len(test_idx), actual_n_neurons
    )

    print(
        f"=== Condition-Level Gratings Egron ({recording_site}, N={actual_n_neurons}, "
        f"{egron_submodels.upper()}, |S|={n_conds} conditions) ===\n"
        f"    Train: {train_data.shape} ({train_data.shape[1]} samples/cond) | "
        f"Test: {test_data.shape} ({test_data.shape[1]} samples/cond)"
    )

    session_dir = ALLEN_EGRON_DIR / f"session_{session_id}"
    dg_legend = pd.read_csv(session_dir / "gratings_stimulus_legend.csv")
    cond_meta = dg_legend.drop_duplicates("condition_id").set_index("condition_id")
    cond_labels = [
        f"c{int(c)} ({int(round(float(cond_meta.loc[int(c), 'orientation'])))}°)"
        for c in unique_conds
    ]
    cond_frame_paths = [
        ALLEN_EGRON_DIR / "rf_frames" / f"gratings_cond_{int(c)}.png"
        for c in unique_conds
    ]

    # Data overview plots
    activity_heatmap = plot_neural_activity_heatmap(
        data_by_stim=data_by_stim,
        save_path=plots_dir / "neural_activity_heatmap.png",
        title=f"Mean Neural Activity Across Repeats ({recording_site}, N={actual_n_neurons})",
        xlabel=f"Stimulus time-bins ({n_conds} conditions x {n_bins} bins @ {bin_tag})",
        section_boundaries=[c_i * n_bins for c_i in range(1, n_conds)],
        section_centers=[(c_i + 0.5) * n_bins for c_i in range(n_conds)],
        section_labels=cond_labels,
        section_frames=cond_frame_paths,
        show=show,
    )
    np.save(run_dir / "neural_activity_heatmap.npy", activity_heatmap)

    rf_density = plot_receptive_fields_heatmap(
        session_id=session_id,
        recording_site=recording_site,
        selected_unit_ids=selected_unit_ids,
        save_path=plots_dir / "receptive_fields_heatmap.png",
        title=f"Receptive Field Coverage over Grating Frame ({recording_site}, N={actual_n_neurons})",
        bg_frame_path=ALLEN_EGRON_DIR / "rf_frames" / "gratings_bg_frame.npy",
        bg_frame_index=None,
        show=show,
    )
    np.save(run_dir / "rf_heatmap.npy", rf_density)

    mean_spiking = plot_average_spiking_per_neuron(
        data_by_stim=data_by_stim,
        bin_tag=bin_tag,
        save_path=plots_dir / "average_spiking_per_neuron.png",
        title=f"Average Spiking Across Gratings Movie ({recording_site}, N={actual_n_neurons})",
        show=show,
    )
    np.save(run_dir / "mean_spiking_per_neuron.npy", mean_spiking)

    # Build & train (or load) the 4-submodel Egron
    stimuli_ids = np.arange(n_conds, dtype=np.int64)
    egron = Egron(
        n_neurons=actual_n_neurons,
        n_stimuli=n_conds,
        model_type=egron_submodels,
        n_projections=n_projections if egron_submodels == "rp" else None,
        indegree=indegree,
        theta=theta,
        stimuli=stimuli_ids,
    )
    train_tensor = torch.as_tensor(train_data, dtype=torch.float32)
    expected_ckpt = ckpt_dir / egron._default_checkpoint_filename()

    if load_if_exists and expected_ckpt.exists():
        print(f"Loading existing Egron checkpoint: {expected_ckpt}")
        egron = Egron.load_model(str(expected_ckpt))
        train_history = {"loaded_from": str(expected_ckpt)}
    elif egron_submodels == "independent":
        train_history = egron.train_independent(
            train_tensor,
            laplace_alpha=0.5,
            stimuli=stimuli_ids,
            save_dir=str(ckpt_dir),
            verbose=True,
        )
    elif actual_n_neurons <= 20:
        train_history = egron.train_exact_z(
            train_tensor,
            lr=lr,
            max_iter=max_iter,
            stimuli=stimuli_ids,
            save_dir=str(ckpt_dir),
            verbose=True,
        )
    else:
        train_history = egron.train_gibbs(
            train_tensor,
            lr=lr,
            max_iter=max_iter,
            compute_ais_after=True,
            stimuli=stimuli_ids,
            save_dir=str(ckpt_dir),
            verbose=True,
        )

    # 1. Clustering & Retained MI curve (evaluate k up to 100, elbow up to 50)
    val_results = run_egron_clustering_validation(
        egron=egron,
        test_data=test_data,
        stimuli_ids=stimuli_ids,
        run_dir=run_dir,
        save_path=plots_dir / "mutual_information_curve.png",
        title=(
            f"Retained Mutual Information (|S|={n_conds} Conditions) — "
            f"{recording_site} ({egron_submodels.upper()}, N={actual_n_neurons})"
        ),
        max_k_cap=100,
        elbow_max_k=50,
        show=show,
    )

    elbow_k = val_results["elbow_k"]
    elbow_mi = val_results["elbow_mi"]
    mi_raw = val_results["mi_raw"]
    elbow_frac = (elbow_mi / mi_raw) if mi_raw > 0 else 0.0
    print(
        f"Elbow point (4-Cond Egron {egron_submodels.upper()}): "
        f"k={elbow_k} | I(cond; C_k)={elbow_mi:.4f} / {mi_raw:.4f} bits "
        f"({100.0 * elbow_frac:.1f}% of raw MI, H(cond)={np.log2(n_conds):.2f} bits)"
    )

    # 2. Three-panel similarity matrices at elbow_k
    plot_similarity_matrices_three_panel(
        egron=egron,
        base_js=val_results["base_js"],
        base_ham=val_results["base_ham"],
        r_patterns=val_results["unique_patterns"],
        n_clusters=elbow_k,
        save_path=plots_dir / f"similarity_matrices_K{elbow_k}.png",
        title=(
            f"Similarity Matrices (|S|={n_conds} Conditions) — {recording_site} "
            f"({egron_submodels.upper()}, N={actual_n_neurons}, K={elbow_k})"
        ),
        show=show,
    )

    # 3. Condition & time-ordered D_JS similarity matrix (using bin-resolved test view)
    plot_gratings_condition_ordered_similarity(
        egron=egron,
        test_data=test_data_by_bin,
        n_bins=n_bins,
        cond_labels=cond_labels,
        save_path=plots_dir / "gratings_condition_ordered_similarity.png",
        title=(
            f"Egron $D_{{JS}}$ (|S|={n_conds} Submodels) by Condition & Time-Bin — "
            f"{recording_site} ({egron_submodels.upper()}, N={actual_n_neurons})"
        ),
        show=show,
    )

    # 4. Cluster condition distribution at elbow_k (n_bins=1 since stimuli == conditions)
    plot_cluster_condition_distribution(
        egron=egron,
        base_js=val_results["base_js"],
        test_data=test_data,
        n_bins=1,
        cond_labels=cond_labels,
        n_clusters=elbow_k,
        save_path=plots_dir / f"cluster_condition_distribution_K{elbow_k}.png",
        title=(
            f"Condition Distribution per Semantic Cluster (|S|={n_conds}) — "
            f"{recording_site} ({egron_submodels.upper()}, N={actual_n_neurons}, K={elbow_k})"
        ),
        show=show,
    )

    # 5. Condition decoder at elbow_k (including Hamming comparison)
    decoder_results = evaluate_cluster_condition_decoder(
        egron=egron,
        test_data=test_data,
        n_bins=1,
        cond_labels=cond_labels,
        base_js=val_results["base_js"],
        base_ham=val_results["base_ham"],
        n_clusters=elbow_k,
        save_path=plots_dir / f"cluster_condition_decoder_K{elbow_k}.png",
        title=(
            f"Grating Condition Decoder (|S|={n_conds} Submodels) — "
            f"{recording_site} ({egron_submodels.upper()}, N={actual_n_neurons}, K={elbow_k})"
        ),
        show=show,
    )

    # Also evaluate decoder at K = n_conds (K=4) when elbow_k != n_conds
    decoder_results_k4 = None
    if elbow_k != n_conds:
        decoder_results_k4 = evaluate_cluster_condition_decoder(
            egron=egron,
            test_data=test_data,
            n_bins=1,
            cond_labels=cond_labels,
            base_js=val_results["base_js"],
            base_ham=val_results["base_ham"],
            n_clusters=n_conds,
            save_path=plots_dir / f"cluster_condition_decoder_K{n_conds}.png",
            title=(
                f"Grating Condition Decoder (|S|={n_conds} Submodels) — "
                f"{recording_site} ({egron_submodels.upper()}, N={actual_n_neurons}, K={n_conds})"
            ),
            show=show,
        )

    return {
        "egron": egron,
        "train_history": train_history,
        "run_dir": run_dir,
        "decoder_results": decoder_results,
        "decoder_results_k4": decoder_results_k4,
        **val_results,
    }


def _run_semantic_clustering_validation_no_hamming(
    egron,
    test_data,
    stimuli_ids,
    run_dir,
    k_values,
    max_trials=8000,
    linkage_method="average",
):
    """
    Semantic-only (D_JS) hierarchical clustering and retained MI evaluation
    matching `Egron.plot_mutual_information_comparison`, but skipping Hamming
    distance matrix and linkage computation entirely to save runtime and memory.
    """
    n_stimuli = len(stimuli_ids)
    n_neurons = test_data.shape[2]
    r_tensor = torch.as_tensor(
        test_data.reshape(-1, n_neurons), dtype=torch.float32, device=egron.device
    )
    s_np = np.repeat(stimuli_ids, test_data.shape[1]).astype(np.int64)

    if max_trials is not None and r_tensor.shape[0] > max_trials:
        perm = torch.randperm(r_tensor.shape[0], device=egron.device)[:max_trials]
        r_tensor = r_tensor[perm]
        s_np = s_np[perm.detach().cpu().numpy()]

    unique_r, inv_idx, counts = torch.unique(
        r_tensor, dim=0, return_inverse=True, return_counts=True
    )
    U = int(unique_r.shape[0])
    if U < 2:
        raise ValueError(f"Need at least 2 unique response patterns, got U={U}")

    with torch.no_grad():
        P_unique = egron.compute_posterior_s_given_r(unique_r)
        _, s_counts = np.unique(s_np, return_counts=True)
        p_s = s_counts / s_counts.sum()
        H_s = float(-np.sum(p_s * np.log2(p_s)))
        H_P_unique = -torch.sum(P_unique * torch.log2(P_unique + 1e-10), dim=1)
        weights = counts.to(dtype=H_P_unique.dtype) / counts.sum()
        mean_H_cond = float(torch.sum(weights * H_P_unique).item())
        mi_raw = max(0.0, H_s - mean_H_cond)
        D_js = egron.jensen_shannon_distance_matrix(P_unique)

    valid_k = sorted({min(int(k), U) for k in k_values if int(k) >= 1})
    base_js = egron.cluster_responses(
        distance_matrix=D_js, n_clusters=valid_k[-1], linkage_method=linkage_method
    )
    del D_js
    np.save(run_dir / "egron_linkage_tree.npy", base_js["linkage_matrix"])

    cuts_js = egron.cut_clusters_at_levels(base_js, valid_k)
    P_u_np = P_unique.detach().cpu().numpy().astype(np.float64)
    counts_np = counts.detach().cpu().numpy().astype(np.float64)
    total_trials = float(counts_np.sum())
    weighted_P_u = P_u_np * counts_np[:, None]

    mi_sem = []
    for k in valid_k:
        cluster_labels_u = cuts_js[k]["labels"]
        k_actual = int(cluster_labels_u.max()) + 1
        cluster_mass = np.bincount(cluster_labels_u, weights=counts_np, minlength=k_actual)
        sum_P = np.zeros((k_actual, P_u_np.shape[1]), dtype=np.float64)
        np.add.at(sum_P, cluster_labels_u, weighted_P_u)
        valid_c = cluster_mass > 0
        P_c = sum_P[valid_c] / cluster_mass[valid_c, None]
        H_c = -np.sum(P_c * np.log2(P_c + 1e-12), axis=1)
        mean_H_c = float(np.sum((cluster_mass[valid_c] / total_trials) * H_c))
        mi_sem.append(max(0.0, H_s - mean_H_c))
    del P_unique

    mi_sem_arr = np.asarray(mi_sem, dtype=np.float64)
    k_arr = np.asarray(valid_k, dtype=np.float64)

    elbow_mask = k_arr <= n_stimuli
    k_elbow_arr = k_arr[elbow_mask] if np.sum(elbow_mask) >= 2 else k_arr
    mi_elbow_arr = mi_sem_arr[elbow_mask] if np.sum(elbow_mask) >= 2 else mi_sem_arr
    k_norm = (k_elbow_arr - k_elbow_arr[0]) / max(k_elbow_arr[-1] - k_elbow_arr[0], 1e-12)
    mi_norm = (mi_elbow_arr - mi_elbow_arr[0]) / max(mi_elbow_arr[-1] - mi_elbow_arr[0], 1e-12)
    elbow_idx = int(np.argmax(mi_norm - k_norm))

    return {
        "base_js": base_js,
        "unique_patterns": unique_r,
        "n_unique": U,
        "k_values": np.asarray(valid_k, dtype=np.int64),
        "mi_semantic": mi_sem_arr,
        "mi_raw": float(mi_raw),
        "elbow_k": int(k_elbow_arr[elbow_idx]),
        "elbow_mi": float(mi_elbow_arr[elbow_idx]),
    }


def run_allen_gratings_cv(
    n_neurons=20,
    bin_size=20,
    recording_site="VISp",
    egron_submodels="rp",
    session_id=779839471,
    condition_ids=(1, 3, 5, 7),
    trial_duration_sec=1.0,
    n_projections=500,
    indegree=7.0,
    theta=None,
    lr=0.05,
    max_iter=1000,
    seed=42,
    load_if_exists=True,
    n_folds=5,
):
    """
    Run k-fold cross-validation (default 5-fold: 80% train / 20% held-out test per fold)
    for the Allen Brain Observatory drifting gratings experiment.

    Reuses the exact same model seed (and RP projection matrix A) across all folds
    so variance reflects only the train/test repeat split. Skips Hamming clustering
    entirely to save runtime and memory, saves each fold independently under
    `<run_name>_cv{n_folds}/fold_{i}/`, saves `cv_summary.npz` and `cv_summary.json`,
    and displays aggregated mean ± std plots for:
      1. Retained Mutual Information I(s; C_k(r)) (semantic D_JS, raw MI reference).
      2. Semantic cluster condition decoder accuracy bars + confusion matrix.
    """
    if int(n_folds) < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    n_folds = int(n_folds)

    bin_tag, bin_sec = _validate_experiment_args(recording_site, egron_submodels, bin_size)
    data_by_stim, selected_unit_ids, unique_conds, n_bins = _load_or_preprocess_gratings(
        session_id=session_id,
        recording_site=recording_site,
        n_neurons=n_neurons,
        bin_tag=bin_tag,
        bin_sec=bin_sec,
        selected_condition_ids=condition_ids,
        trial_duration_sec=trial_duration_sec,
    )
    n_stimuli, n_repeats, actual_n_neurons = data_by_stim.shape
    n_conds = len(unique_conds)

    if n_folds > n_repeats:
        raise ValueError(f"n_folds ({n_folds}) cannot exceed n_repeats ({n_repeats})")

    dur_tag = f"{trial_duration_sec:g}s" if trial_duration_sec is not None else "full"
    run_name = (
        f"gratings_s{session_id}_{recording_site}_N{actual_n_neurons}"
        f"_{bin_tag}_C{n_conds}_{dur_tag}_{egron_submodels}_cv{n_folds}"
    )
    cv_dir = ALLEN_RUNS_DIR / run_name
    plots_dir = cv_dir / "plots"
    os.makedirs(plots_dir, exist_ok=True)

    session_dir = ALLEN_EGRON_DIR / f"session_{session_id}"
    dg_legend = pd.read_csv(session_dir / "gratings_stimulus_legend.csv")
    cond_meta = dg_legend.drop_duplicates("condition_id").set_index("condition_id")
    cond_labels = [
        f"c{int(c)} ({int(round(float(cond_meta.loc[int(c), 'orientation'])))}°)"
        for c in unique_conds
    ]

    # Single repeat permutation partitioned into n_folds disjoint test sets (whole trials kept together)
    rng = np.random.default_rng(seed)
    repeat_perm = rng.permutation(n_repeats)
    test_folds_idx = [np.sort(chunk) for chunk in np.array_split(repeat_perm, n_folds)]
    all_idx = np.arange(n_repeats)
    stimuli_ids = np.arange(n_stimuli, dtype=np.int64)

    # Shared k-grid for aligned MI curve comparison across folds
    max_k_target = max(int(round(1.5 * n_stimuli)), n_stimuli + 25)
    k_grid = np.unique(
        np.concatenate([
            np.arange(2, min(20, max_k_target) + 1),
            np.geomspace(min(20, max_k_target), max_k_target, num=25).round().astype(int),
        ])
    ).astype(np.int64)

    fold_results = []
    mi_sem_aligned = []
    mi_raw_folds = []
    elbow_ks = []
    elbow_mis = []
    acc_full_folds = []
    acc_sem_folds = []
    cm_sem_norm_folds = []

    print(
        f"=== Starting {n_folds}-Fold CV: {run_name} "
        f"(|S|={n_stimuli}, repeats={n_repeats}, N={actual_n_neurons}) ==="
    )

    for fold_idx, test_idx in enumerate(test_folds_idx):
        train_idx = np.setdiff1d(all_idx, test_idx, assume_unique=True)
        train_data = data_by_stim[:, train_idx, :]
        test_data = data_by_stim[:, test_idx, :]

        fold_dir = cv_dir / f"fold_{fold_idx}"
        ckpt_dir = fold_dir / "checkpoints"
        os.makedirs(ckpt_dir, exist_ok=True)

        print(
            f"\n--- Fold {fold_idx + 1}/{n_folds} "
            f"(train repeats={len(train_idx)}, test repeats={len(test_idx)}) ---"
        )

        # Reset seeds identically before each fold to keep model init & RP matrix A fixed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        egron = Egron(
            n_neurons=actual_n_neurons,
            n_stimuli=n_stimuli,
            model_type=egron_submodels,
            n_projections=n_projections if egron_submodels == "rp" else None,
            indegree=indegree,
            theta=theta,
            stimuli=stimuli_ids,
        )
        train_tensor = torch.as_tensor(train_data, dtype=torch.float32)
        expected_ckpt = ckpt_dir / egron._default_checkpoint_filename()

        if load_if_exists and expected_ckpt.exists():
            print(f"Loading existing fold {fold_idx} checkpoint: {expected_ckpt}")
            egron = Egron.load_model(str(expected_ckpt))
            train_history = {"loaded_from": str(expected_ckpt)}
        elif egron_submodels == "independent":
            train_history = egron.train_independent(
                train_tensor,
                laplace_alpha=0.5,
                stimuli=stimuli_ids,
                save_dir=str(ckpt_dir),
                verbose=False,
            )
        elif actual_n_neurons <= 20:
            train_history = egron.train_exact_z(
                train_tensor,
                lr=lr,
                max_iter=max_iter,
                stimuli=stimuli_ids,
                save_dir=str(ckpt_dir),
                verbose=False,
            )
        else:
            train_history = egron.train_gibbs(
                train_tensor,
                lr=lr,
                max_iter=max_iter,
                compute_ais_after=True,
                stimuli=stimuli_ids,
                save_dir=str(ckpt_dir),
                verbose=False,
            )

        val_res = _run_semantic_clustering_validation_no_hamming(
            egron=egron,
            test_data=test_data,
            stimuli_ids=stimuli_ids,
            run_dir=fold_dir,
            k_values=k_grid,
        )

        elbow_k = val_res["elbow_k"]
        elbow_mi = val_res["elbow_mi"]
        mi_raw = val_res["mi_raw"]
        elbow_frac = (elbow_mi / mi_raw) if mi_raw > 0 else 0.0
        print(
            f"Fold {fold_idx + 1} Elbow: k={elbow_k} | "
            f"I(s; C_k)={elbow_mi:.4f} bits ({100.0 * elbow_frac:.1f}% of raw MI={mi_raw:.4f})"
        )

        dec_res = evaluate_cluster_condition_decoder(
            egron=egron,
            test_data=test_data,
            n_bins=n_bins,
            cond_labels=cond_labels,
            base_js=val_res["base_js"],
            base_ham=None,
            n_clusters=elbow_k,
            save_path=fold_dir / f"cluster_condition_decoder_K{elbow_k}.png",
            title=None,
            show=False,
        )

        # Interpolate fold curve onto shared k_grid in case a fold had fewer unique patterns than max_k_target
        mi_interp = np.interp(k_grid, val_res["k_values"], val_res["mi_semantic"])
        mi_sem_aligned.append(mi_interp)
        mi_raw_folds.append(mi_raw)
        elbow_ks.append(elbow_k)
        elbow_mis.append(elbow_mi)
        acc_full_folds.append(dec_res["accuracy_full"])
        acc_sem_folds.append(dec_res["accuracy_semantic"])
        cm_sem_norm_folds.append(dec_res["confusion_matrix_semantic_norm"])

        fold_results.append({
            "fold": fold_idx,
            "train_idx": train_idx,
            "test_idx": test_idx,
            "train_history": train_history,
            "n_unique": val_res["n_unique"],
            "k_values": val_res["k_values"],
            "mi_semantic": val_res["mi_semantic"],
            "mi_raw": mi_raw,
            "elbow_k": elbow_k,
            "elbow_mi": elbow_mi,
            "accuracy_full": dec_res["accuracy_full"],
            "accuracy_semantic": dec_res["accuracy_semantic"],
            "confusion_matrix_semantic_norm": dec_res["confusion_matrix_semantic_norm"],
        })

    mi_sem_mat = np.asarray(mi_sem_aligned, dtype=np.float64)
    mi_raw_arr = np.asarray(mi_raw_folds, dtype=np.float64)
    elbow_ks_arr = np.asarray(elbow_ks, dtype=np.float64)
    elbow_mis_arr = np.asarray(elbow_mis, dtype=np.float64)
    acc_full_arr = np.asarray(acc_full_folds, dtype=np.float64)
    acc_sem_arr = np.asarray(acc_sem_folds, dtype=np.float64)
    cm_sem_norm_arr = np.asarray(cm_sem_norm_folds, dtype=np.float64)

    # Cap plotted k_grid to minimum unique pattern count across folds so no flat extrapolation appears
    min_unique = min(fr["n_unique"] for fr in fold_results)
    keep_k = k_grid <= min_unique
    k_plot = k_grid[keep_k] if np.sum(keep_k) >= 2 else k_grid
    mi_sem_plot = mi_sem_mat[:, keep_k] if np.sum(keep_k) >= 2 else mi_sem_mat

    plot_cv_mutual_information_curve(
        k_grid=k_plot,
        mi_sem_folds=mi_sem_plot,
        mi_raw_folds=mi_raw_arr,
        elbow_ks=elbow_ks_arr,
        elbow_mis=elbow_mis_arr,
        save_path=plots_dir / "mutual_information_curve_cv.png",
        title=(
            f"{n_folds}-Fold CV Retained MI — {recording_site} "
            f"({egron_submodels.upper()}, N={actual_n_neurons})"
        ),
        show=True,
    )

    plot_cv_condition_decoder(
        cond_labels=cond_labels,
        acc_full_folds=acc_full_arr,
        acc_sem_folds=acc_sem_arr,
        cm_sem_norm_folds=cm_sem_norm_arr,
        elbow_ks=elbow_ks_arr,
        save_path=plots_dir / "cluster_condition_decoder_cv.png",
        title=(
            f"{n_folds}-Fold CV Condition Decoder — {recording_site} "
            f"({egron_submodels.upper()}, N={actual_n_neurons})"
        ),
        show=True,
    )

    summary_stats = {
        "run_name": run_name,
        "session_id": int(session_id),
        "recording_site": recording_site,
        "n_neurons": int(actual_n_neurons),
        "n_stimuli": int(n_stimuli),
        "n_conds": int(n_conds),
        "cond_labels": cond_labels,
        "bin_size_ms": float(bin_size),
        "egron_submodels": egron_submodels,
        "n_folds": n_folds,
        "seed": int(seed),
        "mi_raw_mean": float(mi_raw_arr.mean()),
        "mi_raw_std": float(mi_raw_arr.std()),
        "elbow_k_mean": float(elbow_ks_arr.mean()),
        "elbow_k_std": float(elbow_ks_arr.std()),
        "elbow_mi_mean": float(elbow_mis_arr.mean()),
        "elbow_mi_std": float(elbow_mis_arr.std()),
        "acc_full_mean": float(acc_full_arr.mean()),
        "acc_full_std": float(acc_full_arr.std()),
        "acc_semantic_mean": float(acc_sem_arr.mean()),
        "acc_semantic_std": float(acc_sem_arr.std()),
        "elbow_ks": [int(x) for x in elbow_ks],
        "elbow_mis": [float(x) for x in elbow_mis],
        "mi_raw_folds": [float(x) for x in mi_raw_folds],
        "acc_full_folds": [float(x) for x in acc_full_folds],
        "acc_semantic_folds": [float(x) for x in acc_sem_folds],
    }

    np.savez_compressed(
        cv_dir / "cv_summary.npz",
        k_grid=k_plot,
        mi_semantic_folds=mi_sem_plot,
        mi_semantic_mean=mi_sem_plot.mean(axis=0),
        mi_semantic_std=mi_sem_plot.std(axis=0),
        mi_raw_folds=mi_raw_arr,
        elbow_ks=elbow_ks_arr,
        elbow_mis=elbow_mis_arr,
        acc_full_folds=acc_full_arr,
        acc_semantic_folds=acc_sem_arr,
        cm_semantic_norm_folds=cm_sem_norm_arr,
        cm_semantic_norm_mean=cm_sem_norm_arr.mean(axis=0),
        cm_semantic_norm_std=cm_sem_norm_arr.std(axis=0),
        cond_labels=np.asarray(cond_labels),
    )
    with open(cv_dir / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2)

    print(
        f"\n=== {n_folds}-Fold CV Summary ({egron_submodels.upper()}, {recording_site}, N={actual_n_neurons}) ===\n"
        f"  Raw MI:         {mi_raw_arr.mean():.4f} ± {mi_raw_arr.std():.4f} bits\n"
        f"  Elbow K:        {elbow_ks_arr.mean():.1f} ± {elbow_ks_arr.std():.1f} "
        f"(MI={elbow_mis_arr.mean():.4f} ± {elbow_mis_arr.std():.4f} bits)\n"
        f"  Semantic D_JS:  {100.0 * acc_sem_arr.mean():.1f}% ± {100.0 * acc_sem_arr.std():.1f}%\n"
        f"  Full Egron:     {100.0 * acc_full_arr.mean():.1f}% ± {100.0 * acc_full_arr.std():.1f}%\n"
        f"  Saved summary:  {cv_dir / 'cv_summary.npz'}"
    )

    return {
        "cv_dir": cv_dir,
        "summary": summary_stats,
        "k_grid": k_plot,
        "mi_semantic_folds": mi_sem_plot,
        "mi_raw_folds": mi_raw_arr,
        "elbow_ks": elbow_ks_arr,
        "elbow_mis": elbow_mis_arr,
        "acc_full_folds": acc_full_arr,
        "acc_semantic_folds": acc_sem_arr,
        "cm_semantic_norm_folds": cm_sem_norm_arr,
        "fold_results": fold_results,
    }


def evaluate_movie_frame_decoder(
    egron,
    test_data,
    base_js,
    elbow_k,
    extra_ks=(200,),
    unique_patterns_ref=None,
    bin_sec=1.0 / 30.0,
    save_path=None,
    title=None,
    show=True,
):
    """
    Decode the single movie frame index `s in [0, |S|-1]` from held-out test responses
    using only the trained Egron model's posterior `P(s | r)` (zero test-label leakage),
    and plot the test-set frame reconstruction for:
      - Full Egron (unclustered Bayes MAP decoder)
      - Semantic D_JS clusters at `elbow_k`
      - Semantic D_JS clusters at each K in `extra_ks` (default `(200,)`)

    If `test_data` has more unique patterns than `base_js` (e.g. when `base_js` was built
    on a subsampled tree for large 30 s movies), test patterns are assigned to their
    nearest semantic cluster centroid in `D_JS` (build-then-assign, zero leakage).
    """
    n_stimuli, n_test_repeats, n_neurons = test_data.shape
    r_flat = test_data.reshape(-1, n_neurons)
    r_tensor = torch.as_tensor(r_flat, dtype=torch.float32, device=egron.device)
    true_frames = np.repeat(np.arange(n_stimuli, dtype=np.int64), n_test_repeats)

    unique_r, inv_idx, counts = torch.unique(
        r_tensor, dim=0, return_inverse=True, return_counts=True
    )
    inv_np = inv_idx.detach().cpu().numpy()
    counts_np = counts.detach().cpu().numpy().astype(np.float64)
    U = int(unique_r.shape[0])

    with torch.no_grad():
        P_s_unique = (
            egron.compute_posterior_s_given_r(unique_r)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )  # (U, |S|)

    # Full unclustered Egron MAP decoder
    pred_full = np.argmax(P_s_unique, axis=1)[inv_np]

    # Check if base_js was built directly on `unique_r` or on a subsampled `unique_patterns_ref`
    tree_U = int(base_js["distance_matrix"].shape[0])
    direct_match = tree_U == U
    P_ref_np = None
    if not direct_match:
        if unique_patterns_ref is None:
            raise ValueError(
                f"base_js has {tree_U} patterns while test_data has {U} unique patterns; "
                "pass `unique_patterns_ref=val_results['unique_patterns']` for nearest-centroid assignment."
            )
        ref_t = (
            unique_patterns_ref.to(device=egron.device, dtype=torch.float32)
            if isinstance(unique_patterns_ref, torch.Tensor)
            else torch.as_tensor(unique_patterns_ref, dtype=torch.float32, device=egron.device)
        )
        with torch.no_grad():
            P_ref_np = (
                egron.compute_posterior_s_given_r(ref_t)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )

    def _decode_at_k(k_req):
        k_cut = min(int(k_req), tree_U)
        cut = egron.cluster_responses(
            distance_matrix=base_js["distance_matrix"],
            n_clusters=k_cut,
            linkage_method="average",
            linkage_matrix=base_js["linkage_matrix"],
        )
        labels_tree = cut["labels"]
        k_actual = int(labels_tree.max()) + 1

        if direct_match:
            sum_P = np.zeros((k_actual, n_stimuli), dtype=np.float64)
            np.add.at(sum_P, labels_tree, P_s_unique * counts_np[:, None])
            pred_cluster_s = np.argmax(sum_P, axis=1)
            preds = pred_cluster_s[labels_tree[inv_np]]
        else:
            # Compute normalized cluster centroids P(s | C_c) on the reference tree patterns
            sum_P_ref = np.zeros((k_actual, n_stimuli), dtype=np.float64)
            cnt_ref = np.bincount(labels_tree, minlength=k_actual).astype(np.float64)
            np.add.at(sum_P_ref, labels_tree, P_ref_np)
            valid_c = cnt_ref > 0
            centroids = np.zeros_like(sum_P_ref)
            centroids[valid_c] = sum_P_ref[valid_c] / cnt_ref[valid_c, None]
            pred_cluster_s = np.argmax(centroids, axis=1)

            # Assign each unique test pattern to nearest centroid in D_JS (chunked on GPU)
            eps = 1e-10
            P_t = torch.as_tensor(P_s_unique, dtype=torch.float32, device=egron.device)
            C_t = torch.as_tensor(centroids, dtype=torch.float32, device=egron.device)
            H_P = -torch.sum(P_t * torch.log2(P_t + eps), dim=1, keepdim=True)
            H_C = -torch.sum(C_t * torch.log2(C_t + eps), dim=1, keepdim=True)
            assigned_u = np.empty(U, dtype=np.int64)
            step = max(1, (128 * 1024 * 1024) // max(1, k_actual * n_stimuli * 4))
            with torch.no_grad():
                for start in range(0, U, step):
                    end = min(start + step, U)
                    M = 0.5 * (P_t[start:end].unsqueeze(1) + C_t.unsqueeze(0))
                    H_M = -torch.sum(M * torch.log2(M + eps), dim=2)
                    D_pc = H_M - 0.5 * (H_P[start:end] + H_C.T)
                    assigned_u[start:end] = torch.argmin(D_pc, dim=1).detach().cpu().numpy()
                    del M, H_M, D_pc
            preds = pred_cluster_s[assigned_u[inv_np]]

        return k_cut, preds

    def _compute_metrics(preds):
        abs_err = np.abs(preds - true_frames)
        exact_acc = float(np.mean(abs_err == 0))
        acc_tol3 = float(np.mean(abs_err <= 3))
        acc_tol5 = float(np.mean(abs_err <= 5))
        acc_tol10 = float(np.mean(abs_err <= 10))
        mae_frames = float(np.mean(abs_err))
        med_ae_frames = float(np.median(abs_err))
        corr = (
            float(np.corrcoef(true_frames, preds)[0, 1])
            if np.std(preds) > 0
            else 0.0
        )
        # Trial-averaged reconstruction per frame (median & mean across test repeats)
        pred_2d = preds.reshape(n_stimuli, n_test_repeats)
        med_recon = np.median(pred_2d, axis=1)
        mean_recon = np.mean(pred_2d, axis=1)
        q25_recon = np.percentile(pred_2d, 25, axis=1)
        q75_recon = np.percentile(pred_2d, 75, axis=1)
        return {
            "preds": preds,
            "exact_acc": exact_acc,
            "acc_tol3": acc_tol3,
            "acc_tol5": acc_tol5,
            "acc_tol10": acc_tol10,
            "mae_frames": mae_frames,
            "mae_sec": mae_frames * float(bin_sec),
            "median_ae_frames": med_ae_frames,
            "pearson_r": corr,
            "median_recon": med_recon,
            "mean_recon": mean_recon,
            "q25_recon": q25_recon,
            "q75_recon": q75_recon,
        }

    # Build ordered list: fewest clusters -> increasing clusters -> Full Egron (unclustered)
    k_entries = []
    k_elbow_cut, pred_elbow = _decode_at_k(elbow_k)
    k_entries.append((k_elbow_cut, f"Elbow\n(K={k_elbow_cut})", "purple", _compute_metrics(pred_elbow)))

    extra_colors = ["darkorange", "teal", "crimson"]
    for idx_k, k_val in enumerate(extra_ks):
        if int(k_val) == int(k_elbow_cut):
            continue
        k_cut, pred_k = _decode_at_k(k_val)
        k_entries.append(
            (k_cut, f"Semantic $D_{{JS}}$\n(K={k_cut})", extra_colors[idx_k % len(extra_colors)], _compute_metrics(pred_k))
        )

    k_entries.sort(key=lambda item: item[0])
    decoder_specs = [(lbl, col, m) for _, lbl, col, m in k_entries]
    decoder_specs.append(("Full Egron\n(unclustered)", "steelblue", _compute_metrics(pred_full)))

    plot_movie_frame_decoder(
        decoder_specs=decoder_specs,
        true_frames=true_frames,
        n_stimuli=n_stimuli,
        bin_sec=bin_sec,
        save_path=save_path,
        title=title,
        show=show,
    )

    print(f"=== Single-Frame Movie Decoder (|S|={n_stimuli}, test repeats={n_test_repeats}) ===")
    for lbl, _, m in decoder_specs:
        name = lbl.replace("\n", " ")
        print(
            f"  {name:28s} | Exact={100*m['exact_acc']:5.1f}% | "
            f"±3fr={100*m['acc_tol3']:5.1f}% | ±5fr={100*m['acc_tol5']:5.1f}% | ±10fr={100*m['acc_tol10']:5.1f}% | "
            f"MAE={m['mae_frames']:5.1f} fr ({m['mae_sec']:.2f}s) | MedAE={m['median_ae_frames']:4.1f} fr | r={m['pearson_r']:.3f}"
        )

    return {lbl.replace("\n", " "): m for lbl, _, m in decoder_specs}


def run_allen_natural_movie(
    n_neurons=20,
    bin_size=33.3,
    recording_site="VISp",
    egron_submodels="rp",
    session_id=779839471,
    movie_duration_sec=None,
    train_ratio=0.8,
    n_projections=500,
    indegree=7.0,
    theta=None,
    lr=0.05,
    max_iter=1000,
    seed=42,
    load_if_exists=True,
):
    """
    Run the Allen Brain Observatory experiment on the continuous natural movie stimulus
    (`natural_movie_1`, 30 s, 900 frames @ 30 Hz, repeated 60 times).

    Unlike drifting gratings, the natural movie has no discrete condition labels; each
    frame/time-bin is treated as a distinct stimulus `s` (`|S| = 900` at 33.3 ms or
    `1500` at 20 ms for the full 30 s movie) with 60 repeats.

    Args:
        n_neurons (int): Number of neurons to use. Reuses or creates a cached fullscreen
            RF-covered subset matching drifting gratings; uses all units if `n_neurons`
            exceeds the dataset size.
        bin_size (float): Time-bin width in milliseconds. Must be 33.3 (1 frame) or 20.
        recording_site (str): Brain area to analyze ('VISp' or 'LGd').
        egron_submodels (str): Encoding submodel type for Egron ('rp', 'pairwise', or 'independent').
        session_id (int): Allen ecephys session ID (e.g., 779839471 or 794812542).
        movie_duration_sec (float or None): Optional duration in seconds from movie onset
            to keep. Defaults to None (full 30 s movie).
        train_ratio (float): Fraction of movie repeats used for training (e.g., 0.8 for
            80/20 or 0.7 for 70/30).
        n_projections (int): Number of random projections M (used when egron_submodels='rp').
        indegree (float): Mean in-degree of the RP projection matrix A.
        theta (float or None): Activation threshold for RP projections (None uses default).
        lr (float): Learning rate for Egron training.
        max_iter (int): Maximum training iterations per stimulus.
        seed (int): Random seed for repeat splitting and random RF background frame selection.
        load_if_exists (bool): If True and a matching trained checkpoint already exists
            in the run folder, load it instead of retraining.

    Returns:
        dict: Trained Egron model, saved output paths, linkage trees, and MI metrics.
    """
    bin_tag, bin_sec = _validate_experiment_args(recording_site, egron_submodels, bin_size)
    if not (0.0 < float(train_ratio) < 1.0):
        raise ValueError(f"train_ratio must be strictly between 0 and 1, got {train_ratio}")
    train_ratio = float(train_ratio)

    # 1. Load preprocessed natural movie data (|S|, n_repeats, N)
    data_by_stim, selected_unit_ids, n_bins = _load_or_preprocess_natural_movie(
        session_id=session_id,
        recording_site=recording_site,
        n_neurons=n_neurons,
        bin_tag=bin_tag,
        bin_sec=bin_sec,
        movie_duration_sec=movie_duration_sec,
    )
    n_stimuli, n_repeats, actual_n_neurons = data_by_stim.shape

    dur_tag = f"{movie_duration_sec:g}s" if movie_duration_sec is not None else "full"
    split_pct = int(round(train_ratio * 100))
    run_name = (
        f"movie_s{session_id}_{recording_site}_N{actual_n_neurons}"
        f"_{bin_tag}_{dur_tag}_tr{split_pct}_{egron_submodels}"
    )
    run_dir = ALLEN_RUNS_DIR / run_name
    plots_dir = run_dir / "plots"
    ckpt_dir = run_dir / "checkpoints"
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # 2. Split repeats into train / test (e.g. 80/20 or 70/30)
    rng = np.random.default_rng(seed)
    repeat_perm = rng.permutation(n_repeats)
    n_train = max(1, min(n_repeats - 1, int(round(train_ratio * n_repeats))))
    train_data = data_by_stim[:, np.sort(repeat_perm[:n_train]), :]
    test_data = data_by_stim[:, np.sort(repeat_perm[n_train:]), :]

    # 3. Pre-Egron data analysis and plots
    # 3a. Mean neural firing heatmap across movie frames/time-bins (no condition frames below)
    activity_heatmap = plot_neural_activity_heatmap(
        data_by_stim=data_by_stim,
        save_path=plots_dir / "neural_activity_heatmap.png",
        title=f"Mean Neural Activity Across Movie Repeats ({recording_site}, N={actual_n_neurons})",
        xlabel=f"Movie time-bins ({n_bins} bins @ {bin_tag})",
    )
    np.save(run_dir / "neural_activity_heatmap.npy", activity_heatmap)

    # 3b. Receptive field density over a random natural movie frame
    # Uses full movie locally if present; falls back to rf_frames/natural_movie_bg_frame.npy (e.g. on Colab)
    movie_npy_path = ALLEN_EGRON_DIR / "movie" / "natural_movie_1.npy"
    fallback_bg_path = ALLEN_EGRON_DIR / "rf_frames" / "natural_movie_bg_frame.npy"
    if movie_npy_path.exists():
        movie_shape = np.load(movie_npy_path, mmap_mode="r").shape
        bg_frame_idx = int(rng.integers(0, movie_shape[0]))
        bg_path = movie_npy_path
        rf_title = (
            f"Receptive Field Coverage over Natural Movie Frame #{bg_frame_idx} "
            f"({recording_site}, N={actual_n_neurons})"
        )
    else:
        bg_frame_idx = None
        bg_path = fallback_bg_path
        rf_title = (
            f"Receptive Field Coverage over Natural Movie Frame "
            f"({recording_site}, N={actual_n_neurons})"
        )

    rf_density = plot_receptive_fields_heatmap(
        session_id=session_id,
        recording_site=recording_site,
        selected_unit_ids=selected_unit_ids,
        save_path=plots_dir / "receptive_fields_heatmap.png",
        title=rf_title,
        bg_frame_path=bg_path,
        bg_frame_index=bg_frame_idx,
    )
    np.save(run_dir / "rf_heatmap.npy", rf_density)

    # 3c. Average spiking probability per neuron across the entire movie
    mean_spiking = plot_average_spiking_per_neuron(
        data_by_stim=data_by_stim,
        bin_tag=bin_tag,
        save_path=plots_dir / "average_spiking_per_neuron.png",
        title=f"Average Spiking Across Natural Movie ({recording_site}, N={actual_n_neurons})",
    )
    np.save(run_dir / "mean_spiking_per_neuron.npy", mean_spiking)


    # 4. Build and train (or load) the Egron model
    stimuli_ids = np.arange(n_stimuli, dtype=np.int64)
    egron = Egron(
        n_neurons=actual_n_neurons,
        n_stimuli=n_stimuli,
        model_type=egron_submodels,
        n_projections=n_projections if egron_submodels == "rp" else None,
        indegree=indegree,
        theta=theta,
        stimuli=stimuli_ids,
    )
    train_tensor = torch.as_tensor(train_data, dtype=torch.float32)
    expected_ckpt = ckpt_dir / egron._default_checkpoint_filename()

    if load_if_exists and expected_ckpt.exists():
        print(f"Loading existing Egron checkpoint: {expected_ckpt}")
        egron = Egron.load_model(str(expected_ckpt))
        train_history = {"loaded_from": str(expected_ckpt)}
    elif egron_submodels == "independent":
        train_history = egron.train_independent(
            train_tensor,
            laplace_alpha=0.5,
            stimuli=stimuli_ids,
            save_dir=str(ckpt_dir),
            verbose=True,
        )
    elif actual_n_neurons <= 20:
        train_history = egron.train_exact_z(
            train_tensor,
            lr=lr,
            max_iter=max_iter,
            stimuli=stimuli_ids,
            save_dir=str(ckpt_dir),
            verbose=True,
        )
    else:
        train_history = egron.train_gibbs(
            train_tensor,
            lr=lr,
            max_iter=max_iter,
            compute_ais_after=True,
            stimuli=stimuli_ids,
            save_dir=str(ckpt_dir),
            verbose=True,
        )

    # 5. Validate Egron model
    # 5a. Retained Mutual Information curve (Egron D_JS vs Hamming) + linkage trees
    val_results = run_egron_clustering_validation(
        egron=egron,
        test_data=test_data,
        stimuli_ids=stimuli_ids,
        run_dir=run_dir,
        save_path=plots_dir / "mutual_information_curve.png",
        title=(
            f"Retained Mutual Information (Natural Movie) — {recording_site} "
            f"({egron_submodels.upper()}, N={actual_n_neurons})"
        ),
    )

    # 5b. Print elbow point of the semantic MI curve
    elbow_k = val_results["elbow_k"]
    elbow_mi = val_results["elbow_mi"]
    mi_raw = val_results["mi_raw"]
    elbow_frac = (elbow_mi / mi_raw) if mi_raw > 0 else 0.0
    print(
        f"Elbow point (Natural Movie, Egron {egron_submodels.upper()}): "
        f"k={elbow_k} | I(s; C_k)={elbow_mi:.4f} bits ({100.0 * elbow_frac:.1f}% of raw MI)"
    )

    # 5c. 3-panel similarity matrices at elbow K (Rate / Semantic D_JS / Hamming)
    plot_similarity_matrices_three_panel(
        egron=egron,
        base_js=val_results["base_js"],
        base_ham=val_results["base_ham"],
        r_patterns=val_results["unique_patterns"],
        n_clusters=elbow_k,
        save_path=plots_dir / f"similarity_matrices_K{elbow_k}.png",
        title=(
            f"Similarity Matrices (Natural Movie) — {recording_site} "
            f"({egron_submodels.upper()}, N={actual_n_neurons}, K={elbow_k})"
        ),
        show=True,
    )

    # 5d. Single-frame movie decoding & reconstruction (Full Egron vs. Elbow K vs. K=200)
    decoder_results = evaluate_movie_frame_decoder(
        egron=egron,
        test_data=test_data,
        base_js=val_results["base_js"],
        elbow_k=elbow_k,
        extra_ks=(200,),
        unique_patterns_ref=val_results["unique_patterns"],
        bin_sec=bin_sec,
        save_path=plots_dir / f"movie_frame_decoder_K{elbow_k}_K200.png",
        title=(
            f"Single-Frame Movie Reconstruction — {recording_site} "
            f"({egron_submodels.upper()}, N={actual_n_neurons})"
        ),
        show=True,
    )

    # -------------------------------------------------------------------------
    # TODO: Additional natural-movie-specific downstream validation & analyses
    # Ideas to fill in together:
    #   - Cluster frame-distribution preservation (adapted from simulated Egron validation)
    #   - Time-ordered D_JS similarity matrix across movie frames (|S| x |S|)
    #   - Cluster-triggered average movie frame (visual prototype per cluster)
    # -------------------------------------------------------------------------

    return {
        "egron": egron,
        "train_history": train_history,
        "run_dir": run_dir,
        "test_data": test_data,
        "bin_sec": bin_sec,
        "decoder_results": decoder_results,
        **val_results,
    }


def run_allen_pooled_model(
    model_type="rp",
    n_neurons=20,
    dataset="gratings",
    recording_site="VISp",
    bin_size=None,
    session_id=779839471,
    condition_ids=(1, 3, 5, 7),
    trial_duration_sec=1.0,
    movie_duration_sec=15.0,
    train_ratio=0.8,
    n_projections=500,
    indegree=7.0,
    theta=None,
    lr=0.05,
    max_iter=1000,
    seed=42,
    gibbs_n_samples=20000,
    load_if_exists=True,
    show=True,
):
    """
    Train (or load) a SINGLE non-Egron MaxEnt model (`'independent'`, `'pairwise'`, or `'rp'`)
    on pooled Allen Brain Observatory responses (combining all stimuli together into
    one dataset `P(r)` without conditioning on stimulus `s`), and plot:
      - Training 5-panel evaluation dashboard (`evaluation_dashboard.png`) when freshly trained.
      - Held-out test 2x2 evaluation dashboard (`test_dashboard.png`) via
        `src.plotting.plot_single_model_test_dashboard`.
    """
    from src.independent_model import IndependentMEModel
    from src.pairwise_model import PairwiseMEModel
    from src.plotting import plot_model_evaluation_dashboard, plot_single_model_test_dashboard
    from src.rp_model import RPModel

    model_type = str(model_type).strip().lower()
    if model_type not in ("rp", "pairwise", "independent"):
        raise ValueError(f"model_type must be 'rp', 'pairwise', or 'independent', got {model_type!r}")
    dataset_key = str(dataset).strip().lower()
    if dataset_key not in ("gratings", "natural_movie", "movie"):
        raise ValueError(f"dataset must be 'gratings' or 'natural_movie', got {dataset!r}")
    if bin_size is None:
        bin_size = 20.0 if dataset_key == "gratings" else 33.3
    bin_tag, bin_sec = _validate_experiment_args(recording_site, model_type, bin_size)

    # Load and pool all stimuli together (keeping repeat split identical to Egron runs)
    if dataset_key == "gratings":
        data_by_stim, _, unique_conds, _ = _load_or_preprocess_gratings(
            session_id=session_id,
            recording_site=recording_site,
            n_neurons=n_neurons,
            bin_tag=bin_tag,
            bin_sec=bin_sec,
            selected_condition_ids=condition_ids,
            trial_duration_sec=trial_duration_sec,
        )
        dur_tag = f"C{len(unique_conds)}_{trial_duration_sec:g}s" if trial_duration_sec is not None else f"C{len(unique_conds)}_full"
        ds_label = f"Gratings ({recording_site}, N={data_by_stim.shape[2]}, {bin_tag}, {dur_tag})"
    else:
        data_by_stim, _, _ = _load_or_preprocess_natural_movie(
            session_id=session_id,
            recording_site=recording_site,
            n_neurons=n_neurons,
            bin_tag=bin_tag,
            bin_sec=bin_sec,
            movie_duration_sec=movie_duration_sec,
        )
        dur_tag = f"{movie_duration_sec:g}s" if movie_duration_sec is not None else "full"
        ds_label = f"Natural Movie ({recording_site}, N={data_by_stim.shape[2]}, {bin_tag}, {dur_tag})"

    _, n_repeats, actual_n_neurons = data_by_stim.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_repeats)
    n_train = max(1, min(n_repeats - 1, int(round(float(train_ratio) * n_repeats))))
    train_flat = data_by_stim[:, np.sort(perm[:n_train]), :].reshape(-1, actual_n_neurons)
    test_flat = data_by_stim[:, np.sort(perm[n_train:]), :].reshape(-1, actual_n_neurons)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    train_t = torch.as_tensor(train_flat, dtype=torch.float32, device=device)
    test_t = torch.as_tensor(test_flat, dtype=torch.float32, device=device)

    run_name = f"pooled_{'gratings' if dataset_key == 'gratings' else 'movie'}_s{session_id}_{recording_site}_N{actual_n_neurons}_{bin_tag}_{dur_tag}_{model_type}"
    if model_type == "rp":
        run_name += f"_M{int(n_projections)}"
    run_dir = ALLEN_RUNS_DIR / run_name
    plots_dir = run_dir / "plots"
    ckpt_dir = run_dir / "checkpoints"
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    print(
        f"=== Pooled {model_type.upper()} on {ds_label} "
        f"(T_train={train_t.shape[0]}, T_test={test_t.shape[0]}, device={device}) ==="
    )

    ckpt_path = ckpt_dir / "model.pt"
    loaded_existing = bool(load_if_exists and ckpt_path.exists())
    ais_info_str = ""
    loss_hist, marg_dists, rec_iters = [], [], []

    if model_type == "independent":
        model = IndependentMEModel(n_neurons=actual_n_neurons, device=device)
        if loaded_existing:
            print(f"Loading existing checkpoint: {ckpt_path}")
            ck = torch.load(ckpt_path, map_location=device)
            model.factors.data.copy_(ck["factors"].to(device))
            log_z = ck["log_z"].to(device)
        else:
            model.fit(train_t, eps=1e-6, laplace_alpha=0.5)
            log_z = model.compute_log_partition_function().detach()
            torch.save({"model_type": model_type, "factors": model.factors.cpu(), "log_z": log_z.cpu()}, ckpt_path)
        probs_1 = torch.sigmoid(model.factors.detach())
        model_samples = torch.bernoulli(probs_1.unsqueeze(0).expand(gibbs_n_samples, -1))
        get_log_probs_fn = lambda x: model.get_log_probabilities(x.to(device))
        get_probs_fn = lambda x: model.get_probabilities(x.to(device))
        model_info_str = f"Independent ME (N={actual_n_neurons}, params={actual_n_neurons})"
        ais_info_str = f"Exact log_Z={log_z.item():.3f}"
    elif model_type == "pairwise":
        model = PairwiseMEModel(n_neurons=actual_n_neurons)
        model.device = device
        model.to(device)
        if loaded_existing:
            print(f"Loading existing checkpoint: {ckpt_path}")
            ck = torch.load(ckpt_path, map_location=device)
            model.factors.data.copy_(ck["factors"].to(device))
            log_z = ck["log_z"].to(device)
            ais_info_str = f"Loaded log_Z={log_z.item():.3f}"
        else:
            loss_hist, marg_dists, rec_iters = model.train_mcmc(
                train_t, lr=lr, iterations=max_iter, std_factor=1.2, use_gibbs=True
            )
            if actual_n_neurons <= 20:
                log_z = model.compute_log_partition_function().detach()
                ais_info_str = f"Exact log_Z={log_z.item():.3f}"
            else:
                log_z_val, se_val, _ = model.approximate_z(samples=train_t, k=200, M=500, separation=2)
                log_z = torch.tensor(float(log_z_val), dtype=torch.float32, device=device)
                ais_info_str = f"AIS log_Z={log_z_val:.3f} ± {se_val:.3f}"
            torch.save({"model_type": model_type, "factors": model.factors.cpu(), "log_z": log_z.cpu()}, ckpt_path)
        model_samples = model.generate_gibbs_samples_batched(n_samples=gibbs_n_samples, burnin=40, separation=2)
        if isinstance(model_samples, tuple):
            model_samples = model_samples[0]
        def _pw_log_probs(x):
            x_d = x.to(device)
            return model.get_energies(x_d) - log_z
        get_log_probs_fn = _pw_log_probs
        get_probs_fn = lambda x: torch.exp(_pw_log_probs(x))
        n_params = int(model.factors.numel())
        model_info_str = f"Pairwise ME (N={actual_n_neurons}, params={n_params})"
    else:
        rp_kwargs = dict(
            n_neurons=actual_n_neurons,
            n_projections=int(n_projections),
            indegree=float(indegree),
            device=device,
        )
        if theta is not None:
            rp_kwargs["theta"] = float(theta)
        model = RPModel(**rp_kwargs)
        if loaded_existing:
            print(f"Loading existing checkpoint: {ckpt_path}")
            ck = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ck["state_dict"])
            log_z = ck["log_z"].to(device)
            ais_info_str = f"Loaded log_Z={log_z.item():.3f}"
        else:
            if actual_n_neurons <= 20:
                loss_hist, marg_dists, rec_iters = model.train_exact_z(
                    train_t, lr=lr, max_iterations=max_iter
                )
                log_z = model.compute_log_partition_function().detach()
                ais_info_str = f"Exact log_Z={log_z.item():.3f}"
            else:
                loss_hist, marg_dists, rec_iters = model.train_gibbs(
                    train_t, lr=lr, max_iterations=max_iter
                )
                log_z_val, se_val, _ = model.estimate_log_z(samples=train_t, k=200, M=500, separation=2)
                log_z = torch.tensor(float(log_z_val), dtype=torch.float32, device=device)
                ais_info_str = f"AIS log_Z={log_z_val:.3f} ± {se_val:.3f}"
            torch.save({
                "model_type": model_type,
                "state_dict": model.state_dict(),
                "log_z": log_z.cpu(),
                "n_projections": int(n_projections),
                "indegree": float(indegree),
                "theta": theta,
            }, ckpt_path)
        model_samples = model.sample_gibbs(n_samples=gibbs_n_samples, n_chains=200, burnin_sweeps=40, separation_sweeps=2)
        if isinstance(model_samples, tuple):
            model_samples = model_samples[0]
        get_log_probs_fn = lambda x: -model.energy(x.to(device)) - log_z
        get_probs_fn = lambda x: torch.exp(get_log_probs_fn(x))
        model_info_str = f"RP Model (N={actual_n_neurons}, M={int(n_projections)}, indeg={indegree})"

    save_path = plots_dir / "evaluation_dashboard.png"
    if not loaded_existing or not save_path.exists():
        plot_model_evaluation_dashboard(
            train_samples=train_t,
            model_gibbs_samples=model_samples.to(device),
            loss_history=loss_hist,
            marginal_distances=marg_dists,
            recorded_iterations=rec_iters,
            get_model_probs_fn=get_probs_fn,
            get_model_log_probs_fn=get_log_probs_fn,
            model_info_str=model_info_str,
            ais_info_str=ais_info_str,
            title=f"Pooled {model_type.upper()} on {ds_label}  [{model_info_str}]",
            save_path=str(save_path),
            show=show,
        )
        print(f"Saved pooled train dashboard: {save_path}")

    test_save_path = plots_dir / "test_dashboard.png"
    plot_single_model_test_dashboard(
        test_samples=test_t,
        model_gibbs_samples=model_samples.to(device),
        get_model_log_probs_fn=get_log_probs_fn,
        model_info_str=model_info_str,
        train_samples=train_t,
        ais_info_str=ais_info_str,
        title=f"Pooled {model_type.upper()} — Held-Out Test Set on {ds_label}  [{model_info_str}]",
        save_path=str(test_save_path),
        show=show,
    )
    print(f"Saved pooled test dashboard:  {test_save_path}")
    return {
        "model": model,
        "log_z": log_z,
        "run_dir": run_dir,
        "save_path": save_path,
        "test_save_path": test_save_path,
    }


if __name__ == "__main__":
    # run the Allen drifting gratings experiment with default parameters
    results = run_allen_gratings(
        n_neurons=20,
        bin_size=20,
        recording_site="VISp",
        egron_submodels="rp",
        session_id=779839471,
        n_projections=500,
        indegree=7.0,
        theta=None,
        lr=0.05,
        max_iter=1000,
        seed=42,
    )