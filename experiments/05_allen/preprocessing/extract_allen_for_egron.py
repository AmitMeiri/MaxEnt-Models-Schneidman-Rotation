"""
Extract Egron-ready spike matrices, stimulus legends, RF unit metadata, and the
natural movie array from Allen Brain Observatory Visual Coding Neuropixels
(functional_connectivity cohort) NWB files.

Outputs are organized under Egron_Allen_Data/:
  - movie/natural_movie_1.npy
  - session_<id>/units_legend.csv
  - session_<id>/movie_stimulus_legend.csv
  - session_<id>/gratings_stimulus_legend.csv
  - session_<id>/<AREA>_natural_movie.npz
  - session_<id>/<AREA>_drifting_gratings.npz
"""

import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import h5py
import numpy as np
import pandas as pd

from src.paths import ALLEN_ECEPHYS_CACHE_DIR, ALLEN_EGRON_DIR

CACHE_DIR = str(ALLEN_ECEPHYS_CACHE_DIR)
OUT_DIR = str(ALLEN_EGRON_DIR)

SESSIONS = {
    779839471: ["VISp", "LGd"],
    794812542: ["VISp"],
}


def decode_col(arr):
    if arr.dtype.kind in ("S", "O"):
        return np.array([x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr])
    return arr


def load_unit_spikes(nwb_file, target_unit_ids):
    """Load spike_times arrays for the requested unit_ids from an open NWB HDF5 file."""
    u_grp = nwb_file["units"]
    all_ids = u_grp["id"][:]
    id_to_row = {int(uid): idx for idx, uid in enumerate(all_ids)}
    st_idx = u_grp["spike_times_index"][:]
    st_data = u_grp["spike_times"]

    spikes = {}
    for uid in target_unit_ids:
        row = id_to_row[int(uid)]
        start = 0 if row == 0 else int(st_idx[row - 1])
        end = int(st_idx[row])
        spikes[int(uid)] = st_data[start:end]
    return spikes


def bin_movie_spikes(spikes_dict, unit_ids, repeat_starts, n_bins, bin_sec):
    """
    Bin spikes for a repeated movie into shape (n_bins, n_repeats, n_units).
    Uses exact fixed-width bins relative to each repeat's frame-0 start_time.
    """
    n_repeats = len(repeat_starts)
    n_units = len(unit_ids)
    counts = np.zeros((n_bins, n_repeats, n_units), dtype=np.uint8)
    dur = n_bins * bin_sec

    for u_i, uid in enumerate(unit_ids):
        st = spikes_dict[int(uid)]
        if len(st) == 0:
            continue
        for r_i, t0 in enumerate(repeat_starts):
            i0 = np.searchsorted(st, t0, side="left")
            i1 = np.searchsorted(st, t0 + dur, side="left")
            if i1 > i0:
                rel = st[i0:i1] - t0
                bins = np.floor(rel / bin_sec).astype(np.int64)
                bins = bins[(bins >= 0) & (bins < n_bins)]
                if len(bins) > 0:
                    bc = np.bincount(bins, minlength=n_bins)
                    counts[:, r_i, u_i] = np.minimum(bc, 255).astype(np.uint8)
    return counts


def bin_movie_by_frame_edges(spikes_dict, unit_ids, frame_starts_2d, frame_stops_2d):
    """
    Bin spikes using the exact NWB start_time and stop_time of every frame.
    frame_starts_2d, frame_stops_2d have shape (n_repeats, n_frames).
    Returns counts of shape (n_frames, n_repeats, n_units).
    """
    n_repeats, n_frames = frame_starts_2d.shape
    n_units = len(unit_ids)
    counts = np.zeros((n_frames, n_repeats, n_units), dtype=np.uint8)

    for u_i, uid in enumerate(unit_ids):
        st = spikes_dict[int(uid)]
        if len(st) == 0:
            continue
        for r_i in range(n_repeats):
            starts = frame_starts_2d[r_i]
            stops = frame_stops_2d[r_i]
            i_start = np.searchsorted(st, starts, side="left")
            i_stop = np.searchsorted(st, stops, side="left")
            c = i_stop - i_start
            counts[:, r_i, u_i] = np.minimum(c, 255).astype(np.uint8)
    return counts


def bin_gratings(spikes_dict, unit_ids, trials_df, bin_sec=1.0 / 30.0):
    """
    Bin drifting_gratings_75_repeats trials.
    Returns:
      - trial_counts: (n_trials, n_units) total spike count during [start_time, stop_time]
      - trial_counts_evoked_250ms: (n_trials, n_units) spikes during [start_time + 0.05, start_time + 0.30]
      - binned_counts: (n_trials, n_bins, n_units) spikes binned at bin_sec across the trial duration
    """
    starts = trials_df["start_time"].values
    stops = trials_df["stop_time"].values
    med_dur = float(np.median(stops - starts))
    n_bins = int(round(med_dur / bin_sec))
    n_trials = len(trials_df)
    n_units = len(unit_ids)

    trial_counts = np.zeros((n_trials, n_units), dtype=np.uint16)
    evoked_counts = np.zeros((n_trials, n_units), dtype=np.uint16)
    binned_counts = np.zeros((n_trials, n_bins, n_units), dtype=np.uint8)

    for u_i, uid in enumerate(unit_ids):
        st = spikes_dict[int(uid)]
        if len(st) == 0:
            continue
        i0 = np.searchsorted(st, starts, side="left")
        i1 = np.searchsorted(st, stops, side="left")
        trial_counts[:, u_i] = (i1 - i0).astype(np.uint16)

        e0 = np.searchsorted(st, starts + 0.05, side="left")
        e1 = np.searchsorted(st, starts + 0.30, side="left")
        evoked_counts[:, u_i] = (e1 - e0).astype(np.uint16)

        for t_i in range(n_trials):
            if i1[t_i] > i0[t_i]:
                rel = st[i0[t_i]:i1[t_i]] - starts[t_i]
                b = np.floor(rel / bin_sec).astype(np.int64)
                b = b[(b >= 0) & (b < n_bins)]
                if len(b) > 0:
                    bc = np.bincount(b, minlength=n_bins)
                    binned_counts[t_i, :, u_i] = np.minimum(bc, 255).astype(np.uint8)

    return trial_counts, evoked_counts, binned_counts, med_dur


def summarize_binning(name, counts):
    active = counts >= 1
    multi = counts >= 2
    p_active = active.mean()
    p_multi_given_active = multi.sum() / max(active.sum(), 1)
    p_multi_all = multi.mean()
    print(
        f"    {name:18s}: shape={counts.shape} | "
        f"P(k>=1)={100*p_active:5.2f}% | P(k>=2)={100*p_multi_all:4.2f}% | "
        f"P(k>=2 | k>=1)={100*p_multi_given_active:5.2f}%"
    )


def main():
    os.makedirs(os.path.join(OUT_DIR, "movie"), exist_ok=True)

    # 1. Save clean Python-3 .npy copy of natural_movie_1
    movie_src = os.path.join(CACHE_DIR, "natural_movie_templates", "natural_movie_1.h5")
    movie_dst = os.path.join(OUT_DIR, "movie", "natural_movie_1.npy")
    if not os.path.exists(movie_dst):
        movie = np.load(movie_src)
        np.save(movie_dst, movie)
        print(f"Saved clean movie array: {movie_dst} {movie.shape} {movie.dtype}")
    else:
        print(f"Movie array already exists: {movie_dst}")

    # Load global metadata tables
    probes = pd.read_csv(os.path.join(CACHE_DIR, "probes.csv"))
    channels = pd.read_csv(os.path.join(CACHE_DIR, "channels.csv"))
    units_all = pd.read_csv(os.path.join(CACHE_DIR, "units.csv"))
    metrics = pd.read_csv(os.path.join(CACHE_DIR, "functional_connectivity_analysis_metrics.csv"))

    meta = units_all.merge(
        channels[["id", "ecephys_probe_id", "ecephys_structure_acronym",
                  "probe_vertical_position", "probe_horizontal_position"]],
        left_on="ecephys_channel_id", right_on="id", suffixes=("", "_ch")
    ).merge(
        probes[["id", "ecephys_session_id", "name"]],
        left_on="ecephys_probe_id", right_on="id", suffixes=("", "_pr")
    ).merge(
        metrics, left_on="id", right_on="ecephys_unit_id", how="left", suffixes=("", "_am")
    )

    for sid, areas in SESSIONS.items():
        print(f"\n=== Processing session_{sid} (areas: {areas}) ===")
        s_out = os.path.join(OUT_DIR, f"session_{sid}")
        os.makedirs(s_out, exist_ok=True)
        nwb_path = os.path.join(CACHE_DIR, f"session_{sid}", f"session_{sid}.nwb")

        # Filter QC-passing units in requested areas
        sub = meta[
            (meta["ecephys_session_id"] == sid)
            & (meta["ecephys_structure_acronym"].isin(areas))
            & (meta["isi_violations"] < 0.5)
            & (meta["amplitude_cutoff"] < 0.1)
            & (meta["presence_ratio"] > 0.9)
        ].copy()

        # Sort cleanly by area, then firing_rate descending
        sub = sub.sort_values(["ecephys_structure_acronym", "firing_rate"], ascending=[True, False]).reset_index(drop=True)

        keep_cols = [
            "id", "ecephys_structure_acronym", "name", "firing_rate", "snr",
            "isi_violations", "amplitude_cutoff", "presence_ratio",
            "waveform_duration" if "waveform_duration" in sub.columns else "duration",
            "probe_vertical_position",
            "azimuth_rf", "elevation_rf", "area_rf", "width_rf", "height_rf", "p_value_rf",
            "on_screen_rf", "fano_dg", "g_dsi_dg", "g_osi_dg", "pref_ori_dg", "pref_tf_dg",
        ]
        keep_cols = [c for c in keep_cols if c in sub.columns]
        legend_df = sub[keep_cols].rename(columns={"id": "unit_id", "ecephys_structure_acronym": "area", "name": "probe_name"})
        legend_df.to_csv(os.path.join(s_out, "units_legend.csv"), index=False)
        print(f"  Saved units_legend.csv ({len(legend_df)} total QC units across {areas})")

        with h5py.File(nwb_path, "r") as f:
            # --- Natural Movie One More Repeats ---
            nm_grp = f["intervals"]["natural_movie_one_more_repeats_presentations"]
            nm_df = pd.DataFrame({
                "start_time": nm_grp["start_time"][:],
                "stop_time": nm_grp["stop_time"][:],
                "frame": nm_grp["frame"][:].astype(int),
                "stimulus_block": nm_grp["stimulus_block"][:].astype(int),
            })
            # Assign repeat_idx: every time frame == 0 starts a new repeat
            nm_df["repeat_idx"] = (nm_df["frame"] == 0).cumsum() - 1
            n_repeats = int(nm_df["repeat_idx"].max()) + 1
            n_frames = int(nm_df["frame"].max()) + 1
            assert len(nm_df) == n_repeats * n_frames, f"Unexpected movie rows: {len(nm_df)} vs {n_repeats}x{n_frames}"
            nm_df.to_csv(os.path.join(s_out, "movie_stimulus_legend.csv"), index=False)
            print(f"  Movie: {n_repeats} repeats x {n_frames} frames (saved movie_stimulus_legend.csv)")

            frame_starts_2d = nm_df["start_time"].values.reshape(n_repeats, n_frames)
            frame_stops_2d = nm_df["stop_time"].values.reshape(n_repeats, n_frames)
            repeat_starts = frame_starts_2d[:, 0]

            # --- Drifting Gratings 75 Repeats ---
            dg_grp = f["intervals"]["drifting_gratings_75_repeats_presentations"]
            dg_df = pd.DataFrame({
                "trial_idx": np.arange(len(dg_grp["start_time"])),
                "start_time": dg_grp["start_time"][:],
                "stop_time": dg_grp["stop_time"][:],
                "orientation": decode_col(dg_grp["orientation"][:]),
                "temporal_frequency": decode_col(dg_grp["temporal_frequency"][:]),
                "spatial_frequency": decode_col(dg_grp["spatial_frequency"][:]),
                "contrast": decode_col(dg_grp["contrast"][:]),
                "stimulus_block": dg_grp["stimulus_block"][:].astype(int),
            })
            # Assign clean discrete condition_id per unique (orientation, temporal_frequency, spatial_frequency, contrast)
            cond_cols = ["orientation", "temporal_frequency", "spatial_frequency", "contrast"]
            dg_df["condition_label"] = dg_df[cond_cols].astype(str).agg("_".join, axis=1)
            unique_conds = sorted(dg_df["condition_label"].unique())
            cond_map = {lbl: i for i, lbl in enumerate(unique_conds)}
            dg_df["condition_id"] = dg_df["condition_label"].map(cond_map)
            dg_df.to_csv(os.path.join(s_out, "gratings_stimulus_legend.csv"), index=False)
            print(f"  Gratings: {len(dg_df)} trials across {len(unique_conds)} conditions (saved gratings_stimulus_legend.csv)")

            # Load spikes for all target units once
            all_target_ids = legend_df["unit_id"].values
            spikes = load_unit_spikes(f, all_target_ids)

            for area in areas:
                area_units = legend_df[legend_df["area"] == area]["unit_id"].values
                print(f"  Area {area} ({len(area_units)} QC units):")

                # Movie: exact frame bins (~33.3 ms, 900 bins) and 20 ms bins (1500 bins)
                c_frame = bin_movie_by_frame_edges(spikes, area_units, frame_starts_2d, frame_stops_2d)
                c_20ms = bin_movie_spikes(spikes, area_units, repeat_starts, n_bins=1500, bin_sec=0.020)

                summarize_binning("Movie frame (~33ms)", c_frame)
                summarize_binning("Movie 20ms", c_20ms)

                np.savez_compressed(
                    os.path.join(s_out, f"{area}_natural_movie.npz"),
                    counts_frame=c_frame,
                    binary_frame=(c_frame >= 1).astype(np.uint8),
                    counts_20ms=c_20ms,
                    binary_20ms=(c_20ms >= 1).astype(np.uint8),
                    unit_ids=area_units,
                    repeat_starts=repeat_starts,
                )

                # Gratings: full trial counts, 250ms evoked counts, and 33.3ms binned trial matrix
                dg_trial, dg_evoked, dg_binned, med_dur = bin_gratings(spikes, area_units, dg_df, bin_sec=1.0 / 30.0)
                summarize_binning(f"Gratings 33ms ({med_dur:.1f}s)", dg_binned)

                np.savez_compressed(
                    os.path.join(s_out, f"{area}_drifting_gratings.npz"),
                    trial_counts=dg_trial,
                    evoked_250ms_counts=dg_evoked,
                    evoked_250ms_binary=(dg_evoked >= 1).astype(np.uint8),
                    binned_33ms_counts=dg_binned,
                    binned_33ms_binary=(dg_binned >= 1).astype(np.uint8),
                    condition_ids=dg_df["condition_id"].values.astype(np.int32),
                    condition_labels=np.array(unique_conds),
                    unit_ids=area_units,
                )


if __name__ == "__main__":
    main()
