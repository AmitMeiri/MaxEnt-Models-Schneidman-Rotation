"""
Select N=20 reliable, visually-driven neurons that maximally cover the movie screen
(using farthest-point sampling in RF space among high-reliability units) for:
  - session_779839471 / VISp (V1)
  - session_779839471 / LGd  (Thalamus / dLGN)
  - session_794812542 / VISp (V1)

Saves ready-to-use N=20 .npz files (for exact 2^20 Egron), legends, and a visual
RF-coverage plot overlaid on a frame of natural_movie_1.
"""

import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from src.paths import ALLEN_EGRON_DIR

OUT_DIR = str(ALLEN_EGRON_DIR)
N_SELECT = 20

TARGETS = [
    (779839471, "VISp"),
    (779839471, "LGd"),
    (794812542, "VISp"),
]


def split_half_reliability(counts_3d):
    """
    Compute odd-vs-even repeat Pearson correlation of the trial-averaged PSTH
    for each neuron. counts_3d has shape (n_bins, n_repeats, n_units).
    """
    psth_odd = counts_3d[:, 0::2, :].mean(axis=1)   # (n_bins, n_units)
    psth_even = counts_3d[:, 1::2, :].mean(axis=1)  # (n_bins, n_units)
    n_units = counts_3d.shape[2]
    rel = np.zeros(n_units, dtype=np.float64)
    for i in range(n_units):
        a, b = psth_odd[:, i], psth_even[:, i]
        if a.std() > 0 and b.std() > 0:
            rel[i] = np.corrcoef(a, b)[0, 1]
    return rel


def farthest_point_select(coords, scores, k=20):
    """
    Greedy farthest-point sampling in 2D RF coordinates (azimuth, elevation).
    Starts from the highest-scoring (most reliable) unit, then iteratively picks
    the candidate maximizing min-distance to already-selected RFs (with a tiny
    tie-breaker toward higher reliability).
    """
    n = len(coords)
    if n <= k:
        return np.arange(n)
    selected = [int(np.argmax(scores))]
    min_dist = np.full(n, np.inf)
    for _ in range(k - 1):
        last = coords[selected[-1]]
        d = np.hypot(coords[:, 0] - last[0], coords[:, 1] - last[1])
        min_dist = np.minimum(min_dist, d)
        min_dist[selected] = -1.0
        # Slight tie-break by reliability when two units share an identical grid RF center
        obj = min_dist + 1e-3 * scores
        obj[selected] = -1.0
        selected.append(int(np.argmax(obj)))
    return np.array(selected, dtype=int)


def main():
    movie = np.load(os.path.join(OUT_DIR, "movie", "natural_movie_1.npy"))
    sample_frame = movie[300]  # representative mid-movie frame

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)

    for ax, (sid, area) in zip(axes, TARGETS):
        s_dir = os.path.join(OUT_DIR, f"session_{sid}")
        legend = pd.read_csv(os.path.join(s_dir, "units_legend.csv"))
        legend_area = legend[legend["area"] == area].reset_index(drop=True)

        nm = np.load(os.path.join(s_dir, f"{area}_natural_movie.npz"))
        dg = np.load(os.path.join(s_dir, f"{area}_drifting_gratings.npz"))

        # Verify unit order matches legend_area
        assert np.array_equal(nm["unit_ids"], legend_area["unit_id"].values)

        rel_frame = split_half_reliability(nm["counts_frame"])
        rel_20ms = split_half_reliability(nm["counts_20ms"])
        p_fire_frame = nm["binary_frame"].mean(axis=(0, 1))
        p_fire_20ms = nm["binary_20ms"].mean(axis=(0, 1))

        legend_area["movie_rel_frame"] = np.round(rel_frame, 4)
        legend_area["movie_rel_20ms"] = np.round(rel_20ms, 4)
        legend_area["p_fire_frame"] = np.round(p_fire_frame, 4)
        legend_area["p_fire_20ms"] = np.round(p_fire_20ms, 4)

        # Candidate pool: valid RF coordinates + significant RF (p < 0.05) + reliable movie response
        valid_rf = (
            legend_area["azimuth_rf"].notna()
            & legend_area["elevation_rf"].notna()
            & (legend_area["p_value_rf"] < 0.05)
            & (legend_area["movie_rel_frame"] > 0.15)
            & (legend_area["p_fire_frame"] >= 0.02)
            & (legend_area["p_fire_frame"] <= 0.65)
        )
        cand_idx = np.where(valid_rf.values)[0]

        # If fewer than 30 candidates, relax reliability threshold slightly so FPS has room to cover the screen
        if len(cand_idx) < max(N_SELECT + 10, 30):
            valid_rf = (
                legend_area["azimuth_rf"].notna()
                & legend_area["elevation_rf"].notna()
                & (legend_area["p_value_rf"] < 0.10)
                & (legend_area["p_fire_frame"] >= 0.02)
            )
            cand_idx = np.where(valid_rf.values)[0]

        # Keep top ~45 candidates by movie reliability so we only spread across strong visual neurons
        if len(cand_idx) > 45:
            order = np.argsort(rel_frame[cand_idx])[::-1][:45]
            cand_idx = cand_idx[order]

        coords = legend_area.loc[cand_idx, ["azimuth_rf", "elevation_rf"]].values.astype(float)
        scores = rel_frame[cand_idx]
        picked_local = farthest_point_select(coords, scores, k=N_SELECT)
        picked_idx = cand_idx[picked_local]

        # Sort picked neurons cleanly by azimuth then elevation
        sub = legend_area.iloc[picked_idx].copy()
        sub["orig_area_idx"] = picked_idx
        sub = sub.sort_values(["azimuth_rf", "elevation_rf"]).reset_index(drop=True)
        final_idx = sub["orig_area_idx"].values

        # Save N=20 legend
        sub.to_csv(os.path.join(s_dir, f"{area}_top20_fullscreen_legend.csv"), index=False)

        # Save N=20 natural movie npz
        np.savez_compressed(
            os.path.join(s_dir, f"{area}_top20_fullscreen_natural_movie.npz"),
            counts_frame=nm["counts_frame"][:, :, final_idx],
            binary_frame=nm["binary_frame"][:, :, final_idx],
            counts_20ms=nm["counts_20ms"][:, :, final_idx],
            binary_20ms=nm["binary_20ms"][:, :, final_idx],
            unit_ids=nm["unit_ids"][final_idx],
            repeat_starts=nm["repeat_starts"],
            azimuth_rf=sub["azimuth_rf"].values,
            elevation_rf=sub["elevation_rf"].values,
            area_rf=sub["area_rf"].values,
            movie_rel_frame=sub["movie_rel_frame"].values,
        )

        # Save N=20 drifting gratings npz
        np.savez_compressed(
            os.path.join(s_dir, f"{area}_top20_fullscreen_drifting_gratings.npz"),
            trial_counts=dg["trial_counts"][:, final_idx],
            evoked_250ms_counts=dg["evoked_250ms_counts"][:, final_idx],
            evoked_250ms_binary=dg["evoked_250ms_binary"][:, final_idx],
            binned_33ms_counts=dg["binned_33ms_counts"][:, :, final_idx],
            binned_33ms_binary=dg["binned_33ms_binary"][:, :, final_idx],
            condition_ids=dg["condition_ids"],
            condition_labels=dg["condition_labels"],
            unit_ids=dg["unit_ids"][final_idx],
            azimuth_rf=sub["azimuth_rf"].values,
            elevation_rf=sub["elevation_rf"].values,
        )

        bf = nm["binary_frame"][:, :, final_idx]
        b20 = nm["binary_20ms"][:, :, final_idx]
        cf = nm["counts_frame"][:, :, final_idx]
        c20 = nm["counts_20ms"][:, :, final_idx]
        print(
            f"session_{sid} / {area} (N={len(final_idx)} from {len(cand_idx)} candidates):\n"
            f"  RF span: az=[{sub['azimuth_rf'].min():.1f}, {sub['azimuth_rf'].max():.1f}] deg, "
            f"el=[{sub['elevation_rf'].min():.1f}, {sub['elevation_rf'].max():.1f}] deg\n"
            f"  Movie reliability (split-half r): med={sub['movie_rel_frame'].median():.2f}, "
            f"range=[{sub['movie_rel_frame'].min():.2f}, {sub['movie_rel_frame'].max():.2f}]\n"
            f"  Frame (33ms): P(k>=1)={100*bf.mean():.1f}%, P(k>=2)={100*(cf>=2).mean():.2f}% | "
            f"20ms: P(k>=1)={100*b20.mean():.1f}%, P(k>=2)={100*(c20>=2).mean():.2f}%"
        )

        # Plot RF centers & approximate radii over the movie frame
        # Allen Gabor grid spans roughly azimuth [0, 90] deg and elevation [-40, 50] deg on the monitor
        ax.imshow(sample_frame, cmap="gray", extent=[-10, 100, -45, 55], origin="upper", alpha=0.85)
        # Plot all candidate RFs faintly
        all_rf = legend_area.dropna(subset=["azimuth_rf", "elevation_rf"])
        ax.scatter(all_rf["azimuth_rf"], all_rf["elevation_rf"], s=14, c="white", alpha=0.35, label="Other QC units")
        # Plot selected 20 RFs with approximate circle from area_rf
        for idx_i, row in sub.iterrows():
            r_deg = np.sqrt(max(float(row["area_rf"]), 50.0) / np.pi) if pd.notna(row["area_rf"]) else 8.0
            circ = Circle((row["azimuth_rf"], row["elevation_rf"]), radius=r_deg,
                          fill=False, edgecolor="#00e5ff", linewidth=1.1, alpha=0.75)
            ax.add_patch(circ)
        sc = ax.scatter(
            sub["azimuth_rf"], sub["elevation_rf"],
            c=sub["movie_rel_frame"], cmap="plasma", vmin=0.1, vmax=0.85,
            s=45, edgecolors="white", linewidths=0.7, zorder=5, label="Selected 20"
        )
        ax.set_title(f"session_{sid} — {area} (20 units)\nmed rel r={sub['movie_rel_frame'].median():.2f}")
        ax.set_xlabel("Azimuth (deg)")
        ax.set_ylabel("Elevation (deg)")
        ax.set_xlim(-10, 100)
        ax.set_ylim(-45, 55)

    cbar = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("Movie split-half reliability (r)")
    plot_path = os.path.join(OUT_DIR, "rf_coverage_top20.png")
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved RF coverage plot: {plot_path}")


if __name__ == "__main__":
    main()
