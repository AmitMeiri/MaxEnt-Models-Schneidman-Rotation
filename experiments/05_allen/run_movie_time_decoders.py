"""
Control experiment testing whether natural movie frame decoding relies on smooth
"time-neurons" (monotonically/linearly encoding elapsed movie time) versus
frame-specific population patterns.

Trains two direct continuous time decoders on the exact same train/test repeat split
as `run_allen_natural_movie`:
  1. `LinearTimeDecoder` (single linear layer + sigmoid -> normalized time in [0, 1])
  2. `MLPTimeDecoder` (2-layer MLP + sigmoid -> normalized time in [0, 1])

Optionally loads the matching saved Full Egron checkpoint for a side-by-side 3-panel
reconstruction + accuracy bar chart using `plot_movie_frame_decoder`.
"""

import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_EXP_ALLEN = Path(__file__).resolve().parent
if str(_EXP_ALLEN) not in sys.path:
    sys.path.insert(0, str(_EXP_ALLEN))

import numpy as np
import torch

from Allen_experiment import _load_or_preprocess_natural_movie, _validate_experiment_args
from Allen_plotting import plot_movie_frame_decoder
from src.Egron import Egron
from src.linear_time_decoder import LinearTimeDecoder
from src.mlp_time_decoder import MLPTimeDecoder
from src.paths import ALLEN_RUNS_DIR


def _compute_frame_metrics(preds, true_frames, n_stimuli, n_test_repeats, bin_sec):
    """Compute exact, ±3, ±5, ±10 frame accuracies, MAE, MedAE, Pearson r, and median/IQR curves."""
    abs_err = np.abs(preds - true_frames)
    pred_2d = preds.reshape(n_stimuli, n_test_repeats)
    return {
        "preds": preds,
        "exact_acc": float(np.mean(abs_err == 0)),
        "acc_tol3": float(np.mean(abs_err <= 3)),
        "acc_tol5": float(np.mean(abs_err <= 5)),
        "acc_tol10": float(np.mean(abs_err <= 10)),
        "mae_frames": float(np.mean(abs_err)),
        "mae_sec": float(np.mean(abs_err)) * float(bin_sec),
        "median_ae_frames": float(np.median(abs_err)),
        "pearson_r": float(np.corrcoef(true_frames, preds)[0, 1]) if np.std(preds) > 0 else 0.0,
        "median_recon": np.median(pred_2d, axis=1),
        "mean_recon": np.mean(pred_2d, axis=1),
        "q25_recon": np.percentile(pred_2d, 25, axis=1),
        "q75_recon": np.percentile(pred_2d, 75, axis=1),
    }


def run_movie_time_decoders(
    recording_site="VISp",
    n_neurons=200,
    bin_size=33.3,
    session_id=779839471,
    movie_duration_sec=15.0,
    train_ratio=0.8,
    seed=42,
    hidden_dim=128,
    epochs=35,
    compare_egron_submodel="rp",
    egron_n_projections=500,
    show=False,
):
    """
    Train LinearTimeDecoder and MLPTimeDecoder on the exact same natural movie
    train/test split as `run_allen_natural_movie`, save checkpoints, and plot
    the standard single-frame reconstruction & accuracy comparison figure.
    """
    bin_tag, bin_sec = _validate_experiment_args(recording_site, "rp", bin_size)
    data_by_stim, _, n_bins = _load_or_preprocess_natural_movie(
        session_id=session_id,
        recording_site=recording_site,
        n_neurons=n_neurons,
        bin_tag=bin_tag,
        bin_sec=bin_sec,
        movie_duration_sec=movie_duration_sec,
    )
    n_stimuli, n_repeats, actual_n_neurons = data_by_stim.shape

    # Exact same repeat split as `run_allen_natural_movie`
    rng = np.random.default_rng(seed)
    repeat_perm = rng.permutation(n_repeats)
    n_train = max(1, min(n_repeats - 1, int(round(train_ratio * n_repeats))))
    train_data = data_by_stim[:, np.sort(repeat_perm[:n_train]), :]
    test_data = data_by_stim[:, np.sort(repeat_perm[n_train:]), :]
    n_test_repeats = test_data.shape[1]

    r_train = train_data.reshape(-1, actual_n_neurons).astype(np.float32)
    t_train = np.repeat(np.linspace(0.0, 1.0, n_stimuli, dtype=np.float32), n_train)

    r_test = test_data.reshape(-1, actual_n_neurons).astype(np.float32)
    true_frames = np.repeat(np.arange(n_stimuli, dtype=np.int64), n_test_repeats)

    dur_tag = f"{movie_duration_sec:g}s" if movie_duration_sec is not None else "full"
    split_pct = int(round(train_ratio * 100))
    out_dir = (
        ALLEN_RUNS_DIR
        / "time_decoders"
        / f"movie_s{session_id}_{recording_site}_N{actual_n_neurons}_{bin_tag}_{dur_tag}_tr{split_pct}"
    )
    os.makedirs(out_dir, exist_ok=True)

    # 1. Linear Perceptron Time Decoder
    lin_model = LinearTimeDecoder(n_neurons=actual_n_neurons)
    lin_hist = lin_model.fit(r_train, t_train, epochs=epochs, seed=seed)
    pred_lin = lin_model.predict_frames(r_test, n_stimuli=n_stimuli)
    torch.save(lin_model.state_dict(), out_dir / "linear_time_decoder.pt")

    # 2. 2-Layer MLP Time Decoder
    mlp_model = MLPTimeDecoder(n_neurons=actual_n_neurons, hidden_dim=hidden_dim)
    mlp_hist = mlp_model.fit(r_train, t_train, epochs=epochs, seed=seed)
    pred_mlp = mlp_model.predict_frames(r_test, n_stimuli=n_stimuli)
    torch.save(mlp_model.state_dict(), out_dir / "mlp_time_decoder.pt")

    decoder_specs = [
        (
            "Linear Perceptron\n(0–1 time)",
            "purple",
            _compute_frame_metrics(pred_lin, true_frames, n_stimuli, n_test_repeats, bin_sec),
        ),
        (
            f"2-Layer MLP\n(H={hidden_dim}, 0–1 time)",
            "darkorange",
            _compute_frame_metrics(pred_mlp, true_frames, n_stimuli, n_test_repeats, bin_sec),
        ),
    ]

    # 3. Optional Full Egron baseline on the exact same test split (if checkpoint exists)
    if compare_egron_submodel is not None:
        egron_run_dir = (
            ALLEN_RUNS_DIR
            / f"movie_s{session_id}_{recording_site}_N{actual_n_neurons}_{bin_tag}_{dur_tag}_tr{split_pct}_{compare_egron_submodel}"
        )
        if compare_egron_submodel == "rp":
            ckpt_name = f"egron_rp_N{actual_n_neurons}_S{n_stimuli}_M{egron_n_projections}_indeg7.pt"
        elif compare_egron_submodel == "pairwise":
            ckpt_name = f"egron_pw_N{actual_n_neurons}_S{n_stimuli}.pt"
        else:
            ckpt_name = f"egron_ind_N{actual_n_neurons}_S{n_stimuli}.pt"
        ckpt_path = egron_run_dir / "checkpoints" / ckpt_name
        if ckpt_path.exists():
            egron = Egron.load_model(str(ckpt_path))
            r_t = torch.as_tensor(r_test, dtype=torch.float32, device=egron.device)
            unique_r, inv_idx = torch.unique(r_t, dim=0, return_inverse=True)
            with torch.no_grad():
                P_u = egron.compute_posterior_s_given_r(unique_r).detach().cpu().numpy()
            pred_egron = np.argmax(P_u, axis=1)[inv_idx.detach().cpu().numpy()]
            decoder_specs.append((
                f"Full Egron\n({compare_egron_submodel.upper()}, unclustered)",
                "steelblue",
                _compute_frame_metrics(pred_egron, true_frames, n_stimuli, n_test_repeats, bin_sec),
            ))

    save_path = out_dir / "time_decoders_vs_egron_reconstruction.png"
    plot_movie_frame_decoder(
        decoder_specs=decoder_specs,
        true_frames=true_frames,
        n_stimuli=n_stimuli,
        bin_sec=bin_sec,
        save_path=save_path,
        title=(
            f"Time-Neuron Control vs. Full Egron — {recording_site} "
            f"(N={actual_n_neurons}, {dur_tag}, 0–1 Time Regression)"
        ),
        show=show,
    )

    print(
        f"\n=== Time-Decoder Control: {recording_site} (N={actual_n_neurons}, "
        f"|S|={n_stimuli}, test repeats={n_test_repeats}) ==="
    )
    for lbl, _, m in decoder_specs:
        name = lbl.replace("\n", " ")
        print(
            f"  {name:34s} | Exact={100*m['exact_acc']:5.1f}% | "
            f"±3fr={100*m['acc_tol3']:5.1f}% | ±5fr={100*m['acc_tol5']:5.1f}% | "
            f"±10fr={100*m['acc_tol10']:5.1f}% | MAE={m['mae_frames']:5.1f} fr ({m['mae_sec']:.2f}s) | "
            f"MedAE={m['median_ae_frames']:5.1f} fr | r={m['pearson_r']:.3f}"
        )
    print(f"  Saved plot: {save_path}")

    return {
        "out_dir": out_dir,
        "save_path": save_path,
        "linear_history": lin_hist,
        "mlp_history": mlp_hist,
        "metrics": {lbl.replace("\n", " "): m for lbl, _, m in decoder_specs},
    }


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    for site, n_n in [("VISp", 200), ("VISp", 74), ("LGd", 74)]:
        run_movie_time_decoders(
            recording_site=site,
            n_neurons=n_n,
            bin_size=33.3,
            movie_duration_sec=15.0,
            train_ratio=0.8,
            seed=42,
            compare_egron_submodel="rp",
            egron_n_projections=500,
            show=False,
        )
