"""
Recreate the exact drifting_gratings_75_repeats stimulus movies from Allen Brain
Observatory Visual Coding Neuropixels (functional_connectivity cohort).

Allen generates drifting gratings live in PsychoPy (no pre-rendered .h5 exists on S3).
This script reconstructs:
  1. gratings_conditions.npy : (8, 60, 304, 608) uint8 — all 8 conditions x 2.0s @ 30 Hz
     indexed by condition_id (0..7) matching gratings_stimulus_legend.csv.
  2. gratings_all_8_conditions.mp4 : 24s H.264 video showing all 8 conditions (2s on + 1s gray)
     with parameter labels.
  3. gratings_sample_sequence_779839471.mp4 : 30s H.264 video recreating the first 10 actual
     trials of session_779839471 in exact experimental order and timing (2s on + 1s gray ITI).
"""

import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import subprocess
import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

from src.paths import ALLEN_EGRON_DIR

OUT_DIR = str(ALLEN_EGRON_DIR / "gratings_movies")
LEGEND_PATH = str(ALLEN_EGRON_DIR / "session_779839471" / "gratings_stimulus_legend.csv")

# Allen Brain Observatory monitor geometry (~120 deg horizontal x ~95 deg vertical)
H, W = 304, 608
AZ_SPAN_DEG = 120.0
EL_SPAN_DEG = 95.0
FPS = 30
TRIAL_SEC = 2.0
ITI_SEC = 1.0
N_FRAMES_TRIAL = int(round(TRIAL_SEC * FPS))  # 60
N_FRAMES_ITI = int(round(ITI_SEC * FPS))      # 30


def make_grating_clip(ori_deg, tf_hz, sf_cpd, contrast, n_frames=N_FRAMES_TRIAL, fps=FPS):
    """Generate a (n_frames, H, W) uint8 sinusoidal drifting grating clip."""
    az = np.linspace(-AZ_SPAN_DEG / 2.0, AZ_SPAN_DEG / 2.0, W, dtype=np.float32)
    el = np.linspace(EL_SPAN_DEG / 2.0, -EL_SPAN_DEG / 2.0, H, dtype=np.float32)  # top = +el
    AZ, EL = np.meshgrid(az, el)  # (H, W)

    theta = np.deg2rad(ori_deg)
    # Allen/PsychoPy convention: 0 deg drifts rightward (+az), 90 deg drifts upward (+el)
    proj = AZ * np.cos(theta) + EL * np.sin(theta)  # degrees along drift direction

    t = np.arange(n_frames, dtype=np.float32) / float(fps)  # (n_frames,)
    phase = 2.0 * np.pi * (sf_cpd * proj[None, :, :] - tf_hz * t[:, None, None])
    lum = 127.5 * (1.0 + contrast * np.sin(phase))
    return np.clip(np.round(lum), 0, 255).astype(np.uint8)


def write_h264_mp4(frames_bgr, out_path, fps=FPS):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    h, w = frames_bgr.shape[1], frames_bgr.shape[2]
    cmd = [
        ff, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    _, err = p.communicate(frames_bgr.tobytes())
    if p.returncode != 0:
        raise RuntimeError(err.decode("utf-8", errors="ignore")[-500:])


def add_label(clip_gray, text):
    """Convert (T, H, W) gray to BGR and burn a clean status bar label in top-left."""
    out = np.empty((clip_gray.shape[0], clip_gray.shape[1], clip_gray.shape[2], 3), dtype=np.uint8)
    for i in range(clip_gray.shape[0]):
        bgr = cv2.cvtColor(clip_gray[i], cv2.COLOR_GRAY2BGR)
        cv2.rectangle(bgr, (8, 6), (595, 34), (20, 20, 20), -1)
        cv2.putText(bgr, text, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 1, cv2.LINE_AA)
        out[i] = bgr
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(LEGEND_PATH)
    conds = (
        df[["condition_id", "orientation", "temporal_frequency", "spatial_frequency", "contrast"]]
        .drop_duplicates()
        .sort_values("condition_id")
        .reset_index(drop=True)
    )

    # 1. Build (8, 60, 304, 608) uint8 array of all 8 conditions
    all_clips = np.zeros((len(conds), N_FRAMES_TRIAL, H, W), dtype=np.uint8)
    gray_iti = np.full((N_FRAMES_ITI, H, W), 128, dtype=np.uint8)

    showcase_parts = []
    for _, row in conds.iterrows():
        cid = int(row["condition_id"])
        ori = float(row["orientation"])
        tf = float(row["temporal_frequency"])
        sf = float(row["spatial_frequency"])
        con = float(row["contrast"])

        clip = make_grating_clip(ori, tf, sf, con)
        all_clips[cid] = clip

        lbl = f"cond {cid} | ori={ori:.0f} deg | contrast={con:.1f} | SF={sf} cpd | TF={tf} Hz"
        showcase_parts.append(add_label(clip, lbl))
        showcase_parts.append(add_label(gray_iti, "ITI (gray screen, 1.0 s)"))

    npy_path = os.path.join(OUT_DIR, "gratings_conditions.npy")
    np.save(npy_path, all_clips)
    print(f"Saved {npy_path}: shape={all_clips.shape}, size={os.path.getsize(npy_path)/1e6:.1f} MB")

    # 2. Save 24s showcase MP4 of all 8 conditions
    showcase_mp4 = os.path.join(OUT_DIR, "gratings_all_8_conditions.mp4")
    write_h264_mp4(np.concatenate(showcase_parts, axis=0), showcase_mp4)
    print(f"Saved {showcase_mp4}: size={os.path.getsize(showcase_mp4)/1e6:.2f} MB")

    # 3. Save 30s MP4 recreating the first 10 actual trials of session_779839471
    seq_parts = []
    for t_idx, row in df.head(10).iterrows():
        cid = int(row["condition_id"])
        ori = float(row["orientation"])
        con = float(row["contrast"])
        t0 = float(row["start_time"])
        lbl = f"trial {t_idx} (t={t0:.1f}s) | cond {cid} | ori={ori:.0f} deg | contrast={con:.1f}"
        seq_parts.append(add_label(all_clips[cid], lbl))
        seq_parts.append(add_label(gray_iti, f"ITI after trial {t_idx} (1.0 s)"))

    seq_mp4 = os.path.join(OUT_DIR, "gratings_sample_sequence_779839471.mp4")
    write_h264_mp4(np.concatenate(seq_parts, axis=0), seq_mp4)
    print(f"Saved {seq_mp4}: size={os.path.getsize(seq_mp4)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
