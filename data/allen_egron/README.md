# data/allen_egron (Allen Brain Observatory — Egron-Ready Dataset)

Clean, self-contained dataset extracted from the **Allen Brain Observatory — Visual Coding Neuropixels (`functional_connectivity` cohort)** for testing `Egron` (Neural Population Code Thesaurus).

* **Raw NWB cache:** `../allen_raw/ecephys-cache/` (needed when re-binning spikes or adding brain areas/sessions; can be deleted once no longer needed).
* **Preprocessing scripts:** `../../experiments/05_allen/preprocessing/` (`extract_allen_for_egron.py`, `select_20_neurons.py`, `recreate_gratings_movies.py`).

## Folder Structure

```text
data/allen_egron/
├── README.md                                  # This guide
├── rf_coverage_top20.png                      # RF coverage verification for the N=20 subsets
├── movie/
│   ├── natural_movie_1.npy                    # (900, 304, 608) uint8 grayscale movie (30 Hz, 30 s)
│   └── natural_movie_1.mp4                    # Playable H.264 preview
├── gratings_movies/
│   ├── gratings_conditions.npy                # (8, 60, 304, 608) uint8 — 8 conditions x 2.0 s @ 30 Hz
│   ├── gratings_all_8_conditions.mp4          # Playable showcase of all 8 conditions
│   └── gratings_sample_sequence_779839471.mp4 # Sample trial sequence from session_779839471
├── session_779839471/                         # Mouse #1 (wt/wt) — V1 (VISp, 140u) + Thalamus (LGd, 74u)
│   ├── units_legend.csv                       # All 214 QC units with RF coordinates, FR, SNR
│   ├── movie_stimulus_legend.csv              # 60 repeats x 900 frames (repeat_idx, frame, start_time, stop_time)
│   ├── gratings_stimulus_legend.csv           # 600 trials = 8 conditions x 75 repeats (orientation, TF, SF, contrast)
│   ├── VISp_natural_movie.npz                 # All 140 V1 units
│   ├── VISp_drifting_gratings.npz             # All 140 V1 units
│   ├── LGd_natural_movie.npz                  # All 74 dLGN (thalamus) units
│   ├── LGd_drifting_gratings.npz              # All 74 dLGN (thalamus) units
│   ├── VISp_top20_fullscreen_natural_movie.npz
│   ├── VISp_top20_fullscreen_drifting_gratings.npz
│   ├── VISp_top20_fullscreen_legend.csv
│   ├── LGd_top20_fullscreen_natural_movie.npz
│   ├── LGd_top20_fullscreen_drifting_gratings.npz
│   └── LGd_top20_fullscreen_legend.csv
└── session_794812542/                         # Mouse #2 (Sst-IRES-Cre/Ai32) — V1 (VISp, 131u, mean SNR 3.49)
    ├── units_legend.csv
    ├── movie_stimulus_legend.csv
    ├── gratings_stimulus_legend.csv
    ├── VISp_natural_movie.npz
    ├── VISp_drifting_gratings.npz
    ├── VISp_top20_fullscreen_natural_movie.npz
    ├── VISp_top20_fullscreen_drifting_gratings.npz
    └── VISp_top20_fullscreen_legend.csv
```

## Keys Inside Each `.npz` File

### `<AREA>_natural_movie.npz` (and `<AREA>_top20_fullscreen_natural_movie.npz`)
* `binary_frame`: `(900, 60, N)` `uint8` — exact 1-frame bins (~33.3 ms), `1` if $\ge 1$ spike in frame else `0`
* `counts_frame`: `(900, 60, N)` `uint8` — raw spike counts per frame
* `binary_20ms`: `(1500, 60, N)` `uint8` — fixed 20 ms bins across the 30 s movie
* `counts_20ms`: `(1500, 60, N)` `uint8` — raw spike counts per 20 ms bin
* `unit_ids`: `(N,)` `int64` — matches `unit_id` in `units_legend.csv`
* `repeat_starts`: `(60,)` `float64` — NWB start timestamp (seconds) of each movie repeat
* *(Top-20 files also include `azimuth_rf`, `elevation_rf`, `area_rf`, `movie_rel_frame`.)*

### `<AREA>_drifting_gratings.npz` (and `<AREA>_top20_fullscreen_drifting_gratings.npz`)
* `binned_33ms_binary`: `(600, 60, N)` `uint8` — 600 trials × 60 bins (33.3 ms over 2 s trial) × $N$ units
* `binned_33ms_counts`: `(600, 60, N)` `uint8`
* `evoked_250ms_binary` / `evoked_250ms_counts`: `(600, N)` — evoked window `[+50 ms, +300 ms]` post-onset
* `trial_counts`: `(600, N)` `uint16` — full 2 s trial spike count
* `condition_ids`: `(600,)` `int32` — discrete condition index `0..7` (75 repeats per condition)
* `condition_labels`: `(8,)` `str` — `orientation_TF_SF_contrast` for each condition
* `unit_ids`: `(N,)` `int64`

## Empirical Binning Statistics (Binarization Check)

| Session & Area | Bin Size | Tensor Shape | $P(k \ge 1)$ | $P(k \ge 2)$ | $P(k \ge 2 \mid k \ge 1)$ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `779839471` — **V1 (`VISp`, 140u)** | 33.3 ms (frame) | `(900, 60, 140)` | 13.24% | 2.33% | 17.62% |
| `779839471` — **V1 (`VISp`, 140u)** | 20 ms | `(1500, 60, 140)` | 8.77% | 0.86% | 9.81% |
| `779839471` — **Thalamus (`LGd`, 74u)** | 33.3 ms (frame) | `(900, 60, 74)` | 24.56% | 6.43% | 26.19% |
| `779839471` — **Thalamus (`LGd`, 74u)** | 20 ms | `(1500, 60, 74)` | 16.80% | 2.75% | 16.37% |
| `794812542` — **V1 (`VISp`, 131u)** | 33.3 ms (frame) | `(900, 60, 131)` | 11.18% | 2.68% | 24.00% |
| `794812542` — **V1 (`VISp`, 131u)** | 20 ms | `(1500, 60, 131)` | 7.66% | 1.09% | 14.23% |

## Quick Load Example

```python
import numpy as np
import pandas as pd
from src.paths import ALLEN_EGRON_DIR

# Load Thalamus (LGd) or V1 (VISp) natural movie responses
d = np.load(ALLEN_EGRON_DIR / "session_779839471" / "LGd_natural_movie.npz")
X_20ms = d["binary_20ms"]      # shape: (1500 stimuli, 60 repeats, 74 neurons)
X_frame = d["binary_frame"]    # shape: (900 stimuli, 60 repeats, 74 neurons)
unit_ids = d["unit_ids"]

legend = pd.read_csv(ALLEN_EGRON_DIR / "session_779839471" / "units_legend.csv")
movie = np.load(ALLEN_EGRON_DIR / "movie" / "natural_movie_1.npy")  # (900, 304, 608)
```
