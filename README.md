# Neural Population Code Models & Egron (Schneidman Lab Rotation)

Maximum Entropy (Pairwise, Random Projections, Combined, Mixture-of-Experts) and **Egron** (Neural Population Code Thesaurus, following Ganmor, Segev & Schneidman, 2015, *eLife*) models evaluated on synthetic populations, V1/V2 rasters, and Allen Brain Observatory Visual Coding Neuropixels recordings.

## Directory Structure

```text
Learning Assignment/
├── README.md                             # Project overview & directory guide
├── src/                                  # Core reusable Python package
│   ├── __init__.py
│   ├── paths.py                          # Centralized, OS-independent paths anchored to repo root
│   ├── pairwise_model.py                 # Pairwise MaxEnt model (exact Z, MCMC/Gibbs, AIS)
│   ├── rp_model.py                       # Random Projections (RP) MaxEnt model
│   ├── combined_model.py                 # Combined Pairwise + RP MaxEnt model
│   ├── moe_model.py                      # Gated Mixture-of-Experts (Pairwise + RP)
│   ├── Egron.py                          # Unified stimulus-dependent Thesaurus (RP & Pairwise)
│   ├── DataGeneration.py                 # Synthetic distributions, 3rd-degree Boltzmann, V1/V2 loader
│   ├── eval_utils.py                     # Shared held-out LL, checkpoint save/load, & comparison helpers
│   └── plotting.py                       # Unified evaluation dashboards & diagnostic plots
│
├── experiments/                          # Self-contained experiment runners, plots, & checkpoints
│   ├── 01_pairwise/
│   │   ├── run_pairwise_experiments.py   # Pairwise, higher-order, insufficient samples, MCMC/Gibbs
│   │   ├── legacy/                       # Early prototype scripts (independent.py, pairwise_maxent.py)
│   │   └── plots/                        # basic_simulations/, higher_order/, insufficient_samples/, smart_sampling/
│   ├── 02_rp/
│   │   ├── run_rp_experiments.py         # RP & RP-vs-Pairwise benchmarks (synthetic + V1/V2)
│   │   ├── checkpoints/
│   │   └── plots/
│   ├── 03_combined_and_moe/
│   │   ├── run_combined_moe_experiments.py
│   │   ├── checkpoints/                  # Combined & MoE gate checkpoints
│   │   └── plots/                        # combined/, moe/
│   ├── 04_egron_simulated/
│   │   ├── run_egron_simulated.py        # Stimulus-dependent PW & Egron thesaurus validation
│   │   ├── checkpoints/
│   │   └── plots/
│   └── 05_allen/
│       ├── Allen_experiment.py           # Allen Brain Observatory Egron experiments
│       ├── preprocessing/                # extract_allen_for_egron.py, select_20_neurons.py, recreate_gratings_movies.py
│       └── runs/                         # Per-run folders (checkpoints, configs, plots)
│
├── data/                                 # Shared read-only datasets
│   ├── mat/                              # example_spike10.mat, example_spike20.mat, rasters_V1_V2.mat
│   ├── allen_raw/                        # Raw Allen Neuropixels NWB cache & metadata CSVs (~5.3 GB, gitignored — see data/RAW_DATA_GUIDE.md)
│   ├── allen_egron/                      # Preprocessed Egron-ready Allen .npz spike bins & legends (see its README.md)
│   └── RAW_DATA_GUIDE.md                 # Exact Allen Brain Observatory links, sessions, & regeneration instructions
│
├── docs/                                 # Theory notes, math summaries, work plans, drafts
├── Presenting/                           # Slide decks (.pptx, .pdf, .tex)
└── notebooks/                            # Jupyter & Colab notebooks (test.ipynb, colab_runner.ipynb, tutorial)
```

## Path & Import Conventions
* All scripts and notebooks resolve data, plot, and checkpoint directories through `src/paths.py` (`PROJECT_ROOT`-anchored `pathlib.Path` constants), so runs work identically on Windows, Linux, VS Code, and Google Colab regardless of working directory.
* Core modules are imported from `src` (e.g., `from src.Egron import Egron`).
* Notebooks call `from src.paths import ensure_experiment_paths; ensure_experiment_paths()` to import functions directly from any experiment runner (`run_pairwise_experiments`, `run_rp_experiments`, `run_combined_moe_experiments`, `run_egron_simulated`).

## Setup & Additional Resources
* **Install dependencies:**
  ```bash
  pip install -r requirements.txt
  ```
* **Raw Allen data:** Excluded from Git (~5.3 GB). See [`data/RAW_DATA_GUIDE.md`](data/RAW_DATA_GUIDE.md) for exact dataset links, session IDs, and download/regeneration instructions. Preprocessed binned spike matrices (`data/allen_egron/session_*/*.npz`) and trained checkpoints (`*.pt`) are already included in the repo.
* **Plots & Presentations (Google Drive):** Generated `plots/` folders and slide decks (`Presenting/`) are stored externally on Google Drive: `[TODO: paste Google Drive folder link here]`
