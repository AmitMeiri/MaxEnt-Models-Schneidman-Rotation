"""
Centralized, OS- and working-directory-independent paths for the Learning Assignment project.

All paths are anchored to `PROJECT_ROOT` (the parent of `src/`), so scripts and notebooks
work identically on Windows, Linux, VS Code, and Google Colab regardless of CWD.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Data directories ---
DATA_DIR = PROJECT_ROOT / "data"
MAT_DATA_DIR = DATA_DIR / "mat"
ALLEN_RAW_DIR = DATA_DIR / "allen_raw"
ALLEN_ECEPHYS_CACHE_DIR = ALLEN_RAW_DIR / "ecephys-cache"
ALLEN_EGRON_DIR = DATA_DIR / "allen_egron"

# --- Documentation, presentations, notebooks ---
DOCS_DIR = PROJECT_ROOT / "docs"
PRESENTING_DIR = PROJECT_ROOT / "Presenting"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# --- Experiments ---
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# 01: Pairwise model (basic simulations, higher-order, insufficient samples, smart sampling)
EXP_PAIRWISE_DIR = EXPERIMENTS_DIR / "01_pairwise"
PAIRWISE_PLOTS_DIR = EXP_PAIRWISE_DIR / "plots"
PAIRWISE_BASIC_PLOTS_DIR = PAIRWISE_PLOTS_DIR / "basic_simulations"
PAIRWISE_HIGHER_ORDER_PLOTS_DIR = PAIRWISE_PLOTS_DIR / "higher_order"
PAIRWISE_INSUFFICIENT_PLOTS_DIR = PAIRWISE_PLOTS_DIR / "insufficient_samples"
PAIRWISE_SMART_SAMPLING_PLOTS_DIR = PAIRWISE_PLOTS_DIR / "smart_sampling"

# 02: Random Projections (RP) model
EXP_RP_DIR = EXPERIMENTS_DIR / "02_rp"
RP_PLOTS_DIR = EXP_RP_DIR / "plots"
RP_CHECKPOINTS_DIR = EXP_RP_DIR / "checkpoints"

# 03: Combined & Mixture-of-Experts (MoE) models
EXP_COMBINED_MOE_DIR = EXPERIMENTS_DIR / "03_combined_and_moe"
COMBINED_MOE_CHECKPOINTS_DIR = EXP_COMBINED_MOE_DIR / "checkpoints"
COMBINED_PLOTS_DIR = EXP_COMBINED_MOE_DIR / "plots" / "combined"
MOE_PLOTS_DIR = EXP_COMBINED_MOE_DIR / "plots" / "moe"

# 04: Egron / Thesaurus (simulated stimulus-dependent data)
EXP_EGRON_SIM_DIR = EXPERIMENTS_DIR / "04_egron_simulated"
EGRON_SIM_PLOTS_DIR = EXP_EGRON_SIM_DIR / "plots"
EGRON_SIM_CHECKPOINTS_DIR = EXP_EGRON_SIM_DIR / "checkpoints"

# 05: Allen Brain Observatory Neuropixels experiments
EXP_ALLEN_DIR = EXPERIMENTS_DIR / "05_allen"
ALLEN_PREPROCESSING_DIR = EXP_ALLEN_DIR / "preprocessing"
_COLAB_DRIVE_SYNC_DIR = Path("/content/drive/MyDrive/DriveSchneidmannSync")
if _COLAB_DRIVE_SYNC_DIR.exists():
    # Persist Allen checkpoints (including .partial.pt) & plots directly to Drive on Colab
    # so a kernel/VM disconnect never loses training progress.
    ALLEN_RUNS_DIR = _COLAB_DRIVE_SYNC_DIR / "experiments" / "05_allen" / "runs"
else:
    ALLEN_RUNS_DIR = EXP_ALLEN_DIR / "runs"


def ensure_project_root_on_path() -> Path:
    """Ensure PROJECT_ROOT is on sys.path (useful for scripts and notebooks)."""
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return PROJECT_ROOT


def ensure_experiment_paths() -> Path:
    """Add PROJECT_ROOT and experiment script folders to sys.path for notebooks."""
    ensure_project_root_on_path()
    for exp_dir in (
        EXP_PAIRWISE_DIR,
        EXP_PAIRWISE_DIR / "legacy",
        EXP_RP_DIR,
        EXP_COMBINED_MOE_DIR,
        EXP_EGRON_SIM_DIR,
        EXP_ALLEN_DIR,
    ):
        s = str(exp_dir)
        if s not in sys.path:
            sys.path.append(s)
    return PROJECT_ROOT
