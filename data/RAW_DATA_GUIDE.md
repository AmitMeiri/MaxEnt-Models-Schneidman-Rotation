# Raw Data Guide — Allen Brain Observatory (Visual Coding Neuropixels)

This repository **includes** the preprocessed, binned spike matrices (`data/allen_egron/session_*/*.npz`), stimulus/unit legends (`*.csv`), small preview videos, and trained model checkpoints (`*.pt`), so you can reproduce all model fits and analyses immediately without downloading raw recordings.

The **raw NWB recordings and full movie arrays (~5.5 GB total)** are excluded via `.gitignore`:
- `data/allen_raw/` (~5.3 GB)
- `data/allen_egron/movie/natural_movie_1.npy` (~159 MB)
- `data/allen_egron/gratings_movies/gratings_conditions.npy` (~85 MB)

This guide explains exactly where the raw data comes from and how to download and regenerate those files.

---

## 1. Dataset Source & Links

- **Dataset:** Allen Brain Observatory — Visual Coding Neuropixels (`functional_connectivity` cohort)
- **Portal:** https://portal.brain-map.org/explore/circuits/visual-coding-neuropixels
- **Documentation & Tutorials (AllenSDK):** https://allensdk.readthedocs.io/en/latest/visual_coding_neuropixels.html
- **AWS Open Data Registry (S3):** https://registry.opendata.aws/allen-brain-observatory/ (bucket: `s3://allen-brain-observatory/visual-coding-neuropixels/`)
- **Reference Paper:** Siegle et al. (2021), *Survey of spiking in the mouse visual system reveals functional hierarchy*, Nature 592, 86–92. https://doi.org/10.1038/s41586-020-03171-x

---

## 2. Exact Sessions Used

| Session ID | Cohort | Genotype | Brain Areas Extracted | QC Units |
| :--- | :--- | :--- | :--- | :--- |
| `779839471` | `functional_connectivity` | wt/wt | `VISp` (V1), `LGd` (dLGN / Thalamus) | 140 `VISp`, 74 `LGd` |
| `794812542` | `functional_connectivity` | Sst-IRES-Cre/Ai32 | `VISp` (V1) | 131 `VISp` |

**Unit Quality Control (QC) Filters** (applied in `experiments/05_allen/preprocessing/extract_allen_for_egron.py`):
- `isi_violations < 0.5`
- `amplitude_cutoff < 0.1`
- `presence_ratio > 0.9`

**Stimulus Intervals Used:**
- `natural_movie_one_more_repeats_presentations` (60 repeats × 900 frames, 30 Hz, 30 s)
- `drifting_gratings_75_repeats_presentations` (600 trials = 8 conditions × 75 repeats, 2.0 s per trial)

---

## 3. Downloading the Raw Data (with AllenSDK)

Install `allensdk` (plus `h5py` if needed):

```bash
pip install allensdk h5py
```

Then run this Python snippet from the **repository root** to download the metadata CSVs, both session NWB files, and the `natural_movie_1.h5` template into `data/allen_raw/ecephys-cache/`:

```python
from pathlib import Path
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache

cache_dir = Path("data/allen_raw/ecephys-cache")
cache_dir.mkdir(parents=True, exist_ok=True)
manifest_path = cache_dir / "manifest.json"

cache = EcephysProjectCache.from_warehouse(manifest=str(manifest_path))

# 1. Global metadata tables
sessions = cache.get_session_table()
probes = cache.get_probes()
channels = cache.get_channels()
units = cache.get_units()
analysis_metrics = cache.get_unit_analysis_metrics_by_session_type("functional_connectivity")

# 2. Raw NWB files for the two sessions used (~2.5 GB each)
for session_id in [779839471, 794812542]:
    cache.get_session_data(session_id)

# 3. Natural Movie One stimulus template (.h5, ~159 MB)
cache.get_natural_movie_template(1)
```

> **Note on file naming:** `extract_allen_for_egron.py` expects the following layout under `data/allen_raw/ecephys-cache/`:
> ```text
> data/allen_raw/ecephys-cache/
> ├── channels.csv                                  (~6.3 MB)
> ├── functional_connectivity_analysis_metrics.csv  (~30.0 MB)
> ├── probes.csv                                    (~0.03 MB)
> ├── sessions.csv                                  (~0.01 MB)
> ├── units.csv                                     (~49.1 MB)
> ├── natural_movie_templates/
> │   └── natural_movie_1.h5                        (~158.6 MB)
> ├── session_779839471/
> │   └── session_779839471.nwb                     (~2.59 GB)
> └── session_794812542/
>     └── session_794812542.nwb                     (~2.47 GB)
> ```
> If AllenSDK saves `functional_connectivity_analysis_metrics.csv` under a slightly different filename (e.g. inside a subfolder or as `analysis_metrics_functional_connectivity.csv`), copy or export that DataFrame to `data/allen_raw/ecephys-cache/functional_connectivity_analysis_metrics.csv`.

---

## 4. Regenerating the Binned Matrices & Stimulus Arrays

Once the raw files are in `data/allen_raw/ecephys-cache/`, run from the repository root:

```bash
# 1. Extract binned spike .npz tensors, CSV legends, and movie/natural_movie_1.npy
python experiments/05_allen/preprocessing/extract_allen_for_egron.py

# 2. Re-create the drifting gratings condition arrays & preview videos (PsychoPy geometry)
python experiments/05_allen/preprocessing/recreate_gratings_movies.py

# 3. Re-generate the N=20 RF-covering neuron subsets (requires natural_movie_1.npy)
python experiments/05_allen/preprocessing/select_20_neurons.py
```

For full documentation of the `.npz` tensor keys, shapes, and empirical binning statistics, see [`data/allen_egron/README.md`](allen_egron/README.md).
