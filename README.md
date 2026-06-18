# LLM4Weather

**Global 10‑min Meteorological Temporal Super‑Resolution via Large Language Models for Data Gap Filling**

This repository hosts the official code for the paper **“LLM4Weather: Global 10‑min Meteorological Temporal Super‑Resolution via Large Language Models for Data Gap Filling.”**  
We provide an end‑to‑end implementation from data preparation and training to inference and evaluation, along with strict dependency specifications and reproducible configuration tips.

---

## 🔍 What is LLM4Weather?

**LLM4Weather** reconstructs 10‑minute meteorological sequences from standard hourly inputs using a language‑model–based sequence imputation framework. It introduces:

- **Bidirectional sequence modeling** for temporal imputation (overcoming causal masking and leveraging both past & future context).  
- **Climate‑aware prompts** (Köppen–Geiger + IPCC region descriptors) to improve cross‑climate generalization.  
- **Lightweight adaptation** over a frozen LLM backbone (e.g., LLaMA), with fusion of textual prompts and local convolutional features.

### Highlights (from paper experiments)
- **Large‑scale benchmark:** global average **NMAE ↓ to 0.031** (>55% lower than best baseline); feature‑level MAE for temperature/wind **↓ 80–93%** (0.5–0.6 → 0.05–0.09).  
- **Extreme‑case test:** reproduced rapid sub‑hourly dynamics during **Storm Alex**, including **>70% DNI collapse within 30 minutes** without local training data.  
- **Station validation (1‑min):** near‑perfect agreement at **Bermuda** (e.g., Temp **R²≈0.986**, Dew Point **R²≈0.983**) and robust performance at **Barrow** (e.g., Wind Speed **R²≈0.963**, Temp **R²≈0.971**).

---

## 🗂️ Repository Structure

```
LLM4Weather/
├── data/
│   ├── dataset.py                # ImputationDataset & collate_fn
│   ├── scalers.py                # load_scalers
│   └── utils_data.py             # extract_lat_lon, sun_intensity_map, get_koppen_class
├── models/
│   ├── embeddings.py             # TimeFeatureEmbedding, LatLonSphericalEmbedding, MaskEmbedding
│   ├── fusion.py                 # PromptFusion, FusionSequence
│   ├── imputers.py               # MaskedLearnableImputer, SimpleLinearImputer, LocalConv
│   ├── reprogramming.py          # ReprogrammingLayer
│   ├── prompts.py                # describe_koppen_climate, process_weather_codes_fast, get_ipcc_climate_descriptions
│   └── llama_timellm.py          # LLaMA_TIMELLM (main model)
├── utils/
│   └── metrics.py                # get_loss, evaluate_val
├── train.py                      # training entry
├── predict.py                    # inference entry (batch evaluation & metrics dump)
├── requirements.txt
├── README.md (this file)
└── LICENSE
```

You can modify arguments directly in **`train.py` / `predict.py`** or pass them via CLI/config (we also provide an `argparse` style example if you extend the scripts).

---

## 📦 Installation

### 1) Create environment
```bash
# Python 3.10+ recommended
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts ctivate
pip install --upgrade pip
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

- **PyTorch + CUDA:** For GPU acceleration, follow the official PyTorch instructions to install wheels matching your CUDA version *before* installing project deps.  
- **Geo stack (geopandas/fiona/pyproj/shapely):** Some Linux environments require system libs (GDAL/GEOS/PROJ). Prefer Conda for the geo stack or pre‑install OS packages.

---

## 📥 Data Sources & Expected Formats

All datasets used in this study are publicly available:

- **Hourly reanalysis:** Open‑Meteo (OpenM) — <https://open-meteo.com>  
- **High‑frequency radiation:** NSRDB (NREL) — <https://nsrdb.nrel.gov>  
- **Global infrastructure:** Global Solar Power Tracker (Feb‑2025) & Global Wind Power Tracker (Feb‑2025) — <https://globalenergymonitor.org/projects/global-wind-power-tracker/>  
- **Ground stations:** NOAA BASELINE — <https://gml.noaa.gov/aftp/data/radiation/baseline/>

### A) Directory layout
```
/path/to/dataset_root/
├── train_data/   # CSV files
├── vali_data/    # CSV files
└── test_data/    # CSV files
```

### B) File naming
Each CSV filename should include a latitude/longitude pattern for geo‑parsing, e.g.:
```
..._lat32.308-lon-64.765_... .csv
```
`LLM4Weather` extracts lat/lon via regex:
```
r"lat(-?\d+\.\d+)-lon(-?\d+\.\d+)"
```

### C) CSV schema (per file)
**Required columns** (by default; can be customized in `args.input_cols` / `args.target_cols`):
```
datetime, Temperature, Relative Humidity, Dew Point,
Wind Speed, Wind Direction, GHI, DHI, DNI, Pressure, Weather Code
```
- **datetime:** ISO‑like string (UTC).  
- **Weather Code:** integer code (Open‑Meteo convention). If your source uses other codes, map to:

```
0 clear, 1 mainly clear, 2 partly cloudy, 3 overcast,
45 fog, 48 depositing rime fog,
51/53/55 drizzle (light/moderate/dense), 56/57 freezing drizzle,
61/63/65 rain (slight/moderate/heavy), 66/67 freezing rain,
71/73/75 snow (slight/moderate/heavy), 77 snow grains,
80/81/82 rain showers (slight/moderate/violent),
85/86 snow showers (slight/heavy),
95 thunderstorm, 96 thunderstorm w/ hail, 99 severe TS w/ hail
```

**Missing columns / values:**
- `Weather Code` can be `-1` or empty; the script falls back to a default sunlight weight `0.5`.  
- Other **numerical** columns should be present for training. During inference, imputation is performed on **masked time positions** (gap filling), not on **missing feature columns**—please pre‑fill or drop rows with column‑wise missing values.

### D) Köppen–Geiger & IPCC regions

**Köppen–Geiger ASCII (for nearest‑neighbor climate class):**  
Default path (configurable in code):
```
/code/dataset/Webnet_earth/Koeppen weather/Koeppen-Geiger-ASCII.txt
```
Columns (whitespace‑delimited): `Latitude  Longitude  Cls` (first line header may be dropped).  
We build a `cKDTree` on **(lon, lat)** for nearest‑neighbor lookup.

**IPCC WGI reference regions (GeoJSON):**  
Default path (configurable in code):
```
/code/dataset/Webnet_earth/Koeppen weather/IPCC-WGI-reference-regions-v4.geojson
```
Must contain polygon geometry and an **`Acronym`** field (e.g., MED, WCE, NEU, …).  
These regions are used to construct **prompt priors**. If you cannot obtain the official file, provide any polygon GeoJSON containing an `Acronym` field; the model will perform point‑in‑polygon assignment automatically.

If any official URLs change, replicate files to the expected structure and update corresponding `args` or function parameters. Köppen/IPCC resources are used for prompt enrichment and **do not break** the core forward pass if absent (you can stub them).

---

## 🧪 Quick Start

### 1) Prepare data
```
/your_data_root/
├── train_data/*.csv
├── vali_data/*.csv
└── test_data/*.csv
```
Ensure filenames contain `lat...-lon...` and all required columns exist.

### 2) Train
Edit `train.py` defaults (single place) or pass via CLI if you add `argparse`. Example (inline in file):
```python
# In train.py
args = Namespace(
    root_path="/your_data_root/",
    n_files_to_fit=1000,
    input_cols=['Temperature','Relative Humidity','Dew Point','Wind Speed','Wind Direction','GHI','DHI','DNI','Pressure'],
    target_cols=['Temperature','Relative Humidity','Dew Point','Wind Speed','Wind Direction','GHI','DHI','DNI','Pressure'],
    seq_len=512, data_stride=4096,
    d_model=256, n_heads=4, dropout=0.0,
    llm_model='Llama', llm_dim=3072,
    llama_path="/path/to/Llama3.2-Instruct/unpacked",
    content="You are a meteorologist, ...",
    train_epochs=200, batch_size=4, learning_rate=1e-4,
    # logging & checkpoint paths...
)
```
Then:
```bash
python train.py
```
**Outputs:**
- Rolling logs to `./<model>--<log_name>--<timestamp>.txt`  
- Checkpoints: `my_trained_model/<model>-<timestamp>/[save_model.pt, best_model.pt, ...]`

### 3) Inference / Evaluation
Edit `predict.py` and run:
```bash
python predict.py
```
- Loads `best_model.pt`  
- Iterates over `test_data/*.csv`  
- Writes per‑file metrics: `<stem>_metrics.txt`  
- Replaces model predictions at **observed timestamps** (minute==0) with true values (merge‑overwrite) for realistic gap filling.

---

## 🧠 Model Notes

**Backbone:** Frozen LLaMA encoder (via `transformers`), with:
- **ReprogrammingLayer** to project numerical encodings into the LLM token space  
- **PromptFusion** to fuse prompt tokens (climate priors) with context tokens  
- **Bidirectional pathways** (forward/backward) + **FusionSequence** cross‑attention  
- **Local Conv branch:** depthwise temporal conv over raw features (multi‑kernel)  
- **Time/Mask embeddings:** day‑of‑year + (lon‑adjusted) minute‑of‑day; mask embedding for observed/missing positions  
- **Imputation heads:** learnable filler + linear interpolator (residual with conv/LLM outputs)

---

## 📈 Metrics & Logging

- **Loss:** default **L1** on **masked (to‑be‑imputed) positions only**.  
- **Validation:** reports **Val Loss** and **R²** on masked positions.  
- **Prediction:** dumps per‑feature **R² / MAE / RMSE / NMAE (standardized)** and overall means.  
- **Early stopping:** configurable **patience** (`early_stop_patience`).

---

## 🔧 Configuration Tips

- **Sequence window (`seq_len`):** 512 works well for 10‑min cadence with broad context; adjust with GPU memory.  
- **Stride (`data_stride`):** large stride reduces overlap & IO; set smaller for richer augmentation.  
- **Standardization:** `load_scalers` fits `StandardScaler` on a subset of training CSVs; adjust `n_files_to_fit`.  
- **LLM path:** `llama_path` must point to a local HF‑compatible folder (`from_pretrained(..., local_files_only=True)`). For a quick CPU demo, you can switch to GPT‑2 (update `llm_model`/`llm_dim` and related code).

---

## 🧰 Reproducibility

We set seeds for Python/NumPy/PyTorch and pin key versions in `requirements.txt`. For exact determinism across GPUs, also ensure:
- Disable nondeterministic CuDNN kernels (`cudnn.deterministic=True`, `cudnn.benchmark=False` already set).  
- Fix dataset splits and file ordering.

---

## 🧵 Data Provenance (Detailed)

If official links change, replicate files to the paths/formats below.

- **Open‑Meteo (hourly):** Download hourly variables (Temp/RH/Wind/Pressure + cloudiness/sun code if available) and export per‑location CSVs with required columns.  
- **NSRDB (1‑min radiation):** For validation & extreme‑case analysis; map channels to `GHI/DHI/DNI` and unify timezone to UTC.  
- **Global Energy Monitor trackers (Feb‑2025):** Optional for downstream energy simulations (not required to train/infer this repo).  
- **NOAA BASELINE:** Daily SURFRAD‑like ASCII files (1‑min after 1998). Convert to CSV with:  
  - Time columns → single `datetime` (UTC, end‑of‑minute)  
  - Radiation channels → `GHI/DHI/DNI`; meteorology → `Temperature/Dew Point/Wind Speed/Wind Direction/Pressure`  
  - Preserve QC flags if needed; **training expects clean numeric columns**.

**Köppen–Geiger ASCII:**  
Columns: `Latitude  Longitude  Cls` (e.g., `Cfa`, `Dfc`, …). We NN‑query by **(lon, lat)** to get `koppen_code`.

**IPCC WGI regions (GeoJSON):**  
Must include polygon geometry and an `Acronym` field (e.g., MED, WCE, NEU, …). We convert `(lat, lon)` → point and assign region for prompt enrichment.

---

## 🧪 Example Results (Paper)

- **Experiment 1 (Global):** NMAE **0.031**, >55% lower than best baseline; Temp/Wind MAE **↓ 80–93%**.  
- **Experiment 2 (Extreme):** **Storm Alex** sub‑hourly dynamics recovered (**DNI collapse >70% in 30 min**).  
- **Station validation (Bermuda & Barrow, 1‑min):** Temp/Dew‑point **R²** up to **0.986/0.983**; wind‑speed & radiative variables robust across distinct regimes.  
  Extended Data Fig. 8 compares feature‑wise R²/NMAE; dominant radiative/wind variables rank best, weak‑signal variables (e.g., wind direction) show larger spread.

> *Note:* Reproduce numbers via the training/evaluation protocol in this repo; minor differences may arise due to environment variance.

---

## ❓ FAQ / Troubleshooting

**Geo stack build errors (GDAL/PROJ)**  
Use Conda for `geopandas/fiona/pyproj`, or install OS packages first. On Ubuntu:
```bash
sudo apt-get install -y gdal-bin libgdal-dev libspatialindex-dev
```

**No lat/lon in filename**  
Either rename files to include `latX-lonY` or modify `extract_lat_lon` in `data/utils_data.py` to read from CSV columns.

**Different weather code system**  
Map your codes to the Open‑Meteo convention in `models/prompts.py::process_weather_codes_fast` or pre‑convert in your data pipeline.

**Out‑of‑range negatives for radiation**  
We clip predictions for non‑negative features (`GHI/DHI/DNI/Wind Speed/Pressure`) to `≥ 0` during inference.

**Memory errors**  
Reduce `seq_len` and/or `batch_size`; disable DeepSpeed; ensure `torch.compile` is off by default.

---

## 📜 License

**MIT License** (see `LICENSE`).  
Models and third‑party datasets are subject to their respective licenses and terms of use.

---

## 🤝 Acknowledgments

Open‑Meteo, NSRDB (NREL), NOAA/BASELINE, and Global Energy Monitor for open data.  
Hugging Face `transformers`/`accelerate`, the PyTorch team, and the open‑source geospatial community.

---

## ✏️ Citation

If you use this repository or ideas from the paper, please cite:

```bibtex
@article{LLM4Weather2025,
  title   = {LLM4Weather: Global 10-min Meteorological Temporal Super-Resolution via Large Language Models for Data Gap Filling},
  author  = {Authors},
  journal = {arXiv},
  year    = {2025},
  eprint  = {XXXX.XXXXX},
  url     = {https://github.com/<your-org>/LLM4Weather}
}
```

---

## 🧭 Roadmap

- Optional precipitation & additional vertical levels  
- Ensemble imputation & uncertainty  
- Explainability tooling (linking prompts to physical patterns)  
- Plug‑and‑play backbones (LLaMA/GPT‑J/Mistral) and adapters

---

## 📨 Contact

Issues & PRs are welcome! For dataset quirks or environment help, please open a GitHub issue with:

- OS / Python / CUDA versions  
- `pip freeze` or `conda list`  
- A minimal CSV sample and your modified args block

**Happy gap‑filling & high‑frequency reconstruction!** 🌦️⚡️
