<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo-light.png" alt="Logo: an open box with clouds rising out of it" width="240">
  </picture>
</p>

# AI Weather Model Latent Space Visualiser

## Overview

![Example latent activation map](docs/latent_channel_activation_map_read_me.png)

*Example latent activation map showing spatial structure of a selected channel from Graphcast small.*

This repository contains a Streamlit application for exploring the latent space of AI-based weather models. The app enables interactive analysis of latent features, spatial patterns, and their relationship to physical variables. It currently supports Graphcast model configurations (GraphCast small, operational and standard) and is created in a way to allow for easy adaption.

***The aim of this tool is to be able to simply carry out first analysis of the latent space, and to inspire research in this area***. 

The app has two ways of exploring, switched at the top of the page:

- **Guided region analysis** (the workflow of the paper):
  1. Selecting a model and forecast time
  2. Selecting a geographic region (click on a map)
  3. Extracting latent representations
  4. Performing cosine similarity analysis
  5. Performing principal component analysis (PCA)
  6. Embedding & clusters (PaCMAP, t-SNE, UMAP, TriMap)
- **Channel explorer** – pick a date and a latent channel, see it on a global map, click points to inspect them, and run PCA and embeddings.

Both can be used for a **single time** or a **time series** (e.g. every 12 hours between two dates), with a viewer to step through the dates. Plots can be shown in a **detailed** style or in the **paper** style of the publication.

This code accompanies the results presented in the associated conference paper: https://link.springer.com/chapter/10.1007/978-3-032-29915-4_10 (arxiv: https://arxiv.org/abs/2604.20467)

---
## Requirements

- Python >= 3.12
- pip (latest recommended)

## Installation

Clone the repository:

```bash
git clone https://github.com/ktempestuous/latent_space_visualiser_weather_models.git
cd latent_space_visualiser_weather_models
```

Create a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate  # Linux / Mac
venv\Scripts\activate     # Windows
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Optional – the TriMap embedding method and the tests (TriMap needs a C++ compiler, see the file):

```bash
pip install -r requirements-optional.txt
```

Without it the app works as normal; TriMap is then shown as "not installed".

---

## Running the App

```bash
streamlit run app.py
```

The app will open in your browser. The **ⓘ How to use** button at the top explains the app and its terms; every section has a short "What this shows" text and a "How to read it" expander.

In the case you are running the app on Jupyterlab, e.g. on University servers, do the following, replacing the placeholders: 
```bash
streamlit run app.py --server.port 8501
```
On a new browser, open
```bash
https://jupyter.{}.uni-{}.de/user/{user.name}/proxy/8501/
```

The clickable map loads its background tiles from the internet in your browser.

---

## Configuration and Extending the Tool

If you want to modify parameters, add new models, or adapt the data loading, the following files are the main entry points:

| File | Contents |
|---|---|
| `app.py` | Entry point: page setup, top controls, Step 1 sidebar, hand-off to the views |
| `app_config.py` | Data paths (`paths.json`), model definitions (`MODEL_DEFINITIONS`), defaults (`APP_DEFAULTS`), registry of latent file structures (`STRUCTURES`) |
| `data_loading.py` | Loading latent states, ERA5 fields and mesh nodes |
| `graphcast_structure_1.py` | Latent files with one file per processor step and month (GraphCast small) |
| `graphcast_structure_2.py` | Latent files with one file per forecast time (GraphCast small 2020, operational, standard) |
| `analysis.py` | Region selection, top channels, cosine similarity, PCA and the time-series analyses |
| `embedding.py` | PaCMAP, t-SNE, UMAP, TriMap, clustering and quality scores |
| `plotting.py` | All figures, in the *detailed* and *paper* styles |
| `ui_components.py` | Map picker, time pickers, figure cache, "Save plots as PDF" section, shareable links |
| `time_player.py` | Date viewer for time series: the maps are drawn once and played back in the browser |
| `export_pdf.py` | Builds the PDF of the chosen plots, each with the settings used to make it |
| `explanations.py` | All explanatory texts and tooltips shown in the app |
| `assets/` | Logo in a light and a dark version (`logo-*.png`) and square icons (`icon-*.png`) for the browser tab |
| `views/guided.py`, `views/explorer.py` | The two ways of exploring; `views/series_tools.py` and `views/embedding_view.py` are shared sections |

### Adding a New Model

1. Add its paths to `paths.json` (see below) under a new key.
2. Add an entry with the same key to `MODEL_DEFINITIONS` in `app_config.py` (label and structure).
3. If its latent files are stored differently, add a module like `graphcast_structure_2.py` providing
   `index_times(model_cfg)`, `available_steps(model_cfg)` and `load_step(model_cfg, location, step, batch_num)`,
   and register it in `STRUCTURES`.

### Changing Default Parameters

Default parameters (e.g. number of channels, figure sizes) can be modified in `APP_DEFAULTS` in `app_config.py`.
Texts shown in the app can be edited in `explanations.py`.

---

## Data Requirements

This application requires external data, a sample of which is included at https://syncandshare.lrz.de/getlink/fiKpbQtFvZChe1yfM7PqaX/demo_data.

Note that latent data is in a seperate zip file which needs to be unzipped before use.

Required data:

* **Latent data** (GraphCast outputs)
* **Translator matrices** (optional)
* **ERA5 reanalysis data**
* **Mesh node features**

### Directory Configuration

All data paths are configured via a local configuration file. Without `paths.json`, the app uses `paths.example.json`, which points to the demo data in `./demo_data`.

1. Copy the example config:

```bash
cp paths.example.json paths.json
```

2. Edit `paths.json` to point to your local data directories.

Example:

```json
{
  "graphcast_small": {
    "latent_dir": "/path/to/latent_data",
    "translator_dir": "/path/to/translators",
    "era5_basepath": "/path/to/era5",
    "era5_file_template": "{t:%Y}/era4aim_{t:%Y-%m-%dT%H}Z.nc",
    "graph_coords_filepath": "/path/to/mesh_nodes.npy"
  }
}
```

`era5_file_template` is the ERA5 file name relative to `era5_basepath`, filled in with the valid time `t` (Python date format). Examples:

* one file per time in yearly folders: `"{t:%Y}/era4aim_{t:%Y-%m-%dT%H}Z.nc"` (the default)
* one file per month (as in the demo data): `"Graphcast_small_processed_input_{t:%Y%m}.nc"`

Further models (`graphcast_small_2020`, `graphcast_op`, `graphcast_std`) are shown in the app when their keys are present in `paths.json`.

---

## Data Format

### Latent Data

Two layouts are supported:

* **Structure 1** – one file per processor step and month, `latent_mesh_step_<step>_<year>_<month>.npz`, each containing an array with shape `(timesteps, nodes, batch, latent_dim)`. Uncompressed files are memory-mapped, so only the requested time is read.
* **Structure 2** – one file per forecast time, `all_latents_<YYYY>-<MM>-<DD>-<HH>-<MM>.npz`, containing arrays `step_<n>` with shape `(nodes, batch, latent_dim)`.

---

### ERA5 Data

ERA5 files should be NetCDF files with:

* dimensions: `lat`, `lon` (and optionally `time` and a pressure level dimension such as `plev`)
* either one time per file, or several times per file (e.g. monthly) – the requested time is selected

File names are given by `era5_file_template` (see above).

---

### Mesh Nodes

Mesh node file (`.npy`) must contain at least three columns:

```
[cos(theta), cos(phi), sin(phi)]
```

These are used to reconstruct latitude and longitude coordinates of the latent data.

---

## Reproducibility

All results presented in the associated paper can be reproduced using this code and data.

Important notes:

* Use the same dataset versions as described in the paper
* The application workflow mirrors the analysis pipeline used in the study
* The **Reproduce a paper case** menu in the sidebar sets the time, region and settings of the paper's figures
* The latent, cosine similarity and PCA results do not depend on the ERA5 data; the ERA5 maps are sharper when the 0.25° per-timestep ERA5 files are used instead of the paper's 1° files

---

## Usage Guide

### At the top of the page

* **Analysis** – Guided region analysis or Channel explorer
* **Time** – Single time or Time series
* **Plot style** – Detailed (titles, axes, labels) or Paper (the style of the publication)

### Step 1 — Select Parameters (sidebar)

* Choose model
* Select forecast date and hour – or, for a time series, start, end and interval
* Optionally enable translator
* Select number of top latent channels
* Press **Load data**

### Step 2 — Select Region

* Choose variable and level, and whether the left map shows it at the initialisation or at the forecast
  time (the right map shows the 6-hour change)
* Click on the map to select the geographic location (or type exact coordinates)
* Define analysis radius
* Optionally hide the region circle on the latent and analysis maps (sidebar)

### Step 3 — Extract Latents

* Loads latent representations
* Identifies top activated channels
* Visualises global activations
* Time series: activation in the region over time, the channel maps next to the meteorological field, and
  channel–ERA5 correlation

### Step 4 — Cosine Similarity

* Compares selected region with global latent structure
* Time series: similarity to the region's first-time latent fingerprint at every time (all channels or the
  top channels), with optional feature tracking that follows the fingerprint through time

### Step 5 — PCA

* Fits PCA on selected region
* Projects components globally
* Displays dominant latent features
* Time series: PCA over all selected times (EOF analysis), shown next to the meteorological field

### Step 6 — Embedding & Clusters

* 2-D embedding of the latent vectors (PaCMAP, t-SNE, UMAP or TriMap; or compare all)
* Clusters computed on the input features and shown on the globe
* Drag a box in the embedding to highlight those nodes on the map
* Quality scores for local and global structure, following Wang et al. (2021)

### Channel Explorer

* Flick through latent channels and processor steps
* Click a point to see its activation across processor steps and its most active channels
* Optionally show a meteorological field (ERA5) on the clickable map and next to the channel and the PCA maps, at the initialisation,
  at the forecast time or as the 6-hour change
* PCA on the globe or a clicked region, and embeddings
* Time series: the channel over time, correlation with ERA5 variables, PCA over time

### Time Series

* Step through the times with the slider (or the ← → keys) or press play; the colour scale is the same for all times
* The maps of all times are drawn once (with a progress bar) and then played back in the browser, so playing
  and flicking are smooth; several maps (e.g. a channel and a meteorological field) share one slider
* **Analyse this time on its own** opens the time shown in single-time mode
* **Download as GIF** saves an animation

### Times

All dates and times chosen in the app are **forecast times**: the time the model forecasts. The model starts
6 hours earlier (the **initialisation**). Latent maps show the model's internal state during this 6-hour
forecast; every ERA5 map says whether it shows the initialisation, the forecast time or the 6-hour change.

---

## Output

* **Save plots as PDF** (bottom of the page): pick any of the plots on the page; each gets its own page as
  vector graphics, together with the settings used to make it (model, times, region, channel, processor
  step, ...). Date viewers give one page per time.
* **Paper figure**: multi-panel figures in the style of the publication, as PNG or PDF.
* Time series can be saved as GIF animations.
* **Shareable links**: the web address of the page always contains the current settings; copy it (or use
  **🔗 Share this view** in the sidebar) to open the same view elsewhere.

**Light or dark mode:** use the ⋮ menu at the top right → *Settings* (by default the app follows your
computer's setting). Both themes are defined in `.streamlit/config.toml`.

---

## Tests

```bash
pip install -r requirements-optional.txt
pytest tests/
```

The tests use small synthetic data and do not need the model output.

---

## Notes

* Users are able to acquire the latent datasets independently, by extracting intermediate states from AI models
* Additional models/ configurations can be incorporated by creating a new configuration file (e.g. graphcast_structure_2.py), and adding the new configuration to the app_config.py file (see "Adding a New Model").
* Paths must be configured locally via `paths.json`

---

## Citation

If you use this code, please cite:

```
Tempest, K.I., Beylich, M., Craig, G.C. (2026). Mechanistic Interpretability Tool for AI Weather Models. In: Paszynski, M., Barnard, A.S., Zhang, Y.J. (eds) Computational Science – ICCS 2026 Workshops. ICCS 2026. Lecture Notes in Computer Science, vol 16788. Springer, Cham. https://doi.org/10.1007/978-3-032-29915-4_10
```

The embedding methods and quality scores follow:

```
Wang, Y., Huang, H., Rudin, C., Shaposhnik, Y. (2021). Understanding How Dimension Reduction Tools Work: An Empirical Approach to Deciphering t-SNE, UMAP, TriMap, and PaCMAP for Data Visualization. Journal of Machine Learning Research, 22(201), 1-73.
```
