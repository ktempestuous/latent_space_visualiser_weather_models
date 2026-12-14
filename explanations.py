# explanations.py
#
# All explanatory text shown in the app, in one place so the wording is easy
# to edit. Each SECTIONS entry has:
#   "what": 1-3 sentences shown at the top of the section ("What this shows")
#   "how":  longer notes shown in a "How to read it" expander
# TOOLTIPS holds the one-line help texts shown next to widgets.

APP_SUBTITLE = "Explore what AI weather models encode in their latent space"

HOW_TO_USE = """
**What is this tool?** AI weather models such as GraphCast, mostly consist of an encoder, which encodes the real atmospheric data into a *latent space*, a processor, which iterates on this latent data, and a decoder which brings it back to atmospheric variables we understand. and decoder. This app lets you look inside the representations of the processor's latent space, and relate it to meteorological features.

**Two ways to explore** (switch at the top of the page):
- **Guided region analysis** - click a region on the map, find the latent channels that are most
  active there, and see where on the globe similar latent patterns occur.
- **Channel explorer** - pick a date and a latent channel and look at it on a global map.

**Single time or time series** - look at one forecast time, or step through many times to see how
patterns move and change.

**Which time?** Every date and time you choose is a *forecast time*: the time the model forecasts.
The model starts 6 hours earlier (the *initialisation*). Each weather map says which of the two it shows.

**Plot style** – *Detailed* adds titles, axes and labels; *Paper* gives the clean style used in the
publication.

Start in the sidebar: choose a model and time, then press **Load data** - or pick
**Reproduce a paper case** to start from an example of the publication.

**Saving plots:** at the bottom of the page, *Save plots as PDF* lets you pick plots; each one is saved
on its own page together with the settings used to make it.

**Sharing:** the web address (URL) of this page, shown at the top of your browser window, always
contains the current settings (model, time, region, ...). Copy it from there, or from **🔗 Share this view**
at the bottom of the sidebar, and send it to someone: the link opens the app with the same settings
(they need access to the same data).

**Light or dark mode:** ⋮ menu at the top right → *Settings* → choose the theme.
"""

GLOSSARY = """
- **Latent space / latent state** – the model's internal description of the atmosphere, a latent feature vector of latent dimension is at every mesh/grid node.
- **Latent channel** – one value from the latent feature vector.
- **Mesh/Grid node** – a point of the model processor's internal grid. This depends on the model.
- **Processor step (P)** – the processor updates the latent state in several message-passing steps; P picks one of them.
- **Translator** – a learned mapping that puts earlier processor steps onto the basis of the final processor step, allowing channels to be compared across steps.
- **Forecast time** – the time the model forecasts; all dates and times you choose in the app are forecast times.
- **Initialisation** – 6 hours before the forecast time: the latest weather state (ERA5) the model is given as input.
- **Residual / 6-hour change** – how much a meteorological variable changes from the initialisation to the
  forecast time (forecast time minus initialisation).
- **Top channels (T)** – the channels with the strongest (largest magnitude) activation inside your region.
- **Cosine similarity** – how similar two latent vectors are in "direction", from −1 (opposite)
  through 0 (unrelated) to +1 (identical pattern).
- **PCA (C components)** – finds the directions in the latent space that explain most of the
  variation inside your region.
- **EOF analysis** – PCA applied across many times; common in meteorology for finding recurring
  patterns and how strongly they appear over time.
- **Embedding** – a 2-D picture of high-dimensional data where similar points are placed close
  together (t-SNE, UMAP, TriMap, PaCMAP).
- **Cluster** – a group of mesh nodes whose latent vectors are similar to each other.
- **Static vs dynamic channel** – a static channel looks the same at every time (it mostly encodes
  geography, e.g. land/sea); a dynamic channel changes from time to time, following the weather.
"""

SECTIONS = {
    # ---------------- Guided workflow ----------------
    "step1": {
        "what": "Choose the model and the forecast time you want to look at, then press **Load data** in the sidebar.",
        "how": """
- **Model** – which AI model's latent data to use.
- **Forecast time** – the time the model forecasts. The model starts 6 hours earlier (initialisation).
- **Translator** – expresses all processor steps in the final step's terms (recommended).
- **Number of top channels (T)** – how many of the most active channels are analysed further.
""",
    },
    "step2": {
        "what": "Pick a region by clicking on the map. The meteorological maps below show what is happening there.",
        "how": """
- **Click the map** to set the centre of the region; use the slider to change its radius.
  The mesh nodes inside the circle are used in all further steps.
- **Left map:** the chosen meteorological variable at the initialisation (6 hours before the forecast time).
- **Right map:** its change from the initialisation to the forecast time (red = increase, blue = decrease).
- Use **Exact coordinates** to type in a position, e.g. to reproduce a case from the paper.
""",
    },
    "step3": {
        "what": "The latent channels that are most strongly active inside your region, and where on the globe they are active too.",
        "how": """
- **Line plot:** for each top channel, its largest value inside the region at every processor step.
  The channels are chosen at the final step.
- **Histogram:** how each channel's values are distributed over the whole globe at the processor
  step chosen in the sidebar.
- **Maps:** each top channel on the globe. Orange and purple are opposite signs; white is close to
  zero. Similar colours elsewhere suggest the model sees a similar feature there.
""",
    },
    "step4": {
        "what": "Where else on the globe does the model 'see' something similar to your region?",
        "how": """
- A reference latent vector is taken from your region and compared with every mesh node.
- **Green** = similar pattern (cosine similarity near +1), **purple** = opposite pattern (near −1),
  white = unrelated.
- **Left:** only the top T channels are compared. **Right:** all 512 channels.
- *Reference vector:* "first node in region" reproduces the paper; "nearest node to centre" and
  "region mean" are often more intuitive.
""",
    },
    "step5": {
        "what": "PCA finds the main directions of variation of the latent vectors inside your region and shows how strongly each appears across the globe.",
        "how": """
- PCA is fitted on the nodes in your region only, then applied to every node.
- **Maps:** each principal component (PC); brown and teal are opposite signs. PC0 explains the most variation.
- **Explained variance:** how much of the variation in the region each PC captures.
- **Table:** the latent channels that contribute most to each PC (the sign tells the direction).
- You need more nodes in the region than PCs; enlarge the region if you get a warning.
""",
    },
    "step3_series": {
        "what": "The latent channels that are most strongly active inside your region, and how they change over time.",
        "how": """
- The top channels are ranked at the first time, or over the whole series (your choice).
- **Line plot:** each top channel's activation in the region at every forecast time.
- **Channel maps over time:** one channel on the globe, in the date viewer.
- **Channel persistence** and **channel–ERA5 correlation** below look at the same channels in more detail.
""",
    },
    # ---------------- Channel explorer ----------------
    "explorer_channel": {
        "what": "Pick a latent channel and see where on the globe it is active.",
        "how": """
- Move the **channel slider** to flick through channels, or type a number.
- **Click on the map** to inspect a point: you get that node's activation across processor steps (or over time)
  and its most active channels there. Click a row of that table to show the channel.
- **Weather field** (sidebar): shows a meteorological variable on the clickable map and next to the channel map,
  so you can compare them. You choose whether it shows the initialisation, the forecast time or the 6-hour change.
- Colours: orange and purple are opposite signs; white is close to zero.
""",
    },
    "explorer_pca": {
        "what": "PCA on the whole globe (or a clicked region) finds the main patterns in the latent space at this time.",
        "how": """
- Without a region, PCA is fitted on all mesh nodes; with a region, only on the nodes inside it.
- Each map shows one principal component; the table lists the channels that contribute most.
""",
    },
    # ---------------- Time series ----------------
    "series_select": {
        "what": "Choose a start, an end and how often to take a time (e.g. every 12 hours).",
        "how": """
- Only times with data are used. The app shows how many times you selected and roughly how long loading takes.
- Time series use one processor step (P, in the sidebar) to keep memory use small.
""",
    },
    "series_viewer": {
        "what": "▶ Play animates the maps; ◀ and ▶ step one time; drag the slider (or use the ← → keys) to jump to "
                "a time. All times share one colour scale unless you switch that off in the sidebar.",
    },
    "series_region": {
        "what": "How the activation inside your region changes over time.",
        "how": "Each line is one channel (or PC). Peaks show times when the feature is strongest in the region.",
    },
    "series_tracking": {
        "what": "Follows the latent 'fingerprint' of your region through time to see where the feature moves "
                "(cosine similarity, as in Step 4 for a single time).",
        "how": """
- The reference is the region's latent vector at the first time.
- At each later time the most similar mesh node near the previous position is found; the path is drawn on the map.
- The search radius limits how far the feature may move between two frames.
- If the similarity drops a lot, the feature has probably decayed or changed.
""",
    },
    "series_eof": {
        "what": "PCA over all selected times together (EOF analysis, common in meteorology): the main recurring "
                "patterns in the latent space, and how strongly each appears at each time.",
        "how": """
- PCA is fitted on the latent vectors of all selected times together (on your region, or on all mesh nodes).
- **Explained variance:** how much of the variation each pattern (PC) captures. PC0 captures the most.
- **Line plot:** the strength of each pattern over time (its mean score in the region, or on the globe).
- **Maps:** one PC at every time in the date viewer; brown and teal are opposite signs.
- **Table:** the channels that make up each PC, with their weights.
""",
    },
    "series_correlation": {
        "what": "Which meteorological variable does a latent channel follow? Correlation over time at every location.",
        "how": """
- At every mesh node, the channel's values over time are correlated with the meteorological variable at the nearest grid point.
- **Red/blue** = positive/negative correlation. Values near ±1 mean the channel closely follows the variable there.
- The ranking table compares several variables and levels inside your region.
- Needs several timesteps to be meaningful.
""",
    },
    "series_persistence": {
        "what": "Does a channel stay the same over time, or does it change with the weather? A channel whose map "
                "looks the same at every time is **static**: it most likely encodes something fixed, such as land "
                "and sea, mountains or the climate of a region. A channel whose map changes from time to time is "
                "**dynamic**: it most likely follows the weather.",
        "how": """
- **Dynamic score** (bar chart and table) – for one channel:
  *how much it changes over time at a typical place* ÷ *how much it differs between places at a typical time*.
  - **Close to 0 → static:** the map hardly changes between the times (e.g. a channel that always marks the Sahara).
  - **Around 1 or more → dynamic:** the map changes over time as much as it differs across the globe
    (e.g. a channel that follows a moving trough).
  - In the table, *static* / *dynamic* mean a score below half / above 1.5 × the median of all 512 channels.
- **Rank over time** (guided mode only) – one row per top channel, one column per time; the colour is the
  channel's rank in your region (1 = most active). A row that keeps its colour means the channel is
  **persistently** important in the region; changing colours mean its importance comes and goes with the weather.
- Persistence needs several times: the more times (and the longer the period), the more reliable the scores.
""",
    },
    # ---------------- Export ----------------
    "paper_figure": {
        "what": "Combine maps into one figure in the style of the publication – with panel letters, column "
                "titles and date labels – ready for a paper or a talk.",
        "how": """
- Choose up to 4 **columns** (map types) and edit their titles.
- **Time series:** choose up to 6 times as rows.
- **Single time:** press *Add this view as a row*, then change the time or region (and rerun the steps) and add
  the next row – this is how Fig. 1 of the paper combines different dates and regions.
- Every panel has its own colour bar, as in the paper. Download as PNG or PDF.
""",
    },
    "export_pdf": {
        "what": "Pick the plots you want to keep and download them as one PDF. Each plot gets its own page, "
                "together with the settings used to make it (model, times, region, channel, ...). "
                "For figures in the publication style, use **Paper figure** above instead.",
        "how": """
- Every plot currently on the page is listed, in the order shown. Click a name to include it, click it again to remove it.
- A date viewer (time series) gives one page per time.
""",
    },
    "share": {
        "what": "This link opens the app with your current settings (model, time, region, ...). It is the same as "
                "the web address at the top of your browser window. Copy it with the button on the right of the box.",
    },
    "times": {
        "what": "Which time each map refers to.",
        "how": """
- **Forecast time** – the time you chose in the sidebar: the time the model forecasts. All dates and times in the
  app are forecast times unless stated otherwise.
- **Initialisation** – 6 hours earlier: the latest weather state (ERA5) the model is given as input
  (GraphCast also gets the state 6 hours before that).
- **Latent maps** (channels, similarity, PCA, clusters) – the model's internal state while it computes this
  6-hour forecast, from the initialisation to the forecast time.
- **ERA5 maps** – real weather data. Their titles and captions say whether they show the initialisation, the
  forecast time, or the 6-hour change between the two.
""",
    },
    "presets": {
        "what": "Set the time, region and settings of a case from the paper and load it; then follow the steps.",
        "how": "Uses GraphCast small with T = 15 top channels, processor step P = 16 and C = 8 PCs, as in the paper.",
    },
    # ---------------- Embeddings ----------------
    "embedding": {
        "what": "A 2-D map of the latent space: every dot is a mesh node, and nodes with similar latent vectors are placed close together. Colours show clusters of similar nodes.",
        "how": """
- **Input:** by default the PCA scores from the PCA step ("after PCA"); you can also use the top channels or all channels if you prefer.
- **Clusters** are computed on the input (not on the 2-D picture), so all methods show the same groups and can be compared fairly.
- **Drag a box** in the 2-D plot to highlight those nodes on the globe.
- The global map shows which cluster every mesh node belongs to.
- Distances *between* separated groups in a 2-D embedding are not always meaningful; compare methods to be safe.
""",
    },
    "embedding_methods": {
        "what": "The four methods differ in whether they keep small neighbourhoods (local structure) or the overall layout (global structure).",
        "how": """
| Method | Keeps local structure | Keeps global structure | Notes |
|---|---|---|---|
| **t-SNE** | very well | poorly | Can split one group into several islands; perplexity sets the neighbourhood size. |
| **UMAP** | well | moderately | Clean, well-separated clusters; n_neighbors sets the neighbourhood size, min_dist how tightly points pack. |
| **TriMap** | moderately | well | Keeps the big picture by comparing triplets of points; relies on PCA initialisation. |
| **PaCMAP** | well | well | Uses near, mid-near and far pairs; robust to its settings. |

Summary of Wang, Huang, Rudin & Shaposhnik (2021), *Understanding How Dimension Reduction Tools Work*, JMLR 22.
""",
    },
}

TOOLTIPS = {
    "model": "Which AI weather model's latent data to explore.",
    "translator": "Express earlier processor steps in terms of the final step, so channels can be compared across steps.",
    "n_top": "How many of the most active channels in your region are analysed (T).",
    "date": "Date of the forecast time (UTC): the time the model forecasts. Only dates with latent data can be chosen.",
    "hour": "Hour of the forecast time (UTC). The model starts 6 hours earlier.",
    "proc_step": "Processor step P used for maps, histograms, similarity and PCA (16 = final internal state).",
    "variable": "Meteorological variable shown on the maps.",
    "level": "Pressure level of the variable (hPa).",
    "radius": "Radius of the region in degrees of great-circle distance (1° ≈ 111 km).",
    "lat": "Latitude of the region centre (−90 to 90).",
    "lon": "Longitude of the region centre (−180 to 180).",
    "show_field": "Show a meteorological variable (ERA5) on the clickable map and next to the latent maps.",
    "field_time": "Initialisation: the weather the model starts from (6 h before the forecast time). Forecast time: "
                  "the weather the model has to predict. 6-hour change: the difference between the two.",
    "n_pcs": "Number of principal components (C) to compute.",
    "cosine_ref": "Which latent vector of your region is compared with the rest of the globe.",
    "plot_style": "Detailed: titles, axes and labels. Paper: the clean style of the publication.",
    "mode": "Guided region analysis finds channels corresponding to a specific region; Channel explorer shows any channel.",
    "time_mode": "Look at one forecast time, or step through a series of times.",
}

# Caption under the PCA tables of channels per principal component
LOADINGS_CAPTION = (
    "Each row is one principal component (PC); each cell is **channel number (weight)**, strongest first. "
    "The number in brackets is the channel's weight in that PC (between −1 and +1): the bigger it is, ignoring "
    "the sign, the more the channel contributes to the pattern. + means the channel is high where the PC map is "
    "positive, − means it is low there."
)
