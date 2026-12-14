# explanations.py
#
# All explanatory text shown in the app, in one place so the wording is easy
# to edit. Each SECTIONS entry has:
#   "what": 1-3 sentences shown at the top of the section ("What this shows")
#   "how":  longer notes shown in a "How to read it" expander
# TOOLTIPS holds the one-line help texts shown next to widgets.

APP_SUBTITLE = "Explore what AI weather models encode in their latent space"

HOW_TO_USE = """
**What is this tool?** AI weather models such as GraphCast, mostly consist of an encoder, which encodes the real atmospheric data into a *latent space*, a processor, which iterates on this latent data, and a decoder which brings it back to atmospheric variables we understand. This app lets you look inside the representations of the processor's latent space, and relate it to meteorological features.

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
- **Maps:** each top channel on the globe.
""",
    },
    "step4": {
        "what": "Where else on the globe does the model 'see' something similar to your region?",
        "how": """
- A reference latent vector is taken from your region and compared with every mesh node.
- **Green** = similar pattern (cosine similarity near +1), **purple** = opposite pattern (near −1),
  white = unrelated.
- **Left:** only the top T channels are compared. **Right:** all 512 channels.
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
- **Channel–ERA5 correlation** below shows which meteorological variable each channel follows.
""",
    },
    # ---------------- Channel explorer ----------------
    "explorer_channel": {
        "what": "Pick a latent channel and see where on the globe it is active.",
        "how": """
- Move the **channel slider** to flick through channels, or type a number.
- **Click on the map** to inspect a point: you get that node's activation across processor steps (or over time)
  and its most active channels there. Click a row of that table to show the channel.
- **Meteorological field** (sidebar): shows a meteorological variable on the clickable map and next to the channel
  map, so you can compare them. You choose whether it shows the initialisation, the forecast time or the 6-hour change.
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
        "how": "Each line is one channel. Peaks show times when the feature is strongest in the region.",
    },
    "series_tracking": {
        "what": "How similar is the latent state everywhere on the globe to the latent state of your region at the "
                "first time – and how does that change over the following times? The model's description of your "
                "region at the first time acts as a *fingerprint*, and the app looks for that fingerprint again at "
                "every later time. Optionally it also follows the most similar spot from time to time "
                "(**feature tracking**), to show where the model moves the feature – for example a trough "
                "travelling east.",
        "how": """
**What is computed**
1. **Fingerprint** – at the first time, the latent vector of your region: the list of channel values at one mesh
   node (the first node in the region, or the node nearest to the centre) or the average over the region
   (*Reference vector*). It contains all 512 channels, or only the region's top channels (*Channels compared*).
2. **Similarity maps** – at every time, the fingerprint is compared with the latent vector of every mesh node using
   the *cosine similarity*: it is +1 when the two vectors have the same pattern of channel values (whatever their
   strength), 0 when they are unrelated and −1 when the pattern is reversed. These are the maps in the date viewer:
   green = similar, purple = opposite, white = unrelated.
3. **Feature tracking** (optional) – the track starts where the fingerprint was taken (★). From one time to the
   next, the app looks for the most similar mesh node, but only within the *search radius* around the previous
   position, and moves there. Joining these positions gives the black line. The search radius keeps the track
   from jumping to a similar but unrelated feature somewhere else on the globe.

**How to read it**
- **Maps:** a green patch that moves from frame to frame shows the model carrying the feature along. A green patch
  that stays in the same place suggests the fingerprint mainly describes something fixed, such as land or mountains.
  Green patches elsewhere on the globe are places the model describes in a similar way.
- **Track:** where the feature went. A smooth path (e.g. eastwards with the westerlies) means the model keeps
  representing the same feature while it moves.
- **Line plot and table:** the similarity at the tracked position at every time. It starts at or close to 1 (the
  fingerprint compared with itself). If it stays high (above about 0.8), the feature stays clearly recognisable;
  if it falls, the feature weakens, changes shape, or the model describes it differently.

**Choosing the settings**
- *Reference vector:* one node gives a sharp, local fingerprint; the region mean gives a smoother one that
  describes the region as a whole.
- *Channels compared:* all channels compare the complete latent state; the region's top channels compare only the
  channels that are most active there, which is often more specific to the feature.
- *Search radius:* roughly how far the feature can travel between two times. Weather systems in the mid-latitudes
  typically move about 5–10° in 12 hours. If the track jumps around, make the radius smaller; if it falls behind
  the green patch, make it larger.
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
        "what": r"""Which meteorological variable does a latent channel follow? At every mesh node, the app computes
the correlation over the selected times between the channel's value $a_t$ and the meteorological variable $x_t$ at
the nearest grid point (at the forecast time, or its 6-hour change):

$$r = \frac{\sum_t (a_t - \bar{a})\,(x_t - \bar{x})}{\sqrt{\sum_t (a_t - \bar{a})^2}\;\sqrt{\sum_t (x_t - \bar{x})^2}}$$

where $\bar{a}$ and $\bar{x}$ are the averages over the times (Pearson correlation). $r = +1$: the two rise and fall
together; $r = -1$: one rises when the other falls; $r = 0$: no linear relation.""",
        "how": """
- **Red/blue** = positive/negative correlation. Values near ±1 mean the channel closely follows the variable there.
- The ranking table compares several variables and levels inside your region.
- Needs several timesteps to be meaningful.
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
        "what": "Pick the plots you want to keep and press **Download PDF**. Each plot gets its "
                "own page as vector graphics (sharp at any zoom), together with the settings used to make it "
                "(model, times, region, channel, ...). For figures in the publication style, use "
                "**Paper figure** above instead.",
        "how": """
- Every plot currently on the page is listed, in the order shown. Click a name to include it, click it again to remove it.
- A date viewer (time series) gives one page per time.
- The plots are drawn again for the PDF, which takes a moment for many pages (a progress bar shows how far it is).
- Everything is vector graphics (mesh maps, lines, coastlines, colour bars, text) except gridded ERA5 fields:
  they are stored as an image at their native resolution – one pixel per 0.25° grid cell, without smoothing –
  so the data are shown exactly. Drawing each of the ~1 million grid cells as a vector shape would make every
  page hundreds of MB and very slow to open.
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
    "field_time_guided": "Initialisation: the weather the model starts from (6 h before the forecast time). "
                         "Forecast time: the weather the model has to predict. The right map always shows the "
                         "6-hour change between the two.",
    "show_circle": "Draw the region circle on the latent and analysis maps (channels, similarity, PCA, clusters). "
                   "The meteorological maps of Step 2 always show it.",
    "field_time": "Initialisation: the weather the model starts from (6 h before the forecast time). Forecast time: "
                  "the weather the model has to predict. 6-hour change: the difference between the two.",
    "n_pcs": "Number of principal components (C) to compute.",
    "cosine_channels": "Which channels make up the fingerprint and are compared: all channels (the complete latent "
                       "state) or only the channels that are most active in your region.",
    "track_feature": "Follow the most similar spot from time to time and draw its path. Switch off to see only "
                     "the similarity maps.",
    "search_radius": "How far the tracked feature may move between two times (1° ≈ 111 km).",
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
