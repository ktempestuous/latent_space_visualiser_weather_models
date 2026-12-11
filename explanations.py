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

**Plot style** – *Detailed* adds titles, axes and labels; *Paper* gives the clean style used in the
publication.

Start in the sidebar: choose a model and time, then press **Load data** - or pick
**Reproduce a paper case** to start from an example of the publication.

**Sharing:** the address bar always contains a link to the current view (model, time, region and
settings); send it to someone to open the same view.
"""

GLOSSARY = """
- **Latent space / latent state** – the model's internal description of the atmosphere, a latent feature vector of latent dimension is at every mesh/grid node.
- **Latent channel** – one value from the latent feature vector.
- **Mesh/Grid node** – a point of the model processor's internal grid. This depends on the model.
- **Processor step (P)** – Model's have variousmessage-passing steps within it's processor.
- **Translator** – a learned mapping that puts earlier processor steps onto the basis of the final processor step, allowing channels to be compared across steps.
- **Forecast time / initialisation** – the model starts at the initialisation time (fit) and forecasts 6 hours ahead (flt).
- **Residual** – the change of a meteorological variable over those 6 hours (forecast time minus
  initialisation).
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
- **Static vs dynamic channel** – a static channel hardly changes over time (it mostly encodes
  geography, e.g. land/sea); a dynamic channel changes with the meteorological variable.
"""

SECTIONS = {
    # ---------------- Guided workflow ----------------
    "step1": {
        "what": "Choose the model and the forecast time you want to look at, then press **Load data** in the sidebar.",
        "how": """
- **Model** – which AI model's latent data to use.
- **Forecast time** – the time the model forecasts (6 h after initialisation).
- **Translator** – expresses all processor steps in the final step's terms (recommended).
- **Number of top channels (T)** – how many of the most active channels are analysed further.
""",
    },
    "step2": {
        "what": "Pick a region by clicking on the map. The meteorological maps below show what is happening there.",
        "how": """
- **Click the map** to set the centre of the region; use the slider to change its radius.
  The mesh nodes inside the circle are used in all further steps.
- **Left map:** the chosen meteorological variable at initialisation.
- **Right map:** its change over the next 6 hours (red = increase, blue = decrease).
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
    # ---------------- Channel explorer ----------------
    "explorer_channel": {
        "what": "Picking a latent channel, it shows where on the globe it is active.",
        "how": """
- Move the **channel slider** to flick through channels, or type a number.
- **Click on the map** to inspect a point: you get that node's activation across processor steps and its most active channels there.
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
        "what": "Step through the selected times with the slider or press play.",
        "how": """
- The colour scale is the same for all times (unless you switch it off), so colours can be compared between frames.
- **Analyse this time on its own** opens the current frame in single-time mode.
- **Download GIF** saves the animation.
""",
    },
    "series_region": {
        "what": "How the activation inside your region changes over time.",
        "how": "Each line is one channel (or PC). Peaks show times when the feature is strongest in the region.",
    },
    "series_tracking": {
        "what": "Follows the latent 'fingerprint' of your region through time to see where the feature moves.",
        "how": """
- The reference is the region's latent vector at the first time.
- At each later time the most similar mesh node near the previous position is found; the path is drawn on the map.
- The search radius limits how far the feature may move between two frames.
- If the similarity drops a lot, the feature has probably decayed or changed.
""",
    },
    "series_eof": {
        "what": "PCA over all selected times together (EOF analysis): recurring patterns and how strongly they appear at each time.",
        "how": """
- Maps show each pattern (PC) at each time; the line plot shows its strength in the region over time.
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
        "what": "Do the same channels stay important over time, and which channels change with the meteorological features?",
        "how": """
- **Heatmap:** the rank of each top channel at every time (1 = most active). Rows that stay dark are persistent.
- **Static vs dynamic:** for every channel, how much it varies over time compared with how much it varies across the globe.
  Low values = static (mostly geography), high values = dynamic (meteorological features).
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
    "date": "Forecast date (UTC). Only dates with latent data can be chosen.",
    "hour": "Forecast hour (UTC).",
    "proc_step": "Processor step P used for maps, histograms, similarity and PCA (16 = final internal state).",
    "variable": "Meteorological variable shown on the maps.",
    "level": "Pressure level of the variable (hPa).",
    "radius": "Radius of the region in degrees of great-circle distance (1° ≈ 111 km).",
    "lat": "Latitude of the region centre (−90 to 90).",
    "lon": "Longitude of the region centre (−180 to 180).",
    "show_field": "Show the selected meteorological variable on the clickable map.",
    "n_pcs": "Number of principal components (C) to compute.",
    "cosine_ref": "Which latent vector of your region is compared with the rest of the globe.",
    "plot_style": "Detailed: titles, axes and labels. Paper: the clean style of the publication.",
    "mode": "Guided region analysis finds channels corresponding to a specific region; Channel explorer shows any channel.",
    "time_mode": "Look at one forecast time, or step through a series of times.",
}
