# views/embedding_view.py
#
# "Embedding & clusters" step, shared by the guided workflow and the channel
# explorer (single time and time series): 2-D embeddings (PaCMAP, t-SNE, UMAP,
# TriMap) of latent vectors, clusters computed on the input features, a linked
# global cluster map and quality scores.

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from embedding import (
    CLUSTER_METHODS,
    METHODS,
    cluster,
    cluster_summary,
    knn_preservation,
    method_available,
    random_triplet_accuracy,
    run_embedding,
)
from explanations import SECTIONS
from plotting import cluster_colors, plot_embedding_grid, plot_map
from time_player import time_viewer
from ui_components import choice, section, show_figure, viewer_hint

alt.data_transformers.disable_max_rows()

NODE_CHOICES = {"all": "All mesh nodes", "region": "Region only", "region_plus": "Region + global sample"}
COLOR_CHOICES = {"cluster": "Cluster", "region": "Inside / outside region", "lat": "Latitude",
                 "time": "Time", "channel": "A latent channel"}
METHOD_CHOICES = {**{m: METHODS[m]["label"] for m in METHODS}, "compare": "Compare all"}


def _flat_region(region, n_times, n_nodes):
    return (np.arange(n_times)[:, None] * n_nodes + np.asarray(region)[None, :]).ravel()


def _choose_sample(nodes_choice, region, n_times, n_nodes, max_points, seed=0):
    """Flat indices (time * n_nodes + node) of the samples to embed."""
    rng = np.random.default_rng(seed)
    total = n_times * n_nodes
    flat_region = _flat_region(region, n_times, n_nodes) if len(region) else np.array([], int)
    if nodes_choice == "region":
        sample = flat_region
        if len(sample) > max_points:
            sample = rng.choice(sample, max_points, replace=False)
    elif nodes_choice == "region_plus":
        keep = flat_region if len(flat_region) <= max_points else rng.choice(flat_region, max_points, replace=False)
        rest = np.setdiff1d(np.arange(total), keep)
        extra = rng.choice(rest, max(0, min(max_points - len(keep), len(rest))), replace=False)
        sample = np.concatenate([keep, extra])
    else:
        sample = np.arange(total) if total <= max_points else rng.choice(total, max_points, replace=False)
    return np.sort(sample)


def _param_widgets(method, key):
    """Widgets for a method's settings; returns the chosen values."""
    ss = st.session_state
    params = {}
    basic = [p for p in METHODS[method]["params"] if not p[8]]
    advanced = [p for p in METHODS[method]["params"] if p[8]]

    def widget(p, container):
        name, label, kind, default, lo, hi, step, help_text, _ = p
        wkey = f"{key}_{method}_{name}"
        ss.setdefault(wkey, default)
        if kind == "choice":
            return container.selectbox(label, lo, key=wkey, help=help_text)
        if kind == "int":
            return int(container.number_input(label, int(lo), int(hi), step=int(step), key=wkey, help=help_text))
        return float(container.number_input(label, float(lo), float(hi), step=float(step), key=wkey, help=help_text))

    cols = st.columns(max(len(basic), 1))
    for p, col in zip(basic, cols):
        params[p[0]] = widget(p, col)
    if advanced:
        with st.expander("Advanced settings"):
            for p in advanced:
                params[p[0]] = widget(p, st)
    return params


def _current_params(method, key):
    """Settings of a method as stored in the widgets (defaults if never shown)."""
    ss = st.session_state
    return {p[0]: ss.get(f"{key}_{method}_{p[0]}", p[3]) for p in METHODS[method]["params"]}


def embedding_section(ctx, sources, latents, region=None, circle=None, times=None, key="emb",
                      title="Step 6: Embedding & clusters"):
    """
    sources: dict name -> {"data": (T, N, F) array or None, "label": str, "sig": hashable, "why": str}
    latents: (T, N, D) latent vectors (cluster descriptions, channel colouring)
    times:   list of T timestamps
    Returns True when results are shown.
    """
    ss = st.session_state
    style = ctx["style"]
    section(title, "embedding")
    with st.expander("Which method should I use?"):
        st.markdown(SECTIONS["embedding_methods"]["what"])
        st.markdown(SECTIONS["embedding_methods"]["how"])

    n_times, n_nodes = latents.shape[:2]
    region = np.asarray(region if region is not None else [], dtype=int)
    in_region = np.zeros(n_nodes, bool)
    in_region[region] = True

    # ---------- inputs ----------
    usable = {k: v for k, v in sources.items() if v["data"] is not None}
    c1, c2, c3 = st.columns(3)
    # Default to the PCA scores ("after PCA") as soon as they exist, unless the user chose an input
    if ss.get(f"{key}_source") not in usable or ("pca" in usable and not ss.get(f"{key}_source_chosen")):
        ss[f"{key}_source"] = "pca" if "pca" in usable else next(iter(usable))
    source = c1.radio("Input features", list(usable), format_func=lambda k: usable[k]["label"], key=f"{key}_source",
                      help="What describes each mesh node. 'PCA scores' = after PCA (recommended).",
                      on_change=lambda: ss.__setitem__(f"{key}_source_chosen", True))
    for k, v in sources.items():
        if v["data"] is None and v.get("why"):
            c1.caption(f"{v['label']}: {v['why']}")
    node_options = list(NODE_CHOICES) if len(region) else ["all"]
    if ss.get(f"{key}_nodes") not in node_options:
        ss[f"{key}_nodes"] = node_options[0]
    nodes_choice = c2.radio("Mesh nodes", node_options, format_func=NODE_CHOICES.get, key=f"{key}_nodes")
    total = n_times * n_nodes
    ss.setdefault(f"{key}_max_points", min(10000, total))
    max_points = c2.slider("Maximum number of points", min(500, total), min(40000, total), step=500,
                           key=f"{key}_max_points", help="More points = more detail but slower.") \
        if total > 500 else total
    ss.setdefault(f"{key}_cluster_method", "kmeans")
    cluster_method = c3.radio("Clustering", list(CLUSTER_METHODS), format_func=CLUSTER_METHODS.get,
                              key=f"{key}_cluster_method",
                              help="Clusters are found on the input features, so all methods share them.")
    if cluster_method == "kmeans":
        ss.setdefault(f"{key}_k", 8)
        k = c3.slider("Number of clusters (k)", 2, 20, key=f"{key}_k")
        min_size = None
    else:
        ss.setdefault(f"{key}_min_size", 50)
        min_size = c3.number_input("Minimum cluster size", 5, 2000, step=5, key=f"{key}_min_size")
        k = None

    method = choice("Method", list(METHOD_CHOICES), f"{key}_method", METHOD_CHOICES, "pacmap",
                    help="PaCMAP keeps local and global structure; compare methods to be safe.")
    if method != "compare":
        ok, msg = method_available(method)
        if not ok:
            st.warning(msg)
            return False
        params = _param_widgets(method, key)
    st.caption("The first run of a method compiles code and takes longer; later runs are faster.")

    input_sig = (usable[source]["sig"], source, nodes_choice, int(max_points), hash(region.tobytes()))
    cluster_sig = (input_sig, cluster_method, k, min_size)
    label = "Compute all methods" if method == "compare" else f"Compute {METHOD_CHOICES[method]}"
    if st.button(label, key=f"{key}_run", type="primary"):
        state = ss.get(f"{key}_state")
        data = usable[source]["data"]
        n_features = data.shape[-1]
        if state is None or state["input_sig"] != input_sig:
            sample = _choose_sample(nodes_choice, region, n_times, n_nodes, int(max_points))
            if len(sample) < 20:
                st.error("Too few points to embed – select more nodes.")
                return False
            X = np.asarray(data.reshape(-1, n_features)[sample], dtype=np.float32)
            state = {"input_sig": input_sig, "sample": sample, "X": X, "embeddings": {}}
        if state.get("cluster_sig") != cluster_sig:
            with st.spinner("Clustering..."):
                labels, model = cluster(state["X"], cluster_method, k=k or 8, min_cluster_size=min_size or 50)
                if cluster_method == "kmeans":
                    labels_all = np.concatenate([model.predict(np.asarray(data[t], dtype=np.float32))
                                                 for t in range(n_times)]).reshape(n_times, n_nodes)
                else:
                    labels_all = np.full(total, -2, dtype=int)
                    labels_all[state["sample"]] = labels
                    labels_all = labels_all.reshape(n_times, n_nodes)
            state.update(cluster_sig=cluster_sig, labels=labels, labels_all=labels_all)
        to_run = [m for m in METHODS if method_available(m)[0]] if method == "compare" else [method]
        for m in to_run:
            p = params if m == method else _current_params(m, key)
            p_sig = tuple(sorted(p.items()))
            if state["embeddings"].get(m, {}).get("params_sig") == p_sig:
                continue
            with st.spinner(f"Computing {METHODS[m]['label']} for {len(state['X'])} points..."):
                Y, seconds = run_embedding(m, state["X"], p)
                scores = {"kNN preservation (local)": knn_preservation(state["X"], Y),
                          "Random triplet accuracy (global)": random_triplet_accuracy(state["X"], Y)}
            state["embeddings"][m] = {"params_sig": p_sig, "Y": Y, "seconds": seconds, "scores": scores}
        ss[f"{key}_state"] = state

    state = ss.get(f"{key}_state")
    if not state or not state["embeddings"]:
        return False
    if state["input_sig"] != input_sig or state.get("cluster_sig") != cluster_sig:
        st.warning("Settings changed – press the button again to update.")

    sample, labels, labels_all = state["sample"], state["labels"], state["labels_all"]
    t_idx, node_idx = np.divmod(sample, n_nodes)
    n_clusters = int(labels_all.max()) + 1 if labels_all.max() >= 0 else 1

    if method == "compare":
        _show_comparison(ctx, state, labels, key)
        return True
    if method not in state["embeddings"]:
        st.info(f"Press **{label}** to compute {METHOD_CHOICES[method]}.")
        return False

    emb = state["embeddings"][method]
    Y = emb["Y"]
    selected = _embedding_chart(ctx, Y, labels, t_idx, node_idx, in_region, latents, times, key, method, emb)
    st.caption(f"{METHOD_CHOICES[method]}: {len(Y)} points in {emb['seconds']:.1f} s · "
               + " · ".join(f"{k} = {v:.2f}" for k, v in emb["scores"].items()))

    # ---------- linked cluster map ----------
    st.markdown("**Clusters on the globe** (grey: not in the sample or no cluster)"
                + (" – nodes selected in the plot above are outlined." if len(selected) else ""))
    sig = (state["cluster_sig"], style, hash(selected.tobytes()), circle is not None)
    cluster_name = CLUSTER_METHODS[state['cluster_sig'][1]].split(' ')[0]
    meta = {"Input": sources.get(state["input_sig"][1], {}).get("label"),
            "Clustering": CLUSTER_METHODS[state["cluster_sig"][1]], "Number of clusters": n_clusters,
            "Points selected in the 2-D plot": int(len(selected)) or None}
    if n_times == 1:
        sel_nodes = node_idx[selected]
        show_figure(f"fig_emb_{key}_map", sig, lambda: plot_map(
            labels_all[0], ctx["mesh_lat"], ctx["mesh_lon"], kind="cluster", style=style, categories=n_clusters,
            title=f"Clusters ({cluster_name})", circle=circle,
            highlight=sel_nodes, cbar_label="cluster", figsize=ctx["figsize"], dpi=ctx["dpi"]),
            title=f"Clusters on the globe ({cluster_name})", meta=meta)
    else:
        viewer_hint()
        time_viewer(f"tv_{key}_clusters", times, lambda i: plot_map(
            labels_all[i], ctx["mesh_lat"], ctx["mesh_lon"], kind="cluster", style=style, categories=n_clusters,
            title=f"Clusters · forecast {times[i]:%Y-%m-%d %H} UTC", circle=circle,
            highlight=node_idx[selected][t_idx[selected] == i], cbar_label="cluster",
            figsize=ctx["figsize"], dpi=ctx["dpi"]), sig,
            export=[(f"Clusters on the globe over time ({cluster_name})", meta)])

    st.markdown("**Cluster summary**")
    flat_latents = latents.reshape(-1, latents.shape[-1])
    st.dataframe(cluster_summary(labels, ctx["mesh_lat"][node_idx], flat_latents[sample],
                                 in_region[node_idx] if len(region) else None), hide_index=True)
    st.caption("Most distinctive channels: channels whose mean activation in the cluster differs most from all "
               "points (in standard deviations).")
    return True


def _embedding_chart(ctx, Y, labels, t_idx, node_idx, in_region, latents, times, key, method, emb):
    """Interactive Altair scatter; returns indices (into the sample) selected with a box."""
    ss = st.session_state
    paper = ctx["style"] == "paper"
    color_options = [c for c in COLOR_CHOICES if c != "time" or len(times) > 1]
    if ss.get(f"{key}_color") not in color_options:
        ss[f"{key}_color"] = "cluster"
    c1, c2 = st.columns([2, 1])
    color_by = c1.radio("Colour points by", color_options, format_func=COLOR_CHOICES.get, key=f"{key}_color",
                        horizontal=True)
    df = pd.DataFrame({"x": Y[:, 0], "y": Y[:, 1], "node": node_idx,
                       "lat": np.round(ctx["mesh_lat"][node_idx], 2), "lon": np.round(ctx["mesh_lon"][node_idx], 2),
                       "time": [f"{times[t]:%Y-%m-%d %H}" for t in t_idx]})
    if color_by == "cluster":
        n = int(max(labels.max(), 0)) + 1
        df["colour"] = np.where(labels < 0, "none", labels.astype(str))
        domain = [str(i) for i in range(n)] + (["none"] if (labels < 0).any() else [])
        color = alt.Color("colour:N", title="cluster", sort=domain,
                          scale=alt.Scale(domain=domain, range=cluster_colors(n) + ["#d0d0d0"]))
    elif color_by == "region":
        df["colour"] = np.where(in_region[node_idx], "inside region", "outside")
        color = alt.Color("colour:N", title="", scale=alt.Scale(domain=["inside region", "outside"],
                                                                range=["#8C6F5A", "#C9D8B6"]))
    elif color_by == "lat":
        df["colour"] = df["lat"]
        color = alt.Color("colour:Q", title="latitude", scale=alt.Scale(scheme="viridis"))
    elif color_by == "time":
        df["colour"] = df["time"]
        color = alt.Color("colour:O", title="time", scale=alt.Scale(scheme="viridis"))
    else:
        ss.setdefault(f"{key}_color_channel", 0)
        ch = c2.number_input("Channel", 0, latents.shape[-1] - 1, step=1, key=f"{key}_color_channel")
        df["colour"] = latents[t_idx, node_idx, int(ch)]
        vmax = float(np.abs(df["colour"]).max()) or 1.0
        color = alt.Color("colour:Q", title=f"channel {int(ch)}",
                          scale=alt.Scale(scheme="purpleorange", domain=[-vmax, vmax], reverse=True))

    brush = alt.selection_interval(name="brush")
    axis = None if paper else alt.Axis(title=None, grid=False, labels=False, ticks=False)
    size = float(np.clip(40000 / max(len(df), 1), 4, 40))
    chart = (alt.Chart(df).mark_circle(size=size, opacity=0.75)
             .encode(x=alt.X("x:Q", axis=axis), y=alt.Y("y:Q", axis=axis), color=color,
                     tooltip=["node", "lat", "lon", "time", "colour"])
             .add_params(brush).properties(height=460))
    if not paper:
        chart = chart.properties(title=f"{METHOD_CHOICES[method]} embedding – drag a box to select points")
    event = st.altair_chart(chart, on_select="rerun", key=f"{key}_chart_{method}", width="stretch")
    box = (event or {}).get("selection", {}).get("brush", {}) if event else {}
    if box and "x" in box and "y" in box:
        (x0, x1), (y0, y1) = sorted(box["x"]), sorted(box["y"])
        mask = (Y[:, 0] >= x0) & (Y[:, 0] <= x1) & (Y[:, 1] >= y0) & (Y[:, 1] <= y1)
        st.caption(f"{int(mask.sum())} points selected.")
        return np.where(mask)[0]
    return np.array([], dtype=int)


def _show_comparison(ctx, state, labels, key):
    done = {METHODS[m]["label"]: e for m, e in state["embeddings"].items()}
    if not done:
        return
    sig = (state["cluster_sig"], ctx["style"], tuple(sorted((k, v["params_sig"]) for k, v in state["embeddings"].items())))
    show_figure(f"fig_emb_{key}_compare", sig, lambda: plot_embedding_grid(
        {name: (e["Y"], f"{e['seconds']:.1f} s") for name, e in done.items()}, labels, style=ctx["style"],
        dpi=ctx["dpi"]),
        title="Embedding methods compared",
        meta={"Methods": ", ".join(done), "Points": len(state["X"]),
              **{f"{name} scores": ", ".join(f"{k} {v:.2f}" for k, v in e["scores"].items())
                 for name, e in done.items()}})
    table = pd.DataFrame([{"Method": name, "Run time (s)": round(e["seconds"], 1),
                           **{k: round(v, 3) for k, v in e["scores"].items()}} for name, e in done.items()])
    st.dataframe(table, hide_index=True)
    st.caption("All panels use the same clusters (colours). kNN preservation: share of each point's 10 nearest "
               "neighbours kept in 2-D (local structure). Random triplet accuracy: share of random point triplets "
               "whose distance order is kept (global structure). Higher is better for both.")
    unavailable = [METHODS[m]["label"] for m in METHODS if not method_available(m)[0]]
    if unavailable:
        st.caption(f"Not installed: {', '.join(unavailable)}.")
