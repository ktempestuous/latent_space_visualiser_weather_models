# views/paper_figure.py
#
# Build a multi-panel figure in the style of the publication (rows = times or
# cases, columns = map types), with editable column titles, date row labels and
# panel letters; download as PNG or PDF.

import io

import streamlit as st

from explanations import SECTIONS
from plotting import fig_to_png, plot_paper_grid

ORDINALS = ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth", "Tenth"]


def pc_title(k):
    return f"{ORDINALS[k]} principal component" if k < len(ORDINALS) else f"Principal component {k}"


def paper_figure_section(ctx, sources, times, single_label=None, key="paperfig"):
    """
    sources:      dict label -> {"title": default column title, "panel": callable(i) -> draw_map arguments}
    times:        list of times; with one time, rows are added one by one ("Add this view as a row")
    single_label: row label used in single-time mode
    """
    ss = st.session_state
    with st.expander("📄 Export a paper figure (multi-panel, paper style)"):
        st.markdown(SECTIONS["paper_figure"]["what"])
        with st.popover("How does it work?"):
            st.markdown(SECTIONS["paper_figure"]["how"])
        if not sources:
            st.info("Run the analysis steps first – their maps can then be combined here.")
            return

        labels = list(sources)
        ss.setdefault(f"{key}_cols", labels[:min(3, len(labels))])
        ss[f"{key}_cols"] = [c for c in ss[f"{key}_cols"] if c in labels]
        cols = st.multiselect("Columns (map types)", labels, max_selections=4, key=f"{key}_cols")
        titles = []
        if cols:
            title_cols = st.columns(len(cols))
            for j, (c, box) in enumerate(zip(cols, title_cols)):
                titles.append(box.text_input(f"Title of column {j + 1}", value=sources[c]["title"],
                                             key=f"{key}_title_{c}"))

        series = len(times) > 1
        if series:
            options = list(range(len(times)))
            ss.setdefault(f"{key}_rows_sel", options[:min(3, len(options))])
            chosen = st.multiselect("Rows (times)", options, format_func=lambda i: f"{times[i]:%Y-%m-%d %H:%M} UTC",
                                    max_selections=6, key=f"{key}_rows_sel")
            rows = [{"label": f"{times[i]:%Y-%m-%d %H:%M} UTC", "panels": [sources[c]["panel"](i) for c in cols]}
                    for i in chosen]
        else:
            stored = ss.setdefault(f"{key}_rows", [])
            c_add, c_clear = st.columns(2)
            if c_add.button("Add this view as a row", key=f"{key}_add", disabled=not cols,
                            help="Stores the selected maps of the current time and region; change the time or "
                                 "region and add further rows."):
                stored.append({"label": single_label, "panels": [sources[c]["panel"](0) for c in cols]})
            if c_clear.button("Remove all rows", key=f"{key}_clear", disabled=not stored):
                stored.clear()
            for r, row in enumerate(stored):
                st.caption(f"Row {r + 1}: {row['label']} ({len(row['panels'])} panels)")
            rows = stored

        c1, c2 = st.columns(2)
        ss.setdefault(f"{key}_letters", True)
        letters = c1.checkbox("Panel letters (a), (b), …", key=f"{key}_letters")
        ss.setdefault(f"{key}_dpi", 300)
        dpi = c2.select_slider("Resolution (dpi)", [150, 300, 600], key=f"{key}_dpi")

        if st.button("Build figure", key=f"{key}_build", type="primary", disabled=not (rows and cols)):
            with st.spinner("Rendering figure..."):
                fig = plot_paper_grid([r["panels"] for r in rows], titles, [r["label"] for r in rows],
                                      dpi=dpi, letters=letters)
                pdf = io.BytesIO()
                fig.savefig(pdf, format="pdf", bbox_inches="tight")
                ss[f"{key}_out"] = (fig_to_png(fig), pdf.getvalue())
        if ss.get(f"{key}_out"):
            png, pdf = ss[f"{key}_out"]
            st.image(png, width="stretch")
            d1, d2 = st.columns(2)
            d1.download_button("Download PNG", png, file_name="latent_space_figure.png", mime="image/png",
                               key=f"{key}_dl_png")
            d2.download_button("Download PDF", pdf, file_name="latent_space_figure.pdf", mime="application/pdf",
                               key=f"{key}_dl_pdf")
