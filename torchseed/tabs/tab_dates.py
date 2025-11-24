"""Tab 2 – Dates."""
from __future__ import annotations

import re

import streamlit as st

from ..state import has_alignment, init_state


def _parse_dates_from_names(
    names: list[str], pattern: str
) -> tuple[dict[str, float], list[str]]:
    dates: dict[str, float] = {}
    failed: list[str] = []
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        return {}, [f"Invalid regex: {exc}"]
    for name in names:
        m = rx.search(name)
        if m:
            try:
                dates[name] = float(m.group(1))
            except (IndexError, ValueError):
                failed.append(name)
        else:
            failed.append(name)
    return dates, failed


def _parse_dates_from_csv(text: str) -> tuple[dict[str, float], str | None]:
    import csv, io
    dates: dict[str, float] = {}
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        return {}, "Empty CSV."
    fn = [f.strip() for f in reader.fieldnames]
    if "strain" not in fn or "date" not in fn:
        return {}, "CSV must have 'strain' and 'date' columns."
    for row in reader:
        try:
            dates[row["strain"].strip()] = float(row["date"].strip())
        except (KeyError, ValueError):
            pass
    return dates, None


def render() -> None:
    init_state()
    st.header("Dates")

    if not has_alignment():
        st.info("Load an alignment first (Tab 1).")
        return

    taxa_names: list[str] = st.session_state.alignments[0]["taxa_names"]

    use_dates = st.checkbox(
        "Use tip dates (for time trees)",
        value=st.session_state["use_dates"],
        key="use_dates",
    )

    if not use_dates:
        st.session_state["dates"] = {}
        st.info("Dates disabled – tree will be treated as unrooted.")
        st.session_state["tree_type"] = "Unrooted"
        return

    st.session_state["tree_type"] = "Time tree"

    current_time_direction = st.session_state["time_direction"]
    time_direction = st.selectbox(
        "Time direction",
        ["Since some time in the past", "Before present"],
        index=0 if current_time_direction == 'Since some time in the past' else 1,
        key="time_direction",
    )

    source = st.radio(
        "Date source",
        ["From taxon names (regex)", "From CSV file"],
        index=0 if "regex" in st.session_state["dates_source"] else 1,
        horizontal=True,
        key="dates_source",
    )

    dates: dict[str, float] = {}

    if "regex" in st.session_state["dates_source"]:
        pattern = st.text_input(
            "Regex (first capture group = decimal year)",
            value=st.session_state["dates_regex"],
        )
        st.session_state["dates_regex"] = pattern

        if st.button("Parse dates from taxon names"):
            dates, failed = _parse_dates_from_names(taxa_names, pattern)
            if failed:
                st.warning(
                    f"Could not parse dates for {len(failed)} taxa: "
                    + ", ".join(failed[:10])
                    + ("…" if len(failed) > 10 else "")
                )
            if dates:
                st.session_state["dates"] = dates
        else:
            dates = st.session_state.get("dates", {})

    else:  # CSV
        uploaded = st.file_uploader("CSV with 'strain' and 'date' columns", type=["csv"])
        if uploaded is not None:
            text = uploaded.read().decode("utf-8", errors="replace")
            st.session_state["dates_csv_text"] = text
            dates, err = _parse_dates_from_csv(text)
            if err:
                st.error(err)
            else:
                st.session_state["dates"] = dates
        else:
            dates = st.session_state.get("dates", {})

    # ── Summary ──
    if dates:
        min_d, max_d = min(dates.values()), max(dates.values())
        coverage = len(dates)
        st.success(
            f"Dates loaded for **{coverage}/{len(taxa_names)}** taxa  "
            f"· range **{min_d:.3f} – {max_d:.3f}**"
        )
        if time_direction == "Since some time in the past":
            heights = {taxon: max_d - date for taxon, date in dates.items()}
        else:
            heights = dates.copy()
        st.session_state["heights"] = heights
                
        with st.expander("Date table", expanded=True):
            import pandas as pd
            df = pd.DataFrame(
                {"Taxon": list(dates.keys()), "Date": list(dates.values()), "Age/Height": list(heights.values())}
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

        with st.expander("Date histogram", expanded=False):
            import plotly.graph_objects as go
            n_dates  = len(dates)
            max_bins = min(100, max(2, n_dates))
            default_bins = min(30, max(5, n_dates // 3 or 1))
            nbins = st.slider(
                "Number of bins", min_value=1, max_value=max_bins,
                value=default_bins, step=1, key="dates_hist_nbins",
            )
            values = list(dates.values())
            fig = go.Figure(go.Histogram(
                x=values, nbinsx=nbins,
                marker=dict(color="#1f77b4", line=dict(color="#0d4c80", width=1)),
            ))
            fig.update_layout(
                xaxis_title="Date", yaxis_title="Count",
                bargap=0.02, height=320,
                margin=dict(l=40, r=20, t=20, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)
    elif use_dates:
        st.session_state["dates"] = {taxon: 0.0 for taxon in taxa_names}
        st.session_state["heights"] = {taxon: 0.0 for taxon in taxa_names}

        with st.expander("Date table", expanded=True):
            import pandas as pd
            df = pd.DataFrame(
                {"Taxon": taxa_names, "Date": [0.0] * len(taxa_names), "Age/Height": [0.0] * len(taxa_names)}
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
