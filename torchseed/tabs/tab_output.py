"""Tab 8 – JSON output."""
from __future__ import annotations

import json

import streamlit as st

from torchseed.builders.assemble import assemble_config
from torchseed.state import has_alignment, has_tree, init_state


def render() -> None:
    init_state()
    st.header("JSON Configuration")

    if not has_alignment() or not has_tree():
        st.info("Load an alignment (Tab 1) and a tree (Tab 3) first.")
        return

    if st.button("Generate / Refresh JSON", type="primary"):
        config, err = assemble_config(st.session_state)
        if err:
            st.error(f"Could not build configuration: {err}")
            st.session_state["_last_config"] = None
            st.session_state["_last_config_json"] = None
        else:
            st.session_state["_last_config"] = config
            st.session_state["_last_config_json"] = json.dumps(config, indent=2)

    config_json: str | None = st.session_state.get("_last_config_json")

    if config_json is not None:
        st.success("Configuration ready.")

        stem = st.session_state.get("output_stem", "config") or "config"
        filename = f"{stem}.json"

        st.download_button(
            label=f"Download {filename}",
            data=config_json,
            file_name=filename,
            mime="application/json",
        )

        with st.expander("JSON preview", expanded=True):
            # Show with syntax highlighting via st.code
            # st.code(config_json, language="json")
            st.json(config_json)

        # Component summary
        config_list = st.session_state.get("_last_config", [])
        if config_list:
            with st.expander("Component summary", expanded=False):
                rows = [
                    {"id": c.get("id", "—"), "type": c.get("type", "—")}
                    for c in config_list
                    if isinstance(c, dict)
                ]
                import pandas as pd
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        st.info("Click **Generate / Refresh JSON** to build the configuration.")
