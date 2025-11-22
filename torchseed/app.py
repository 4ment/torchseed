"""Torchtree GUI – BEAUTi-style configuration builder.

Run with:
    streamlit run torchtree_gui/app.py
"""
from __future__ import annotations

import os
import sys

# When Streamlit runs this file as __main__ the package root is not on sys.path.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from torchseed.state import init_state
from torchseed.tabs import (
    tab_alignment,
    tab_algorithm,
    tab_clock,
    tab_dates,
    tab_output,
    tab_priors,
    tab_site_model,
    tab_tree,
)

st.set_page_config(
    page_title="torchtree GUI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

init_state()

st.title("torchtree GUI")
st.caption(
    "Graphical configuration builder for torchtree — "
    "generates a valid JSON config for variational inference."
)

tabs = st.tabs(
    [
        "1 · Alignment",
        "2 · Dates",
        "3 · Tree",
        "4 · Site Model",
        "5 · Clock Model",
        "6 · Priors",
        "7 · Algorithm",
        "8 · Output",
    ]
)

with tabs[0]:
    tab_alignment.render()

with tabs[1]:
    tab_dates.render()

with tabs[2]:
    tab_tree.render()

with tabs[3]:
    tab_site_model.render()

with tabs[4]:
    tab_clock.render()

with tabs[5]:
    tab_priors.render()

with tabs[6]:
    tab_algorithm.render()

with tabs[7]:
    tab_output.render()
