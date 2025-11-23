"""Session state schema and helpers."""
import streamlit as st

DEFAULT_STATE: dict = {
    # --- Tab 1: Alignment ---
    # "alignment_text": None,
    # "alignment_filename": None,
    "alignments": [],
    "taxa_names": [],
    # "sequences": {},
    # "n_sites": 0,
    # "datatype": "DNA",

    # --- Tab 2: Dates ---
    "use_dates": False,
    "dates_source": "regex",
    "dates_regex": r"_(\d{4}(?:\.\d+)?)$",
    "dates_csv_text": None,
    "dates": {},
    "heights": {},
    "time_direction": "Before present",

    # --- Tab 3: Tree ---
    "tree_text": None,
    "tree_filename": None,
    "tree_type": "Unrooted",

    # --- Tab 4: Site Model  (model-choice keys only; parameter values live in registry) ---
    "subst_model": "JC69",
    "custom_model_str": "",
    "rate_heterogeneity": False,
    "weibull_categories": 4,
    "invariant": False,

    # --- Tab 5: Clock Model ---
    "clock_type": "strict",

    # --- Tab 6: Priors ---
    "coalescent": "constant",
    "skygrid_n": 10,
    "skygrid_cutoff": 10.0,
    "gmrf_integrated": False,

    # --- Tab 7: Algorithm ---
    "tree_reparam": "proportions",
    "optimizer": "torch.optim.Adam",
    "lr": 0.1,
    "iterations": 100000,
    "grad_samples": 1,
    "elbo_samples": 100,
    "output_stem": "samples",
    "n_samples": 1000,
    "convergence_every": 100,
    "tol_rel_obj": 0.01,

    # --- Central parameter registry (replaces all scattered *_init / *_estimate keys) ---
    "parameter_registry": [],
}


def init_state() -> None:
    for key, val in DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_registry() -> list:
    """Return the current parameter registry, rebuilding it if empty."""
    from .parameter_registry import build_default_registry, merge_registry
    state = st.session_state
    new_default = build_default_registry(state)
    old = state.get("parameter_registry") or []
    merged = merge_registry(old, new_default)
    state["parameter_registry"] = merged
    return merged


def s(key: str):
    return st.session_state[key]


def has_alignment() -> bool:
    return len(st.session_state.get("alignments", [])) > 0


def has_tree() -> bool:
    return bool(st.session_state.get("tree_text"))


def has_dates() -> bool:
    return bool(st.session_state.get("dates"))


def is_time_tree() -> bool:
    return st.session_state.get("tree_type") == "Time tree"


def n_taxa() -> int:
    return len(st.session_state.get("taxa_names", []))
