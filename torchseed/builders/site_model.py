"""Build substitution model and site model JSON dicts."""
from __future__ import annotations


def build_subst_model_json(
    model: str,
    kappa:       dict | None = None,
    frequencies: dict | None = None,
    rates:       dict | None = None,
    custom_str:  str         = "",
) -> dict:
    """Accepts pre-built Parameter dicts from the registry."""
    if model == "JC69":
        return {"id": "substmodel", "type": "JC69"}
    if model == "WAG":
        return {"id": "substmodel", "type": "WAG"}
    if model == "LG":
        return {"id": "substmodel", "type": "LG"}

    if model in ("HKY", "K80"):
        d: dict = {"id": "substmodel", "type": "HKY", "kappa": kappa}
        if frequencies is not None:
            d["frequencies"] = frequencies
        return d

    if model == "GTR":
        return {
            "id": "substmodel",
            "type": "GTR",
            "rates": rates,
            "frequencies": frequencies,
        }

    if model == "Custom":
        return {"id": "substmodel", "type": "GTR", "_custom_definition": custom_str}

    raise ValueError(f"Unknown substitution model: {model}")


def build_site_model_json(
    rate_het:   bool,
    categories: int,
    shape:      dict | None = None,
    pinv:       dict | None = None,
) -> dict:
    """Accepts pre-built Parameter dicts from the registry."""
    if rate_het:
        d: dict = {
            "id": "sitemodel",
            "type": "WeibullSiteModel",
            "categories": categories,
            "shape": shape,
        }
        if pinv is not None:
            d["invariant"] = pinv
        return d

    if pinv is not None:
        return {"id": "sitemodel", "type": "InvariantSiteModel", "invariant": pinv}

    return {"id": "sitemodel", "type": "ConstantSiteModel"}
