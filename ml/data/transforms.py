"""Pure, deterministic row-level and entity-resolution transforms for Phase 1.

Kept free of heavy C-extension dependencies so every transform is fast,
portable, and unit-testable across local Windows, HPC, and Azure runtimes.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from typing import Any

from ml.data.schema import (
    GROWTH_STAGE_CANONICAL_MAP,
    NON_SUGARCANE_PEST_PREFIXES,
    WEATHER_STATION_NAMES,
)

_NULL_TOKENS = frozenset({"", "na", "nan", "null", "none", "n/a"})
_PLOT_SUFFIX_RE = re.compile(r"(?:[_\s-]+plot[_\s-]*(\d+))$", re.IGNORECASE)


def is_missing(val: Any) -> bool:
    """Return True if value represents a missing observation."""
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip().lower() in _NULL_TOKENS
    return False


def clean_str(val: Any) -> str | None:
    """Trim whitespace and convert null tokens to None."""
    if is_missing(val):
        return None
    return str(val).strip()


def parse_float(val: Any, round_digits: int | None = None) -> float | None:
    """Parse finite float from string/number; return None if missing or non-finite."""
    if is_missing(val):
        return None
    try:
        num = float(str(val).strip())
    except (TypeError, ValueError):
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return round(num, round_digits) if round_digits is not None else num


def parse_ddmmyyyy(val: Any) -> date | None:
    """Parse DD-MM-YYYY (or YYYY-MM-DD fallback) date string."""
    s = clean_str(val)
    if s is None:
        return None
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unparseable date string: {s!r}")


def _short_hash(text: str, length: int = 10) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def resolve_entity_identity(
    raw_farmer_id: Any, raw_farmer_name: Any
) -> dict[str, Any]:
    """Resolve canonical farmer_id, plot_id, plot_label, and station flags.

    Rules verified in Phase 0 audit:
    - Non-blank Farmer_ID + plot suffix in Farmer_Name uniquely identifies every plot-day.
    - Blank Farmer_ID rows (1,453) split into 6 unnamed farm plots and 1 weather station
      ('Satki - Hub Ws').
    """
    fid = clean_str(raw_farmer_id)
    fname = clean_str(raw_farmer_name) or "UNKNOWN_NAME"
    is_weather_station = fname in WEATHER_STATION_NAMES
    is_blank_farmer_id = fid is None

    if is_blank_farmer_id:
        prefix = "STATION_" if is_weather_station else "SYNTH_BLANK_"
        canonical_farmer_id = f"{prefix}{_short_hash(fname.lower())}"
        plot_slug = "station" if is_weather_station else "plot_1"
        plot_label = "Weather Station" if is_weather_station else "Plot 1 (Unlinked ID)"
    else:
        canonical_farmer_id = fid
        match = _PLOT_SUFFIX_RE.search(fname)
        if match:
            plot_num = match.group(1)
            plot_slug = f"plot_{plot_num}"
            plot_label = f"Plot {plot_num}"
        else:
            plot_slug = "plot_1"
            plot_label = "Plot 1"

    canonical_plot_id = f"{canonical_farmer_id}__{plot_slug}"
    return {
        "farmer_id": canonical_farmer_id,
        "plot_id": canonical_plot_id,
        "plot_label": plot_label,
        "is_blank_farmer_id": is_blank_farmer_id,
        "is_weather_station": is_weather_station,
    }


def normalize_growth_stage(raw_stage: Any) -> str | None:
    """Map dataset growth stage variants to the 4 canonical sugarcane stages."""
    s = clean_str(raw_stage)
    if s is None:
        return None
    return GROWTH_STAGE_CANONICAL_MAP.get(s, s)


def classify_pest_alert(
    raw_pest_name: Any, raw_pest_risk: Any
) -> dict[str, Any]:
    """Audit and classify pest alert fields without introducing leakage."""
    pest_name = clean_str(raw_pest_name)
    pest_risk = clean_str(raw_pest_risk)
    alert_logged = pest_risk is not None or pest_name is not None

    if not alert_logged:
        return {
            "pest_alert_logged": 0,
            "pest_is_non_sugarcane": 0,
            "pest_valid_sugarcane_alert": 0,
            "pest_family": None,
        }

    is_non_sugarcane = bool(
        pest_name and pest_name.startswith(NON_SUGARCANE_PEST_PREFIXES)
    )
    if is_non_sugarcane:
        family = "Non_Sugarcane_Noise"
    elif pest_name == "SUGARCANE_MOSAIC_ALERT":
        family = "Mosaic"
    elif pest_name == "PEST_SUGARCANE_WOOLLY_APHID_ALERT":
        family = "Woolly_Aphid"
    elif pest_name == "PEST_SUGARCANE_MITE_ALERT":
        family = "Mite"
    elif pest_name == "PEST_SUGARCANE_WHITEFLY_ALERT":
        family = "Whitefly"
    elif pest_name == "PEST_SUGARCANE_PYRILLA_ALERT":
        family = "Pyrilla"
    elif pest_name == "SUGARCANE_YELLOW_LEAF_ALERT":
        family = "Yellow_Leaf"
    elif pest_name and "BORER" in pest_name:
        family = "Borer"
    elif pest_name == "PEST_SUGARCANE_APHIDS_ALERT":
        family = "Aphids"
    else:
        family = "Other_Sugarcane_Disease"

    return {
        "pest_alert_logged": 1,
        "pest_is_non_sugarcane": int(is_non_sugarcane),
        "pest_valid_sugarcane_alert": int(not is_non_sugarcane),
        "pest_family": family,
    }


def mask_mobile_number(raw_mobile: Any) -> str | None:
    """Return last-2-digit masked representation for operational display only."""
    s = clean_str(raw_mobile)
    if s is None:
        return None
    digits = re.sub(r"\D", "", s)
    if len(digits) < 4:
        return "****"
    return f"{'*' * (len(digits) - 2)}{digits[-2:]}"


def coarse_geo(lat: float | None, lon: float | None) -> tuple[float | None, float | None]:
    """Round coordinates to 0.1 deg (~11 km) so exact farm coordinates are protected."""
    if lat is None or lon is None:
        return None, None
    return round(lat, 1), round(lon, 1)
