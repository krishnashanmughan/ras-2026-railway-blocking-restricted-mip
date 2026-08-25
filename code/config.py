# ----------------------------------------------------------------------------
# ras_solver/config.py – RAS 2026 v2.0 Constants & Helpers
#
# Single source of truth for constants, commodity logic, and Class-I railroad
# handling used by the ZBB/Benders MIP solvers, PhysicalRouter, and exporter.
# Aligns with fast_validator_v2_0.py (official scoring).
# ----------------------------------------------------------------------------

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

# ----------------------------------------------------------------------------
# 1. OFFICIAL v2.0 SETTINGS (overridden by setting.csv)
# ----------------------------------------------------------------------------

DEFAULT_SETTINGS: Dict[str, float] = {
    "min_block_vol_short(<100mi)": 350.0,
    "min_block_vol_med(100-500mi)": 700.0,
    "min_block_vol_long(>500mi)": 1050.0,
    "max_circuitous_ratio": 1.3,
    "operating_cycle": 70.0,
    "block_fixed_cost": 2500.0,
    "transport_cost_coefficient": 1.0,
    "interchange_cost": 100.0,
    "stress_penalty_M": 5.0,
    "demand_multiplier": 1.0,
}

# Shorthand for the circuitous ratio (validator constant).
MAX_CIRCUITOUS_RATIO: float = 1.3

# ----------------------------------------------------------------------------
# 2. COMMODITY TYPE LOGIC (validator mirrors)
# ----------------------------------------------------------------------------

DIRECT_ONLY_KEYWORDS: tuple[str, ...] = (
    "intermodal",
    "automobile",
    "multilevel",
    "auto",
)

CLASSIFICATION_BLOCK_TYPES: set[str] = {"manifest", "coal", "grain"}

def is_direct_only(commodity_label: Any) -> bool:
    s = str(commodity_label or "").strip().lower()
    return any(k in s for k in DIRECT_ONLY_KEYWORDS)

def is_classification(commodity_label: Any, manifest_label: str = "manifest") -> bool:
    s = str(commodity_label or "").strip().lower()
    if s in CLASSIFICATION_BLOCK_TYPES:
        return True
    if s == str(manifest_label).strip().lower():
        return True
    return False

# ----------------------------------------------------------------------------
# 3. CLASS-I RAILROAD HANDLING (v2.0 endpoint-only interchange)
# ----------------------------------------------------------------------------

CLASS_I_RAILROADS: set[str] = {"BNSF", "CN", "CSX", "UP", "NS", "CPKC"}
_RR_ALIASES: dict[str, str] = {"CSXT": "CSX"}

# Integer encoding for vectorised interchange checks
CLASS_I_LIST: list[str] = sorted(CLASS_I_RAILROADS)
RR_TO_INT: dict[str, int] = {rr: i + 1 for i, rr in enumerate(CLASS_I_LIST)}
RR_TO_INT[""] = 0   # non-Class-I or unknown

def normalize_railroad(label: Any) -> str:
    s = str(label or "").strip().upper()
    if s in {"", "NAN", "NONE", "NULL", "-1"}:
        return ""
    return _RR_ALIASES.get(s, s)

def crosses_class_i(rr_from: str, rr_to: str) -> bool:
    r1 = normalize_railroad(rr_from)
    r2 = normalize_railroad(rr_to)
    return (
        r1 in CLASS_I_RAILROADS
        and r2 in CLASS_I_RAILROADS
        and r1 != r2
    )

def rr_to_int(rr_str: str) -> int:
    """Convert railroad string to integer for vectorised computation."""
    return RR_TO_INT.get(rr_str, 0)

# ----------------------------------------------------------------------------
# 4. C4 MINIMUM BLOCK VOLUME
# ----------------------------------------------------------------------------

def min_block_volume(distance: float, settings: Optional[Dict[str, float]] = None) -> float:
    s = settings or DEFAULT_SETTINGS
    if distance < 100.0:
        return float(s["min_block_vol_short(<100mi)"])
    if distance <= 500.0:
        return float(s["min_block_vol_med(100-500mi)"])
    return float(s["min_block_vol_long(>500mi)"])

# ----------------------------------------------------------------------------
# 5. PHYSICAL LINK CAPACITY DEFAULT
# ----------------------------------------------------------------------------

LINK_CAPACITY_DEFAULT: float = 1e12

# ----------------------------------------------------------------------------
# 6. PARALLELISM
# ----------------------------------------------------------------------------

NUM_WORKERS_OVERRIDE: Optional[int] = None

def get_num_workers() -> int:
    """Number of parallel workers for multiprocessing."""
    if NUM_WORKERS_OVERRIDE is not None:
        return NUM_WORKERS_OVERRIDE
    n = os.cpu_count() or 4
    return max(1, min(n - 1, 8))  # leave 1 core for OS, cap at 8

# ----------------------------------------------------------------------------
# 7. EXPORT-TIME BLOCK-TYPE MAPPING
# ----------------------------------------------------------------------------

_EXPORT_BLOCK_TYPE_LABEL: dict[str, str] = {
    "merchandise": "manifest",
    "manifest": "manifest",
    "coal": "coal",
    "grain": "grain",
    "automobile": "automobile",
    "intermodal": "intermodal",
}

def export_block_type_label(commodity_label: Any, manifest_label: str = "manifest") -> str:
    s = str(commodity_label or "").strip().lower()
    if s == str(manifest_label).strip().lower():
        return "manifest"
    return _EXPORT_BLOCK_TYPE_LABEL.get(s, s)

# ----------------------------------------------------------------------------
# 8. FILENAME HELPER
# ----------------------------------------------------------------------------

def scale_tag(multiplier: float) -> str:
    return f"{int(round(multiplier * 10)):02d}"

# ----------------------------------------------------------------------------
# 9. PACKAGE EXPOSURE
# ----------------------------------------------------------------------------

__all__ = [
    "DEFAULT_SETTINGS",
    "MAX_CIRCUITOUS_RATIO",
    "DIRECT_ONLY_KEYWORDS",
    "CLASSIFICATION_BLOCK_TYPES",
    "is_direct_only",
    "is_classification",
    "CLASS_I_RAILROADS",
    "CLASS_I_LIST",
    "RR_TO_INT",
    "normalize_railroad",
    "crosses_class_i",
    "rr_to_int",
    "min_block_volume",
    "LINK_CAPACITY_DEFAULT",
    "get_num_workers",
    "export_block_type_label",
    "scale_tag",
]

# ----------------------------------------------------------------------------
# 10. SELF-TEST
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    t0 = time.perf_counter()
    print(f"[START] config.py self-test at {time.strftime('%Y-%m-%d %H:%M:%S')}")

    assert is_direct_only("intermodal") is True
    assert is_classification("manifest") is True
    assert normalize_railroad("CSXT") == "CSX"
    assert crosses_class_i("BNSF", "UP") is True
    assert min_block_volume(500.0) == 700.0
    assert scale_tag(2.0) == "20"
    assert export_block_type_label("merchandise", "merchandise") == "manifest"
    assert rr_to_int("BNSF") > 0
    assert rr_to_int("") == 0

    t1 = time.perf_counter()
    print(f"[END] config.py self-test completed in {t1 - t0:.4f}s")
    print("All tests passed. config.py is ready.")
