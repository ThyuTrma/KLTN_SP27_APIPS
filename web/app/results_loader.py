"""CSV evaluation results loader for the APIPS Results page.

Reads benchmark results from ``APIPS_RESULTS_CSV`` (default ``../results/benchmark.csv``).
If the CSV file is missing or empty, returns a clearly marked placeholder structure with
NO invented numbers so the frontend renders honest ``[TBD]`` cells.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

METHOD_ORDER = [
    "Unprotected Original",
    "Fawkes",
    "Standard PGD",
    "APIPS (Low)",
    "APIPS (Mid)",
    "APIPS (High)",
]

CONDITION_KEYS = [
    ("clean", "Clean"),
    ("jpeg", "JPEG (Q75)"),
    ("resize", "Resizing"),
    ("restoration", "Face Restoration (GFPGAN)"),
    ("social", "Social Media (FB / Zalo)"),
]

_METHOD_ALIASES: dict[str, str] = {
    "clean": "Unprotected Original",
    "original": "Unprotected Original",
    "unprotected": "Unprotected Original",
    "unprotected original": "Unprotected Original",
    "fawkes": "Fawkes",
    "fawkes (baseline)": "Fawkes",
    "pgd": "Standard PGD",
    "pgd_plain": "Standard PGD",
    "standard pgd": "Standard PGD",
    "apips_low": "APIPS (Low)",
    "apips low": "APIPS (Low)",
    "apips (low)": "APIPS (Low)",
    "apips_mid": "APIPS (Mid)",
    "apips mid": "APIPS (Mid)",
    "apips (mid)": "APIPS (Mid)",
    "apips": "APIPS (Mid)",
    "apips_high": "APIPS (High)",
    "apips high": "APIPS (High)",
    "apips (high)": "APIPS (High)",
}

_CONDITION_ALIASES: dict[str, str] = {
    "clean": "clean",
    "none": "clean",
    "jpeg": "jpeg",
    "jpeg75": "jpeg",
    "jpeg_75": "jpeg",
    "resize": "resize",
    "resize0.5": "resize",
    "resize_0.5": "resize",
    "resizing": "resize",
    "gfpgan": "restoration",
    "restoration": "restoration",
    "face_restoration": "restoration",
    "social": "social",
    "fb_zalo": "social",
    "facebook": "social",
    "zalo": "social",
}


def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip().rstrip("%")
    if not s or s.lower() in {"na", "n/a", "nan", "null", "none", "-", "tbd", "[tbd]"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_bool_rate(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip().lower()
    if s in {"1", "true", "yes"}:
        return 100.0
    if s in {"0", "false", "no"}:
        return 0.0
    val = _parse_float(raw)
    if val is None:
        return None
    # Normalize [0, 1] fraction to percentage if clearly a fraction
    return val * 100.0 if 0.0 <= val <= 1.0 and "%" not in raw else val


def _canonical_method(method: str, level: str = "") -> str:
    raw = method.strip()
    lvl = level.strip().lower()
    if raw.lower() == "apips" and lvl in {"low", "mid", "high"}:
        return _METHOD_ALIASES[f"apips_{lvl}"]
    return _METHOD_ALIASES.get(raw.lower(), raw or "Unknown")


def _canonical_condition(raw: str) -> str:
    return _CONDITION_ALIASES.get(raw.strip().lower(), raw.strip().lower() or "clean")


def _placeholder_payload(csv_path: Path, reason: str) -> dict[str, Any]:
    methods_summary = [
        {
            "method": name,
            "psnr": None,
            "ssim": None,
            "lpips": None,
            "id_similarity": None,
            "psr_whitebox": None,
            "psr_blackbox": None,
            "runtime_s": None,
        }
        for name in METHOD_ORDER
    ]
    robustness = [
        {
            "method": name,
            "conditions": {key: None for key, _ in CONDITION_KEYS},
        }
        for name in ["Fawkes", "Standard PGD", "APIPS (Mid)", "APIPS (High)"]
    ]
    return {
        "available": False,
        "status_note": reason,
        "expected_file": csv_path.name,
        "conditions": [{"key": k, "label": lbl} for k, lbl in CONDITION_KEYS],
        "summary_rows": methods_summary,
        "robustness_rows": robustness,
        "row_count": 0,
    }


def load_evaluation_results(csv_path: Path) -> dict[str, Any]:
    """Load and aggregate evaluation metrics from CSV, or return placeholder structure if missing."""
    if not csv_path.exists() or not csv_path.is_file():
        return _placeholder_payload(
            csv_path,
            "No evaluation CSV file was found yet. Showing clearly marked [TBD] placeholders until benchmark runs finish.",
        )

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return _placeholder_payload(
                    csv_path,
                    "The evaluation CSV file is currently empty. Showing [TBD] placeholders.",
                )
            rows = list(reader)
    except OSError:
        return _placeholder_payload(
            csv_path,
            "Could not read the evaluation CSV file. Showing [TBD] placeholders.",
        )

    if not rows:
        return _placeholder_payload(
            csv_path,
            "The evaluation CSV contains headers only (0 experiment rows yet). Showing [TBD] placeholders.",
        )

    # Aggregate clean metrics by method, and protection rates by (method, condition)
    clean_buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    cond_buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    seen_methods: list[str] = []

    for row in rows:
        method = _canonical_method(row.get("method", ""), row.get("level", ""))
        if method not in seen_methods:
            seen_methods.append(method)
        cond = _canonical_condition(row.get("condition", "clean"))
        swapper = (row.get("swapper") or "").strip().lower()

        psr_val = _parse_bool_rate(row.get("protected") or row.get("protection_rate") or row.get("psr"))
        if psr_val is not None:
            cond_buckets[(method, cond)].append(psr_val)

        if cond == "clean":
            for src_col, dest_key in (
                ("psnr", "psnr"),
                ("ssim", "ssim"),
                ("lpips", "lpips"),
                ("cos_prot_swap", "id_similarity"),
                ("id_similarity", "id_similarity"),
                ("runtime_s", "runtime_s"),
            ):
                val = _parse_float(row.get(src_col))
                if val is not None:
                    clean_buckets[method][dest_key].append(val)

            if psr_val is not None:
                if "simswap" in swapper or "black" in swapper:
                    clean_buckets[method]["psr_blackbox"].append(psr_val)
                else:
                    clean_buckets[method]["psr_whitebox"].append(psr_val)

    ordered_methods = [m for m in METHOD_ORDER if m in seen_methods] + [
        m for m in seen_methods if m not in METHOD_ORDER
    ]

    def _avg(vals: list[float], ndigits: int) -> float | None:
        return round(mean(vals), ndigits) if vals else None

    summary_rows = []
    for m in ordered_methods:
        b = clean_buckets[m]
        summary_rows.append(
            {
                "method": m,
                "psnr": _avg(b["psnr"], 2),
                "ssim": _avg(b["ssim"], 4),
                "lpips": _avg(b["lpips"], 4),
                "id_similarity": _avg(b["id_similarity"], 3),
                "psr_whitebox": _avg(b["psr_whitebox"], 1),
                "psr_blackbox": _avg(b["psr_blackbox"], 1),
                "runtime_s": _avg(b["runtime_s"], 2),
            }
        )

    robustness_rows = []
    for m in ordered_methods:
        if m == "Unprotected Original":
            continue
        robustness_rows.append(
            {
                "method": m,
                "conditions": {
                    key: _avg(cond_buckets[(m, key)], 1)
                    for key, _ in CONDITION_KEYS
                },
            }
        )

    return {
        "available": True,
        "status_note": f"Loaded {len(rows)} evaluation records from {csv_path.name}.",
        "expected_file": csv_path.name,
        "conditions": [{"key": k, "label": lbl} for k, lbl in CONDITION_KEYS],
        "summary_rows": summary_rows,
        "robustness_rows": robustness_rows,
        "row_count": len(rows),
    }
