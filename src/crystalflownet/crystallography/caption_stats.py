"""Structure caption numerical precision analysis and in-plane lattice-order statistics.

Analyzes decimal rounding and angle floor-truncation quantization in C2DB structure
captions (2-decimal lattice lengths in Angstroms, integer-truncated lattice angles in
degrees, 3-decimal fractional coordinates) and computes summary statistics on in-plane
``(a, b)`` length ordering across angle, crystal-system, and stoichiometry subsets.
"""

import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np


def parse_formula_counts(formula: str) -> Dict[str, int]:
    """Parse a chemical formula string into element -> count mapping."""
    tokens = re.findall(r"([A-Z][a-z]*)(\d*)", formula.strip())
    counts: Dict[str, int] = {}
    for el, num in tokens:
        if not el:
            continue
        c = int(num) if num else 1
        counts[el] = counts.get(el, 0) + c
    return counts


def anonymous_stoichiometry(formula: str) -> str:
    """Return canonical anonymous stoichiometry prototype (sorted ascending counts: e.g. A, AB, AB2, ABC, AB3)."""
    counts = parse_formula_counts(formula)
    vals = sorted(counts.values())
    if not vals:
        return ""
    g = vals[0]
    for v in vals[1:]:
        g = math.gcd(g, v)
    vals = [v // g for v in vals]
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(f"{letters[i]}{v if v > 1 else ''}" for i, v in enumerate(vals))


def compute_caption_precision_audit(records: Sequence[Any]) -> Dict[str, Any]:
    """Analyze decimal precision and rounding/truncation quantization of structure captions.

    Inspects caption formatting across a record sequence:
    - Lattice lengths ``a, b, c`` (Angstroms): 2 decimal places (``0.01 A`` grid).
    - Lattice angles ``alpha, beta, gamma`` (degrees): floor-truncated integers toward zero.
    - Fractional coordinates ``(u, v, w)`` in ``[0, 1)^3``: 3 decimal places (``0.001`` grid).
    """
    a_dec: Counter = Counter()
    b_dec: Counter = Counter()
    c_dec: Counter = Counter()
    angle_dec: Counter = Counter()
    coord_dec: Counter = Counter()
    max_a_mismatch = 0.0

    gamma_vals: Counter = Counter()
    alpha_vals: Counter = Counter()
    beta_vals: Counter = Counter()

    g119_total = 0
    g119_aeqb = 0
    g119_near_eq = 0
    g59_total = 0

    c_lengths = []
    ab_lengths = []

    for rec in records:
        caption = rec["caption"] if isinstance(rec, dict) else rec.caption
        rec_a = float(rec["a"] if isinstance(rec, dict) else rec.a)
        rec_b = float(rec["b"] if isinstance(rec, dict) else rec.b)
        rec_c = float(rec["c"] if isinstance(rec, dict) else rec.c)
        c_lengths.append(rec_c)
        ab_lengths.extend([rec_a, rec_b])

        lines = [ln.strip() for ln in caption.strip().splitlines() if ln.strip()]
        t_abc = lines[0].split()
        t_ang = lines[1].split()

        max_a_mismatch = max(max_a_mismatch, abs(rec_a - float(t_abc[0])))
        for tok, cnt in zip(t_abc, (a_dec, b_dec, c_dec)):
            cnt[len(tok.split(".")[1]) if "." in tok else 0] += 1

        for tok in t_ang:
            angle_dec[len(tok.split(".")[1]) if "." in tok else 0] += 1

        al_i, be_i, ga_i = int(t_ang[0]), int(t_ang[1]), int(t_ang[2])
        alpha_vals[al_i] += 1
        beta_vals[be_i] += 1
        gamma_vals[ga_i] += 1

        if ga_i == 119:
            g119_total += 1
            if rec_a == rec_b:
                g119_aeqb += 1
            if abs(rec_a - rec_b) <= 0.0101:
                g119_near_eq += 1
        if ga_i == 59:
            g59_total += 1

        for ln in lines[2:]:
            parts = ln.split()
            for tok in parts[1:4]:
                clean_tok = tok.rstrip(".")
                coord_dec[len(clean_tok.split(".")[1]) if "." in clean_tok else 0] += 1

    mean_ab = float(np.mean(ab_lengths))
    mean_c = float(np.mean(c_lengths))
    max_c = float(np.max(c_lengths))

    return {
        "n_records": len(records),
        "max_target_a_vs_caption_a_diff": max_a_mismatch,
        "a_decimal_places": dict(a_dec),
        "b_decimal_places": dict(b_dec),
        "c_decimal_places": dict(c_dec),
        "angle_decimal_places": dict(angle_dec),
        "coord_decimal_places": dict(coord_dec),
        "alpha_distribution": dict(alpha_vals),
        "beta_distribution": dict(beta_vals),
        "gamma_distribution": dict(gamma_vals.most_common()),
        "truncated_119_total": g119_total,
        "truncated_119_exact_a_eq_b": g119_aeqb,
        "truncated_119_within_0p01": g119_near_eq,
        "truncated_59_total": g59_total,
        "theoretical_rounding_errors": {
            "length_step_A": 0.01,
            "length_uniform_mae_A": 0.0025,
            "length_uniform_rmse_A": float(0.01 / math.sqrt(12.0)),
            "length_max_abs_err_A": 0.0050,
            "angle_truncation_formula": "str(int(angle)) [floor truncation toward zero]",
            "angle_max_err_deg": 1.0,
            "angle_1deg_cartesian_shear_at_mean_b_A": float(mean_ab * math.pi / 180.0),
            "coord_step_frac": 0.001,
            "coord_inplane_mean_abs_err_A": float(0.00025 * mean_ab),
            "coord_z_mean_abs_err_A": float(0.00025 * mean_c),
            "coord_z_max_abs_err_at_max_c_A": float(0.0005 * max_c),
        },
    }


def compute_lattice_order_stats(records: Iterable[Any]) -> Dict[str, Any]:
    """Compute ``a`` vs ``b`` ordering counts, fractions, and ``min(a,b)``/``max(a,b)``/mean MAE (in Angstroms)."""
    recs = list(records)
    n = len(recs)
    if n == 0:
        return {
            "n": 0,
            "a_eq_b": 0,
            "a_gt_b": 0,
            "a_lt_b": 0,
            "frac_eq": 0.0,
            "frac_gt": 0.0,
            "frac_lt": 0.0,
            "mae_min": 0.0,
            "mae_max": 0.0,
            "mae_avg": 0.0,
            "mean_abs_diff": 0.0,
        }
    a = np.array([float(r["a"] if isinstance(r, dict) else r.a) for r in recs], dtype=np.float64)
    b = np.array([float(r["b"] if isinstance(r, dict) else r.b) for r in recs], dtype=np.float64)
    eq = int(np.sum(a == b))
    gt = int(np.sum(a > b))
    lt = int(np.sum(a < b))
    return {
        "n": n,
        "a_eq_b": eq,
        "a_gt_b": gt,
        "a_lt_b": lt,
        "frac_eq": float(eq / n),
        "frac_gt": float(gt / n),
        "frac_lt": float(lt / n),
        "mae_min": float(np.mean(np.abs(np.minimum(a, b) - a))),
        "mae_max": float(np.mean(np.abs(np.maximum(a, b) - a))),
        "mae_avg": float(np.mean(np.abs(0.5 * (a + b) - a))),
        "mean_abs_diff": float(np.mean(np.abs(a - b))),
    }


def compute_full_task1_report(records: Sequence[Any], crystal_systems: Sequence[str] = ()) -> Dict[str, Any]:
    """Compute caption precision and in-plane lattice-order statistics across dataset subsets.

    Aggregates ``compute_caption_precision_audit`` and ``compute_lattice_order_stats``
    over the full sequence, its first 100 entries, anisotropic (``a ≠ b``) entries,
    included-angle ``gamma`` classes, top anonymous stoichiometries, and optional crystal systems.
    """
    precision = compute_caption_precision_audit(records)
    first_100 = compute_lattice_order_stats(records[:100])
    all_records = compute_lattice_order_stats(records)
    anisotropic = compute_lattice_order_stats(
        [r for r in records if (r["a"] if isinstance(r, dict) else r.a) != (r["b"] if isinstance(r, dict) else r.b)]
    )

    def _get(r, key):
        return r[key] if isinstance(r, dict) else getattr(r, key)

    by_gamma = {
        "gamma == 90": compute_lattice_order_stats([r for r in records if int(_get(r, "gamma")) == 90]),
        "gamma == 120": compute_lattice_order_stats([r for r in records if int(_get(r, "gamma")) == 120]),
        "gamma == 119 (all)": compute_lattice_order_stats([r for r in records if int(_get(r, "gamma")) == 119]),
        "gamma == 119 & |a-b|<=0.01 (truncated 120)": compute_lattice_order_stats(
            [r for r in records if int(_get(r, "gamma")) == 119 and abs(_get(r, "a") - _get(r, "b")) <= 0.0101]
        ),
        "gamma == 119 & |a-b|>0.01 (distorted/oblique)": compute_lattice_order_stats(
            [r for r in records if int(_get(r, "gamma")) == 119 and abs(_get(r, "a") - _get(r, "b")) > 0.0101]
        ),
        "gamma in {59, 60}": compute_lattice_order_stats([r for r in records if int(_get(r, "gamma")) in (59, 60)]),
        "oblique gamma not in {59,60,90,119,120}": compute_lattice_order_stats(
            [r for r in records if int(_get(r, "gamma")) not in (59, 60, 90, 119, 120)]
        ),
    }

    stoich_of = [anonymous_stoichiometry(_get(r, "composition")) for r in records]
    top_stoichs = [s for s, _ in Counter(stoich_of).most_common(12)]
    by_stoichiometry = {
        s: compute_lattice_order_stats([r for r, st in zip(records, stoich_of) if st == s])
        for s in top_stoichs
    }
    other = [r for r, st in zip(records, stoich_of) if st not in set(top_stoichs)]
    if other:
        by_stoichiometry["Other"] = compute_lattice_order_stats(other)

    by_crystal_system = {}
    if crystal_systems and len(crystal_systems) == len(records):
        for cs in ["trigonal", "hexagonal", "tetragonal", "orthorhombic", "monoclinic", "triclinic"]:
            by_crystal_system[cs] = compute_lattice_order_stats(
                [r for r, c in zip(records, crystal_systems) if c == cs]
            )

    return {
        "precision_audit": precision,
        "first_100": first_100,
        "all_records": all_records,
        "anisotropic_subset": anisotropic,
        "by_gamma": by_gamma,
        "by_crystal_system": by_crystal_system,
        "by_stoichiometry": by_stoichiometry,
    }
