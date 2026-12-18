"""Inspect training duplicates, near-duplicates, formulas, and build locked splits_v1.json."""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.data_interface.loader import load_train_records

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula(formula: str) -> Dict[str, int]:
    """Parse a chemical formula string like 'Mo2S4' or 'BiI3' into {elem: count}."""
    counts: Dict[str, int] = defaultdict(int)
    pos = 0
    for m in _ELEM_RE.finditer(formula):
        if m.start() != pos:
            raise ValueError(f"Unexpected characters in formula {formula!r} at {pos}")
        elem = m.group(1)
        cnt = int(m.group(2)) if m.group(2) else 1
        counts[elem] += cnt
        pos = m.end()
    if pos != len(formula):
        raise ValueError(f"Unparsed trailing characters in formula {formula!r}")
    return dict(counts)


def reduced_formula(counts: Dict[str, int]) -> str:
    """Return canonical reduced chemical formula sorted alphabetically by element symbol."""
    if not counts:
        return ""
    g = 0
    for c in counts.values():
        g = math.gcd(g, c)
    parts = []
    for el in sorted(counts.keys()):
        n = counts[el] // g
        parts.append(f"{el}{n}" if n > 1 else el)
    return "".join(parts)


def inspect_train_data() -> None:
    records = load_train_records(as_numpy=True)
    n = len(records)
    print(f"Loaded {n} training records.")

    # 1. Decimal precision of a, b, c, alpha, beta, gamma
    a_decs = Counter()
    angle_decs = Counter()
    coord_decs = Counter()
    comp_vs_reduced = 0
    comp_vs_caption_mismatch = 0
    comp_is_unreduced = 0

    img_hashes: Dict[str, List[int]] = defaultdict(list)
    caption_hashes: Dict[str, List[int]] = defaultdict(list)
    reduced_groups: Dict[str, List[int]] = defaultdict(list)
    raw_comp_groups: Dict[str, List[int]] = defaultdict(list)

    imgs = np.empty((n, 256, 256), dtype=np.uint8)
    a_vals = np.empty(n, dtype=np.float64)
    b_vals = np.empty(n, dtype=np.float64)
    gammas = np.empty(n, dtype=np.float64)

    for i, rec in enumerate(records):
        arr = rec.image_array
        imgs[i] = arr
        a_vals[i] = rec.a
        b_vals[i] = rec.b
        gammas[i] = rec.gamma

        h_img = hashlib.sha256(arr.tobytes()).hexdigest()
        img_hashes[h_img].append(i)

        h_cap = hashlib.sha256(rec.caption.strip().encode("utf-8")).hexdigest()
        caption_hashes[h_cap].append(i)

        # Parse formula
        fc = parse_formula(rec.composition)
        rf = reduced_formula(fc)
        reduced_groups[rf].append(i)
        raw_comp_groups[rec.composition].append(i)
        if rf != rec.composition:
            comp_vs_reduced += 1
        g_fc = 0
        for v in fc.values():
            g_fc = math.gcd(g_fc, v)
        if g_fc > 1:
            comp_is_unreduced += 1

        cap_fc = Counter(rec.elements)
        if reduced_formula(cap_fc) != rf:
            comp_vs_caption_mismatch += 1

        # Precision inspection
        lines = [ln.strip() for ln in rec.caption.strip().splitlines() if ln.strip()]
        tok0 = lines[0].split()
        tok1 = lines[1].split()
        for t in tok0:
            a_decs[len(t.split(".")[1]) if "." in t else 0] += 1
        for t in tok1:
            angle_decs[len(t.split(".")[1]) if "." in t else 0] += 1
        if len(lines) > 2:
            t2 = lines[2].split()
            for t in t2[1:4]:
                t_clean = t.rstrip(".")
                coord_decs[len(t_clean.split(".")[1]) if "." in t_clean else 0] += 1

    print("\n--- Formula & Precision ---")
    print(f"Unique raw compositions: {len(raw_comp_groups)}")
    print(f"Unique reduced formulas: {len(reduced_groups)}")
    print(f"Compositions with gcd > 1 (unreduced in prompt!): {comp_is_unreduced} / {n}")
    print(f"Reduced formula mismatch between prompt and caption elements: {comp_vs_caption_mismatch}")
    print(f"Lattice length decimal places: {dict(a_decs)}")
    print(f"Lattice angle decimal places:  {dict(angle_decs)}")
    print(f"Coord decimal places (line 2): {dict(coord_decs)}")

    # Print sample raw compositions with gcd > 1
    def _gcd_list(vals):
        g = 0
        for v in vals:
            g = math.gcd(g, v)
        return g

    unred_examples = [
        (rec.id, rec.composition, rec.num_atoms, reduced_formula(parse_formula(rec.composition)))
        for rec in records
        if _gcd_list(parse_formula(rec.composition).values()) > 1
    ][:10]
    print(f"Sample unreduced compositions: {unred_examples}")

    # 2. Exact image and caption duplicates
    exact_img_dups = [idxs for idxs in img_hashes.values() if len(idxs) > 1]
    exact_cap_dups = [idxs for idxs in caption_hashes.values() if len(idxs) > 1]
    print("\n--- Exact Duplicates ---")
    print(f"Exact image duplicate clusters: {len(exact_img_dups)} (total records: {sum(len(c) for c in exact_img_dups)})")
    for c in exact_img_dups[:10]:
        info = [(records[i].id, records[i].composition, records[i].a, records[i].b, records[i].gamma) for i in c]
        print("  img dup:", info)
    print(f"Exact caption duplicate clusters: {len(exact_cap_dups)} (total records: {sum(len(c) for c in exact_cap_dups)})")
    for c in exact_cap_dups[:10]:
        info = [(records[i].id, records[i].composition, records[i].a, records[i].b, records[i].gamma) for i in c]
        print("  cap dup:", info)

    # 3. Near-duplicate images (downsampled 32x32 block mean -> fast pairwise L2, then verify full 256x256 MAE & corr)
    print("\n--- Near-Duplicate Image Scan ---")
    ds = imgs.reshape(n, 32, 8, 32, 8).mean(axis=(2, 4)).reshape(n, 1024).astype(np.float32)
    # Compute squared Euclidean distance matrix
    sq_norms = np.sum(ds * ds, axis=1)
    dists_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (ds @ ds.T)
    np.maximum(dists_sq, 0.0, out=dists_sq)
    rmse_ds = np.sqrt(dists_sq / 1024.0)
    np.fill_diagonal(rmse_ds, 999.0)

    # Also compute normalized Pearson correlation on 32x32
    ds_centered = ds - ds.mean(axis=1, keepdims=True)
    ds_norm = np.linalg.norm(ds_centered, axis=1, keepdims=True) + 1e-8
    ds_unit = ds_centered / ds_norm
    corr_ds = ds_unit @ ds_unit.T
    np.fill_diagonal(corr_ds, -1.0)

    for thresh in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]:
        pairs = np.argwhere(np.triu(rmse_ds < thresh, k=1))
        print(f"  32x32 RMSE < {thresh:4.1f}: {len(pairs)} pairs")

    for cthresh in [0.9999, 0.999, 0.995, 0.99, 0.98]:
        pairs = np.argwhere(np.triu(corr_ds > cthresh, k=1))
        print(f"  32x32 Corr > {cthresh:.4f}: {len(pairs)} pairs")

    # Verify full 256x256 MAE and RMSE on candidate pairs with rmse_ds < 10.0 or corr_ds > 0.98
    cand_mask = np.triu((rmse_ds < 10.0) | (corr_ds > 0.98), k=1)
    cand_pairs = np.argwhere(cand_mask)
    print(f"Evaluating full 256x256 similarity on {len(cand_pairs)} candidate pairs...")
    full_stats = []
    for i, j in cand_pairs:
        diff = np.abs(imgs[i].astype(np.float32) - imgs[j].astype(np.float32))
        mae = float(diff.mean())
        rmse = float(np.sqrt(np.mean(diff * diff)))
        maxd = float(diff.max())
        a_i, a_j = imgs[i].astype(np.float32), imgs[j].astype(np.float32)
        c_full = float(np.corrcoef(a_i.ravel(), a_j.ravel())[0, 1])
        full_stats.append((mae, rmse, maxd, c_full, int(i), int(j)))
    full_stats.sort()

    for mae_th in [0.0001, 0.5, 1.0, 2.0, 3.0, 5.0]:
        cnt = sum(1 for x in full_stats if x[0] <= mae_th)
        same_rf = sum(
            1 for x in full_stats
            if x[0] <= mae_th
            and reduced_formula(parse_formula(records[x[4]].composition))
            == reduced_formula(parse_formula(records[x[5]].composition))
        )
        same_a = sum(1 for x in full_stats if x[0] <= mae_th and abs(records[x[4]].a - records[x[5]].a) < 0.02)
        print(f"  Full 256x256 MAE <= {mae_th:6.4f}: {cnt:4d} pairs (same reduced formula: {same_rf}, |da|<0.02: {same_a})")

    print("\nTop 25 closest full-256x256 image pairs:")
    for mae, rmse, maxd, c_full, i, j in full_stats[:25]:
        ri, rj = records[i], records[j]
        print(
            f"  MAE={mae:5.2f} RMSE={rmse:5.2f} max={maxd:3.0f} corr={c_full:.5f} | "
            f"{ri.id}({ri.composition}, a={ri.a}, b={ri.b}, g={ri.gamma}) vs "
            f"{rj.id}({rj.composition}, a={rj.a}, b={rj.b}, g={rj.gamma})"
        )

    # 4. Polymorphs (reduced formula multiplicity)
    poly_sizes = Counter(len(v) for v in reduced_groups.values())
    print("\n--- Reduced Formula Multiplicity (Polymorphs) ---")
    print("Group size histogram:", sorted(poly_sizes.items()))
    multi_rf = [(rf, idxs) for rf, idxs in reduced_groups.items() if len(idxs) > 1]
    print(f"Formulas with >=2 records: {len(multi_rf)} (covering {sum(len(v) for _, v in multi_rf)} / {n} records)")
    a_spreads = [max(a_vals[i] for i in idxs) - min(a_vals[i] for i in idxs) for _, idxs in multi_rf]
    if a_spreads:
        print(
            f"Within-formula a-spread: median={np.median(a_spreads):.3f}, "
            f"mean={np.mean(a_spreads):.3f}, P90={np.percentile(a_spreads, 90):.3f}, max={max(a_spreads):.3f}"
        )
    # Top largest reduced formula groups
    multi_rf.sort(key=lambda x: -len(x[1]))
    print("Largest reduced formula families:")
    for rf, idxs in multi_rf[:15]:
        as_str = [round(float(a_vals[i]), 2) for i in idxs]
        comps = Counter(records[i].composition for i in idxs)
        print(f"  {rf:12s} (n={len(idxs):2d}): raw_comps={dict(comps)} a={as_str}")

    # 5. Anisotropy & gamma & target a distribution
    print("\n--- Anisotropy, Gamma & Target a Distribution ---")
    eq_mask = np.isclose(a_vals, b_vals, atol=1e-6)
    gt_mask = a_vals > b_vals + 1e-6
    lt_mask = a_vals < b_vals - 1e-6
    print(f"a == b: {eq_mask.sum()} ({100*eq_mask.mean():.2f}%)")
    print(f"a >  b: {gt_mask.sum()} ({100*gt_mask.mean():.2f}%)")
    print(f"a <  b: {lt_mask.sum()} ({100*lt_mask.mean():.2f}%)")

    gamma_counts = Counter(int(round(g)) for g in gammas)
    print("Top gamma values:", gamma_counts.most_common(12))

    # Cross-tab gamma class vs anisotropy
    def gamma_cls(g: float) -> str:
        gi = int(round(g))
        if gi == 120:
            return "hex_120"
        if gi == 60:
            return "hex_60"
        if gi == 90:
            return "ortho_90"
        return "oblique"

    ct = Counter((gamma_cls(gammas[i]), "a==b" if eq_mask[i] else ("a>b" if gt_mask[i] else "a<b")) for i in range(n))
    print("Cross-tab (gamma_cls, anisotropy):")
    for k, v in sorted(ct.items()):
        print(f"  {k}: {v}")

    qs = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    print("Target a percentiles:")
    for q, val in zip(qs, np.percentile(a_vals, qs)):
        print(f"  P{q:3d}: {val:.4f} A")
    print(f"Target a mean={a_vals.mean():.4f}, std={a_vals.std():.4f}, MAD_from_median={np.mean(np.abs(a_vals - np.median(a_vals))):.4f}")


if __name__ == "__main__":
    inspect_train_data()
