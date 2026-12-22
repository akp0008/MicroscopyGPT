#!/usr/bin/env python3
"""Build deterministic 5-fold cross-validation splits over all 3,155 C2DB training records.

Writes `data/splits/c2db_splits.json` using a deterministic NumPy implementation of
stratified grouped k-fold partitioning (`SEED = 20261222`). Preserves the development
and held-out audit splits (`dev_train_ids` n=2,766, `audit_ids` n=389, `rep_folds`,
`group_folds`) verbatim from `data/splits/dev_splits.json`, and adds two 5-fold schemes
covering all 3,155 training records:
  - `rep_folds_3155`: Stratified 5-fold split keeping exact/near-duplicate clusters
    intact (matching image SHA-256, matching caption SHA-256, or identical reduced
    formula with shift-invariant FFT normalized cross-correlation >= 0.85).
  - `group_folds_3155`: Stratified 5-fold split keeping every canonical reduced formula
    and near-duplicate cluster within a single fold (disjoint formulas across folds).

CLI usage:
  python scripts/build_splits.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.crystalflownet.data.loader import DATASET_METADATA, load_train_records

SEED = 20261222
NEAR_DUP_SHIFT_CORR_THRESHOLD = 0.85
LOW_SIGNAL_MAX_THRESHOLD = 200
SPLITS_V1_PATH = REPO_ROOT / "data" / "splits" / "dev_splits.json"
SPLITS_V5_PATH = REPO_ROOT / "data" / "splits" / "c2db_splits.json"

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula_counts(formula: str) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    pos = 0
    for m in _ELEM_RE.finditer(formula.strip()):
        if m.start() != pos:
            raise ValueError(f"Unexpected token in formula {formula!r} at {pos}")
        elem = m.group(1)
        cnt = int(m.group(2)) if m.group(2) else 1
        counts[elem] += cnt
        pos = m.end()
    if pos != len(formula.strip()):
        raise ValueError(f"Unparsed trailing characters in formula {formula!r}")
    return dict(counts)


def canonical_reduced_formula(formula: str) -> str:
    counts = parse_formula_counts(formula)
    g = 0
    for c in counts.values():
        g = math.gcd(g, c)
    parts = []
    for el in sorted(counts.keys()):
        n = counts[el] // max(g, 1)
        parts.append(f"{el}{n}" if n > 1 else el)
    return "".join(parts)


class _DisjointSet:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            if rx < ry:
                self.parent[ry] = rx
            else:
                self.parent[rx] = ry


def build_and_save_near_dup_clusters(
    records: Sequence[Any],
    reduced_formulas: Sequence[str],
    shift_corr_thresh: float = NEAR_DUP_SHIFT_CORR_THRESHOLD,
) -> Tuple[List[int], Dict[str, Any]]:
    """Cluster records sharing identical image/caption hashes or same reduced formula with shift correlation >= 0.85."""
    n = len(records)
    dsu = _DisjointSet(n)

    img_hash_map: Dict[str, List[int]] = defaultdict(list)
    cap_hash_map: Dict[str, List[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        h_img = hashlib.sha256(rec.image_array.tobytes()).hexdigest()
        h_cap = hashlib.sha256(rec.caption.strip().encode("utf-8")).hexdigest()
        img_hash_map[h_img].append(i)
        cap_hash_map[h_cap].append(i)

    exact_img_edges = 0
    for idxs in img_hash_map.values():
        for k in range(1, len(idxs)):
            dsu.union(idxs[0], idxs[k])
            exact_img_edges += 1

    exact_cap_edges = 0
    for idxs in cap_hash_map.values():
        for k in range(1, len(idxs)):
            dsu.union(idxs[0], idxs[k])
            exact_cap_edges += 1

    by_rf: Dict[str, List[int]] = defaultdict(list)
    for i, rf in enumerate(reduced_formulas):
        by_rf[rf].append(i)

    near_dup_edges = 0
    for _rf, idxs in by_rf.items():
        if len(idxs) < 2:
            continue
        ffts = []
        norms = []
        for i in idxs:
            arr = records[i].image_array.astype(np.float32)
            arr = arr - float(arr.mean())
            norms.append(float(np.linalg.norm(arr)) + 1e-8)
            ffts.append(np.fft.rfft2(arr))
        for p in range(len(idxs)):
            for q in range(p + 1, len(idxs)):
                cc = np.fft.irfft2(ffts[p] * np.conj(ffts[q]), s=(256, 256))
                max_corr = float(cc.max() / (norms[p] * norms[q]))
                if max_corr >= shift_corr_thresh:
                    dsu.union(idxs[p], idxs[q])
                    near_dup_edges += 1

    roots = [dsu.find(i) for i in range(n)]
    unique_roots = {r: cid for cid, r in enumerate(sorted(set(roots)))}
    cluster_ids = [unique_roots[r] for r in roots]
    cluster_sizes = Counter(cluster_ids)
    diag = {
        "exact_image_edges": exact_img_edges,
        "exact_caption_edges": exact_cap_edges,
        "same_rf_shift_corr_edges": near_dup_edges,
        "shift_corr_threshold": shift_corr_thresh,
        "total_clusters": len(unique_roots),
        "multi_record_clusters": sum(1 for s in cluster_sizes.values() if s > 1),
        "records_in_multi_clusters": sum(s for s in cluster_sizes.values() if s > 1),
        "max_cluster_size": max(cluster_sizes.values()),
    }
    return cluster_ids, diag


def build_and_save_strata(records: Sequence[Any]) -> List[str]:
    a_vals = np.array([float(r.a) for r in records], dtype=np.float64)
    q25, q50, q75 = np.percentile(a_vals, [25, 50, 75])
    strata: List[str] = []
    for r in records:
        if int(r.image_array.max()) < LOW_SIGNAL_MAX_THRESHOLD:
            strata.append("low_signal")
            continue
        if abs(float(r.a) - float(r.b)) <= 1e-6:
            aniso = "eq"
        elif float(r.a) > float(r.b):
            aniso = "gt"
        else:
            aniso = "lt"
        if float(r.a) < q25:
            qbin = "q0"
        elif float(r.a) < q50:
            qbin = "q1"
        elif float(r.a) < q75:
            qbin = "q2"
        else:
            qbin = "q3"
        strata.append(f"{aniso}_{qbin}")
    return strata


def deterministic_stratified_group_kfold(
    y_strata: np.ndarray,
    group_ids: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
) -> Dict[str, List[int]]:
    """Deterministic NumPy stratified grouped k-fold splitter balancing per-stratum and total fold sizes."""
    n = len(y_strata)
    n_classes = int(np.max(y_strata)) + 1
    rng = np.random.default_rng(int(seed))

    by_group: Dict[int, List[int]] = defaultdict(list)
    for i, g in enumerate(group_ids.tolist()):
        by_group[int(g)].append(i)

    # Compute per-group stratum histograms
    groups_info: List[Tuple[int, np.ndarray, int, float]] = []
    for g, idxs in by_group.items():
        hist = np.bincount(y_strata[idxs], minlength=n_classes).astype(np.float64)
        tie = float(rng.random())
        groups_info.append((int(g), hist, len(idxs), tie))

    total_hist = np.bincount(y_strata, minlength=n_classes).astype(np.float64)
    target_per_fold = total_hist / float(n_splits)
    inv_target = 1.0 / np.maximum(target_per_fold, 1.0)
    target_size = float(n) / float(n_splits)

    # Sort descending by group size and inverse-frequency stratum weight
    groups_info.sort(
        key=lambda t: (-t[2], -float(np.sum(t[1] * inv_target)), t[3])
    )

    fold_hists = np.zeros((n_splits, n_classes), dtype=np.float64)
    fold_sizes = np.zeros((n_splits,), dtype=np.float64)
    fold_indices: List[List[int]] = [[] for _ in range(n_splits)]

    for g, hist, sz, _tie in groups_info:
        best_k = 0
        best_cost = float("inf")
        for k in range(n_splits):
            cand_hist = fold_hists[k] + hist
            cand_sz = fold_sizes[k] + float(sz)
            # Incremental normalized variance across strata plus fold-size balance penalty
            old_err = float(np.sum(((fold_hists[k] - target_per_fold) ** 2) * inv_target))
            new_err = float(np.sum(((cand_hist - target_per_fold) ** 2) * inv_target))
            sz_err = ((cand_sz - target_size) ** 2 - (fold_sizes[k] - target_size) ** 2) / max(target_size, 1.0)
            cost = (new_err - old_err) + 0.35 * sz_err
            if cost < best_cost - 1e-12 or (abs(cost - best_cost) <= 1e-12 and fold_sizes[k] < fold_sizes[best_k]):
                best_cost = cost
                best_k = k
        fold_hists[best_k] += hist
        fold_sizes[best_k] += float(sz)
        fold_indices[best_k].extend(by_group[g])

    return {f"fold_{k}": sorted(fold_indices[k]) for k in range(n_splits)}


def build_and_save_split_summary(
    indices: Sequence[int],
    records: Sequence[Any],
    reduced_formulas: Sequence[str],
) -> Dict[str, Any]:
    a_vals = np.array([float(records[i].a) for i in indices], dtype=np.float64)
    b_vals = np.array([float(records[i].b) for i in indices], dtype=np.float64)
    return {
        "count": len(indices),
        "unique_reduced_formulas": len({reduced_formulas[i] for i in indices}),
        "a_eq_b": int(np.isclose(a_vals, b_vals, atol=1e-6).sum()),
        "a_gt_b": int((a_vals > b_vals + 1e-6).sum()),
        "a_lt_b": int((a_vals < b_vals - 1e-6).sum()),
        "low_signal_images": int(sum(1 for i in indices if int(records[i].image_array.max()) < LOW_SIGNAL_MAX_THRESHOLD)),
        "a_mean": round(float(a_vals.mean()), 4),
        "a_median": round(float(np.median(a_vals)), 4),
    }


def build_and_save_splits_v5() -> Dict[str, Any]:
    with open(SPLITS_V1_PATH, "r", encoding="utf-8") as f:
        v1 = json.load(f)

    records = load_train_records(as_numpy=True)
    n = len(records)
    assert n == 3155, f"Expected 3155 train records, got {n}"
    ids = [r.id for r in records]
    reduced_formulas = [canonical_reduced_formula(r.composition) for r in records]
    cluster_ids, dup_diag = build_and_save_near_dup_clusters(records, reduced_formulas)
    strata = build_and_save_strata(records)

    unique_strata = sorted(set(strata))
    stratum_to_int = {s: k for k, s in enumerate(unique_strata)}
    y_strata = np.array([stratum_to_int[s] for s in strata], dtype=np.int64)
    groups_cluster = np.array(cluster_ids, dtype=np.int64)

    # 1. rep_folds_3155: 5 stratified folds keeping near-duplicate clusters together
    rep_3155_idx = deterministic_stratified_group_kfold(
        y_strata, groups_cluster, n_splits=5, seed=SEED + 11
    )

    # 2. group_folds_3155: union reduced-formula and near-duplicate groups so neither crosses folds
    dsu_grp = _DisjointSet(n)
    by_rf: Dict[str, List[int]] = defaultdict(list)
    by_cl: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        by_rf[reduced_formulas[i]].append(i)
        by_cl[cluster_ids[i]].append(i)
    for idxs in by_rf.values():
        for k in range(1, len(idxs)):
            dsu_grp.union(idxs[0], idxs[k])
    for idxs in by_cl.values():
        for k in range(1, len(idxs)):
            dsu_grp.union(idxs[0], idxs[k])
    grp_roots = [dsu_grp.find(i) for i in range(n)]
    grp_map = {r: k for k, r in enumerate(sorted(set(grp_roots)))}
    groups_rf_cl = np.array([grp_map[r] for r in grp_roots], dtype=np.int64)

    grp_3155_idx = deterministic_stratified_group_kfold(
        y_strata, groups_rf_cl, n_splits=5, seed=SEED + 23
    )

    # Disjointness and coverage assertions
    rep_folds_3155: Dict[str, List[str]] = {}
    id_to_rep_fold_3155: Dict[str, int] = {}
    seen_ids: Set[str] = set()
    seen_cl: Set[int] = set()
    for k in range(5):
        fk = f"fold_{k}"
        f_idx = rep_3155_idx[fk]
        f_ids = sorted(ids[i] for i in f_idx)
        f_cl = {cluster_ids[i] for i in f_idx}
        assert len(seen_ids & set(f_ids)) == 0
        assert len(seen_cl & f_cl) == 0, "Near-dup cluster leaked across rep_folds_3155"
        seen_ids.update(f_ids)
        seen_cl.update(f_cl)
        rep_folds_3155[fk] = f_ids
        for rid in f_ids:
            id_to_rep_fold_3155[rid] = k
    assert seen_ids == set(ids)

    group_folds_3155: Dict[str, List[str]] = {}
    id_to_group_fold_3155: Dict[str, int] = {}
    seen_g_ids: Set[str] = set()
    seen_g_rf: Set[str] = set()
    seen_g_cl: Set[int] = set()
    for k in range(5):
        fk = f"fold_{k}"
        f_idx = grp_3155_idx[fk]
        f_ids = sorted(ids[i] for i in f_idx)
        f_rf = {reduced_formulas[i] for i in f_idx}
        f_cl = {cluster_ids[i] for i in f_idx}
        assert len(seen_g_ids & set(f_ids)) == 0
        assert len(seen_g_rf & f_rf) == 0, "Reduced formula leaked across group_folds_3155"
        assert len(seen_g_cl & f_cl) == 0, "Near-dup cluster leaked across group_folds_3155"
        seen_g_ids.update(f_ids)
        seen_g_rf.update(f_rf)
        seen_g_cl.update(f_cl)
        group_folds_3155[fk] = f_ids
        for rid in f_ids:
            id_to_group_fold_3155[rid] = k
    assert seen_g_ids == set(ids)

    # Tabulate Z_mult and num_atoms distributions across all 3,155 training records
    z_mult_counts: Counter = Counter()
    natoms_counts: Counter = Counter()
    gt12_examples: List[Dict[str, Any]] = []
    z_other_examples: List[Dict[str, Any]] = []
    dev_set = set(v1["dev_train_ids"])
    for r in records:
        n_red = sum(parse_formula_counts(r.composition).values())
        zm = int(round(float(r.num_atoms) / float(max(n_red, 1))))
        z_mult_counts[zm] += 1
        natoms_counts[int(r.num_atoms)] += 1
        if int(r.num_atoms) > 12:
            gt12_examples.append({
                "id": r.id, "comp": r.composition, "split": "dev" if r.id in dev_set else "audit",
                "num_atoms": int(r.num_atoms), "z_mult": zm, "a": float(r.a), "b": float(r.b), "gamma": float(r.gamma),
            })
        if zm not in (1, 2, 4):
            z_other_examples.append({
                "id": r.id, "comp": r.composition, "split": "dev" if r.id in dev_set else "audit",
                "num_atoms": int(r.num_atoms), "z_mult": zm, "a": float(r.a), "b": float(r.b), "gamma": float(r.gamma),
            })

    payload = {
        "version": "c2db_splits",
        "seed": SEED,
        "dataset_id": DATASET_METADATA["dataset_id"],
        "hf_commit_sha": DATASET_METADATA["hf_commit_sha"],
        "total_train": n,
        "policy": {
            "dev_subset": "dev_splits.json (dev_train_ids n=2,766 + out-of-sample audit_ids n=389 + 5-fold rep_folds & group_folds over dev_train_ids) for architecture and feature proving.",
            "rep_folds_3155": "5-fold StratifiedGroupKFold over all 3,155 official train structures keeping near-duplicate clusters intact.",
            "group_folds_3155": "5-fold StratifiedGroupKFold over all 3,155 official train structures with 0% reduced-formula overlap and 0% near-duplicate cluster overlap.",
        },
        # Development/audit splits preserved verbatim from dev_splits.json
        "audit_ids": list(v1["audit_ids"]),
        "dev_train_ids": list(v1["dev_train_ids"]),
        "rep_folds": v1["rep_folds"],
        "group_folds": v1["group_folds"],
        "id_to_rep_fold": v1["id_to_rep_fold"],
        "id_to_group_fold": v1["id_to_group_fold"],
        # Full 3,155-record cross-validation splits
        "all_train_ids": sorted(ids),
        "rep_folds_3155": rep_folds_3155,
        "group_folds_3155": group_folds_3155,
        "id_to_rep_fold_3155": id_to_rep_fold_3155,
        "id_to_group_fold_3155": id_to_group_fold_3155,
        "near_duplicate_diagnostics": dup_diag,
        "summaries_3155": {
            "rep_folds_3155": {
                fk: build_and_save_split_summary(rep_3155_idx[fk], records, reduced_formulas)
                for fk in sorted(rep_3155_idx.keys())
            },
            "group_folds_3155": {
                fk: build_and_save_split_summary(grp_3155_idx[fk], records, reduced_formulas)
                for fk in sorted(grp_3155_idx.keys())
            },
        },
        "train_3155_structure_stats": {
            "z_mult_distribution": {str(k): int(v) for k, v in sorted(z_mult_counts.items())},
            "num_atoms_distribution": {str(k): int(v) for k, v in sorted(natoms_counts.items())},
            "num_atoms_gt_12_count": len(gt12_examples),
            "z_mult_not_in_124_count": len(z_other_examples),
        },
    }

    SPLITS_V5_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SPLITS_V5_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, SPLITS_V5_PATH)

    print(f"Saved {SPLITS_V5_PATH} ({n} train records, 0% cluster/formula leaks).", flush=True)
    print(f"Z_mult distribution (3,155): {dict(sorted(z_mult_counts.items()))}", flush=True)
    print(f"num_atoms distribution (3,155): {dict(sorted(natoms_counts.items()))}", flush=True)
    print(f"num_atoms > 12 ({len(gt12_examples)}): {gt12_examples[:10]}", flush=True)
    print(f"Z_mult not in (1,2,4) ({len(z_other_examples)}): {z_other_examples[:15]}", flush=True)
    for name, folds_sum in payload["summaries_3155"].items():
        print(f"  {name}:", {fk: (s["count"], s["unique_reduced_formulas"], s["low_signal_images"]) for fk, s in folds_sum.items()})
    return payload


def _run_builder() -> None:
    _res = build_and_save_splits_v5()
    assert len(_res["all_train_ids"]) == 3155


if __name__ == "__main__":
    _run_builder()
