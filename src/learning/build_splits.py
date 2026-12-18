"""Build deterministic, leak-free locked splits (`data/splits/splits_v1.json`).

Constructs:
  - `audit_ids`: ~12% untouched internal audit set, stratified by anisotropy,
    target-`a` quartile, and low-signal image flag, with near-duplicate clusters
    strictly kept together so no duplicate/near-duplicate leaks across dev/audit.
  - `dev_train_ids`: remaining ~88% development training set.
  - `rep_folds`: 5-fold stratified representative CV over `dev_train_ids`,
    keeping exact/near-duplicate clusters strictly inside the same fold.
  - `group_folds`: 5-fold grouped CV over `dev_train_ids`, grouped strictly by
    reduced chemical formula (zero reduced-formula overlap across folds) and
    balanced across anisotropy and target-`a` range.
"""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.data_interface.loader import DATASET_METADATA, REPO_ROOT, load_train_records

SEED = 20261218
NEAR_DUP_SHIFT_CORR_THRESHOLD = 0.85
LOW_SIGNAL_MAX_THRESHOLD = 200
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits_v1.json"

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula(formula: str) -> Dict[str, int]:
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


def canonical_reduced_formula(formula: str) -> str:
    counts = parse_formula(formula)
    g = 0
    for c in counts.values():
        g = math.gcd(g, c)
    parts = []
    for el in sorted(counts.keys()):
        n = counts[el] // g
        parts.append(f"{el}{n}" if n > 1 else el)
    return "".join(parts)


class UnionFind:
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


def find_near_duplicate_clusters(
    records: List[Any],
    reduced_formulas: List[str],
    shift_corr_thresh: float = NEAR_DUP_SHIFT_CORR_THRESHOLD,
) -> Tuple[List[int], Dict[str, Any]]:
    """Return cluster ID per record and diagnostic counts."""
    n = len(records)
    uf = UnionFind(n)

    # 1. Exact image hash and exact caption hash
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
            uf.union(idxs[0], idxs[k])
            exact_img_edges += 1

    exact_cap_edges = 0
    for idxs in cap_hash_map.values():
        for k in range(1, len(idxs)):
            uf.union(idxs[0], idxs[k])
            exact_cap_edges += 1

    # 2. Same reduced chemical formula + shift-invariant FFT normalized cross-correlation
    by_rf: Dict[str, List[int]] = defaultdict(list)
    for i, rf in enumerate(reduced_formulas):
        by_rf[rf].append(i)

    near_dup_edges = 0
    for rf, idxs in by_rf.items():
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
                    uf.union(idxs[p], idxs[q])
                    near_dup_edges += 1

    roots = [uf.find(i) for i in range(n)]
    unique_roots = {r: cid for cid, r in enumerate(sorted(set(roots)))}
    cluster_ids = [unique_roots[r] for r in roots]
    cluster_sizes = Counter(cluster_ids)
    multi_clusters = sum(1 for s in cluster_sizes.values() if s > 1)
    multi_records = sum(s for s in cluster_sizes.values() if s > 1)
    diag = {
        "exact_image_edges": exact_img_edges,
        "exact_caption_edges": exact_cap_edges,
        "same_rf_shift_corr_edges": near_dup_edges,
        "shift_corr_threshold": shift_corr_thresh,
        "total_clusters": len(unique_roots),
        "multi_record_clusters": multi_clusters,
        "records_in_multi_clusters": multi_records,
        "max_cluster_size": max(cluster_sizes.values()),
    }
    return cluster_ids, diag


def make_strata(records: List[Any]) -> List[str]:
    """Composite stratification label: anisotropy x target-a quartile (plus low-signal)."""
    a_vals = np.array([r.a for r in records], dtype=np.float64)
    q25, q50, q75 = np.percentile(a_vals, [25, 50, 75])
    strata: List[str] = []
    for r in records:
        is_low = int(r.image_array.max()) < LOW_SIGNAL_MAX_THRESHOLD
        if is_low:
            strata.append("low_signal")
            continue
        if abs(r.a - r.b) <= 1e-6:
            aniso = "eq"
        elif r.a > r.b:
            aniso = "gt"
        else:
            aniso = "lt"
        if r.a < q25:
            qbin = "q0"
        elif r.a < q50:
            qbin = "q1"
        elif r.a < q75:
            qbin = "q2"
        else:
            qbin = "q3"
        strata.append(f"{aniso}_{qbin}")
    return strata


def split_summary(indices: List[int], records: List[Any], reduced_formulas: List[str]) -> Dict[str, Any]:
    a_vals = np.array([records[i].a for i in indices], dtype=np.float64)
    b_vals = np.array([records[i].b for i in indices], dtype=np.float64)
    eq = int(np.isclose(a_vals, b_vals, atol=1e-6).sum())
    gt = int((a_vals > b_vals + 1e-6).sum())
    lt = int((a_vals < b_vals - 1e-6).sum())
    low_sig = int(sum(1 for i in indices if int(records[i].image_array.max()) < LOW_SIGNAL_MAX_THRESHOLD))
    return {
        "count": len(indices),
        "unique_reduced_formulas": len({reduced_formulas[i] for i in indices}),
        "a_eq_b": eq,
        "a_gt_b": gt,
        "a_lt_b": lt,
        "low_signal_images": low_sig,
        "a_mean": round(float(a_vals.mean()), 4),
        "a_std": round(float(a_vals.std()), 4),
        "a_median": round(float(np.median(a_vals)), 4),
        "a_min": round(float(a_vals.min()), 4),
        "a_max": round(float(a_vals.max()), 4),
    }


def build_and_save_splits() -> Dict[str, Any]:
    records = load_train_records(as_numpy=True)
    n = len(records)
    ids = [r.id for r in records]
    reduced_formulas = [canonical_reduced_formula(r.composition) for r in records]
    cluster_ids, dup_diag = find_near_duplicate_clusters(records, reduced_formulas)
    strata = make_strata(records)

    # Encode strata as integer labels for StratifiedGroupKFold
    unique_strata = sorted(set(strata))
    stratum_to_int = {s: k for k, s in enumerate(unique_strata)}
    y_strata = np.array([stratum_to_int[s] for s in strata], dtype=np.int64)
    groups_cluster = np.array(cluster_ids, dtype=np.int64)

    # Step 1: Carve out ~12% untouched audit split via 8-fold StratifiedGroupKFold (1/8 = 12.5%)
    # Choose the fold whose size is closest to 12.0% (~379) while keeping near-dup clusters intact.
    sgkf_audit = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=SEED)
    audit_folds = [val_idx for _, val_idx in sgkf_audit.split(np.zeros(n), y_strata, groups_cluster)]
    # Pick fold 0 deterministically (StratifiedGroupKFold already balances all 8 folds equally)
    # Verify its size and balance:
    target_n = round(0.12 * n)
    best_audit_k = min(range(len(audit_folds)), key=lambda k: abs(len(audit_folds[k]) - target_n))
    audit_idx = sorted(int(i) for i in audit_folds[best_audit_k])
    audit_set = set(audit_idx)
    dev_idx = sorted(i for i in range(n) if i not in audit_set)

    # Step 2: 5-fold stratified representative CV on dev_train_ids (keeping near-dup clusters together)
    y_dev = y_strata[dev_idx]
    g_dev_cluster = groups_cluster[dev_idx]
    sgkf_rep = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    rep_folds_idx: Dict[str, List[int]] = {}
    for k, (_, val_rel) in enumerate(sgkf_rep.split(np.zeros(len(dev_idx)), y_dev, g_dev_cluster)):
        rep_folds_idx[f"fold_{k}"] = sorted(dev_idx[int(r)] for r in val_rel)

    # Step 3: 5-fold grouped CV on dev_train_ids grouped strictly by reduced_formula
    rf_unique = sorted({reduced_formulas[i] for i in dev_idx})
    rf_to_int = {rf: k for k, rf in enumerate(rf_unique)}
    g_dev_rf = np.array([rf_to_int[reduced_formulas[i]] for i in dev_idx], dtype=np.int64)
    sgkf_grp = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 2)
    group_folds_idx: Dict[str, List[int]] = {}
    for k, (_, val_rel) in enumerate(sgkf_grp.split(np.zeros(len(dev_idx)), y_dev, g_dev_rf)):
        group_folds_idx[f"fold_{k}"] = sorted(dev_idx[int(r)] for r in val_rel)

    # Strict integrity assertions
    audit_ids = sorted(ids[i] for i in audit_idx)
    dev_train_ids = sorted(ids[i] for i in dev_idx)
    assert len(audit_ids) + len(dev_train_ids) == n
    assert len(set(audit_ids) & set(dev_train_ids)) == 0

    # Zero near-dup cluster leak between audit and dev
    audit_clusters = {cluster_ids[i] for i in audit_idx}
    dev_clusters = {cluster_ids[i] for i in dev_idx}
    assert len(audit_clusters & dev_clusters) == 0, "Near-duplicate cluster leaked across audit/dev!"

    # Rep folds assertions
    rep_folds: Dict[str, List[str]] = {}
    id_to_rep_fold: Dict[str, int] = {}
    seen_rep_ids: Set[str] = set()
    seen_rep_clusters: Set[int] = set()
    for k in range(5):
        fk = f"fold_{k}"
        f_idx = rep_folds_idx[fk]
        f_ids = sorted(ids[i] for i in f_idx)
        f_clusters = {cluster_ids[i] for i in f_idx}
        assert len(seen_rep_ids & set(f_ids)) == 0
        assert len(seen_rep_clusters & f_clusters) == 0, "Near-dup cluster split across rep_folds!"
        seen_rep_ids.update(f_ids)
        seen_rep_clusters.update(f_clusters)
        rep_folds[fk] = f_ids
        for rid in f_ids:
            id_to_rep_fold[rid] = k
    assert seen_rep_ids == set(dev_train_ids)

    # Group folds assertions (zero reduced-formula overlap AND zero near-dup cluster overlap)
    group_folds: Dict[str, List[str]] = {}
    id_to_group_fold: Dict[str, int] = {}
    seen_grp_ids: Set[str] = set()
    seen_grp_rfs: Set[str] = set()
    seen_grp_clusters: Set[int] = set()
    for k in range(5):
        fk = f"fold_{k}"
        f_idx = group_folds_idx[fk]
        f_ids = sorted(ids[i] for i in f_idx)
        f_rfs = {reduced_formulas[i] for i in f_idx}
        f_clusters = {cluster_ids[i] for i in f_idx}
        assert len(seen_grp_ids & set(f_ids)) == 0
        assert len(seen_grp_rfs & f_rfs) == 0, "Reduced formula leaked across group_folds!"
        assert len(seen_grp_clusters & f_clusters) == 0, "Near-dup cluster leaked across group_folds!"
        seen_grp_ids.update(f_ids)
        seen_grp_rfs.update(f_rfs)
        seen_grp_clusters.update(f_clusters)
        group_folds[fk] = f_ids
        for rid in f_ids:
            id_to_group_fold[rid] = k
    assert seen_grp_ids == set(dev_train_ids)

    # Build cluster export for auditability
    cluster_to_ids: Dict[int, List[str]] = defaultdict(list)
    for i, cid in enumerate(cluster_ids):
        cluster_to_ids[cid].append(ids[i])
    multi_cluster_members = [sorted(v) for v in cluster_to_ids.values() if len(v) > 1]
    multi_cluster_members.sort()

    payload: Dict[str, Any] = {
        "version": "splits_v1",
        "seed": SEED,
        "dataset_id": DATASET_METADATA["dataset_id"],
        "hf_commit_sha": DATASET_METADATA["hf_commit_sha"],
        "total_train": n,
        "policy": {
            "audit_ids": "STRICTLY UNTOUCHED internal audit split (~12.5% via 8-fold StratifiedGroupKFold on near-dup clusters). Never train, tune, or select features on audit_ids.",
            "rep_folds": "5-fold StratifiedGroupKFold over dev_train_ids keeping near-duplicate clusters in the same fold.",
            "group_folds": "5-fold StratifiedGroupKFold over dev_train_ids grouped strictly by canonical reduced chemical formula.",
            "near_duplicate_rule": f"exact_image_sha256 OR exact_caption_sha256 OR (same_reduced_formula AND shift_invariant_fft_corr >= {NEAR_DUP_SHIFT_CORR_THRESHOLD})",
            "stratification": "anisotropy (a==b, a>b, a<b) x target-a quartile, with low-signal images (max < 200) stratified separately.",
        },
        "audit_ids": audit_ids,
        "dev_train_ids": dev_train_ids,
        "rep_folds": rep_folds,
        "group_folds": group_folds,
        "id_to_rep_fold": id_to_rep_fold,
        "id_to_group_fold": id_to_group_fold,
        "metadata": {
            "duplicate_diagnostics": dup_diag,
            "multi_record_near_duplicate_clusters": multi_cluster_members,
            "full_train_summary": split_summary(list(range(n)), records, reduced_formulas),
            "audit_summary": split_summary(audit_idx, records, reduced_formulas),
            "dev_train_summary": split_summary(dev_idx, records, reduced_formulas),
            "rep_fold_summaries": {
                f"fold_{k}": split_summary(rep_folds_idx[f"fold_{k}"], records, reduced_formulas)
                for k in range(5)
            },
            "group_fold_summaries": {
                f"fold_{k}": split_summary(group_folds_idx[f"fold_{k}"], records, reduced_formulas)
                for k in range(5)
            },
        },
    }

    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)

    print(f"Saved locked splits to {SPLITS_PATH}")
    print(f"Duplicate diagnostics: {json.dumps(dup_diag)}")
    print(f"Audit ({len(audit_ids)}, {100*len(audit_ids)/n:.2f}%): {payload['metadata']['audit_summary']}")
    print(f"Dev   ({len(dev_train_ids)}, {100*len(dev_train_ids)/n:.2f}%): {payload['metadata']['dev_train_summary']}")
    print("rep_folds:")
    for k in range(5):
        fk = f"fold_{k}"
        print(f"  {fk}: {payload['metadata']['rep_fold_summaries'][fk]}")
    print("group_folds:")
    for k in range(5):
        fk = f"fold_{k}"
        print(f"  {fk}: {payload['metadata']['group_fold_summaries'][fk]}")
    return payload


if __name__ == "__main__":
    build_and_save_splits()
