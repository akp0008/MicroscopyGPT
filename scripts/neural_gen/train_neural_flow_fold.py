#!/usr/bin/env python3
"""Train pure-neural `NeuralMultiModeCrystalFlowModel` on a dev_train CV fold.

Trains strictly on ground-truth `dev_train_ids` crystals proper-SO(3)-aligned
to 5-channel analytical `Phi_cell` (`dev_train_aligned_phi_v2_so3.pkl`), with
zero template retrieval and zero tree/GBDT models.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import sys
import time
from typing import Any, Dict, List

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.neural_gen.models.neural_crystal_flow import (
    NeuralCrystalFlowConfig,
    TorchNeuralCrystalFlowTrainer,
)

SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits_v1.json"
ALIGNED_SO3_PATH = REPO_ROOT / "src" / "generative" / "model" / "outputs" / "dev_train_aligned_phi_v2_so3.pkl"
MODEL_OUT_DIR = REPO_ROOT / "src" / "neural_gen" / "models" / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", type=str, default="rep_folds", choices=["rep_folds", "group_folds"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--init-epochs", type=int, default=110)
    parser.add_argument("--flow-epochs", type=int, default=220)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr-init", type=float, default=1.5e-3)
    parser.add_argument("--lr-flow", type=float, default=1.3e-3)
    parser.add_argument("--d-mode-init", type=int, default=96)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=5)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--tag", type=str, default="n1")
    args = parser.parse_args()

    t0 = time.perf_counter()
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    with open(ALIGNED_SO3_PATH, "rb") as f:
        aligned_by_id: Dict[str, Dict[str, Any]] = pickle.load(f)

    fmap_key = "id_to_rep_fold" if args.scheme == "rep_folds" else "id_to_group_fold"
    fmap = splits[fmap_key]
    dev_ids: List[str] = list(splits["dev_train_ids"])

    tr_items = [aligned_by_id[rid] for rid in dev_ids if int(fmap[rid]) != int(args.fold)]
    va_ids = [rid for rid in dev_ids if int(fmap[rid]) == int(args.fold)]
    print(
        f"[NeuralFlow {args.scheme} fold {args.fold}] n_train={len(tr_items)} n_val={len(va_ids)} "
        f"init_ep={args.init_epochs} flow_ep={args.flow_epochs} bs={args.batch_size}",
        flush=True,
    )

    cfg = NeuralCrystalFlowConfig(
        phi_channels=5,
        n_modes=6,
        d_mode_init=int(args.d_mode_init),
        n_mode_layers=3,
        d_latent=64,
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        d_ff=int(args.d_ff),
    )
    trainer = TorchNeuralCrystalFlowTrainer(cfg=cfg, device=args.device, seed=int(args.seed))
    print(f"[NeuralFlow] Params: {trainer.count_parameters()} on {trainer.device}", flush=True)

    stats = trainer.fit(
        tr_items,
        n_init_epochs=int(args.init_epochs),
        n_flow_epochs=int(args.flow_epochs),
        batch_size=int(args.batch_size),
        lr_init=float(args.lr_init),
        lr_flow=float(args.lr_flow),
        seed=int(args.seed),
        verbose=True,
    )

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_OUT_DIR / f"neural_flow_{args.scheme}_fold{args.fold}_{args.tag}.pt"
    elapsed = time.perf_counter() - t0
    torch.save(
        {
            "scheme": args.scheme,
            "fold": int(args.fold),
            "tag": args.tag,
            "elapsed_s": round(elapsed, 2),
            "stats": stats,
            "bundle": trainer.state_dict_bundle(),
        },
        out_path,
    )
    print(f"[Saved] {out_path} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
