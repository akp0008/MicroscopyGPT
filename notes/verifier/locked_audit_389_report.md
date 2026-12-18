# One-Time Locked Audit Split (`n = 389`) Evaluation Report (`@verifier`)

- **Timestamp (UTC)**: `2026-12-18T22:51:33Z`

- **Frozen Dev-Train Bundle**: `src/learning/outputs/phase3_model_bundle.pkl` (`0` `audit_ids` / `0` `test` IDs verified in binary)

- **Inference Runtime**: `657.25 s` (`1689.6 ms/img`)

### Locked Internal Audit (`n = 389`)

| Metric | Value | Notes |
|---|---:|---|
| Count ($N$) | `389` | Evaluated records |
| **Unrounded MAE** | **`0.006581 Å`** | Primary continuous objective |
| **Official Rounded MAE (4 dp)** | **`0.0066 Å`** | `rebuild.py` `round(mae, 4)` |
| Total Absolute Error | `2.5600 Å` | Raw sum over $N$ |
| **352-Test Equivalent Total AE** | **`2.3165 Å`** | Budgets: `35.20` / `17.60` / `3.52` Å |
| Median AE | `0.000000 Å` | 50th percentile |
| P90 / P95 / P99 AE | `0.0100` / `0.0100` / `0.0224 Å` | Tail quantiles |
| Max AE | `1.4100 Å` | Worst single error |
| RMSE / Signed Bias | `0.0738 Å` / `+0.00422 Å` | L2 & systematic shift |
| Within `<= 0.005 Å` / `<= 0.01 Å` | `323` (`83.0%`) / `383` (`98.5%`) | Sub-centi-Å accuracy |
| Exceeding `> 0.01` / `0.05` / `0.1` / `0.5` / `1.0 Å` | `26` / `3` / `3` / `1` / `1` | Outlier counts |
| Error Share of Worst `1%` / `5%` / `10%` | `75.0%` / `82.0%` / `89.5%` | Tail dominance |
