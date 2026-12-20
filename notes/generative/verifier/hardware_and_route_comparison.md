# Hardware, CUDA GPU, and Generative Route Feasibility Audit

## 1. Empirical Workstation and Environment Audit

Audited on `2026-12-20` across both the Standard Sandbox execution environment and the host Python 3.12 conda environment (`mlip_arena`).

### 1.1 Compute, Memory, and Storage Inventory

| Resource | Measured Specification | Operational Constraints & Verification |
|---|---|---|
| **GPU** | `1x NVIDIA Quadro P2200` (`Pascal` GP106, compute capability `6.1`) | Driver `535.183.01`, CUDA `12.2`; live CUDA matmul verified (`cuda_matmul_ok = True`) in `torch 2.4.0+cu121` (`sm_60` kernel compatibility confirmed). |
| **GPU VRAM** | `5,120 MiB` (`5.00 GB`) total; **`~3,821 MiB` (`~3.73 GiB`) free** (`~1,299 MiB` used by host display/processes) | Native high-throughput precision is **FP32** (`1,280` CUDA cores, `~3.8 TFLOPS` FP32). Pascal `sm_61` has **no Tensor Cores**, **no native `bfloat16`**, **1:64 rate FP16**, and **no FlashAttention-2** (`sm_80+`). |
| **CPU** | `Intel Xeon Gold 6154 @ 3.00 GHz` (`72` logical cores) | Available directly inside Standard Sandbox (`BypassSandbox: false`); requires `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` per worker process to avoid OpenMP spinlock contention. |
| **System RAM** | `377.47 GiB` total; **`~333 GiB` available** | Ample memory for in-RAM caching of all `2,766` `dev_train` `32x32` conditioning fields (`< 100 MB`) and multi-process forward-STEM candidate refinement. |
| **Workspace Disk** | `/dev/nvme0n1p2`: `468 GB` total, `428 GB` used, **`17–18.6 GB` free (`97%` full)** | Strict disk ceiling: prohibits multi-gigabyte VLM base weights (`5–18 GB` per checkpoint), HuggingFace cache duplication, or unpruned epoch checkpoints. |

### 1.2 Python Execution Environments

1. **Host GPU & Crystallography Environment (Python `3.12.11` conda environment `mlip_arena`, outside sandbox)**:
   - Python `3.12.11`, `torch 2.4.0+cu121` (`torch.cuda.is_available() == True`, `arch_list = ['sm_50', 'sm_60', 'sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90']`), `pymatgen` (`StructureMatcher`), `jarvis-tools 2025.5.30`, `spglib 2.6.0`, `ase 3.26.0`, `numpy 1.26.4`, `scipy 1.16.2`, `scikit-learn 1.7.2`.
2. **In-Sandbox Multi-Core Environment (`/usr/bin/python3.8`, inside Standard Sandbox)**:
   - Python `3.8.10`, `numpy 1.24.1`, `scipy 1.10.1`, `scikit-learn 1.3.2`, `pandas 1.5.2`, `ase 3.22.1`, `Pillow 7.0.0`, plus local `external/jarvis` (`jarvis.io.vasp.inputs.Poscar`, `jarvis.core.atoms.Atoms`, `jarvis.core.lattice.Lattice`).

### 1.3 Local Gemini API & SDK Audit (Boolean Presence Only)
Checked both environments for Gemini / Vertex AI Python SDK packages and credential environment variables without reading or printing any secret values:
- Environment variables: `GEMINI_API_KEY = False`, `GOOGLE_API_KEY = False`, `GOOGLE_APPLICATION_CREDENTIALS = False`, `VERTEXAI_PROJECT = False`.
- Installed Python SDKs: `google.genai = False`, `google.generativeai = False`, `vertexai = False`.
- Conclusion: **Zero local Gemini API inference or fine-tuning access exists on this machine.**

---

## 2. Head-to-Head Generative Route Comparison

We compare the two candidate generative paradigms under the challenge rules, hardware ceilings (`3.73 GiB` free Pascal FP32 VRAM, `17 GB` free disk, `72`-core Xeon CPU), foundation-model policy (no unapproved non-Gemini pretrained foundation weights), and target accuracy (`StructureMatcher` match rate $\to 100\%$, normalized `rms_dist` $< 0.05$, and generated-POSCAR lattice `a` MAE $< 0.05\text{ Å}$ / $< 0.01\text{ Å}$).

| Dimension | Route A: Compact From-Scratch Conditional Crystal Flow / Denoising Network (`CondCrystalFlow`) + Forward-STEM Guidance | Route B: Vision-Language Model Generation (B1: Permitted Gemini VLM Route; B2: Local Open-Weight VLM QLoRA) |
|---|---|---|
| **Policy & Rule Compliance** | **100% compliant immediately**: trained 100% from scratch on `dev_train` (`0` external pretrained weights); genuine conditional diffusion/flow generative model reconstructing full 3D POSCARs (`AtomGen` subcategory). | **Blocked**: (B1) No Gemini API key or SDK installed locally, and cloud API calls break standalone offline `run.sh` reproducibility; (B2) Open-weight VLMs (`Qwen2-VL`, `Qwen3-VL`, `Llama-3.2-Vision`) require external pretrained weights barred by project policy without prior approval. |
| **GPU VRAM Footprint (`3.73 GiB` ceiling)** | **`~150–450 MiB` FP32** for a `2M–8M` parameter `CondCrystalFlow` transformer at batch size `32–64` (`>8x` headroom on `Quadro P2200` in native FP32!). | **Infeasible on `Quadro P2200`**: `Qwen2-VL-2B` LoRA (`brezelstem`) required a `24 GB` RTX 4090; `Qwen3-VL-8B` LoRA (`supersonic` / `AtomGPT`) required an `80 GB` A100 / GB10. Pascal `sm_61` lacks `bf16`, Tensor Cores, and FlashAttention-2. |
| **Disk Footprint (`17 GB` ceiling)** | **`< 150 MB` total** across all 5 cross-validation fold checkpoints (`5 x ~15–25 MB`) + cached conditioning tensors (`< 80 MB`). | **`5–25 GB`** for base VLM weights + tokenizer + LoRA optimizer checkpoints, risking immediate filesystem exhaustion (`97%` full). |
| **Training & Inference Runtime** | **`~2–6 min/fold`** on Quadro P2200 FP32 (`~10–30 min` for full 5-fold CV on `2,766` crystals), plus `~0.1–0.3 s/crystal` vectorized/multi-core forward-STEM 3D refinement across 72 Xeon cores. | **Unavailable (B1)** or **`>10–30 hours` / OOM crash (B2)** on Pascal GP106 without `bf16` or FlashAttention. |
| **3D Coordinate & Stoichiometry Precision** | **Exact continuous representation**: generates exact stoichiometric species counts $(Z_{\text{mult}} \cdot C_{\text{reduced}})$ by construction (`100%` formula validity, `100%` POSCAR parse validity) and continuous `float32`/`float64` coordinates $(u_i, v_i, \Delta z_i)$ on $\mathbb{T}^{2N} \times \mathbb{R}^N$. | **Tokenization & hallucination bottleneck**: merged VLM entries suffer `7.6–8.3%` wrong chemical formulas, `10.6–16.9%` wrong atom counts, `6.5–15.0%` `StructureMatcher` misses, and `0.15–0.34 Å` lattice-`a` MAE due to discrete text token generation. |
| **Physics Coupling (`STEMConv` Likelihood)** | **Differentiable / continuous coupling**: $K$ flow-sampled 3D candidate structures $(Z_{\text{mult}}, a, b, c, \gamma, \{s_i, u_i, v_i, \Delta z_i\})$ are directly scored and continuously refined against the observed HAADF STEM image using actual $Z_i^{1.7}$ atomic column intensities and 3D covalent/Pauling bond priors. | Text-only autoregressive decoding cannot backpropagate forward-STEM image residuals or enforce continuous 3D bond-buckling geometry during token sampling. |

---

## 3. Operational Recommendation for Phase G1+

1. **Adopt Route A (`CondCrystalFlow` + Forward-STEM 3D Refinement) exclusively**:
   - Design `CondCrystalFlow` in clean **native FP32 PyTorch** (`2M–6M` parameters, zero `bfloat16` or `flash_attn` assumptions so it runs natively at full throughput on `Quadro P2200` `sm_61` under the Python 3.12 GPU environment, while keeping inference/refinement lightweight enough to run rapidly across CPU cores as well).
2. **Enforce Strict Disk Hygiene (`< 500 MB` budget for Phase G1)**:
   - Store only compact `.pt` / `.npz` fold weights (`float32`), avoid per-epoch checkpoint accumulation, and clean up any `/tmp` scratch files immediately after verification.
3. **Dual-Environment Evaluator Compatibility**:
   - Implement `src/generative/evaluation/evaluate_structures.py` so it executes identically inside the Standard Sandbox (`/usr/bin/python3.8` using `external/jarvis` + `ase`/`scipy` periodic primitive-cell `StructureMatcher` implementation) and in the Python 3.12 `pymatgen` environment (using official `pymatgen.analysis.structure_matcher.StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`), preventing any workflow stall while guaranteeing 100% parity with `rebuild.py`.
