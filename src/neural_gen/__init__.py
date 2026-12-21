"""Pure-neural 3D crystal structure generation from simulated HAADF-STEM micrographs.

Every learned predictive component in `src.neural_gen` is a PyTorch
`torch.nn.Module` trained directly from ground-truth C2DB structures and STEM
micrographs, with zero GBDT/tree models and zero template-retrieval banks.
"""

from __future__ import annotations

__all__ = ["models"]
