"""Physical pixel scale and coordinate grid mapping for STEM images.

Decouples pixel-space subpixel translation vectors ``(dx_col, dy_row)`` from the
physical Angstrom conversion (default ``0.05 A/px`` across a ``256 x 256`` raster
with ``12.75 A`` center-to-center span and Cartesian-to-row/col axis mapping).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass(frozen=True)
class PixelScaleConfig:
    """Physical pixel-to-Angstrom calibration for an H x W STEM raster.

    Convention in NumPy image `img[row, col]` = `img[y, x]`:
      - `x` (axis 1, column index, horizontal): physical scale `sx_angstrom` (A/px)
      - `y` (axis 0, row index, vertical): physical scale `sy_angstrom` (A/px)
      - If `transpose_xy` is True, simulation Cartesian X corresponds to image row `y`
        and simulation Cartesian Y corresponds to image col `x`.
    """

    sx_angstrom: float = 0.05
    sy_angstrom: float = 0.05
    image_width: int = 256
    image_height: int = 256
    grid_mode: str = "exact_step"  # e.g. 'exact_step' (0.05), 'L_over_N', 'L_over_N_minus_1'
    fov_x_angstrom: float = 12.8
    fov_y_angstrom: float = 12.8
    transpose_xy: bool = False

    @classmethod
    def atomgpt_stemconv(
        cls,
        px_scale: float = 0.05,
        width: int = 256,
        height: int = 256,
    ) -> "PixelScaleConfig":
        """Return the ``0.05 A/px`` STEMConv grid mapping with Cartesian ``X`` along image rows.

        In ``STEMConv.simulate_surface``:
          - ``view_size = px_scale * (output_px - 1)`` (``12.75 A`` center-to-center span for 256 px)
          - ``atom_px = pos / px_scale`` (uniform ``0.05 A/px`` grid step)
          - ``rows, cols = rounded[:, 0], rounded[:, 1]``: simulation Cartesian ``X`` (``a1`` of
            ``Surface([0, 0, 1])``) maps to NumPy axis 0 (rows / vertical) and Cartesian ``Y``
            maps to axis 1 (columns / horizontal), setting ``transpose_xy = True``.
        """
        return cls(
            sx_angstrom=float(px_scale),
            sy_angstrom=float(px_scale),
            image_width=int(width),
            image_height=int(height),
            grid_mode="atomgpt_stemconv_exact",
            fov_x_angstrom=float(px_scale) * float(width - 1),
            fov_y_angstrom=float(px_scale) * float(height - 1),
            transpose_xy=True,
        )

    @classmethod
    def from_uniform_step(
        cls,
        step_angstrom: float = 0.05,
        width: int = 256,
        height: int = 256,
        transpose_xy: bool = False,
    ) -> "PixelScaleConfig":
        return cls(
            sx_angstrom=float(step_angstrom),
            sy_angstrom=float(step_angstrom),
            image_width=int(width),
            image_height=int(height),
            grid_mode="exact_step",
            fov_x_angstrom=float(step_angstrom) * int(width),
            fov_y_angstrom=float(step_angstrom) * int(height),
            transpose_xy=transpose_xy,
        )

    @classmethod
    def from_fov_over_n(
        cls,
        fov_x: float = 12.8,
        fov_y: float = 12.8,
        width: int = 256,
        height: int = 256,
        endpoint_inclusive: bool = False,
        transpose_xy: bool = False,
    ) -> "PixelScaleConfig":
        denom_x = (width - 1) if endpoint_inclusive else width
        denom_y = (height - 1) if endpoint_inclusive else height
        return cls(
            sx_angstrom=float(fov_x) / float(denom_x),
            sy_angstrom=float(fov_y) / float(denom_y),
            image_width=int(width),
            image_height=int(height),
            grid_mode="L_over_N_minus_1" if endpoint_inclusive else "L_over_N",
            fov_x_angstrom=float(fov_x),
            fov_y_angstrom=float(fov_y),
            transpose_xy=transpose_xy,
        )

    def px_to_angstrom_vec(self, vec_px: np.ndarray) -> np.ndarray:
        """Convert 2D vector(s) (..., 2) from image pixels (dx_col, dy_row) to Angstroms.

        If `transpose_xy` is False:
            v_ang = (dx_col * sx, dy_row * sy)
        If `transpose_xy` is True (Cartesian X mapped to row axis 0, Cartesian Y to col axis 1):
            v_ang = (dy_row * sy, dx_col * sx)
        """
        arr = np.asarray(vec_px, dtype=np.float64)
        dx = arr[..., 0] * self.sx_angstrom
        dy = arr[..., 1] * self.sy_angstrom
        if self.transpose_xy:
            return np.stack([dy, dx], axis=-1)
        return np.stack([dx, dy], axis=-1)

    def px_to_angstrom_length(self, vec_px: np.ndarray) -> float | np.ndarray:
        """Euclidean physical length in Angstroms for pixel displacement vector(s)."""
        v_ang = self.px_to_angstrom_vec(vec_px)
        lengths = np.hypot(v_ang[..., 0], v_ang[..., 1])
        if np.ndim(vec_px) == 1:
            return float(lengths)
        return lengths

    def angstrom_to_px_vec(self, vec_ang: np.ndarray) -> np.ndarray:
        """Convert physical Cartesian vector(s) (ax, ay) in Angstroms to image pixels (dx_col, dy_row)."""
        arr = np.asarray(vec_ang, dtype=np.float64)
        if self.transpose_xy:
            dy = arr[..., 0] / self.sy_angstrom
            dx = arr[..., 1] / self.sx_angstrom
        else:
            dx = arr[..., 0] / self.sx_angstrom
            dy = arr[..., 1] / self.sy_angstrom
        return np.stack([dx, dy], axis=-1)

    @property
    def mean_scale(self) -> float:
        return 0.5 * (self.sx_angstrom + self.sy_angstrom)
