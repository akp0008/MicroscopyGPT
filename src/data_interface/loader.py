"""Strict train/test quarantined loader for knc6/microscopygpt-c2db-stem.

Dataset documentation (verified across all 3,155 train and 352 test records):
- HuggingFace dataset: ``knc6/microscopygpt-c2db-stem``
- Exact HF revision SHA: ``0db756fb10712364f3f870e17dea2ae18442ee37``
- Splits & counts:
  * ``train``: 3,155 examples (3,155 unique IDs)
  * ``test``: 352 examples (3,507 total across train + test; 352 unique IDs)
- Image specification (100% of train and test images):
  * File container & compression: Lossless PNG (IHDR ``compression=0``, ``filter=0``, ``interlace=0``; NO JPEG artifacts)
  * Dimensions: ``256 x 256`` pixels (width=256, height=256)
  * Bit depth & color mode: 8-bit single-channel grayscale (IHDR ``bit_depth=8, color_type=0``, PIL mode ``'L'``, NumPy ``dtype=uint8``)
  * Intensity statistics:
    - Train global min / max: ``0`` to ``252`` (per-image min P0/P50/P95/P100 = ``0 / 0 / 2 / 9``; per-image max P0/P5/P50/P95/P100 = ``45 / 242 / 246 / 249 / 252``)
    - Test global min / max: ``0`` to ``253`` (per-image min P0/P50/P95/P100 = ``0 / 0 / 2 / 4``; per-image max P0/P5/P50/P95/P100 = ``235 / 242 / 246 / 249 / 253``)
- Question prompt template (100% exact regex match on all 3,155 train and 352 test rows):
  ``"The chemical formula is <COMPOSITION>. Generate atomic structure description with lattice lengths, angles, coordinates, and atom types. Also predict the Miller index."``
- Quarantine policy:
  * Raw HF parquet files include ``answer`` and serialized ``messages`` (with assistant ground-truth responses) on BOTH train and test splits.
  * Raw test parquet is quarantined in ``data/raw/_quarantine_do_not_read/``.
  * ``load_test_inputs()`` reads ONLY the stripped ``data/raw/extracted/test_inputs.jsonl`` + ``test_images/*.png``, asserts the complete absence of target/message keys, and keeps ``id`` in an outer ``TestInputEnvelope`` wrapper while ``envelope.inputs`` exposes ONLY ``(image, question, composition)`` for predictive functions.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple, Union

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRACTED_DIR = REPO_ROOT / "data" / "raw" / "extracted"
TRAIN_JSONL_PATH = EXTRACTED_DIR / "train_records.jsonl"
TEST_INPUTS_JSONL_PATH = EXTRACTED_DIR / "test_inputs.jsonl"

DATASET_METADATA: Dict[str, Any] = {
    "dataset_id": "knc6/microscopygpt-c2db-stem",
    "hf_commit_sha": "0db756fb10712364f3f870e17dea2ae18442ee37",
    "train_count": 3155,
    "test_count": 352,
    "image_format": "PNG",
    "image_compression": "lossless_png_deflate",
    "image_dimensions": (256, 256),
    "image_mode": "L",
    "image_bit_depth": 8,
    "image_dtype": "uint8",
    "train_intensity_min_max": (0, 252),
    "test_intensity_min_max": (0, 253),
    "question_prompt_template": (
        "The chemical formula is {composition}. Generate atomic structure description "
        "with lattice lengths, angles, coordinates, and atom types. Also predict the Miller index."
    ),
}

_QUESTION_RE = re.compile(
    r"^The chemical formula is ([^\s.]+)\.\s*Generate atomic structure description "
    r"with lattice lengths, angles, coordinates, and atom types\."
    r"(?:\s*Also predict the Miller index\.)?$"
)
_NUM_RE = r"[-+]?(?:\d+\.?\d*|\.\d+)"
_TRIPLE_RE = re.compile(rf"^\s*({_NUM_RE})\s+({_NUM_RE})\s+({_NUM_RE})\s*$")
# Note: in AtomGPT/MicroscopyGPT captions, ". The miller index is (0 0 1)." is
# appended directly onto the last atom coordinate line after a period.
_ATOM_RE = re.compile(
    rf"^\s*([A-Z][a-z]?)\s+({_NUM_RE})\s+({_NUM_RE})\s+({_NUM_RE})(?=\.?(?:\s|$))"
)
_MILLER_RE = re.compile(r"The miller index is \(([^)]+)\)", re.IGNORECASE)

_FORBIDDEN_TEST_KEYS = frozenset(
    {
        "answer",
        "caption",
        "target",
        "messages",
        "a",
        "b",
        "c",
        "alpha",
        "beta",
        "gamma",
        "elements",
        "frac_coords",
        "num_atoms",
        "miller_index",
    }
)


def parse_composition_from_question(question: str) -> str:
    """Extract the supplied chemical formula from an official prompt string."""
    q = question.strip()
    m = _QUESTION_RE.match(q)
    if m:
        return m.group(1)
    m_fallback = re.search(r"The chemical formula is ([^\s.]+)\.", q)
    if m_fallback:
        return m_fallback.group(1)
    raise ValueError(f"Unable to parse chemical formula from question: {question!r}")


def parse_structure_caption(caption: str) -> Dict[str, Any]:
    """Parse a training structure caption into lattice parameters, elements, and fractional coords."""
    lines = [ln.strip() for ln in caption.strip().splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(f"Structure caption has fewer than 3 non-empty lines: {caption!r}")
    m1 = _TRIPLE_RE.match(lines[0])
    m2 = _TRIPLE_RE.match(lines[1])
    if not (m1 and m2):
        raise ValueError(f"Failed to parse lattice header lines: {lines[:2]!r}")
    a, b, c = (float(x) for x in m1.groups())
    alpha, beta, gamma = (float(x) for x in m2.groups())
    elements: List[str] = []
    frac_coords: List[List[float]] = []
    for ln in lines[2:]:
        ma = _ATOM_RE.match(ln)
        if ma:
            elements.append(ma.group(1))
            frac_coords.append([float(ma.group(2)), float(ma.group(3)), float(ma.group(4))])
    if not elements:
        raise ValueError(f"No atomic coordinates parsed from caption: {caption!r}")
    mm = _MILLER_RE.search(caption)
    return {
        "a": a,
        "b": b,
        "c": c,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "num_atoms": len(elements),
        "elements": elements,
        "frac_coords": frac_coords,
        "miller_index": mm.group(1) if mm else None,
    }


class ModelInputs(NamedTuple):
    """Strictly leak-free model input tuple ``(image, question, composition)`` without ``id``."""

    image: Union[Image.Image, np.ndarray]
    question: str
    composition: str


class TrainRecord:
    """Training split record supporting attribute access, dict access, and 6-tuple unpacking.

    Primary fields (and iteration order):
        ``(id, image, question, composition, a, caption)``
    Additional convenience properties on train records:
        ``pil_image``, ``image_array``, ``image_path``, ``b``, ``c``, ``alpha``, ``beta``,
        ``gamma``, ``num_atoms``, ``elements``, ``frac_coords``, ``miller_index``.
    """

    _FIELDS = (
        "id",
        "image",
        "pil_image",
        "image_array",
        "image_path",
        "question",
        "composition",
        "a",
        "caption",
        "b",
        "c",
        "alpha",
        "beta",
        "gamma",
        "num_atoms",
        "elements",
        "frac_coords",
        "miller_index",
    )

    def __init__(self, row: Dict[str, Any], extracted_dir: Path, as_numpy: bool = False) -> None:
        self.id: str = str(row["id"])
        self.image_path: str = str(extracted_dir / row["image_relpath"])
        self.question: str = str(row["question"])
        self.composition: str = str(row["composition"])
        self.a: float = float(row["a"])
        self.caption: str = str(row["caption"])
        self.b: float = float(row["b"])
        self.c: float = float(row["c"])
        self.alpha: float = float(row["alpha"])
        self.beta: float = float(row["beta"])
        self.gamma: float = float(row["gamma"])
        self.num_atoms: int = int(row["num_atoms"])
        self.elements: List[str] = list(row["elements"])
        self.frac_coords: List[List[float]] = [list(x) for x in row["frac_coords"]]
        self.miller_index: Optional[str] = row.get("miller_index")
        self._as_numpy: bool = as_numpy
        self._cached_array: Optional[np.ndarray] = None

    @property
    def pil_image(self) -> Image.Image:
        with Image.open(self.image_path) as im:
            return im.copy()

    @property
    def image_array(self) -> np.ndarray:
        if self._cached_array is None:
            with Image.open(self.image_path) as im:
                arr = np.asarray(im, dtype=np.uint8).copy()
                arr.setflags(write=False)
                self._cached_array = arr
        return self._cached_array

    @property
    def image(self) -> Union[Image.Image, np.ndarray]:
        return self.image_array if self._as_numpy else self.pil_image

    @property
    def inputs(self) -> ModelInputs:
        return ModelInputs(image=self.image, question=self.question, composition=self.composition)

    def __iter__(self) -> Iterator[Any]:
        yield self.id
        yield self.image
        yield self.question
        yield self.composition
        yield self.a
        yield self.caption

    def __len__(self) -> int:
        return 6

    def __contains__(self, key: object) -> bool:
        return key in self._FIELDS

    def keys(self) -> Tuple[str, ...]:
        return self._FIELDS

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._FIELDS:
            return getattr(self, key)
        return default

    def __getitem__(self, key: Union[str, int, slice]) -> Any:
        if isinstance(key, (int, slice)):
            tup = (self.id, self.image, self.question, self.composition, self.a, self.caption)
            return tup[key]
        if key in self._FIELDS:
            return getattr(self, key)
        raise KeyError(f"Unknown TrainRecord key: {key!r}")

    def to_dict(self, include_image: bool = False) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "image_path": self.image_path,
            "question": self.question,
            "composition": self.composition,
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "num_atoms": self.num_atoms,
            "elements": self.elements,
            "frac_coords": self.frac_coords,
            "miller_index": self.miller_index,
            "caption": self.caption,
        }
        if include_image:
            d["image"] = self.image
        return d

    def __repr__(self) -> str:
        return (
            f"TrainRecord(id={self.id!r}, composition={self.composition!r}, "
            f"a={self.a:.4f}, b={self.b:.4f}, gamma={self.gamma:.1f})"
        )


class TestInputEnvelope:
    """Outer wrapper around test ``id`` and strictly target-free ``(image, question, composition)``.

    Predictive functions MUST accept ONLY ``(image, question, composition)`` via ``envelope.inputs``
    (or ``run_predictive_function_on_test(predict_fn)``), keeping ``envelope.id`` strictly outside
    all predictive logic.
    """

    _FIELDS = ("id", "image", "pil_image", "image_array", "image_path", "question", "composition", "inputs")

    def __init__(self, row: Dict[str, Any], extracted_dir: Path, as_numpy: bool = False) -> None:
        leaked = _FORBIDDEN_TEST_KEYS.intersection(row.keys())
        if leaked:
            raise RuntimeError(f"SECURITY/QUARANTINE VIOLATION: forbidden keys in test input: {sorted(leaked)}")
        self.id: str = str(row["id"])
        self.image_path: str = str(extracted_dir / row["image_relpath"])
        self.question: str = str(row["question"])
        self.composition: str = str(row["composition"])
        self._as_numpy: bool = as_numpy
        self._cached_array: Optional[np.ndarray] = None

    @property
    def pil_image(self) -> Image.Image:
        with Image.open(self.image_path) as im:
            return im.copy()

    @property
    def image_array(self) -> np.ndarray:
        if self._cached_array is None:
            with Image.open(self.image_path) as im:
                arr = np.asarray(im, dtype=np.uint8).copy()
                arr.setflags(write=False)
                self._cached_array = arr
        return self._cached_array

    @property
    def image(self) -> Union[Image.Image, np.ndarray]:
        return self.image_array if self._as_numpy else self.pil_image

    @property
    def inputs(self) -> ModelInputs:
        """Return strictly ``(image, question, composition)`` with ``id`` excluded."""
        return ModelInputs(image=self.image, question=self.question, composition=self.composition)

    def __iter__(self) -> Iterator[Any]:
        yield self.id
        yield self.image
        yield self.question
        yield self.composition

    def __len__(self) -> int:
        return 4

    def __contains__(self, key: object) -> bool:
        return key in self._FIELDS

    def keys(self) -> Tuple[str, ...]:
        return self._FIELDS

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._FIELDS:
            return getattr(self, key)
        return default

    def __getitem__(self, key: Union[str, int, slice]) -> Any:
        if isinstance(key, (int, slice)):
            tup = (self.id, self.image, self.question, self.composition)
            return tup[key]
        if key in _FORBIDDEN_TEST_KEYS:
            raise PermissionError(f"QUARANTINE: key {key!r} is strictly stripped from test inputs.")
        if key in self._FIELDS:
            return getattr(self, key)
        raise KeyError(f"Unknown TestInputEnvelope key: {key!r}")

    def __repr__(self) -> str:
        return f"TestInputEnvelope(id={self.id!r}, composition={self.composition!r})"


def load_train_records(
    as_numpy: bool = False,
    limit: Optional[int] = None,
) -> List[TrainRecord]:
    """Load training split records ONLY (3,155 total unless ``limit`` is set).

    Args:
        as_numpy: If False (default), ``rec.image`` returns a 256x256 grayscale ``PIL.Image.Image``
            (mode ``'L'``). If True, ``rec.image`` returns a read-only ``(256, 256)`` ``uint8``
            ``np.ndarray``. Both ``rec.pil_image`` and ``rec.image_array`` are always available.
        limit: Optional cap on number of records loaded (for smoke tests).
    """
    if not TRAIN_JSONL_PATH.exists():
        raise FileNotFoundError(f"Missing extracted training records at {TRAIN_JSONL_PATH}")
    records: List[TrainRecord] = []
    with open(TRAIN_JSONL_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            row = json.loads(line)
            records.append(TrainRecord(row, EXTRACTED_DIR, as_numpy=as_numpy))
    return records


def load_test_inputs(
    as_numpy: bool = False,
    limit: Optional[int] = None,
) -> List[TestInputEnvelope]:
    """Load strictly stripped test input envelopes ONLY (352 total unless ``limit`` is set).

    All answers, structure captions, targets, and assistant messages are stripped prior to storage
    and verified absent on load. Use ``envelope.inputs`` (or ``run_predictive_function_on_test``)
    so predictive functions receive ONLY ``(image, question, composition)``.
    """
    if not TEST_INPUTS_JSONL_PATH.exists():
        raise FileNotFoundError(f"Missing extracted test inputs at {TEST_INPUTS_JSONL_PATH}")
    envelopes: List[TestInputEnvelope] = []
    with open(TEST_INPUTS_JSONL_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            row = json.loads(line)
            envelopes.append(TestInputEnvelope(row, EXTRACTED_DIR, as_numpy=as_numpy))
    return envelopes


def run_predictive_function_on_test(
    predict_fn: Callable[[Union[Image.Image, np.ndarray], str, str], float],
    as_numpy: bool = False,
    limit: Optional[int] = None,
) -> List[Tuple[str, float]]:
    """Evaluate ``predict_fn(image, question, composition)`` across test inputs without exposing ``id``."""
    results: List[Tuple[str, float]] = []
    for env in load_test_inputs(as_numpy=as_numpy, limit=limit):
        img, question, composition = env.inputs
        pred = float(predict_fn(img, question, composition))
        results.append((env.id, pred))
    return results
