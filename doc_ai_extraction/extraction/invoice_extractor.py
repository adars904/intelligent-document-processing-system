#!/usr/bin/env python3
"""
invoice_extractor.py - single-file, layout-independent invoice extraction.

PDF / JPG / JPEG / PNG  ->  preprocessing (OpenCV)  ->  Tesseract OCR  ->  regex + contextual
extraction  ->  normalisation  ->  validation  ->  JSON.

Install:   pip install opencv-python numpy Pillow pytesseract pdf2image
Also needs the Tesseract binary (and Poppler for PDFs) - see README / comments below.

Usage:     python invoice_extractor.py invoice.pdf
           python invoice_extractor.py folder/ --out results.json
           python invoice_extractor.py invoice.png --details --debug-dir debug

Library:   from invoice_extractor import process_invoice
           result = process_invoice("invoice.pdf")
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import (Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Pattern, Sequence, Tuple,
                    Union)

import logging
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import cv2
import re
import shutil
import statistics
import datetime as _dt
import json
import argparse
import sys


# ==========================================================================
# CONFIGURATION
# ==========================================================================
# Central configuration for the invoice extraction pipeline.
#
# Every tunable constant lives here so behaviour can be adjusted without
# touching the algorithms.  Environment variables override the Windows-specific
# paths (TESSERACT_CMD, POPPLER_PATH).

class config:
    """Namespace holding every tunable constant."""
    # --------------------------------------------------------------------------
    # Input handling
    # --------------------------------------------------------------------------
    SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
    SUPPORTED_PDF_EXTENSIONS = {".pdf"}
    SUPPORTED_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS

    PDF_DPI = 300            # rasterisation resolution for PDF pages
    MAX_PDF_PAGES = 20       # safety limit for very large documents
    MAX_FILE_SIZE_MB = 50

    # --------------------------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------------------------
    MIN_WIDTH = 1600         # images narrower than this are up-scaled
    TARGET_WIDTH = 2400      # width used when up-scaling
    MAX_WIDTH = 3600         # images wider than this are down-scaled
    MAX_SKEW_ANGLE = 10.0    # degrees searched by the deskew step
    NOISE_SIGMA_THRESHOLD = 1.0   # below this the image is considered clean

    # --------------------------------------------------------------------------
    # OCR
    # --------------------------------------------------------------------------
    OCR_LANG = "eng"
    # Page-segmentation modes tried in order (4 = single column of variable text sizes;
    # 6 drops lines whose font size differs from the rest).  The first is used unless its result
    # is poor, in which case the others are tried and the best one is kept.
    OCR_PSM_ORDER = (4, 6, 3, 11)
    OCR_TIMEOUT_SECONDS = 120
    LOW_CONF_WORD = 60       # words below this confidence count as "low confidence"
    LOW_CONF_PAGE = 60       # mean page confidence below this -> needs_review
    MIN_WORDS_FOR_GOOD_PAGE = 15

    # --------------------------------------------------------------------------
    # Extraction / validation
    # --------------------------------------------------------------------------
    DAY_FIRST = True                 # 01/02/2024 -> 1 Feb 2024 (India/UK/EU style)
    AMOUNT_TOL_ABS = 1.00            # absolute tolerance for subtotal + tax == total
    AMOUNT_TOL_REL = 0.005           # ... or 0.5 % of the total, whichever is larger
    MAX_PLAUSIBLE_TAX_RATIO = 0.50   # tax / subtotal above this is suspicious
    DERIVE_PAN_FROM_GSTIN = False    # PAN is chars 3-12 of a valid GSTIN; off by default
    HEADER_LINES_FOR_VENDOR = 15     # how many top lines are scanned for the vendor name

    REQUIRED_FIELDS = ("invoice_number", "invoice_date", "total", "vendor_name")

    # Exact output schema/order.
    OUTPUT_FIELDS = (
        "invoice_number", "invoice_date", "due_date", "po_number",
        "subtotal", "tax", "total",
        "gstin", "pan", "email", "phone", "vendor_name", "currency",
    )


# ==========================================================================
# EXCEPTIONS AND DATA CONTAINERS
# ==========================================================================
# Shared exceptions and small data containers.

# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------
class InvoiceError(Exception):
    """Base class for all pipeline errors."""


class UnsupportedFileError(InvoiceError):
    """File type is not PDF/JPG/JPEG/PNG (or content does not match)."""


class DocumentLoadError(InvoiceError):
    """File is missing, empty, corrupted, encrypted or otherwise unreadable."""


class OCRError(InvoiceError):
    """Tesseract is missing or OCR failed."""


# --------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------
@dataclass
class FieldResult:
    """One extracted field plus the evidence behind it.

    confidence: "high" (explicit label, validated), "medium" (label but weak or
    unverified), "low" (heuristic guess) or "none" (nothing found).
    flags: machine-readable remarks.  Flags starting with "info:" are purely
    informational; any other flag marks something suspicious.
    """
    value: Any = None
    confidence: str = "none"
    evidence: str = ""
    line_idx: Optional[int] = None
    flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "line_idx": self.line_idx,
            "flags": list(self.flags),
        }


@dataclass
class OCRWord:
    text: str
    conf: float
    left: int
    top: int
    width: int
    height: int


@dataclass
class OCRPage:
    text: str                      # layout-preserving text, one visual row per line
    words: List[OCRWord]
    mean_conf: float
    low_conf_ratio: float
    psm: int
    page_index: int = 0


@dataclass
class InvoiceExtraction:
    """Full result of process_invoice_detailed()."""
    result: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    field_details: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    ocr_mean_confidence: Optional[float] = None
    page_count: int = 0
    text: str = ""
    error: Optional[str] = None


# ==========================================================================
# STAGE 1 - LOAD DOCUMENT / PDF TO IMAGES
# ==========================================================================
# Stage 1 - accept PDF / image files and turn them into page images.
#
# All returned images are BGR ``numpy.ndarray`` objects (OpenCV convention).
# The file *content* (magic bytes) is checked as well as the extension, so a
# renamed or truncated file produces a clear error instead of an obscure crash.

logger = logging.getLogger(__name__)

PathLike = Union[str, "os.PathLike[str]"]


def _sniff_type(path: Path) -> Optional[str]:
    """Return 'pdf', 'jpeg', 'png' based on magic bytes, or None."""
    with path.open("rb") as fh:
        head = fh.read(1024)
    if b"%PDF-" in head:
        return "pdf"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    return None


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    rgb = np.array(img.convert("RGB"))
    return rgb[:, :, ::-1].copy()


def _load_image(path: Path) -> np.ndarray:
    """Load JPG/PNG honouring EXIF rotation and flattening transparency."""
    try:
        with Image.open(path) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[-1])
                img = background
            return _pil_to_bgr(img)
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise DocumentLoadError(f"Image is corrupted or unreadable: {path.name} ({exc})") from exc


def convert_pdf_to_images(
    pdf_path: PathLike,
    dpi: int = config.PDF_DPI,
    max_pages: int = config.MAX_PDF_PAGES,
    poppler_path: Optional[str] = None,
) -> List[np.ndarray]:
    """Rasterise every page of a PDF (up to ``max_pages``) into BGR arrays.

    Requires Poppler.  On Windows pass ``poppler_path`` (the ``bin`` folder) or
    set the POPPLER_PATH environment variable.
    """
    try:
        from pdf2image import convert_from_path, pdfinfo_from_path
        from pdf2image.exceptions import (
            PDFInfoNotInstalledError,
            PDFPageCountError,
            PDFPopplerTimeoutError,
            PDFSyntaxError,
        )
    except ImportError as exc:  # pragma: no cover
        raise DocumentLoadError("pdf2image is not installed (pip install pdf2image)") from exc

    poppler_path = poppler_path or os.environ.get("POPPLER_PATH") or None
    path = str(pdf_path)
    try:
        info = pdfinfo_from_path(path, poppler_path=poppler_path)
        n_pages = int(info.get("Pages", 0))
        if n_pages < 1:
            raise DocumentLoadError("PDF contains no pages")
        if n_pages > max_pages:
            logger.warning("PDF has %d pages; only the first %d will be processed", n_pages, max_pages)
        pages = convert_from_path(
            path,
            dpi=dpi,
            first_page=1,
            last_page=min(n_pages, max_pages),
            thread_count=2,
            poppler_path=poppler_path,
        )
    except PDFInfoNotInstalledError as exc:
        raise DocumentLoadError(
            "Poppler is not installed or not on PATH. On Windows download Poppler and set "
            "POPPLER_PATH to its 'bin' folder."
        ) from exc
    except (PDFPageCountError, PDFSyntaxError) as exc:
        raise DocumentLoadError(
            f"PDF is corrupted, encrypted or malformed: {Path(path).name} ({exc})"
        ) from exc
    except PDFPopplerTimeoutError as exc:
        raise DocumentLoadError("Poppler timed out while converting the PDF") from exc
    except DocumentLoadError:
        raise
    except Exception as exc:  # any other poppler failure
        raise DocumentLoadError(f"Could not convert PDF to images: {exc}") from exc

    if not pages:
        raise DocumentLoadError("PDF conversion produced no pages")
    return [_pil_to_bgr(p) for p in pages]


def load_document(
    file_path: PathLike,
    dpi: int = config.PDF_DPI,
    max_pages: int = config.MAX_PDF_PAGES,
    poppler_path: Optional[str] = None,
) -> List[np.ndarray]:
    """Validate ``file_path`` and return a list of page images (BGR arrays).

    Raises:
        UnsupportedFileError: extension/content is not PDF, JPG, JPEG or PNG.
        DocumentLoadError: missing, empty, too large, corrupted or encrypted file.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentLoadError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in config.SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported file type '{ext or '(none)'}'. "
            f"Supported: {', '.join(sorted(config.SUPPORTED_EXTENSIONS))}"
        )

    size = path.stat().st_size
    if size == 0:
        raise DocumentLoadError(f"File is empty: {path.name}")
    if size > config.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise DocumentLoadError(f"File exceeds {config.MAX_FILE_SIZE_MB} MB: {path.name}")

    kind = _sniff_type(path)
    if kind is None:
        raise UnsupportedFileError(
            f"File content of '{path.name}' is not a valid PDF/JPEG/PNG (extension says {ext})"
        )

    # Trust the content, not the extension (a .jpg that is really a PDF still works).
    if kind == "pdf":
        return convert_pdf_to_images(path, dpi=dpi, max_pages=max_pages, poppler_path=poppler_path)
    return [_load_image(path)]


# ==========================================================================
# STAGE 2 - IMAGE PREPROCESSING
# ==========================================================================
# Stage 2 - image preprocessing for OCR.
#
# Order of operations (each step is optional and individually testable):
#
#     grayscale -> resize -> (orientation fix) -> adaptive denoise -> deskew
#               -> illumination normalisation + Otsu threshold
#
# Heavy filtering can *hurt* Tesseract on already-clean scans, so denoising is
# only applied when the estimated noise level warrants it.

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Basic steps
# --------------------------------------------------------------------------
def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_for_ocr(gray: np.ndarray) -> np.ndarray:
    """Up-scale small images / down-scale huge ones to a sensible OCR width."""
    h, w = gray.shape[:2]
    if w < 100 or h < 100:
        raise ValueError(f"Image too small to OCR ({w}x{h}px)")
    if w < config.MIN_WIDTH:
        scale = min(config.TARGET_WIDTH / w, 4.0)
        return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if w > config.MAX_WIDTH:
        scale = config.MAX_WIDTH / w
        return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Robust noise estimate: median absolute Laplacian (clean scans give ~0)."""
    lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
    return float(np.median(np.abs(lap)) / 0.6745)


def remove_noise(gray: np.ndarray) -> np.ndarray:
    """Denoise only when needed (non-local means, strength scaled to noise)."""
    sigma = estimate_noise_sigma(gray)
    if sigma < config.NOISE_SIGMA_THRESHOLD:
        return gray
    h = float(np.clip(sigma * 2.5, 5, 18))
    logger.debug("Denoising (sigma=%.2f, h=%.1f)", sigma, h)
    return cv2.fastNlMeansDenoising(gray, None, h=h, templateWindowSize=7, searchWindowSize=21)


# --------------------------------------------------------------------------
# Orientation (90/180/270) via Tesseract OSD
# --------------------------------------------------------------------------
def fix_orientation(gray: np.ndarray) -> np.ndarray:
    """Rotate pages that are scanned sideways/upside-down. Silent no-op on failure."""
    try:
        import pytesseract

        osd = pytesseract.image_to_osd(
            gray, config="--psm 0 -c min_characters_to_try=40", output_type=pytesseract.Output.DICT
        )
        angle = int(osd.get("rotate", 0))
        conf = float(osd.get("orientation_conf", 0))
        if angle and conf >= 2.0:
            logger.debug("OSD: rotating page %d deg clockwise (conf %.1f)", angle, conf)
            code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(angle)
            if code is not None:
                return cv2.rotate(gray, code)
    except Exception as exc:  # OSD needs osd.traineddata and enough text
        logger.debug("Orientation detection skipped: %s", exc)
    return gray


# --------------------------------------------------------------------------
# Deskew (projection-profile search; independent of OpenCV angle conventions)
# --------------------------------------------------------------------------
def _rotate_bound(img: np.ndarray, angle: float, border: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += new_w / 2 - w / 2
    m[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, m, (new_w, new_h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def estimate_skew_angle(gray: np.ndarray, max_angle: float = config.MAX_SKEW_ANGLE) -> float:
    """Return the rotation (degrees, cv2 convention) that straightens the text lines."""
    h, w = gray.shape[:2]
    scale = 1000.0 / max(h, w)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if np.count_nonzero(bw) < 0.002 * bw.size:      # almost blank page
        return 0.0
    sh, sw = bw.shape

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D((sw / 2, sh / 2), angle, 1.0)
        rot = cv2.warpAffine(bw, m, (sw, sh), flags=cv2.INTER_NEAREST)
        proj = rot.sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(proj) ** 2))

    coarse = np.arange(-max_angle, max_angle + 0.01, 1.0)
    best = max(coarse, key=score)
    fine = np.arange(best - 1.0, best + 1.01, 0.1)
    best = max(fine, key=score)
    # Only rotate when it clearly improves line alignment.
    if abs(best) < 0.3 or score(best) < 1.03 * score(0.0):
        return 0.0
    return float(best)


def deskew(gray: np.ndarray) -> Tuple[np.ndarray, float]:
    angle = estimate_skew_angle(gray)
    if angle == 0.0:
        return gray, 0.0
    logger.debug("Deskew: rotating by %.2f deg", angle)
    return _rotate_bound(gray, angle, border=255), angle


# --------------------------------------------------------------------------
# Thresholding
# --------------------------------------------------------------------------
def binarize(gray: np.ndarray) -> np.ndarray:
    """Illumination-normalised Otsu threshold (handles shadows/uneven scans).

    The page background is estimated with a large morphological close (removes any
    dark structure - including thick headline strokes - smaller than the kernel),
    computed on a 1/4-scale copy for speed.  Dividing by it flattens the lighting.
    """
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    k = max(15, (w // 4) // 20) | 1                      # odd kernel, ~5 % of page width
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel), (0, 0), k / 3)
    background = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    norm = cv2.divide(gray, np.maximum(background, 1), scale=255)
    _, th = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:          # dark page -> make text black on white
        th = 255 - th
    return th


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def preprocess_image(
    image: np.ndarray,
    *,
    resize: bool = True,
    auto_orient: bool = True,
    denoise: bool = True,
    deskew_image: bool = True,
    threshold: bool = True,
) -> np.ndarray:
    """Return an OCR-ready image (uint8, single channel).

    Each stage can be disabled, e.g. ``threshold=False`` returns the cleaned
    grayscale image, which sometimes works better on high-quality scans.
    """
    if image is None or image.size == 0:
        raise ValueError("Empty image passed to preprocess_image")
    gray = to_grayscale(image)
    if resize:
        gray = resize_for_ocr(gray)
    if auto_orient:
        gray = fix_orientation(gray)
    if denoise:
        gray = remove_noise(gray)
    if deskew_image:
        gray, _ = deskew(gray)
    if threshold:
        gray = binarize(gray)
    return gray


# ==========================================================================
# STAGE 3 - OCR (TESSERACT) AND LAYOUT TEXT
# ==========================================================================
# Stage 3 - OCR with Tesseract and layout-preserving text reconstruction.
#
# Tesseract's own line/block grouping splits side-by-side columns into separate
# blocks, which destroys "label ... value" relationships.  Instead we take the
# raw word boxes and rebuild lines ourselves:
#
# * words are clustered into visual rows by vertical centre,
# * inside a row, each word is placed at a character column proportional to its
#   x position (like ``pdftotext -layout``).
#
# The result is plain text (regex-friendly) whose character offsets still encode
# horizontal position, which the extractors use for column alignment.

logger = logging.getLogger(__name__)

_WINDOWS_TESSERACT_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
)
_NOISE_TOKEN = re.compile(r"^[|_=~\\^`´'\"…·•¦]+$")

_configured = False


# --------------------------------------------------------------------------
# Tesseract discovery
# --------------------------------------------------------------------------
def configure_tesseract(cmd: Optional[str] = None) -> str:
    """Locate the Tesseract binary and register it with pytesseract."""
    global _configured
    import pytesseract

    candidate = cmd or os.environ.get("TESSERACT_CMD")
    if not candidate:
        candidate = shutil.which("tesseract")
    if not candidate:
        for p in _WINDOWS_TESSERACT_PATHS:
            if os.path.isfile(p):
                candidate = p
                break
    if not candidate:
        raise OCRError(
            "Tesseract executable not found. Install it and add it to PATH, or set the "
            "TESSERACT_CMD environment variable to the full path of tesseract.exe."
        )
    pytesseract.pytesseract.tesseract_cmd = candidate
    try:
        version = pytesseract.get_tesseract_version()
    except Exception as exc:
        raise OCRError(f"Tesseract found at '{candidate}' but could not be executed: {exc}") from exc
    logger.debug("Using Tesseract %s at %s", version, candidate)
    _configured = True
    return str(version)


# --------------------------------------------------------------------------
# Word extraction
# --------------------------------------------------------------------------
def _run_tesseract(image: np.ndarray, lang: str, psm: int) -> List[OCRWord]:
    import pytesseract

    cfg = f"--oem 3 --psm {psm} -c preserve_interword_spaces=1"
    try:
        data = pytesseract.image_to_data(
            image, lang=lang, config=cfg, output_type=pytesseract.Output.DICT,
            timeout=config.OCR_TIMEOUT_SECONDS,
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRError("Tesseract is not installed or not on PATH") from exc
    except RuntimeError as exc:           # timeout
        raise OCRError(f"Tesseract timed out: {exc}") from exc
    except pytesseract.TesseractError as exc:
        raise OCRError(f"Tesseract failed (is the '{lang}' language pack installed?): {exc}") from exc

    words: List[OCRWord] = []
    for i, raw in enumerate(data["text"]):
        text = (raw or "").strip().strip("|_~¦")
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if not text or conf < 0 or _NOISE_TOKEN.match(text):
            continue
        words.append(OCRWord(text, conf, int(data["left"][i]), int(data["top"][i]),
                             int(data["width"][i]), int(data["height"][i])))
    return words


def _glyph_width(w: OCRWord) -> float:
    return w.width / len(w.text) if len(w.text) >= 2 and w.width > 0 else 0.0


def words_to_layout_text(words: Sequence[OCRWord]) -> str:
    """Rebuild visual lines from word boxes (see module docstring)."""
    if not words:
        return ""
    med_h = statistics.median(w.height for w in words) or 1
    widths = [w.width / len(w.text) for w in words if len(w.text) >= 2 and w.width > 0]
    char_w = statistics.median(widths) if widths else max(med_h * 0.5, 1)

    rows: List[dict] = []
    for w in sorted(words, key=lambda w: w.top + w.height / 2):
        cy = w.top + w.height / 2
        if rows and abs(cy - rows[-1]["cy"]) <= 0.6 * med_h:
            rows[-1]["words"].append(w)
            n = len(rows[-1]["words"])
            rows[-1]["cy"] += (cy - rows[-1]["cy"]) / n
        else:
            rows.append({"cy": cy, "words": [w]})

    pitches = [b["cy"] - a["cy"] for a, b in zip(rows, rows[1:])]
    pitch = statistics.median(pitches) if pitches else med_h * 1.5

    out: List[str] = []
    prev_cy: Optional[float] = None
    for row in rows:
        if prev_cy is not None and row["cy"] - prev_cy > 1.8 * pitch:
            out.append("")                      # visual paragraph break
        prev_cy = row["cy"]
        buf = ""
        prev: Optional[OCRWord] = None
        for w in sorted(row["words"], key=lambda w: w.left):
            if prev is None:
                col = int(round(w.left / char_w))
            else:
                # Judge the gap against the *local* glyph width so that big/bold headings
                # ("ACME TRADERS PVT LTD") stay one phrase, while real column gaps (>= ~1.6
                # glyph widths) become 2+ spaces.
                local = max(char_w, _glyph_width(prev), _glyph_width(w))
                gap = w.left - (prev.left + prev.width)
                if gap <= 1.6 * local:
                    col = len(buf) + 1
                else:
                    col = max(int(round(w.left / char_w)), len(buf) + 2)
            buf += " " * (col - len(buf)) + w.text
            prev = w
        out.append(buf.rstrip())
    return "\n".join(out)


def _page_from_words(words: List[OCRWord], psm: int, page_index: int) -> OCRPage:
    if words:
        confs = [w.conf for w in words]
        mean_conf = float(sum(confs) / len(confs))
        low_ratio = sum(1 for c in confs if c < config.LOW_CONF_WORD) / len(confs)
    else:
        mean_conf, low_ratio = 0.0, 1.0
    return OCRPage(words_to_layout_text(words), words, mean_conf, low_ratio, psm, page_index)


def perform_ocr(
    image: np.ndarray,
    lang: str = config.OCR_LANG,
    psm_order: Sequence[int] = config.OCR_PSM_ORDER,
    page_index: int = 0,
) -> OCRPage:
    """OCR one preprocessed page.

    The first page-segmentation mode is used; if the result looks poor (low
    mean confidence or very few words) the remaining modes are tried and the
    one that recovered the most *confident* words wins.
    """
    if not _configured:
        configure_tesseract()

    best: Optional[OCRPage] = None
    for psm in psm_order:
        page = _page_from_words(_run_tesseract(image, lang, psm), psm, page_index)
        if best is None or _reliable_words(page) > _reliable_words(best):
            best = page
        if best.mean_conf >= config.LOW_CONF_PAGE and len(best.words) >= config.MIN_WORDS_FOR_GOOD_PAGE:
            break
        logger.debug("PSM %d gave mean conf %.1f with %d words; trying next mode",
                     psm, page.mean_conf, len(page.words))
    assert best is not None
    return best


def _reliable_words(page: OCRPage) -> int:
    return sum(1 for w in page.words if w.conf >= 70)


# ==========================================================================
# NORMALIZERS AND VALIDATORS (amounts, dates, phone, e-mail, GSTIN, PAN)
# ==========================================================================
# Value normalisation and validation helpers.
#
# Every function returns ``None`` when the input cannot be interpreted
# unambiguously - nothing is ever guessed.

# ==========================================================================
# Amounts
# ==========================================================================
_CURRENCY_STRIP = re.compile(r"(?i)(?:rs\.?|inr|usd|eur|gbp|aed|sgd|aud|cad|us\$|[₹$€£¥])")
_OCR_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"})


def normalize_amount(raw: str) -> Optional[float]:
    """Parse '1,234.56', '1.234,56', '12,34', '1,23,456.00', '(500.00)', 'Rs. 1180/-' ...

    Decimal-separator rules (the last separator wins when both are present):
      * both ',' and '.'   -> the one appearing last is the decimal separator
      * only ','           -> decimal comma if followed by 1-2 digits, else thousands
      * only '.'           -> decimal point, unless repeated (then thousands)
    Returns a float rounded to 2 decimals, or None.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    negative = s.startswith("(") and s.endswith(")") or s.startswith("-") or s.upper().endswith("CR")
    s = _CURRENCY_STRIP.sub("", s)
    s = re.sub(r"(?i)/-|\bcr\b|\bdr\b", "", s)
    s = s.strip(" ()-+").replace(" ", "").replace("'", "")
    # Repair obvious OCR letter/digit swaps, but only inside mostly-numeric tokens.
    if sum(ch.isdigit() for ch in s) >= 2 and sum(ch.isalpha() for ch in s) <= 1:
        s = s.translate(_OCR_DIGIT_FIX)
    if not re.fullmatch(r"[\d.,]+", s) or not re.search(r"\d", s):
        return None

    has_c, has_d = "," in s, "." in s
    if has_c and has_d:
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        thou = "." if dec == "," else ","
        s = s.replace(thou, "").replace(dec, ".")
    elif has_c:
        parts = s.split(",")
        if len(parts) == 2 and re.fullmatch(r"\d{1,2}", parts[1]):
            s = parts[0] + "." + parts[1]                      # 12,34 -> 12.34
        elif all(re.fullmatch(r"\d{2,3}", p) for p in parts[1:]) and re.fullmatch(r"\d{1,3}", parts[0]):
            s = "".join(parts)                                  # 1,234 / 1,23,456
        else:
            return None
    elif has_d:
        if s.count(".") > 1:
            if not re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
                return None
            s = s.replace(".", "")
    try:
        value = round(float(s), 2)
    except ValueError:
        return None
    if value < 0 or value > 1e11:
        return None
    return -value if negative else value


# ==========================================================================
# Dates
# ==========================================================================
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
MONTH_PATTERN = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
                 r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")

DATE_PATTERN = (
    r"(?<![\d/])(?:"
    r"\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}"                                   # 2024-01-31
    r"|\d{1,2}[/\-.]\d{1,2}[/\-.](?:\d{4}|\d{2})"                       # 31/01/2024, 31.01.24
    rf"|\d{{1,2}}(?:st|nd|rd|th)?[\s\-./,]*{MONTH_PATTERN}(?![a-z])[\s\-./,]*(?:\d{{4}}|\d{{2}})"   # 31 Jan 2024
    rf"|{MONTH_PATTERN}(?![a-z])\.?[\s\-./]*\d{{1,2}}(?:st|nd|rd|th)?,?[\s\-./]*\d{{4}}"              # Jan 31, 2024
    r")(?![\d])"
)
DATE_RE = re.compile(DATE_PATTERN, re.I)

_NUM_DATE = re.compile(r"^(\d{1,4})[/\-.](\d{1,2})[/\-.](\d{2,4})$")
_DMY_TEXT = re.compile(rf"^(\d{{1,2}})(?:st|nd|rd|th)?[\s\-./,]*({MONTH_PATTERN})[a-z]*[\s\-./,]*(\d{{2,4}})$", re.I)
_MDY_TEXT = re.compile(rf"^({MONTH_PATTERN})[a-z]*\.?[\s\-./]*(\d{{1,2}})(?:st|nd|rd|th)?,?[\s\-./]*(\d{{4}})$", re.I)


def _expand_year(y: int) -> int:
    if y < 100:
        return 2000 + y if y <= 69 else 1900 + y
    return y


def _make_date(y: int, m: int, d: int) -> Optional[_dt.date]:
    y = _expand_year(y)
    if not (1990 <= y <= 2100):
        return None
    try:
        return _dt.date(y, m, d)
    except ValueError:
        return None


def parse_date(raw: str, dayfirst: Optional[bool] = None) -> Optional[Tuple[str, bool]]:
    """Return ``(iso_date, ambiguous)`` or None.

    ``ambiguous`` is True for numeric dates where day and month are both <= 12
    and differ (e.g. 03/04/2024) - the interpretation then rests on ``dayfirst``.
    """
    dayfirst = config.DAY_FIRST if dayfirst is None else dayfirst
    s = re.sub(r"\s+", " ", (raw or "").strip().strip(",.:;"))
    if not s:
        return None

    m = _NUM_DATE.match(s)
    if m:
        a, b, c = m.group(1), m.group(2), m.group(3)
        if len(a) == 4:                                    # Y-M-D
            d = _make_date(int(a), int(b), int(c))
            return (d.isoformat(), False) if d else None
        if len(c) not in (2, 4) or len(a) > 2:
            return None
        x, y, yr = int(a), int(b), int(c)
        if x > 12 and y <= 12:
            day, mon, amb = x, y, False
        elif y > 12 and x <= 12:
            day, mon, amb = y, x, False
        else:
            day, mon = (x, y) if dayfirst else (y, x)
            amb = x != y and x <= 12 and y <= 12
        d = _make_date(yr, mon, day)
        return (d.isoformat(), amb) if d else None

    m = _DMY_TEXT.match(s)
    if m:
        d = _make_date(int(m.group(3)), _MONTHS[m.group(2)[:3].lower()], int(m.group(1)))
        return (d.isoformat(), False) if d else None

    m = _MDY_TEXT.match(s)
    if m:
        d = _make_date(int(m.group(3)), _MONTHS[m.group(1)[:3].lower()], int(m.group(2)))
        return (d.isoformat(), False) if d else None
    return None


def normalize_date(raw: str, dayfirst: Optional[bool] = None) -> Optional[str]:
    """Convenience wrapper returning only the ISO string (YYYY-MM-DD)."""
    parsed = parse_date(raw, dayfirst)
    return parsed[0] if parsed else None


# ==========================================================================
# Phone numbers
# ==========================================================================
def normalize_phone(raw: str) -> Optional[str]:
    """Normalise a phone number string, or return None if implausible.

    * Indian mobiles (10 digits starting 6-9, optional 91/+91)  -> '+91XXXXXXXXXX'
    * Numbers with an explicit '+<country code>'                 -> '+<digits>'
    * 0-prefixed numbers (landlines with STD code, e.g. 080-2345 6789) -> digits only
    """
    if not raw:
        return None
    s = raw.strip()
    plus = s.startswith("+") or s.startswith("00")
    digits = re.sub(r"\D", "", s)
    if s.startswith("00"):
        digits = digits[2:]
    if not digits or len(set(digits)) == 1:
        return None
    if plus and digits.startswith("91") and len(digits) == 12 and digits[2] in "6789":
        return "+" + digits
    if len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
        return "+" + digits
    if len(digits) == 10 and digits[0] in "6789":
        return "+91" + digits
    if plus and 8 <= len(digits) <= 15:
        return "+" + digits
    if not plus and 8 <= len(digits) <= 13 and digits.startswith("0"):
        return digits
    return None


# ==========================================================================
# E-mail
# ==========================================================================
EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+\-]+\s?[@©]\s?[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,10}"
)


def normalize_email(raw: str) -> Optional[str]:
    s = re.sub(r"\s+", "", (raw or "")).replace("©", "@").strip(".,;:-").lower()
    if not re.fullmatch(r"[a-z0-9._%+\-]+@[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.[a-z]{2,10}", s):
        return None
    local, domain = s.split("@")
    if ".." in s or local.startswith(".") or domain.startswith("-"):
        return None
    return s


# ==========================================================================
# GSTIN / PAN
# ==========================================================================
_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_FORMAT = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_VALID_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}
PAN_RE = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")
_PAN_HOLDER_TYPES = set("ABCFGHJLPT")

_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}
_TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}


def gstin_checksum(first14: str) -> str:
    """Official GSTIN check character (mod-36 weighted sum)."""
    total = 0
    for i, ch in enumerate(first14):
        val = _GSTIN_CHARS.index(ch)
        prod = val * (1 if i % 2 == 0 else 2)
        total += prod // 36 + prod % 36
    return _GSTIN_CHARS[(36 - total % 36) % 36]


def repair_gstin(candidate: str) -> Optional[str]:
    """Fix position-dependent OCR confusions (O/0, I/1, S/5, B/8 ...) in a 15-char token."""
    s = re.sub(r"[\s\-]", "", candidate).upper()
    if len(s) != 15 or not s.isalnum():
        return None
    out = []
    for i, ch in enumerate(s):
        if i in (0, 1, 7, 8, 9, 10):                 # must be digits
            ch = _TO_DIGIT.get(ch, ch)
            if not ch.isdigit():
                return None
        elif i in (2, 3, 4, 5, 6, 11):               # must be letters
            ch = _TO_ALPHA.get(ch, ch)
            if not ch.isalpha():
                return None
        elif i == 13:
            ch = "Z" if ch in ("2", "Z") else ch
        out.append(ch)
    return "".join(out)


def validate_gstin(gstin: str) -> Tuple[bool, bool]:
    """Return ``(format_ok, checksum_ok)``."""
    g = (gstin or "").upper()
    if not _GSTIN_FORMAT.match(g) or g[:2] not in _VALID_STATE_CODES:
        return False, False
    return True, gstin_checksum(g[:14]) == g[14]


def repair_pan(candidate: str) -> Optional[str]:
    s = re.sub(r"[\s\-]", "", candidate).upper()
    if len(s) != 10 or not s.isalnum():
        return None
    out = []
    for i, ch in enumerate(s):
        if 5 <= i <= 8:
            ch = _TO_DIGIT.get(ch, ch)
            if not ch.isdigit():
                return None
        else:
            ch = _TO_ALPHA.get(ch, ch)
            if not ch.isalpha():
                return None
        out.append(ch)
    return "".join(out)


def validate_pan(pan: str) -> bool:
    p = (pan or "").upper()
    return bool(PAN_RE.match(p)) and p[3] in _PAN_HOLDER_TYPES


# ==========================================================================
# LAYOUT-AWARE TEXT HELPERS
# ==========================================================================
# Layout-aware text helpers shared by all extractors.
#
# The OCR stage produces text where character offsets mirror horizontal
# position.  The helpers here exploit that to find the value belonging to a
# label in three situations:
#
#   1. same row:      "Invoice No: INV-1001"
#   2. stacked:       "Invoice No"          (value on the next row, same column)
#                     "INV-1001"
#   3. header table:  "Invoice No     Invoice Date"   <- labels
#                     "INV-1001       12/01/2024"      <- values, column-aligned

_SEPARATORS = re.compile(r"[\s:#.\-–—=|]*")
_COLUMN_GAP = re.compile(r"\s{2,}(?=\S)")


class Label(NamedTuple):
    regex: Pattern
    priority: int
    allow_below: bool = True


def L(pattern: str, priority: int, allow_below: bool = True) -> Label:
    """Build a case-insensitive Label."""
    return Label(re.compile(pattern, re.I), priority, allow_below)


class Hit(NamedTuple):
    value: str
    line_idx: int
    start: int          # span of the value inside the line
    end: int
    source: str         # "same_line" | "below"
    priority: int
    label_text: str


def ensure_lines(text: Union[str, Sequence[str]]) -> List[str]:
    """Accept raw text or a list of lines; always return a list of lines."""
    if isinstance(text, str):
        return text.splitlines()
    return list(text)


def skip_separators(line: str, pos: int) -> int:
    return _SEPARATORS.match(line, pos).end()


def _below_value(lines: Sequence[str], i: int, m: re.Match, value_re: Pattern, max_below: int):
    line = lines[i]
    nxt = _COLUMN_GAP.search(line, m.end())
    win_start = max(0, m.start() - 6)
    win_end = nxt.end() if nxt else m.end() + 40

    seen = 0
    j = i + 1
    while j < len(lines) and seen < max_below:
        below = lines[j]
        if not below.strip():
            break                                   # block boundary
        seen += 1
        for tok in re.finditer(r"\S+", below):
            if not (win_start <= tok.start() < win_end):
                continue
            # value must be the first thing in this column window (not "Due Date: ...")
            if re.search(r"[A-Za-z]", below[win_start:tok.start()]):
                continue
            mv = value_re.match(below, tok.start())
            if mv:
                return j, tok.start(), mv.end(), mv.group(0)
        j += 1
    return None


def find_labeled_values(
    lines: Sequence[str],
    labels: Sequence[Label],
    value_re: Pattern,
    *,
    max_below: int = 2,
    label_filter: Optional[Callable[[str, re.Match], bool]] = None,
) -> List[Hit]:
    """Return every (label -> value) association found, in document order.

    ``value_re`` is matched with ``.match`` at the position right after the label
    (same row) or at a column-aligned token on the following rows.
    """
    hits: List[Hit] = []
    seen = set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        for lab in labels:
            for m in lab.regex.finditer(line):
                if label_filter and not label_filter(line, m):
                    continue
                pos = skip_separators(line, m.end())
                mv = value_re.match(line, pos)
                if mv:
                    found = (i, pos, mv.end(), mv.group(0), "same_line")
                elif lab.allow_below:
                    below = _below_value(lines, i, m, value_re, max_below)
                    if not below:
                        continue
                    found = (*below, "below")
                else:
                    continue
                key = (found[0], found[1], lab.priority)
                if key in seen:
                    continue
                seen.add(key)
                hits.append(Hit(found[3], found[0], found[1], found[2], found[4],
                                lab.priority, m.group(0)))
    return hits


# --------------------------------------------------------------------------
# Buyer / seller context (used to avoid returning the customer's GSTIN, e-mail...)
# --------------------------------------------------------------------------
BUYER_CUES = re.compile(
    r"(?i)\b(?:bill(?:ed)?\s*to|ship(?:ped)?\s*to|sold\s*to|invoice\s*to|deliver(?:y|ed)?\s*to|"
    r"buyer|recipient|receiver|consignee|client|customer(?!\s*(?:care|support|service|help))|"
    r"details\s*of\s*(?:receiver|buyer)|place\s*of\s*delivery)\b"
)
SELLER_CUES = re.compile(
    r"(?i)\b(?:supplier|seller|vendor|sold\s*by|bill(?:ed)?\s*by|issued\s*by|from|remit\s*to|pay\s*to|"
    r"payee|registered\s*office|beneficiary|our\s*(?:gstin|pan|details))\b"
)


# "ORIGINAL FOR RECIPIENT", "Duplicate for Transporter", "Customer copy" ... are copy markers,
# not party headings, so they are blanked (same length -> columns preserved) before cue matching.
_COPY_MARKER = re.compile(
    r"(?i)\b(?:original|duplicate|triplicate|quadruplicate|extra|office)\s*(?:copy\s*)?(?:for\s*)?"
    r"(?:the\s*)?(?:recipient|buyer|customer|supplier|transporter|consignee|assessee|office|records?)\b"
    r"|\b(?:recipient|buyer|customer|supplier|office)\s*copy\b"
)


def _blank_copy_markers(line: str) -> str:
    return _COPY_MARKER.sub(lambda m: " " * len(m.group(0)), line)


def party_context(lines: Sequence[str], idx: int, col: int, lookback: int = 5) -> Optional[str]:
    """Return 'buyer', 'seller' or None for the item at ``lines[idx][col:]``.

    Looks at the nearest cue that sits to the left of ``col`` on the same row, or
    at/left of ``col`` on the rows above (so side-by-side "Supplier | Buyer"
    columns are resolved by horizontal position).
    """
    for look in range(0, lookback + 1):
        j = idx - look
        if j < 0:
            break
        line = _blank_copy_markers(lines[j])
        limit = col if look == 0 else col + 1
        best = None
        for kind, rx in (("buyer", BUYER_CUES), ("seller", SELLER_CUES)):
            for m in rx.finditer(line):
                if m.start() < limit and (best is None or m.start() > best[1]):
                    best = (kind, m.start())
        if best:
            return best[0]
    return None


def context_score(lines: Sequence[str], idx: int, col: int, n_lines: Optional[int] = None) -> int:
    """+3 seller context, -4 buyer context, +1 when in the top third of the document."""
    score = 0
    ctx = party_context(lines, idx, col)
    if ctx == "seller":
        score += 3
    elif ctx == "buyer":
        score -= 4
    n = n_lines or len(lines)
    if idx < 0.35 * n:
        score += 1
    return score


# ==========================================================================
# INVOICE NUMBER, PO NUMBER, DATES
# ==========================================================================
# Invoice number, PO number and date extraction.
#
# All functions accept either the raw OCR text or a list of lines and return
# ``FieldResult`` objects (value ``None`` when nothing reliable was found).

# ==========================================================================
# Invoice number / PO number
# ==========================================================================
# A document-number token: 2-30 chars of [A-Za-z0-9-/_.#] containing at least one digit.
_DOC_TOKEN = re.compile(r"(?=[A-Za-z0-9\-/_.]*\d)[A-Za-z0-9][A-Za-z0-9\-/_.]{0,29}")

_INVOICE_NO_LABELS = [
    # "Invoice No", "Tax Invoice Number", "Invoice #", "INVOICE ID"
    L(r"(?:tax\s*)?[il1]nv[o0]ice\s*(?:n[o0]|number|num|nbr|id|#)(?![A-Za-z])\.?", 3),
    # "Inv No", "Bill No", "Document No", "Receipt No"
    L(r"(?<![A-Za-z])(?:inv|bill|doc(?:ument)?|receipt|voucher)\s*\.?\s*(?:n[o0]|number|num|#)(?![A-Za-z])\.?", 2),
    # "Invoice: 1234" / "INVOICE #1234" (same row only - avoids grabbing the next heading)
    L(r"(?:tax\s*)?[il1]nv[o0]ice(?![A-Za-z])\s*[:#]", 1, allow_below=False),
]
_STANDALONE_INVOICE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:INV|BILL)[\-/_]?(?=[A-Z0-9\-/_]*\d)[A-Z0-9][A-Z0-9\-/_]{2,}"
)

_PO_LABELS = [
    L(r"(?<![A-Za-z])purchase\s*order\s*(?:n[o0]|number|num|#|ref(?:erence)?)(?![A-Za-z])\.?", 3),
    L(r"(?<![A-Za-z])p\.?\s?o\.?\s*(?:n[o0]|number|num|#|ref)(?![A-Za-z])\.?", 3),
    L(r"(?<![A-Za-z])(?:buyer'?s?|customer'?s?|your)\s*(?:order|p\.?o\.?)\s*(?:n[o0]|number|#|ref)?(?![A-Za-z])\.?", 2),
    L(r"(?<![A-Za-z])(?:purchase\s*order|p\.o\.|po)(?![A-Za-z])\s*[:#]", 2, allow_below=False),
]


def _clean_token(tok: str) -> str:
    return tok.strip("-/_.#")


def _plausible_doc_number(tok: str, min_len: int = 1) -> bool:
    if not tok or len(tok) < min_len or len(tok) > 30:
        return False
    if not re.search(r"\d", tok):
        return False
    if DATE_RE.fullmatch(tok):
        return False
    if len(tok) == 15 and validate_gstin(tok.upper())[0]:
        return False
    if re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", tok.upper()):      # PAN
        return False
    return True


def _pick_doc_number(hits: Sequence[Hit], exclude: Optional[str] = None) -> Optional[Hit]:
    ordered = sorted(hits, key=lambda h: (-h.priority, h.source != "same_line", h.line_idx))
    for h in ordered:
        tok = _clean_token(h.value)
        if _plausible_doc_number(tok) and tok != exclude:
            return h
    return None


def extract_invoice_number(text: Union[str, Sequence[str]]) -> FieldResult:
    """Find the invoice number by label ("Invoice No", "Bill #" ...), with a weak fallback."""
    lines = ensure_lines(text)
    hit = _pick_doc_number(find_labeled_values(lines, _INVOICE_NO_LABELS, _DOC_TOKEN))
    if hit:
        conf = "high" if hit.priority == 3 and hit.source == "same_line" else "medium"
        return FieldResult(_clean_token(hit.value), conf, f"{hit.label_text.strip()} -> {hit.value}", hit.line_idx)

    # Fallback: a token that looks like INV-2024-001 in the upper part of the document.
    limit = max(10, int(len(lines) * 0.4))
    for i, line in enumerate(lines[:limit]):
        m = _STANDALONE_INVOICE.search(line)
        if m and _plausible_doc_number(_clean_token(m.group(0)), 3):
            return FieldResult(_clean_token(m.group(0)), "low", m.group(0), i,
                               ["unlabelled_invoice_number"])
    return FieldResult()


def extract_po_number(text: Union[str, Sequence[str]], invoice_number: Optional[str] = None) -> FieldResult:
    """Find the purchase-order reference ("PO No", "Purchase Order #", "Buyer's Order No")."""
    lines = ensure_lines(text)
    hit = _pick_doc_number(find_labeled_values(lines, _PO_LABELS, _DOC_TOKEN), exclude=invoice_number)
    if not hit:
        return FieldResult()
    conf = "high" if hit.priority == 3 and hit.source == "same_line" else "medium"
    return FieldResult(_clean_token(hit.value), conf, f"{hit.label_text.strip()} -> {hit.value}", hit.line_idx)


# ==========================================================================
# Dates
# ==========================================================================
_INVOICE_DATE_LABELS = [
    L(r"(?:tax\s*)?[il1]nv[o0]ice\s*date(?:d)?", 3),
    L(r"(?<![A-Za-z])inv\.?\s*(?:date|dt)(?![A-Za-z])", 3),
    L(r"bill(?:ing)?\s*date", 3),
    L(r"date\s*of\s*(?:invoice|issue)", 3),
    L(r"issue(?:d)?\s*date|date\s*issued", 3),
    L(r"(?<![A-Za-z])dated?(?![A-Za-z])", 1),                    # bare "Date" - filtered below
]
_DUE_DATE_LABELS = [
    L(r"(?:payment\s*)?due\s*date", 3),
    L(r"date\s*due", 3),
    L(r"payment\s*due(?:\s*(?:on|by|date))?", 3),
    L(r"due\s*(?:on|by)(?![A-Za-z])", 3),
    L(r"(?:last|final)\s*date\s*(?:of|for)\s*payment", 2),
    L(r"pay(?:able)?\s*(?:by|before)(?![A-Za-z])", 2),
    L(r"(?<![A-Za-z])due(?![A-Za-z])\s*[:\-]", 2),
]
# A bare "Date" label must not be preceded by one of these ("Due Date", "PO Date" ...).
_NOT_INVOICE_DATE_PREFIX = {
    "due", "delivery", "ship", "shipping", "order", "po", "purchase", "payment", "supply",
    "expiry", "expiration", "valid", "validity", "dispatch", "challan", "lr", "manufacturing",
    "mfg", "exp", "birth", "doc", "document", "e-way", "eway", "start", "end", "service", "period",
}
_DATE_VALUE = DATE_RE


def _bare_date_filter(line: str, m: re.Match) -> bool:
    if m.re.pattern.startswith("(?<![A-Za-z])dated?"):
        prev = re.findall(r"[A-Za-z\-]+", line[:m.start()])
        if prev and prev[-1].lower() in _NOT_INVOICE_DATE_PREFIX:
            return False
    return True


def _best_date(hits: Sequence[Hit], flags_out: List[str]) -> Optional[FieldResult]:
    for h in sorted(hits, key=lambda h: (-h.priority, h.source != "same_line", h.line_idx)):
        parsed = parse_date(h.value)
        if not parsed:
            continue
        iso, ambiguous = parsed
        flags: List[str] = []
        if ambiguous:
            flags.append("info:date_ambiguous_assumed_%s" % ("dd/mm" if config.DAY_FIRST else "mm/dd"))
        conf = "high" if h.priority >= 3 and h.source == "same_line" else "medium"
        return FieldResult(iso, conf, f"{h.label_text.strip()} -> {h.value}", h.line_idx, flags)
    return None


def extract_dates(text: Union[str, Sequence[str]]) -> Dict[str, FieldResult]:
    """Return ``{"invoice_date": FieldResult, "due_date": FieldResult}`` (ISO YYYY-MM-DD)."""
    lines = ensure_lines(text)
    inv_hits = find_labeled_values(lines, _INVOICE_DATE_LABELS, _DATE_VALUE, label_filter=_bare_date_filter)
    due_hits = find_labeled_values(lines, _DUE_DATE_LABELS, _DATE_VALUE)

    due = _best_date(due_hits, []) or FieldResult()
    # A date that was claimed as the due date must not also become the invoice date.
    due_positions = {(h.line_idx, h.start) for h in due_hits}
    inv_hits = [h for h in inv_hits if (h.line_idx, h.start) not in due_positions]
    invoice = _best_date(inv_hits, [])

    if invoice is None:
        invoice = _fallback_invoice_date(lines, due_positions)
    return {"invoice_date": invoice or FieldResult(), "due_date": due}


def _fallback_invoice_date(lines: Sequence[str], claimed: set) -> Optional[FieldResult]:
    """Weak heuristic: first unlabelled date in the top of the document."""
    for i, line in enumerate(lines[:35]):
        for m in DATE_RE.finditer(line):
            if (i, m.start()) in claimed:
                continue
            prev = re.findall(r"[A-Za-z\-]+", line[:m.start()])
            if prev and prev[-1].lower() in _NOT_INVOICE_DATE_PREFIX:
                continue
            parsed = parse_date(m.group(0))
            if parsed:
                flags = ["unlabelled_invoice_date"]
                if parsed[1]:
                    flags.append("info:date_ambiguous_assumed_%s" % ("dd/mm" if config.DAY_FIRST else "mm/dd"))
                return FieldResult(parsed[0], "low", m.group(0), i, flags)
    return None


# ==========================================================================
# SUBTOTAL / TAX / TOTAL / CURRENCY
# ==========================================================================
# Subtotal / tax / total / currency extraction.
#
# Strategy
# --------
# 1. Every row is scanned for *amount labels* (Sub Total, Taxable Value, CGST,
#    Total GST, Grand Total, Amount Payable ...).  When several labels overlap
#    ("Total Amount Before Tax" vs "Total Amount" vs "Tax") the LONGEST match wins,
#    which is what keeps subtotal, tax and total apart.
# 2. The amount belonging to a label is the last number between that label and
#    the next label on the same row; for header-row/stacked layouts the
#    column-aligned number on the next row is used (with lower priority).
#    Percentages, dates, quantities and "@ 18" rates are ignored.
# 3. Split taxes (CGST + SGST + IGST + cess) are summed into a tax candidate.
# 4. Because layouts are ambiguous, candidates are kept as *sets* and resolved by
#    searching for the combination where  subtotal + tax ~ total.  Only if no
#    consistent combination exists do we fall back to the strongest individual
#    labels - and the validator will flag the inconsistency.

# --------------------------------------------------------------------------
# Label lexicon: (category, sub-type, strength 1-3, regex)
# --------------------------------------------------------------------------
_TAX_GUARD = r"(?!\s*(?:invoice|inv\b|n[o0]\b|number|id\b|reg|rate|%|in\b|identification|credit|exempt))"
_NOT_TOTAL_SUFFIX = (r"(?!\s*(?:tax|gst|vat|qty|quantity|items?|pcs|units?|discount|cgst|sgst|igst|"
                     r"taxable|cess|weight|hours|savings|in\s*words|nos?\b))")
_EXCL = r"(?:before|excl(?:uding|usive|\.)?|ex\.?|without|pre)"
_INCL = r"(?:incl(?:uding|usive|\.)?|inc\.?|with|after)"

_LABEL_DEFS: List[Tuple[str, Optional[str], int, str]] = [
    # ---- subtotal -----------------------------------------------------------------
    ("subtotal", None, 3, r"\bsub[\s\-]*total\b"),
    ("subtotal", None, 3, r"\b(?:total\s*)?taxable\s*(?:value|amount|amt)\b"),
    ("subtotal", None, 3, rf"\b(?:total|amount|value)\s*\(?\s*{_EXCL}[\s\-]*(?:of\s*)?(?:all\s*)?(?:tax(?:es)?|gst|vat)\)?"),
    ("subtotal", None, 1, r"\bnet\s*(?:amount|value)\b"),
    # ---- total tax ----------------------------------------------------------------
    ("tax", None, 3, r"\btotal\s*(?:tax(?:es)?|gst|vat)(?:\s*amount)?\b"),
    ("tax", None, 3, r"\b(?:tax|gst|vat)\s*(?:amount|total)\b"),
    ("tax", None, 2, rf"\b(?:sales\s*tax|service\s*tax|tax(?:es)?|gst|vat)\b{_TAX_GUARD}"),
    # ---- tax components -----------------------------------------------------------
    ("component", "cgst", 2, r"\bcgst\b"),
    ("component", "sgst", 2, r"\b(?:sgst|utgst|ugst)\b"),
    ("component", "igst", 2, r"\bigst\b"),
    ("component", "cess", 2, r"\bcess\b"),
    # ---- total --------------------------------------------------------------------
    ("total", None, 3, r"\bgrand\s*total\b"),
    ("total", None, 3, r"\b(?:total|net)\s*(?:amount\s*)?(?:payable|due)\b"),
    ("total", None, 3, r"\b(?:amount|balance)\s*(?:payable|due)\b"),
    ("total", None, 3, r"\binvoice\s*(?:total|value|amount)\b"),
    ("total", None, 3, r"\btotal\s*(?:invoice\s*)?(?:value|amount)\b"),
    ("total", None, 3, rf"\b(?:total|amount|value)\s*\(?\s*{_INCL}[\s\-]*(?:of\s*)?(?:all\s*)?(?:tax(?:es)?|gst|vat)\)?"),
    ("total", None, 2, r"\bnet\s*total\b"),
    ("total", None, 1, rf"\btotal\b{_NOT_TOTAL_SUFFIX}"),
]
_COMPILED = [(c, s, st, re.compile(p, re.I)) for c, s, st, p in _LABEL_DEFS]


@dataclass
class _Label:
    start: int
    end: int
    category: str
    sub: Optional[str]
    strength: int


@dataclass
class _Cand:
    category: str
    value: float
    line_idx: int
    strength: int
    source: str
    evidence: str
    sub: Optional[str] = None


@dataclass
class AmountToken:
    value: float
    start: int
    end: int
    has_decimals: bool


# --------------------------------------------------------------------------
# Tokenising numbers
# --------------------------------------------------------------------------
_NUM_TOKEN = re.compile(r"\d[\d,.]*")


def find_amount_tokens(s: str) -> List[AmountToken]:
    """Find numeric tokens that can be monetary amounts (skips %, dates, rates, codes)."""
    out: List[AmountToken] = []
    for m in _NUM_TOKEN.finditer(s):
        raw = m.group().rstrip(",.")
        if not raw:
            continue
        start, end = m.start(), m.start() + len(raw)
        before = s[start - 1] if start > 0 else " "
        after = s[end] if end < len(s) else " "
        tail = s[end:]
        if before.isalpha() or (after.isalpha()):
            continue                                              # "INV123", "5pcs", "27AAAA.."
        if tail.lstrip().startswith("%") or s[:start].rstrip().endswith("@"):
            continue                                              # rates
        if before in "/-" and start >= 2 and s[start - 2].isdigit():
            continue                                              # inside a date / range
        if after in "/-" and tail[:2] != "/-" and end + 1 < len(s) and s[end + 1].isdigit():
            continue
        value = normalize_amount(raw)
        if value is None:
            continue
        if before == "-" or (before == "(" and after == ")"):
            value = -value
        out.append(AmountToken(value, start, end, "." in raw or "," in raw))
    return out


# --------------------------------------------------------------------------
# Label detection per row
# --------------------------------------------------------------------------
def _find_labels(line: str) -> List[_Label]:
    found: List[_Label] = []
    for cat, sub, strength, rx in _COMPILED:
        for m in rx.finditer(line):
            found.append(_Label(m.start(), m.end(), cat, sub, strength))
    # Longest match wins; ties -> higher strength.
    found.sort(key=lambda lb: (-(lb.end - lb.start), -lb.strength, lb.start))
    accepted: List[_Label] = []
    for lb in found:
        if all(lb.end <= a.start or lb.start >= a.end for a in accepted):
            accepted.append(lb)
    return sorted(accepted, key=lambda lb: lb.start)


def _amount_below(lines: Sequence[str], i: int, lab: _Label, next_start: Optional[int]):
    """Column-aligned amount on the following rows (header-row / stacked layouts)."""
    win_start = max(0, lab.start - 8)
    win_end = next_start if next_start else lab.end + 30
    seen = 0
    j = i + 1
    while j < len(lines) and seen < 2:
        below = lines[j]
        if not below.strip():
            break
        seen += 1
        for tok in find_amount_tokens(below):
            if win_start <= tok.start < win_end and not re.search(r"[A-Za-z]", below[win_start:tok.start]):
                return j, tok
        j += 1
    return None


def _collect_candidates(lines: Sequence[str]) -> List[_Cand]:
    cands: List[_Cand] = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        labels = _find_labels(line)
        if not labels:
            continue
        distinct = {lb.category for lb in labels}
        for k, lab in enumerate(labels):
            region_end = labels[k + 1].start if k + 1 < len(labels) else len(line)
            tokens = find_amount_tokens(line[lab.end:region_end])
            if tokens:
                tok = tokens[-1]
                cands.append(_Cand(lab.category, tok.value, i, lab.strength, "same_line",
                                   line.strip(), lab.sub))
                continue
            # Value not on this row: allow column-aligned lookup only for header rows or
            # rows that contain nothing but the label (avoids grabbing table body cells).
            rest = line[:lab.start] + line[lab.end:]
            label_only = not re.search(r"[A-Za-z0-9]", rest)
            if lab.category != "component" and (len(distinct) >= 2 or label_only):
                below = _amount_below(lines, i, lab, labels[k + 1].start if k + 1 < len(labels) else None)
                if below:
                    j, tok = below
                    cands.append(_Cand(lab.category, tok.value, j, max(1, lab.strength - 1), "below",
                                       f"{line.strip()} / {lines[j].strip()}", lab.sub))
    return cands


# --------------------------------------------------------------------------
# Resolving candidates
# --------------------------------------------------------------------------
def amount_tolerance(total: float) -> float:
    return max(config.AMOUNT_TOL_ABS, config.AMOUNT_TOL_REL * abs(total))


def _top(cands: Sequence[_Cand], n: int = 6) -> List[_Cand]:
    best: Dict[float, _Cand] = {}
    for c in cands:
        key = round(c.value, 2)
        if key not in best or (c.strength, c.line_idx) > (best[key].strength, best[key].line_idx):
            best[key] = c
    return sorted(best.values(), key=lambda c: (-c.strength, -c.line_idx))[:n]


def _tax_candidates(cands: Sequence[_Cand]) -> List[_Cand]:
    """Labelled total-tax values plus sums of split taxes (CGST+SGST+IGST+cess)."""
    out = [c for c in cands if c.category == "tax"]
    comps = [c for c in cands if c.category == "component" and c.value >= 0]
    by_sub: Dict[str, List[_Cand]] = {}
    for c in comps:
        by_sub.setdefault(c.sub or "", []).append(c)
    main = [s for s in by_sub if s in ("cgst", "sgst", "igst")]
    if main:
        partial = ("igst" not in main) and not ({"cgst", "sgst"} <= set(main))
        for pick in ("last", "first"):
            parts = [(v[-1] if pick == "last" else v[0]) for v in by_sub.values()]
            total = round(sum(p.value for p in parts), 2)
            out.append(_Cand("tax", total, max(p.line_idx for p in parts), 1 if partial else 2,
                             "components", " + ".join(f"{p.sub.upper()} {p.value:,.2f}" for p in parts)))
    return out


def _resolve(cands: Sequence[_Cand]) -> Dict[str, Optional[_Cand]]:
    totals = _top([c for c in cands if c.category == "total" and c.value > 0])
    subs = _top([c for c in cands if c.category == "subtotal" and c.value >= 0])
    taxes = _top([c for c in _tax_candidates(cands) if c.value >= 0])

    best_combo, best_score = None, -1.0
    for t in totals:
        for s in subs:
            for x in taxes:
                if abs(s.value + x.value - t.value) <= amount_tolerance(t.value):
                    score = t.strength + s.strength + x.strength + 0.001 * t.line_idx
                    if score > best_score:
                        best_combo, best_score = (s, x, t), score
    if best_combo:
        s, x, t = best_combo
        return {"subtotal": s, "tax": x, "total": t, "_consistent": True}
    return {
        "subtotal": subs[0] if subs else None,
        "tax": taxes[0] if taxes else None,
        "total": totals[0] if totals else None,
        "_consistent": False,
        "_n_totals": len({round(c.value, 2) for c in totals if c.strength >= 3}),
    }


# --------------------------------------------------------------------------
# Currency
# --------------------------------------------------------------------------
_CURRENCY_PATTERNS: Dict[str, List[Tuple[int, str]]] = {
    "INR": [(1, r"₹"), (2, r"\bRs\b\.?"), (3, r"\bINR\b"), (1, r"\bRupees?\b")],
    "USD": [(1, r"(?<![A-Z])\$"), (3, r"\bUSD\b"), (3, r"\bUS\$")],
    "EUR": [(1, r"€"), (3, r"\bEUR\b")],
    "GBP": [(1, r"£"), (3, r"\bGBP\b")],
    "AED": [(3, r"\bAED\b"), (2, r"\bDhs?\b")],
    "SGD": [(3, r"\bSGD\b"), (3, r"\bS\$")],
    "AUD": [(3, r"\bAUD\b"), (3, r"\bA\$")],
    "CAD": [(3, r"\bCAD\b"), (3, r"\bC\$")],
    "JPY": [(1, r"¥"), (3, r"\bJPY\b")],
    "CNY": [(3, r"\bCNY\b"), (3, r"\bRMB\b")],
    "CHF": [(3, r"\bCHF\b")],
    "ZAR": [(3, r"\bZAR\b")],
}


def detect_currency(lines: Sequence[str], gstin_present: bool = False) -> FieldResult:
    """ISO currency code from symbols/codes; falls back to INR when a valid GSTIN exists."""
    text = "\n".join(lines)
    scores: Dict[str, int] = {}
    for code, pats in _CURRENCY_PATTERNS.items():
        for weight, pat in pats:
            flags = re.I if ("Rs" in pat or "Rupee" in pat or "Dh" in pat) else 0
            n = len(re.findall(pat, text, flags=flags))
            if n:
                scores[code] = scores.get(code, 0) + weight * min(n, 5)
    if gstin_present:
        scores["INR"] = scores.get("INR", 0) + 2
    if not scores:
        return FieldResult()
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return FieldResult()                       # genuinely ambiguous -> null
    code, score = ranked[0]
    explicit = score - (2 if gstin_present and code == "INR" else 0)
    if explicit <= 0:
        return FieldResult("INR", "low", "inferred from GSTIN", None, ["info:currency_inferred_from_gstin"])
    flags = ["info:currency_from_ambiguous_symbol"] if code == "USD" and explicit <= 5 and "USD" not in text else []
    return FieldResult(code, "high" if explicit >= 3 else "medium", f"score={score}", None, flags)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def extract_amounts(
    text: Union[str, Sequence[str]], gstin_present: bool = False
) -> Dict[str, FieldResult]:
    """Return FieldResults for ``subtotal``, ``tax``, ``total`` and ``currency``."""
    lines = ensure_lines(text)
    cands = _collect_candidates(lines)
    resolved = _resolve(cands)
    out: Dict[str, FieldResult] = {}
    consistent = resolved["_consistent"]
    for name in ("subtotal", "tax", "total"):
        c = resolved.get(name)
        if c is None:
            out[name] = FieldResult()
            continue
        conf = "high" if consistent else ("medium" if c.strength >= 3 else "low")
        out[name] = FieldResult(round(c.value, 2), conf, c.evidence, c.line_idx)
    if not consistent and resolved.get("_n_totals", 0) > 1:
        out["total"].flags.append("multiple_total_candidates")
    out["currency"] = detect_currency(lines, gstin_present)
    return out


# ==========================================================================
# VENDOR NAME, GSTIN, PAN, EMAIL, PHONE
# ==========================================================================
# Vendor name, GSTIN, PAN, e-mail and phone extraction.
#
# An invoice contains details of *two* parties (seller and buyer), so for every
# identifier all candidates are collected and scored by:
#
#   * context     - nearest "Supplier/From/Sold by" (+) or "Bill To/Buyer/Consignee" (-)
#                   cue to the left / above, resolved by horizontal position so that
#                   side-by-side columns work,
#   * position    - the top third of the document is more likely the seller,
#   * validation  - GSTIN checksum, PAN format, e-mail syntax, phone length,
#   * labels      - an explicit "GSTIN:", "Email:", "Tel:" label.
#
# A value that only appears in buyer context is NOT returned (null is better than
# the customer's GSTIN).

# ==========================================================================
# GSTIN
# ==========================================================================
_GSTIN_TOKEN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9]{15}(?![A-Za-z0-9])")
_GSTIN_LABEL = re.compile(
    r"(?i)\b(?:gstin|gst\s*(?:no|number|reg\w*|id|in|uin)|gst)\b\.?[\s.:#\-]*(?P<chunk>[A-Za-z0-9][A-Za-z0-9 \-]{13,30})"
)


def _gstin_candidates(lines: Sequence[str]) -> List[dict]:
    cands: Dict[str, dict] = {}

    def add(raw: str, i: int, col: int, labelled: bool):
        fixed = repair_gstin(raw)
        if not fixed:
            return
        fmt_ok, chk_ok = validate_gstin(fixed)
        if not fmt_ok:
            return
        entry = {"value": fixed, "line": i, "col": col, "checksum": chk_ok,
                 "labelled": labelled, "repaired": fixed != raw.upper().replace(" ", "")}
        old = cands.get(fixed)
        if old is None or (labelled and not old["labelled"]):
            cands[fixed] = entry

    for i, line in enumerate(lines):
        has_label = bool(re.search(r"(?i)\bgst", line))
        for m in _GSTIN_TOKEN.finditer(line):
            add(m.group(0), i, m.start(), has_label)
        for m in _GSTIN_LABEL.finditer(line):          # handles "29 AABCU 9603 R1ZX"
            squeezed = re.sub(r"[^A-Za-z0-9]", "", m.group("chunk"))[:15]
            add(squeezed, i, m.start("chunk"), True)
    return list(cands.values())


def _extract_gstin(lines: Sequence[str]) -> FieldResult:
    cands = _gstin_candidates(lines)
    if not cands:
        return FieldResult()
    scored = []
    for c in cands:
        ctx = party_context(lines, c["line"], c["col"])
        score = context_score(lines, c["line"], c["col"]) + (2 if c["checksum"] else 0) + (1 if c["labelled"] else 0)
        scored.append((score, -c["line"], c, ctx))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    usable = [t for t in scored if t[3] != "buyer"]
    if not usable:
        return FieldResult(None, "none", "", None, ["info:only_buyer_gstin_found"])
    score, _, c, ctx = usable[0]
    flags: List[str] = []
    if not c["checksum"]:
        flags.append("gstin_checksum_invalid")
        conf = "low"
    else:
        conf = "high" if (ctx == "seller" or c["labelled"]) else "medium"
    if c["repaired"]:
        flags.append("info:gstin_ocr_repaired")
    return FieldResult(c["value"], conf, lines[c["line"]].strip(), c["line"], flags)


# ==========================================================================
# PAN
# ==========================================================================
_PAN_TOKEN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9]{10}(?![A-Za-z0-9])")
_PAN_LABEL = re.compile(r"(?i)\bpan\b(?:\s*(?:no|number|card))?\.?[\s.:#\-]*(?P<chunk>[A-Za-z0-9][A-Za-z0-9 \-]{9,18})")


def _extract_pan(lines: Sequence[str], gstin: Optional[str], gstin_checksum_ok: bool) -> FieldResult:
    cands: Dict[str, dict] = {}

    def add(raw: str, i: int, col: int, labelled: bool):
        exact = bool(re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", raw))
        pan = raw.upper() if exact else (repair_pan(raw) if labelled else None)
        if not pan or not validate_pan(pan):
            return
        old = cands.get(pan)
        if old is None or (labelled and not old["labelled"]):
            cands[pan] = {"value": pan, "line": i, "col": col, "labelled": labelled}

    for i, line in enumerate(lines):
        has_label = bool(re.search(r"(?i)\bpan\b", line))
        for m in _PAN_TOKEN.finditer(line):
            add(m.group(0), i, m.start(), has_label)
        for m in _PAN_LABEL.finditer(line):
            add(re.sub(r"[^A-Za-z0-9]", "", m.group("chunk"))[:10], i, m.start("chunk"), True)

    if cands:
        scored = []
        for c in cands.values():
            ctx = party_context(lines, c["line"], c["col"])
            score = context_score(lines, c["line"], c["col"]) + (1 if c["labelled"] else 0)
            if gstin and c["value"] == gstin[2:12]:
                score += 5                                   # PAN embedded in the vendor's GSTIN
            scored.append((score, -c["line"], c, ctx))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        usable = [t for t in scored if t[3] != "buyer"]
        if usable:
            _, _, c, ctx = usable[0]
            flags: List[str] = []
            conf = "high" if (c["labelled"] or ctx == "seller") else "medium"
            if gstin and c["value"] != gstin[2:12]:
                flags.append("pan_gstin_mismatch")
                conf = "low"
            return FieldResult(c["value"], conf, lines[c["line"]].strip(), c["line"], flags)

    if config.DERIVE_PAN_FROM_GSTIN and gstin and gstin_checksum_ok:
        return FieldResult(gstin[2:12], "medium", "derived from GSTIN", None, ["info:pan_derived_from_gstin"])
    return FieldResult()


# ==========================================================================
# E-mail
# ==========================================================================
_EMAIL_LABEL = re.compile(r"(?i)e-?mail|mail\s*id|mail")


def _extract_email(lines: Sequence[str]) -> FieldResult:
    scored = []
    for i, raw in enumerate(lines):
        line = re.sub(r"(@[A-Za-z0-9\-]+),([A-Za-z]{2,})", r"\1.\2", raw)       # "gmail,com" -> "gmail.com"
        for m in EMAIL_RE.finditer(line):
            email = normalize_email(m.group(0))
            if not email:
                continue
            ctx = party_context(lines, i, m.start())
            labelled = bool(_EMAIL_LABEL.search(line[max(0, m.start() - 14):m.start()]))
            score = context_score(lines, i, m.start()) + (1 if labelled else 0)
            scored.append((score, -i, email, i, ctx, labelled))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    for score, _, email, i, ctx, labelled in scored:
        if ctx == "buyer":
            continue
        return FieldResult(email, "high" if (labelled or ctx == "seller") else "medium", lines[i].strip(), i)
    return FieldResult()


# ==========================================================================
# Phone
# ==========================================================================
_PHONE_LABEL = re.compile(
    r"(?i)(?<![A-Za-z])(?:tel(?:ephone)?|ph(?:one)?|mob(?:ile)?|cell|contact|call|whats\s*app|helpline|customer\s*care)"
    r"(?![A-Za-z])\.?\s*(?:no\.?|number|#)?"
)
_PHONE_STOP = re.compile(r"(?i)\b(?:e-?mail|gstin|gst|pan|web|website|fax|cin|www|a/c|account|ifsc|invoice|date|dated)\b")
_PHONE_CHUNK = re.compile(r"\+?\(?\d[\d\s\-().]{6,22}\d")
_PHONE_INTL = re.compile(r"(?<![\w+])\+\d{1,3}[\s\-]?\(?\d[\d\s\-().]{7,16}\d")
_PHONE_SPLIT = re.compile(r"[,/;|]|\bor\b|\band\b", re.I)


def _extract_phone(lines: Sequence[str]) -> FieldResult:
    scored = []
    for i, line in enumerate(lines):
        seen_cols = set()
        for lm in _PHONE_LABEL.finditer(line):
            if re.search(r"(?i)fax", line[max(0, lm.start() - 6):lm.end() + 6]):
                continue
            region = line[lm.end():]
            stop = _PHONE_STOP.search(region)
            if stop:
                region = region[:stop.start()]
            offset = lm.end()
            for piece in _PHONE_SPLIT.split(region):
                cm = _PHONE_CHUNK.search(piece)
                if cm:
                    phone = normalize_phone(cm.group(0))
                    col = offset + region.find(piece) + cm.start()
                    if phone and col not in seen_cols:
                        seen_cols.add(col)
                        ctx = party_context(lines, i, lm.start())
                        score = context_score(lines, i, lm.start()) + 1
                        scored.append((score, -i, phone, i, ctx, True))
                        break
        for m in _PHONE_INTL.finditer(line):               # unlabelled but explicit +CC format
            if m.start() in seen_cols or re.search(r"(?i)fax", line[max(0, m.start() - 8):m.start()]):
                continue
            phone = normalize_phone(m.group(0))
            if phone:
                ctx = party_context(lines, i, m.start())
                scored.append((context_score(lines, i, m.start()), -i, phone, i, ctx, False))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    for score, _, phone, i, ctx, labelled in scored:
        if ctx == "buyer":
            continue
        conf = "high" if labelled and ctx != "buyer" else "medium"
        return FieldResult(phone, conf, lines[i].strip(), i)
    return FieldResult()


# ==========================================================================
# Vendor name
# ==========================================================================
_COMPANY_SUFFIX = re.compile(
    r"(?i)(?<![A-Za-z])(?:pvt\.?|private|ltd\.?|limited|llp|inc\.?|incorporated|llc|corp\.?|corporation|co\.|company|"
    r"enterprises?|traders?|trading|industries|solutions?|technolog(?:y|ies)|services?|associates|consultants?|"
    r"consulting|logistics|systems|software|labs?|studios?|agency|group|holdings|ventures|exports?|imports?|"
    r"international|infotech|engineering|manufacturers?|suppliers?|distributors?|stores?|mart|gmbh|pty|plc|pte|"
    r"bros\.?|brothers|sons)(?![A-Za-z])"
)
_HARD_REJECT = re.compile(
    r"(?i)\b(?:tax\s*invoice|invoice|bill\s*of\s*supply|pro\s*forma|proforma|credit\s*note|debit\s*note|bill\s*to|"
    r"ship\s*to|sold\s*to|gstin|gst\s*no|pan\s*no|e-?mail|phone|tel|mobile|www|http|date|page\s*\d|original\s*for|"
    r"duplicate\s*for|triplicate|receipt|quotation|estimate|purchase\s*order|statement)\b"
)
_SOFT_REJECT = re.compile(
    r"(?i)\b(?:total|subtotal|amount|bank|description|qty|quantity|hsn|customer|buyer|terms|signature|"
    r"authori[sz]ed|particulars|rate|item|cin|ifsc|a/c|account)\b"
)
_ADDRESS = re.compile(
    r"(?i)\b(?:road|rd\.?|street|st\.|lane|nagar|floor|building|bldg|plot|sector|block|near|opp\.?|pin(?:code)?|"
    r"district|dist\.?|state|india|avenue|ave\.?|tower|complex|colony|phase|cross|layout|marg|chowk|village|"
    r"taluk|city|suite|po\s*box)\b|\b\d{6}\b|^\s*\d+[,/\- ]"
)
_CONTACT_CUE = re.compile(r"(?i)\b(?:gstin|gst|pan|cin|tel|phone|mob|e-?mail|www)\b|@|\b\d{6}\b")
_PAREN_NOISE = re.compile(r"(?i)\(\s*(?:original|duplicate|triplicate|office\s*copy)[^)]*\)")

_VENDOR_LABELS = [
    L(r"(?<![A-Za-z])(?:vendor|supplier|seller|sold\s*by|bill(?:ed)?\s*by|issued\s*by|payee|company)\s*(?:name)?\s*[:\-]", 3),
    L(r"(?<![A-Za-z])name\s*of\s*(?:the\s*)?(?:supplier|vendor|seller|company|firm)\s*[:\-]?", 3),
    L(r"(?<![A-Za-z])from\s*:", 2),
]
_VENDOR_VALUE = re.compile(r"[A-Za-z0-9&][^\n]*?(?=\s{2,}|$)")


def _clean_name(seg: str) -> str:
    seg = _PAREN_NOISE.sub("", seg)
    seg = re.sub(r"[^\w&.,'()\-/ ]", " ", seg)
    seg = re.sub(r"\s+", " ", seg).strip(" ,-:|/")
    return seg


def _alpha_ratio(s: str) -> float:
    chars = [c for c in s if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0


def _eligible_name(seg: str) -> bool:
    if not (3 <= len(seg) <= 80) or sum(c.isalpha() for c in seg) < 3:
        return False
    if _alpha_ratio(seg) < 0.6 or _HARD_REJECT.search(seg) or "@" in seg:
        return False
    if _SOFT_REJECT.search(seg) and not _COMPANY_SUFFIX.search(seg):
        return False
    return True


def _score_name(seg: str, rank: int, following: Sequence[str]) -> int:
    score = 0
    if _COMPANY_SUFFIX.search(seg):
        score += 4
    score += 2 if rank < 3 else (1 if rank < 8 else 0)
    letters = [c for c in seg if c.isalpha()]
    if letters and (sum(c.isupper() for c in letters) / len(letters) > 0.8 or seg.istitle()):
        score += 1
    if _ADDRESS.search(seg):
        score -= 2
    digits = sum(c.isdigit() for c in seg)
    if digits / max(1, len(seg.replace(" ", ""))) > 0.2:
        score -= 3
    if re.search(r"(?i)\.com\b|www\.", seg) or seg.endswith(":"):
        score -= 3
    if any(_ADDRESS.search(l) or _CONTACT_CUE.search(l) for l in following[:3]):
        score += 1                                           # name block followed by address/contact
    return score


def _extract_vendor_name(lines: Sequence[str]) -> FieldResult:
    # 1) explicit label ("Supplier: ...", "Sold By: ...")
    hits = find_labeled_values(lines, _VENDOR_LABELS, _VENDOR_VALUE)
    for h in sorted(hits, key=lambda h: (-h.priority, h.source != "same_line", h.line_idx)):
        name = _clean_name(h.value)
        if _eligible_name(name):
            return FieldResult(name, "high" if h.source == "same_line" else "medium",
                               f"{h.label_text.strip()} -> {h.value}", h.line_idx)

    # 2) heuristic: best-looking company line in the header area
    candidates: List[Tuple[int, int, str]] = []        # (score, -line, name)
    rank = 0
    non_blank = [(i, l) for i, l in enumerate(lines) if l.strip()]
    for pos, (i, line) in enumerate(non_blank[:config.HEADER_LINES_FOR_VENDOR]):
        following = [l for _, l in non_blank[pos + 1:pos + 4]]
        any_eligible = False
        for sm in re.finditer(r"\S+(?: \S+)*", line):          # column segments (2+ spaces separate)
            name = _clean_name(sm.group(0))
            if not _eligible_name(name):
                continue
            if party_context(lines, i, sm.start()) == "buyer":     # e.g. the "Bill To" company
                continue
            any_eligible = True
            candidates.append((_score_name(name, rank, following), -i, name))
        if any_eligible:
            rank += 1
    if not candidates:
        return FieldResult()
    candidates.sort(reverse=True)
    score, neg_i, name = candidates[0]
    if score < 3:
        return FieldResult()
    conf = "medium" if score >= 6 else "low"
    return FieldResult(name, conf, "header heuristic", -neg_i, ["vendor_name_inferred"] if conf == "low" else [])


# ==========================================================================
# Public API
# ==========================================================================
def extract_vendor_details(text: Union[str, Sequence[str]]) -> Dict[str, FieldResult]:
    """Return FieldResults for vendor_name, gstin, pan, email and phone."""
    lines = ensure_lines(text)
    gstin = _extract_gstin(lines)
    gstin_ok = bool(gstin.value) and validate_gstin(gstin.value)[1]
    pan = _extract_pan(lines, gstin.value, gstin_ok)
    return {
        "vendor_name": _extract_vendor_name(lines),
        "gstin": gstin,
        "pan": pan,
        "email": _extract_email(lines),
        "phone": _extract_phone(lines),
    }


# ==========================================================================
# VALIDATION AND STATUS
# ==========================================================================
# Stage 8 - validation and extraction status.
#
# ``validate_invoice`` never changes extracted values; it only reports on them.

@dataclass
class ValidationReport:
    missing_required_fields: List[str]
    amounts_consistent: Optional[bool]
    extraction_status: str                       # success | needs_review | failed
    warnings: List[str] = field(default_factory=list)   # affect the status
    notes: List[str] = field(default_factory=list)      # informational only


def validate_invoice(
    fields: Mapping[str, Any],
    *,
    confidences: Optional[Mapping[str, str]] = None,
    flags: Optional[Mapping[str, List[str]]] = None,
    ocr_mean_conf: Optional[float] = None,
    text_length: int = 0,
) -> ValidationReport:
    """Check completeness and internal consistency of the extracted fields.

    Checks performed
      * required fields present (``config.REQUIRED_FIELDS``)
      * ``total ~ subtotal + tax`` (tolerance: max(1.00, 0.5 % of total))
      * negative / zero amounts, tax larger than the total, implausible tax ratio
      * due date earlier than invoice date
      * field-level flags from the extractors (bad GSTIN checksum, PAN/GSTIN mismatch ...)
      * low-confidence required fields and low OCR confidence

    Status
      * ``failed``       - no text, or fewer than two required fields found
      * ``needs_review`` - anything missing, inconsistent or suspicious
      * ``success``      - everything required is present, consistent and not flagged
    """
    confidences = confidences or {}
    flags = flags or {}
    warnings: List[str] = []
    notes: List[str] = []

    missing = [f for f in config.REQUIRED_FIELDS if fields.get(f) is None]

    # ---- amounts ---------------------------------------------------------------------
    subtotal, tax, total = fields.get("subtotal"), fields.get("tax"), fields.get("total")
    consistent: Optional[bool] = None
    if subtotal is not None and tax is not None and total is not None:
        expected = round(subtotal + tax, 2)
        consistent = abs(expected - total) <= amount_tolerance(total)
        if not consistent:
            warnings.append(
                f"amounts_inconsistent: subtotal {subtotal:,.2f} + tax {tax:,.2f} = {expected:,.2f} "
                f"but total is {total:,.2f}"
            )
    elif total is not None:
        notes.append("amount_consistency_not_checked: subtotal and/or tax not found")

    for name in ("subtotal", "tax", "total"):
        v = fields.get(name)
        if v is not None and v < 0:
            warnings.append(f"negative_amount:{name}")
    if total is not None and total == 0:
        warnings.append("zero_total")
    if total is not None and subtotal is not None and subtotal > total + amount_tolerance(total):
        warnings.append("subtotal_exceeds_total")
    if total is not None and tax is not None and tax > total:
        warnings.append("tax_exceeds_total")
    if subtotal and tax and subtotal > 0 and tax / subtotal > config.MAX_PLAUSIBLE_TAX_RATIO:
        warnings.append(f"implausible_tax_ratio:{tax / subtotal:.0%}")

    # ---- dates -----------------------------------------------------------------------
    inv, due = fields.get("invoice_date"), fields.get("due_date")
    if inv and due and due < inv:                       # ISO strings compare chronologically
        warnings.append("due_date_before_invoice_date")

    # ---- extractor flags / confidence ------------------------------------------------
    for fname, fl in flags.items():
        for f in fl:
            (notes if f.startswith("info:") else warnings).append(f"{fname}:{f}")
    for fname in config.REQUIRED_FIELDS:
        if fields.get(fname) is not None and confidences.get(fname) == "low":
            tag = f"low_confidence:{fname}"
            if not any(w.startswith(f"{fname}:") for w in warnings):
                warnings.append(tag)

    low_ocr = ocr_mean_conf is not None and ocr_mean_conf < config.LOW_CONF_PAGE
    if low_ocr:
        warnings.append(f"low_ocr_confidence:{ocr_mean_conf:.0f}")

    # ---- status ----------------------------------------------------------------------
    found_required = len(config.REQUIRED_FIELDS) - len(missing)
    if text_length == 0 or found_required < 2:
        status = "failed"
    elif missing or warnings:
        status = "needs_review"
    else:
        status = "success"
    return ValidationReport(missing, consistent, status, warnings, notes)


# ==========================================================================
# PIPELINE ORCHESTRATION
# ==========================================================================
# Orchestration: file -> pages -> preprocess -> OCR -> extraction -> validation -> JSON.

logger = logging.getLogger(__name__)
PathLike = Union[str, "os.PathLike[str]"]


def _empty_result(status: str = "needs_review") -> Dict[str, Any]:
    result: Dict[str, Any] = {name: None for name in config.OUTPUT_FIELDS}
    result["missing_required_fields"] = []
    result["amounts_consistent"] = None
    result["extraction_status"] = status
    return result


def extract_invoice_fields(
    text: Union[str, List[str]],
    *,
    ocr_mean_conf: Optional[float] = None,
    page_count: int = 1,
) -> InvoiceExtraction:
    """Run extraction + validation on already-OCR'd text (also handy for unit tests)."""
    lines = ensure_lines(text)
    text_str = "\n".join(lines)

    vendor = extract_vendor_details(lines)
    gstin = vendor["gstin"].value
    gstin_ok = bool(gstin) and validate_gstin(gstin)[1]
    invoice_no = extract_invoice_number(lines)
    po = extract_po_number(lines, invoice_number=invoice_no.value)
    dates = extract_dates(lines)
    amounts = extract_amounts(lines, gstin_present=bool(gstin_ok))

    results: Dict[str, FieldResult] = {
        "invoice_number": invoice_no, "invoice_date": dates["invoice_date"],
        "due_date": dates["due_date"], "po_number": po,
        "subtotal": amounts["subtotal"], "tax": amounts["tax"], "total": amounts["total"],
        "gstin": vendor["gstin"], "pan": vendor["pan"], "email": vendor["email"],
        "phone": vendor["phone"], "vendor_name": vendor["vendor_name"],
        "currency": amounts["currency"],
    }
    values = {k: r.value for k, r in results.items()}
    report = validate_invoice(
        values,
        confidences={k: r.confidence for k, r in results.items()},
        flags={k: r.flags for k, r in results.items() if r.flags},
        ocr_mean_conf=ocr_mean_conf,
        text_length=len(text_str.strip()),
    )

    output = _empty_result()
    for name in config.OUTPUT_FIELDS:
        output[name] = values[name]
    output["missing_required_fields"] = report.missing_required_fields
    output["amounts_consistent"] = report.amounts_consistent
    output["extraction_status"] = report.extraction_status

    return InvoiceExtraction(
        result=output,
        warnings=report.warnings,
        notes=report.notes,
        field_details={k: r.to_dict() for k, r in results.items()},
        ocr_mean_confidence=ocr_mean_conf,
        page_count=page_count,
        text=text_str,
    )


def process_invoice_detailed(
    file_path: PathLike,
    *,
    lang: str = config.OCR_LANG,
    dpi: int = config.PDF_DPI,
    max_pages: int = config.MAX_PDF_PAGES,
    poppler_path: Optional[str] = None,
    debug_dir: Optional[PathLike] = None,
    raise_errors: bool = False,
) -> InvoiceExtraction:
    """Full pipeline returning the result plus warnings, per-field evidence and OCR text.

    Errors (unsupported/corrupted file, Tesseract missing ...) produce a
    ``failed`` result with the message in ``.error`` unless ``raise_errors=True``.
    """
    try:
        images = load_document(file_path, dpi=dpi, max_pages=max_pages, poppler_path=poppler_path)

        if debug_dir:
            Path(debug_dir).mkdir(parents=True, exist_ok=True)

        page_texts: List[str] = []
        total_conf, total_words = 0.0, 0
        page_errors: List[str] = []
        for idx, image in enumerate(images):
            try:
                prepared = preprocess_image(image)
                if debug_dir:
                    cv2.imwrite(str(Path(debug_dir) / f"page_{idx + 1}_preprocessed.png"), prepared)
                page = perform_ocr(prepared, lang=lang, page_index=idx)
            except OCRError:
                raise                                   # engine problem: not page specific
            except (ValueError, cv2.error) as exc:
                logger.warning("Page %d skipped: %s", idx + 1, exc)
                page_errors.append(f"page_{idx + 1}_skipped: {exc}")
                continue
            page_texts.append(page.text)
            total_conf += sum(w.conf for w in page.words)
            total_words += len(page.words)
            if debug_dir:
                (Path(debug_dir) / f"page_{idx + 1}_ocr.txt").write_text(page.text, encoding="utf-8")

        if not page_texts:
            raise InvoiceError("No page could be processed: " + "; ".join(page_errors))

        mean_conf = (total_conf / total_words) if total_words else 0.0
        text = "\n\n".join(t for t in page_texts if t.strip())
        extraction = extract_invoice_fields(text, ocr_mean_conf=mean_conf, page_count=len(images))
        extraction.warnings.extend(page_errors)
        if page_errors and extraction.result["extraction_status"] == "success":
            extraction.result["extraction_status"] = "needs_review"
        return extraction

    except Exception as exc:
        if raise_errors:
            raise
        known = isinstance(exc, InvoiceError)
        if not known:
            logger.exception("Unexpected error while processing %s", file_path)
        result = _empty_result("failed")
        result["missing_required_fields"] = list(config.REQUIRED_FIELDS)
        return InvoiceExtraction(result=result, error=f"{type(exc).__name__}: {exc}")


def process_invoice(file_path: PathLike, **kwargs: Any) -> Dict[str, Any]:
    """Process one invoice file and return the JSON-serialisable result dict.

    Keyword arguments are forwarded to :func:`process_invoice_detailed`.
    """
    return process_invoice_detailed(file_path, **kwargs).result


def to_json(result: Dict[str, Any], indent: int = 2) -> str:
    return json.dumps(result, indent=indent, ensure_ascii=False)


# ==========================================================================
# COMMAND LINE INTERFACE
# ==========================================================================
# Command line interface:  python -m invoice_ai.cli invoice.pdf [--details]

def _collect(paths: List[str]) -> List[Path]:
    files: List[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in config.SUPPORTED_EXTENSIONS))
        else:
            files.append(p)
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Extract structured data from invoice PDFs/images")
    ap.add_argument("paths", nargs="+", help="invoice file(s) or folder(s)")
    ap.add_argument("--details", action="store_true", help="include warnings, evidence and OCR text")
    ap.add_argument("--debug-dir", help="save preprocessed pages and OCR text here")
    ap.add_argument("--lang", default=config.OCR_LANG, help="Tesseract language (default: eng)")
    ap.add_argument("--out", help="write JSON to this file instead of stdout")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    files = _collect(args.paths)
    outputs = []
    for f in files:
        ext = process_invoice_detailed(f, lang=args.lang, debug_dir=args.debug_dir)
        if args.details:
            payload = {"result": ext.result, "warnings": ext.warnings, "notes": ext.notes,
                       "error": ext.error, "ocr_mean_confidence": ext.ocr_mean_confidence,
                       "pages": ext.page_count, "field_details": ext.field_details, "ocr_text": ext.text}
        else:
            payload = ext.result
        outputs.append(payload if len(files) == 1 else {"file": f.name, **({"result": payload} if not args.details else payload)})

    data = outputs[0] if len(outputs) == 1 else outputs
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
