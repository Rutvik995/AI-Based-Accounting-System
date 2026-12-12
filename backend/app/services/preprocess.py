from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from pdf2image import convert_from_path
from pdf2image.exceptions import PDFInfoNotInstalledError
from PIL import Image, ImageOps

from app.core.config import settings

logger = logging.getLogger(__name__)

MAX_PAGES_PER_LLM_REQUEST = 3
DEFAULT_JPEG_QUALITY = 85


class PreprocessingError(ValueError):
    """Raised when an uploaded image or PDF cannot be preprocessed."""


@dataclass(frozen=True)
class PreprocessResult:
    """Outputs of preprocessing a document into normalized JPEG page images."""

    page_paths: list[Path]
    ocr_page_paths: list[Path] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.page_paths)


def batch_pages_for_llm(
    page_paths: Sequence[Path],
    max_pages_per_request: int = MAX_PAGES_PER_LLM_REQUEST,
) -> list[list[Path]]:
    """Group pages for LLM extraction.

    Documents up to ``max_pages_per_request`` (default 3) are sent together in
    one batch; longer documents are processed page by page.
    """
    if max_pages_per_request <= 0:
        raise ValueError("max_pages_per_request must be positive")
    pages = list(page_paths)
    if not pages:
        return []
    if len(pages) <= max_pages_per_request:
        return [pages]
    return [[page] for page in pages]


def fix_exif_orientation(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation tags and normalize the image to RGB."""
    transposed = ImageOps.exif_transpose(image)
    if transposed.mode in ("RGBA", "LA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    if transposed.mode != "RGB":
        return transposed.convert("RGB")
    return transposed


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate skew angle in degrees within [-45, 45] from foreground text."""
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is None or len(coords) < 50:
        return 0.0

    _, (width, height), angle = cv2.minAreaRect(coords)
    if width == 0 or height == 0:
        return 0.0

    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0
    return float(angle)


def deskew_image(
    image: Image.Image,
    *,
    min_angle_deg: float = 0.5,
    max_angle_deg: float = 15.0,
) -> Image.Image:
    """Correct small rotational skew on scanned/photographed document pages."""
    rgb = np.array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    angle = _estimate_skew_angle(gray)

    if abs(angle) < min_angle_deg or abs(angle) > max_angle_deg:
        return image

    height, width = rgb.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        rgb,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return Image.fromarray(rotated, mode="RGB")


def resize_longest_side(image: Image.Image, max_side: int) -> Image.Image:
    """Downscale image proportionally so max(width, height) <= max_side."""
    if max_side <= 0:
        raise ValueError("max_side must be positive")
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def make_high_contrast(image: Image.Image) -> Image.Image:
    """Produce a high-contrast RGB image suitable for OCR cross-checking."""
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    # Mild sharpening to crisp faint text edges
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(enhanced, 1.4, blurred, -0.4, 0)
    rgb = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb, mode="RGB")


def _pdf_to_images_pymupdf(pdf_path: Path, dpi: int) -> list[Image.Image]:
    import fitz

    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pages: list[Image.Image] = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    return pages


def pdf_to_images(pdf_path: Path, dpi: int = 200) -> list[Image.Image]:
    """Render each page of a PDF file as a PIL Image using pdf2image."""
    try:
        return convert_from_path(str(pdf_path), dpi=dpi)
    except PDFInfoNotInstalledError:
        logger.warning(
            "Poppler (pdfinfo/pdftoppm) not found on PATH; falling back to PyMuPDF for %s",
            pdf_path.name,
        )
        return _pdf_to_images_pymupdf(pdf_path, dpi=dpi)


def _load_source_pages(source_path: Path, dpi: int = 200) -> list[Image.Image]:
    suffix = source_path.suffix.lower()
    if suffix == ".pdf":
        pages = pdf_to_images(source_path, dpi=dpi)
        if not pages:
            raise PreprocessingError(f"PDF {source_path.name} contains 0 pages")
        return pages

    try:
        with Image.open(source_path) as img:
            img.load()
            return [img.copy()]
    except Exception as exc:
        raise PreprocessingError(f"Failed to open image {source_path.name}: {exc}") from exc


def preprocess_document(
    source_path: Path,
    output_dir: Path | None = None,
    *,
    max_image_side: int | None = None,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    include_ocr_variant: bool = False,
    dpi: int = 200,
) -> PreprocessResult:
    """Convert an uploaded PDF or image into normalized JPEG page images.

    Steps per page: EXIF orientation fix -> auto-deskew -> resize longest side
    to at most ``max_image_side`` -> save JPEG (quality 85). Optionally also
    writes a high-contrast OCR variant alongside each page.
    """
    src = Path(source_path)
    if not src.exists():
        raise PreprocessingError(f"Source file does not exist: {src}")

    out_dir = Path(output_dir) if output_dir is not None else src.parent / "pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    max_side = max_image_side if max_image_side is not None else settings.MAX_IMAGE_SIDE

    raw_pages = _load_source_pages(src, dpi=dpi)
    page_paths: list[Path] = []
    ocr_page_paths: list[Path] = []

    for index, raw_page in enumerate(raw_pages, start=1):
        oriented = fix_exif_orientation(raw_page)
        deskewed = deskew_image(oriented)
        resized = resize_longest_side(deskewed, max_side)

        page_path = out_dir / f"page_{index:03d}.jpg"
        resized.save(page_path, format="JPEG", quality=jpeg_quality, optimize=True)
        page_paths.append(page_path)

        if include_ocr_variant:
            ocr_img = make_high_contrast(resized)
            ocr_path = out_dir / f"page_{index:03d}_ocr.jpg"
            ocr_img.save(ocr_path, format="JPEG", quality=jpeg_quality, optimize=True)
            ocr_page_paths.append(ocr_path)

    return PreprocessResult(page_paths=page_paths, ocr_page_paths=ocr_page_paths)
