from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OCRLine:
    """Single recognized text line with bounding box coordinates and confidence."""

    text: str
    bbox: list[list[float]]
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "bbox": self.bbox,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class OCRResult:
    """Structured OCR output across one or more document pages."""

    lines: list[OCRLine] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n".join(line.text for line in self.lines if line.text)

    def to_json(self) -> list[dict[str, Any]]:
        return [line.to_dict() for line in self.lines]


class OCRProvider(ABC):
    """Abstract OCR provider interface so RapidOCR can be swapped for PaddleOCR."""

    @abstractmethod
    def extract_text(self, image_path: Path) -> OCRResult:
        """Run OCR on a single image path and return lines with boxes & confidences."""

    def extract_pages(self, image_paths: Sequence[Path]) -> OCRResult:
        """Run OCR across multiple page images and combine lines in page order."""
        all_lines: list[OCRLine] = []
        for path in image_paths:
            page_result = self.extract_text(Path(path))
            all_lines.extend(page_result.lines)
        return OCRResult(lines=all_lines)


class RapidOCRProvider(OCRProvider):
    """CPU-only OCR provider backed by rapidocr-onnxruntime."""

    def __init__(self, engine: Any | None = None) -> None:
        self._engine = engine

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def extract_text(self, image_path: Path) -> OCRResult:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"OCR image not found: {path}")

        engine = self._get_engine()
        raw_result, _ = engine(str(path))
        if not raw_result:
            return OCRResult(lines=[])

        lines: list[OCRLine] = []
        for item in raw_result:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            box_raw, text_raw, score_raw = item[0], item[1], item[2]
            bbox = [[float(pt[0]), float(pt[1])] for pt in box_raw]
            lines.append(
                OCRLine(
                    text=str(text_raw).strip(),
                    bbox=bbox,
                    confidence=float(score_raw),
                )
            )
        return OCRResult(lines=lines)
