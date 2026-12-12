from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from app.models.enums import TxnDirection

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def build_memory_text(
    *,
    counterparty: str | None = None,
    description: str | None = None,
    direction: TxnDirection | str | None = None,
) -> str:
    """Build canonical text representation for transaction similarity memory."""
    dir_str = direction.value if isinstance(direction, TxnDirection) else (direction or "")
    parts = [
        (counterparty or "").strip(),
        (description or "").strip(),
        str(dir_str).strip(),
    ]
    non_empty = [p for p in parts if p]
    return " | ".join(non_empty) if non_empty else "unknown"


def _normalize_vector(values: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(v) * float(v) for v in values))
    if norm == 0.0:
        return [0.0] * len(values)
    return [float(v) / norm for v in values]


class EmbeddingService:
    """CPU-only sentence-transformers embedding wrapper (all-MiniLM-L6-v2, 384-dim)."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        *,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed_text(self, text: str) -> list[float]:
        """Encode a single text into a unit-normalized 384-dim vector."""
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a batch of texts into unit-normalized 384-dim vectors on CPU."""
        if not texts:
            return []
        model = self._get_model()
        raw = model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors: list[list[float]] = []
        for row in raw:
            vec = _normalize_vector([float(x) for x in row])
            if len(vec) != EMBEDDING_DIM:
                raise ValueError(
                    f"Expected {EMBEDDING_DIM}-dim embedding, got {len(vec)}"
                )
            vectors.append(vec)
        return vectors


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return a singleton EmbeddingService so all-MiniLM-L6-v2 is loaded once."""
    return EmbeddingService()
