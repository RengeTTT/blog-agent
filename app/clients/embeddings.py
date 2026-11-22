from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from app.core.config import Settings

_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


class EmbeddingProvider(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    def ready(self) -> bool:
        ...


class FakeEmbeddingProvider:
    """Deterministic local vectors for tests and offline smoke runs."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def ready(self) -> bool:
        return True

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(text) for text in texts]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower()) or [text.lower()]
        for index, token in enumerate(tokens):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for offset in range(0, min(len(digest), 16), 2):
                slot = (digest[offset] + index * 31 + offset * 17) % self.dim
                sign = 1.0 if digest[offset + 1] % 2 == 0 else -1.0
                vector[slot] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]


class LocalEmbeddingProvider:
    def __init__(self, model_name: str, dim: int) -> None:
        self.model_name = model_name
        self.dim = dim
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            actual_dim = int(self._model.get_sentence_embedding_dimension())
            if actual_dim != self.dim:
                raise ValueError(
                    f"embedding dim mismatch: model={actual_dim}, config={self.dim}"
                )
        return self._model

    def ready(self) -> bool:
        try:
            self._load()
            return True
        except Exception:
            return False

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, vector)) for vector in vectors]


class OpenAIEmbeddingProvider:
    """LlamaIndex OpenAI-compatible embedding provider.

    DashScope compatible mode is used through the same provider:
    base_url points to .../compatible-mode/v1, model is text-embedding-v4.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        dim: int,
        batch_size: int = 10,
        timeout: float = 30.0,
    ) -> None:
        from llama_index.embeddings.openai import OpenAIEmbedding

        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.batch_size = max(1, batch_size)
        self.timeout = timeout
        self._model = OpenAIEmbedding(
            # LlamaIndex validates `model` against its OpenAI enum; the real
            # DashScope model name must go through `model_name` so it is sent
            # to the compatible endpoint unchanged.
            model="text-embedding-ada-002",
            model_name=model,
            api_key=api_key or "missing",
            api_base=self.base_url or None,
            dimensions=dim,
            embed_batch_size=self.batch_size,
            timeout=timeout,
            max_retries=2,
        )

    @property
    def llama_index_model(self):
        return self._model

    def ready(self) -> bool:
        return bool(self.api_key) and bool(self.base_url)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.ready():
            raise RuntimeError(
                "EMBEDDING_PROVIDER=dashscope/openai requires "
                "EMBEDDING_BASE_URL and EMBEDDING_API_KEY"
            )
        vectors = self._model.get_text_embedding_batch(
            list(texts),
            show_progress=False,
        )
        result = [list(map(float, vector)) for vector in vectors]
        for vector in result:
            if len(vector) != self.dim:
                raise ValueError(
                    f"embedding dim mismatch: got {len(vector)}, expected {self.dim}; "
                    "set EMBEDDING_DIM to the actual model output dimension"
                )
        return result


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "fake":
        return FakeEmbeddingProvider(settings.embedding_dim)
    if settings.embedding_provider == "local":
        return LocalEmbeddingProvider(settings.embedding_model, settings.embedding_dim)
    if settings.embedding_provider in ("openai", "dashscope"):
        return OpenAIEmbeddingProvider(
            settings.embedding_base_url,
            settings.embedding_api_key,
            settings.embedding_model,
            settings.embedding_dim,
            settings.embedding_batch_size,
            settings.embedding_timeout_seconds,
        )
    raise ValueError(f"unsupported embedding provider: {settings.embedding_provider}")