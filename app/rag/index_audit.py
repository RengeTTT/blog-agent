from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from app.repositories.vector_repository import VectorRepository
from app.schemas.documents import ChunkRef

_BROKEN_DOC_IDS = {"", "None", "none", "null", "NULL"}
_SAMPLE_SIZE = 5


def _sample(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(list(values)[:_SAMPLE_SIZE])


@dataclass(frozen=True)
class IndexAuditReport:
    backend: str
    index_name: str
    chunks: int
    tracked_docs: int
    hashed_docs: int
    orphan_chunks: tuple[str, ...]
    dangling_docs: tuple[str, ...]
    docs_without_hash: tuple[str, ...]
    hashes_without_doc: tuple[str, ...]
    stale_chunks: tuple[str, ...]
    chunks_missing_hash: tuple[str, ...]
    broken_doc_id_chunks: tuple[str, ...]
    empty_post_id_chunks: tuple[str, ...]
    duplicate_node_ids: tuple[str, ...]
    chunks_without_anchor: int

    @property
    def ok(self) -> bool:
        return not any(
            (
                self.orphan_chunks,
                self.dangling_docs,
                self.docs_without_hash,
                self.hashes_without_doc,
                self.stale_chunks,
                self.chunks_missing_hash,
                self.broken_doc_id_chunks,
                self.empty_post_id_chunks,
                self.duplicate_node_ids,
            )
        )

    def as_dict(self) -> dict:
        return {
            "backend": self.backend,
            "index": self.index_name,
            "ok": self.ok,
            "chunks": self.chunks,
            "trackedDocs": self.tracked_docs,
            "hashedDocs": self.hashed_docs,
            "orphanChunks": len(self.orphan_chunks),
            "danglingDocs": len(self.dangling_docs),
            "docsWithoutHash": len(self.docs_without_hash),
            "hashesWithoutDoc": len(self.hashes_without_doc),
            "staleChunks": len(self.stale_chunks),
            "chunksMissingHash": len(self.chunks_missing_hash),
            "brokenDocIdChunks": len(self.broken_doc_id_chunks),
            "emptyPostIdChunks": len(self.empty_post_id_chunks),
            "duplicateNodeIds": len(self.duplicate_node_ids),
            "chunksWithoutAnchor": self.chunks_without_anchor,
            "samples": {
                "orphanChunks": list(_sample(self.orphan_chunks)),
                "danglingDocs": list(_sample(self.dangling_docs)),
                "docsWithoutHash": list(_sample(self.docs_without_hash)),
                "hashesWithoutDoc": list(_sample(self.hashes_without_doc)),
                "staleChunks": list(_sample(self.stale_chunks)),
                "chunksMissingHash": list(_sample(self.chunks_missing_hash)),
                "brokenDocIdChunks": list(_sample(self.broken_doc_id_chunks)),
                "emptyPostIdChunks": list(_sample(self.empty_post_id_chunks)),
                "duplicateNodeIds": list(_sample(self.duplicate_node_ids)),
            },
        }


def audit_index(
    vectors: VectorRepository,
    *,
    backend: str,
    index_name: str,
) -> IndexAuditReport:
    """Read-only consistency check for chunk state, doc bookkeeping and hashes.

    Detects the 0.4.0 stale/metadata cases without reading chunk text:
    orphan chunks, dangling docs, missing doc hashes, stale chunks whose
    content hash no longer matches the tracked doc hash, and the Redis
    ``doc_id`` regression where the top-level field is ``None``.
    """
    refs = list(vectors.iter_chunk_refs())
    docs = {str(doc_id) for doc_id in vectors.list_doc_ids() if str(doc_id)}
    hashes = {str(key): str(value) for key, value in vectors.get_doc_hashes().items()}

    orphan_chunks: list[str] = []
    stale_chunks: list[str] = []
    missing_hash_chunks: list[str] = []
    broken_doc_id_chunks: list[str] = []
    empty_post_id_chunks: list[str] = []
    chunks_by_post: dict[str, list[ChunkRef]] = {}
    node_counts: dict[str, int] = {}
    chunks_without_anchor = 0

    for ref in refs:
        node_counts[ref.node_id] = node_counts.get(ref.node_id, 0) + 1
        if not ref.anchor:
            chunks_without_anchor += 1

        post_id = ref.post_id.strip()
        if not post_id:
            empty_post_id_chunks.append(ref.node_id)
            orphan_chunks.append(ref.node_id)
            continue
        chunks_by_post.setdefault(post_id, []).append(ref)

        if ref.doc_id.strip() in _BROKEN_DOC_IDS or ref.doc_id.strip() != post_id:
            broken_doc_id_chunks.append(ref.node_id)

        tracked_hash = hashes.get(post_id)
        if not ref.content_hash:
            missing_hash_chunks.append(ref.node_id)
        elif tracked_hash is not None and ref.content_hash != tracked_hash:
            stale_chunks.append(ref.node_id)

        if post_id not in docs:
            orphan_chunks.append(ref.node_id)

    dangling_docs = sorted(docs - set(chunks_by_post))
    docs_without_hash = sorted(docs - set(hashes))
    hashes_without_doc = sorted(set(hashes) - docs)
    duplicate_node_ids = sorted(
        node_id for node_id, count in node_counts.items() if count > 1
    )

    return IndexAuditReport(
        backend=backend,
        index_name=index_name,
        chunks=len(refs),
        tracked_docs=len(docs),
        hashed_docs=len(hashes),
        orphan_chunks=tuple(orphan_chunks),
        dangling_docs=tuple(dangling_docs),
        docs_without_hash=tuple(docs_without_hash),
        hashes_without_doc=tuple(hashes_without_doc),
        stale_chunks=tuple(stale_chunks),
        chunks_missing_hash=tuple(missing_hash_chunks),
        broken_doc_id_chunks=tuple(broken_doc_id_chunks),
        empty_post_id_chunks=tuple(empty_post_id_chunks),
        duplicate_node_ids=tuple(duplicate_node_ids),
        chunks_without_anchor=chunks_without_anchor,
    )