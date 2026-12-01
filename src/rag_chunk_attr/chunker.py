"""Document chunking strategies and exact evidence-span integrity checks.

Separating chunk boundary fragmentation from retrieval ranking errors requires
knowing whether any single chunk preserved the entire gold evidence span.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag_chunk_attr.config import ChunkingConfig, PolicyError
from rag_chunk_attr.corpus import Document

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    """A contiguous character slice of a source Document."""

    chunk_id: str
    doc_id: str
    domain: str
    status: str
    start_char: int
    end_char: int
    text: str


def _fixed_chunks(doc: Document, size: int, overlap: int) -> list[Chunk]:
    step = size - overlap
    chunks: list[Chunk] = []
    pos = 0
    idx = 0
    text_len = len(doc.text)
    while pos < text_len:
        end = min(pos + size, text_len)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#C{idx:03d}",
                doc_id=doc.doc_id,
                domain=doc.domain,
                status=doc.status,
                start_char=pos,
                end_char=end,
                text=doc.text[pos:end],
            )
        )
        if end >= text_len:
            break
        pos += step
        idx += 1
    return chunks


def _sentence_chunks(doc: Document, max_size: int) -> list[Chunk]:
    """Pack whole sentences up to max_size without splitting mid-sentence."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_SPLIT_RE.finditer(doc.text):
        spans.append((cursor, match.start()))
        cursor = match.end()
    if cursor < len(doc.text):
        spans.append((cursor, len(doc.text)))

    chunks: list[Chunk] = []
    idx = 0
    cur_start: int | None = None
    cur_end = 0

    for s_start, s_end in spans:
        if cur_start is None:
            cur_start, cur_end = s_start, s_end
            continue
        if (s_end - cur_start) <= max_size:
            cur_end = s_end
        else:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#C{idx:03d}",
                    doc_id=doc.doc_id,
                    domain=doc.domain,
                    status=doc.status,
                    start_char=cur_start,
                    end_char=cur_end,
                    text=doc.text[cur_start:cur_end],
                )
            )
            idx += 1
            cur_start, cur_end = s_start, s_end

    if cur_start is not None:
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#C{idx:03d}",
                doc_id=doc.doc_id,
                domain=doc.domain,
                status=doc.status,
                start_char=cur_start,
                end_char=cur_end,
                text=doc.text[cur_start:cur_end],
            )
        )
    return chunks


def chunk_document(doc: Document, config: ChunkingConfig) -> list[Chunk]:
    """Split a single Document according to the configured chunking strategy."""
    if config.strategy == "fixed":
        return _fixed_chunks(doc, config.chunk_size_chars, 0)
    if config.strategy == "overlap":
        return _fixed_chunks(doc, config.chunk_size_chars, config.overlap_chars)
    if config.strategy == "sentence":
        return _sentence_chunks(doc, config.chunk_size_chars)
    raise PolicyError(f"unsupported chunking strategy: {config.strategy}")


def chunk_corpus(documents: tuple[Document, ...], config: ChunkingConfig) -> list[Chunk]:
    """Chunk every document in deterministic order."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, config))
    return all_chunks


def evidence_span_intact(
    chunks: list[Chunk],
    doc_id: str,
    span_start: int,
    span_end: int,
) -> bool:
    """Return True if at least one chunk fully covers [span_start, span_end)."""
    for chunk in chunks:
        if (
            chunk.doc_id == doc_id
            and chunk.start_char <= span_start
            and chunk.end_char >= span_end
        ):
            return True
    return False
