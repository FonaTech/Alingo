from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import re
from html.parser import HTMLParser
from pathlib import Path

import httpx
import numpy as np
from docx import Document as DocxDocument
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader
from sqlalchemy import bindparam, delete, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..models import Document, KnowledgeChunk, Library, User
from .assets import asset_store
from .model_catalog import model_catalog_service, parse_catalog_id


class TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        value = data.strip()
        if value:
            self.parts.append(value)


class EmbeddingService:
    def __init__(self) -> None:
        self._model = None
        self._model_id: str | None = None
        self._lock = asyncio.Lock()

    async def embed(
        self, texts: list[str], *, query: bool = False, model_id: str | None = None
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    f"{get_settings().audio_worker_url}/embed",
                    json={"texts": texts, "query": query, "model": model_id},
                )
                response.raise_for_status()
                values = response.json().get("embeddings")
                result = np.asarray(values, dtype=np.float32)
                if result.ndim == 2 and result.shape[0] == len(texts):
                    return result
        except (httpx.HTTPError, ValueError, TypeError):
            pass
        try:
            async with self._lock:
                selected_model = get_settings().embedding_model
                if model_id:
                    _runtime, adapter, selected_model = parse_catalog_id(model_id)
                    if adapter != "transformers-embedding":
                        raise ValueError("Selected model cannot create text embeddings")
                if self._model is None or self._model_id != selected_model:
                    from sentence_transformers import SentenceTransformer

                    self._model = await asyncio.to_thread(
                        SentenceTransformer, selected_model
                    )
                    self._model_id = selected_model
                prefix = "query: " if query else "passage: "
                values = await asyncio.to_thread(
                    self._model.encode,
                    [prefix + item for item in texts],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return np.asarray(values, dtype=np.float32)
        except (ImportError, OSError, RuntimeError):
            return np.vstack([self._hash_embedding(item) for item in texts])

    @staticmethod
    def _hash_embedding(value: str) -> np.ndarray:
        vector = np.zeros(384, dtype=np.float32)
        for token in _feature_terms(value):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % len(vector)
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector


embedding_service = EmbeddingService()


def _feature_terms(value: str) -> list[str]:
    """Create stable word and CJK n-gram features for the offline fallback."""
    terms: list[str] = []
    for block in re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]+", value.casefold()):
        if re.fullmatch(r"[\u3400-\u9fff]+", block):
            terms.extend(block)
            terms.extend(block[index : index + 2] for index in range(len(block) - 1))
        else:
            terms.append(block)
    return terms


def _fts_query(value: str) -> str:
    terms = list(dict.fromkeys(_feature_terms(value)))[:32]
    return " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)


def _chunk_sections(
    sections: list[tuple[str, str]], max_chars: int = 1800
) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    for locator, content in sections:
        clean = re.sub(r"\s+", " ", content).strip()
        while clean:
            if len(clean) <= max_chars:
                chunks.append((locator, clean))
                break
            split = max(clean.rfind(mark, 0, max_chars) for mark in ("。", ". ", "\n", "; "))
            if split < max_chars // 3:
                split = max_chars
            chunks.append((locator, clean[: split + 1].strip()))
            clean = clean[max(1, split - 160) :].strip()
    return chunks


def extract_sections(filename: str, data: bytes) -> list[tuple[str, str]]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [
            (f"p.{index + 1}", page.extract_text() or "") for index, page in enumerate(reader.pages)
        ]
    if suffix == ".docx":
        document = DocxDocument(io.BytesIO(data))
        return [("document", "\n".join(paragraph.text for paragraph in document.paragraphs))]
    if suffix == ".pptx":
        presentation = Presentation(io.BytesIO(data))
        sections = []
        for index, slide in enumerate(presentation.slides):
            parts = [shape.text for shape in slide.shapes if hasattr(shape, "text")]
            if slide.has_notes_slide:
                parts.extend(
                    paragraph.text for paragraph in slide.notes_slide.notes_text_frame.paragraphs
                )
            sections.append((f"slide {index + 1}", "\n".join(str(part) for part in parts)))
        return sections
    if suffix in (".xlsx", ".xlsm"):
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        sections = []
        for sheet in workbook.worksheets:
            rows = []
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                if any(values):
                    rows.append("\t".join(values))
            sections.append((f"sheet {sheet.title}", "\n".join(rows)))
        return sections
    if suffix == ".csv":
        decoded = data.decode("utf-8-sig", errors="replace")
        rows = ["\t".join(row) for row in csv.reader(io.StringIO(decoded))]
        return [("csv", "\n".join(rows))]
    decoded = data.decode("utf-8", errors="replace")
    if suffix in (".html", ".htm"):
        parser = TextHTMLParser()
        parser.feed(decoded)
        decoded = "\n".join(parser.parts)
    return [("document", decoded)]


async def index_document(db: AsyncSession, document_id: str) -> None:
    document = await db.get(Document, document_id)
    if not document:
        return
    try:
        raw = asset_store.get(document.storage_key)
        chunks = _chunk_sections(extract_sections(document.filename, raw))
        if not chunks:
            raise ValueError("Document has no extractable text")
        owner = await db.get(User, document.uploaded_by)
        selection = (
            model_catalog_service.resolve_local_stage(owner, "text_embedding") if owner else None
        )
        model_id = selection.id if selection else None
        vectors = await embedding_service.embed([item[1] for item in chunks], model_id=model_id)
        await db.execute(
            text(
                "DELETE FROM knowledge_chunks_fts WHERE chunk_id IN "
                "(SELECT id FROM knowledge_chunks WHERE document_id = :document_id)"
            ),
            {"document_id": document.id},
        )
        await db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == document.id))
        for ordinal, ((locator, content), vector) in enumerate(zip(chunks, vectors, strict=True)):
            chunk = KnowledgeChunk(
                library_id=document.library_id,
                document_id=document.id,
                ordinal=ordinal,
                locator=locator,
                text=content,
                embedding=np.asarray(vector, dtype=np.float32).tobytes(),
                embedding_model=model_id,
            )
            db.add(chunk)
            await db.flush()
            await db.execute(
                text("INSERT INTO knowledge_chunks_fts(chunk_id, text) VALUES (:id, :body)"),
                {"id": chunk.id, "body": content},
            )
        document.status = "ready"
        document.error = None
    except Exception as exc:
        document.status = "error"
        document.error = str(exc)[:2000]
    await db.commit()


async def search_libraries(
    db: AsyncSession,
    library_ids: list[str],
    query: str,
    limit: int = 8,
    *,
    model_id: str | None = None,
) -> list[dict]:
    if not library_ids or not query.strip():
        return []
    query_vector = (
        await embedding_service.embed([query], query=True, model_id=model_id)
    )[0]
    legacy_embedding_compatible = model_id is None
    if model_id:
        try:
            _runtime, adapter, selected_model = parse_catalog_id(model_id)
            configured_model = Path(str(get_settings().embedding_model)).resolve()
            legacy_embedding_compatible = (
                adapter == "transformers-embedding"
                and Path(selected_model).resolve() == configured_model
            )
        except (OSError, ValueError):
            legacy_embedding_compatible = False
    lexical_ranks: dict[str, float] = {}
    match = _fts_query(query)
    if match:
        statement = text(
            """
            SELECT knowledge_chunks_fts.chunk_id,
                   bm25(knowledge_chunks_fts) AS rank
            FROM knowledge_chunks_fts
            JOIN knowledge_chunks
              ON knowledge_chunks.id = knowledge_chunks_fts.chunk_id
            WHERE knowledge_chunks_fts MATCH :match
              AND knowledge_chunks.library_id IN :library_ids
            ORDER BY rank
            LIMIT :candidate_limit
            """
        ).bindparams(bindparam("library_ids", expanding=True))
        try:
            rows = (
                await db.execute(
                    statement,
                    {
                        "match": match,
                        "library_ids": library_ids,
                        "candidate_limit": max(limit * 8, 40),
                    },
                )
            ).all()
            lexical_ranks = {
                chunk_id: 1.0 / (1.0 + rank_index)
                for rank_index, (chunk_id, _rank) in enumerate(rows)
            }
        except SQLAlchemyError:
            # Semantic retrieval remains available if an older DB lacks the FTS table.
            lexical_ranks = {}
    chunks = list(
        (
            await db.scalars(
                select(KnowledgeChunk).where(KnowledgeChunk.library_id.in_(library_ids))
            )
        ).all()
    )
    scored = []
    for chunk in chunks:
        semantic = 0.0
        if chunk.embedding and (
            chunk.embedding_model == model_id
            or (chunk.embedding_model is None and legacy_embedding_compatible)
        ):
            vector = np.frombuffer(chunk.embedding, dtype=np.float32)
            if len(vector) == len(query_vector):
                semantic = max(0.0, float(np.dot(query_vector, vector)))
        lexical = lexical_ranks.get(chunk.id, 0.0)
        score = semantic * 0.72 + lexical * 0.28
        scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    results = []
    for score, chunk in scored[:limit]:
        document = await db.get(Document, chunk.document_id)
        library = await db.get(Library, chunk.library_id)
        results.append(
            {
                "chunk_id": chunk.id,
                "text": chunk.text,
                "locator": chunk.locator,
                "filename": document.filename if document else "unknown",
                "library": library.name if library else "unknown",
                "score": score,
            }
        )
    return results
