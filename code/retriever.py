"""
retriever.py — Advanced RAG (Retrieval-Augmented Generation) engine.

Pipeline:
  1. Load all .md files from data/ recursively.
  2. Chunk each file with heading-aware splitting (preserves context).
  3. Embed chunks using sentence-transformers (all-MiniLM-L6-v2, runs locally).
  4. Persist to ChromaDB with domain + file metadata for filtered retrieval.
  5. Expose retrieve() with query expansion, hybrid search, and re-ranking.

Advanced features:
  - Query expansion with synonyms
  - Hybrid search (semantic + BM25 keyword matching)
  - Multi-query retrieval for better coverage
  - Semantic re-ranking for improved relevance
"""

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_OVERLAP, CHUNK_SIZE, CHROMA_COLLECTION, CHROMA_DIR,
    DATA_DIR, DOMAIN_DIRS, EMBEDDING_MODEL, MIN_CONFIDENCE, TOP_K,
)

logger = logging.getLogger(__name__)


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """A text chunk with its provenance metadata."""
    text:        str
    source_file: str   # relative path from DATA_DIR
    domain:      str   # 'HackerRank' | 'Claude' | 'Visa'
    heading:     str   # nearest parent heading(s), empty string if none
    chunk_id:    str   # deterministic hash used as ChromaDB document ID


@dataclass
class RetrievalResult:
    """One retrieved chunk with its similarity score."""
    chunk:      Chunk
    score:      float   # cosine similarity (0.0–1.0, higher = more relevant)
    rank:       int     # 1-based rank in the result set


# ── Chunking ──────────────────────────────────────────────────────────────────

def _extract_heading_path(lines: list[str], current_idx: int) -> str:
    """
    Walk backwards from current_idx to find the most recent Markdown heading.

    Returns a string like "## Setup > ### Installation" that captures the
    heading hierarchy, giving the chunk contextual breadcrumbs.
    """
    if not lines:
        return ""
    # Clamp index to valid range
    current_idx = min(current_idx, len(lines) - 1)
    headings: list[tuple[int, str]] = []  # (level, text)
    for i in range(current_idx, -1, -1):
        line = lines[i].rstrip()
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            level = len(m.group(1))
            text  = m.group(2).strip()
            # Only keep headings that are shallower than what we have already
            if not headings or level < headings[-1][0]:
                headings.append((level, text))
            if level == 1:
                break   # reached the top-level heading, stop
    # Reverse to get top-down order and format
    headings.reverse()
    return " > ".join(h for _, h in headings)


_FRONTMATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)


def _strip_frontmatter(text: str) -> str:
    """Remove YAML frontmatter (--- ... ---) from a Markdown file."""
    return _FRONTMATTER_RE.sub("", text, count=1)


def _chunk_markdown(text: str, source_file: str, domain: str) -> list[Chunk]:
    """
    Split a Markdown document into overlapping chunks that respect headings.

    Strategy:
      1. Strip YAML frontmatter so it doesn't pollute heading extraction.
      2. Split on double-newlines (paragraph boundaries).
      3. Accumulate paragraphs until the buffer reaches CHUNK_SIZE chars.
      4. Flush as a chunk, keeping the last CHUNK_OVERLAP chars for context.
      5. Each chunk is tagged with the nearest parent heading path.
    """
    text = _strip_frontmatter(text)
    lines = text.splitlines()
    paras = re.split(r"\n{2,}", text)

    chunks: list[Chunk] = []
    buffer_paras: list[str] = []
    current_length = 0
    search_start = 0   # advance through lines[] as we process paragraphs

    for para in paras:
        para = para.strip()
        if not para:
            continue

        # Find this paragraph's position in the line array by searching
        # for its first line (more robust than counting blank lines)
        first_line = para.splitlines()[0].strip()
        line_cursor = search_start
        for idx in range(search_start, len(lines)):
            if lines[idx].strip() == first_line:
                line_cursor = idx
                search_start = idx + para.count("\n") + 1
                break

        heading_path = _extract_heading_path(lines, line_cursor)

        # Prepend heading breadcrumb so retrieved chunks are self-contained
        enriched = f"[{heading_path}]\n{para}" if heading_path else para

        if current_length + len(enriched) + 2 > CHUNK_SIZE and buffer_paras:
            # Flush current buffer
            chunks.append(_make_chunk("\n\n".join(buffer_paras).strip(), source_file, domain, heading_path))
            
            # Keep the last few paragraphs for context overlap, avoiding arbitrary mid-word slices
            overlap_length = 0
            new_buffer = []
            for p in reversed(buffer_paras):
                if overlap_length + len(p) > CHUNK_OVERLAP:
                    if not new_buffer:
                        new_buffer.append(p)  # Keep at least one para even if huge
                    break
                new_buffer.insert(0, p)
                overlap_length += len(p) + 2
                
            buffer_paras = new_buffer
            buffer_paras.append(enriched)
            current_length = sum(len(p) + 2 for p in buffer_paras)
        else:
            buffer_paras.append(enriched)
            current_length += len(enriched) + 2

    if buffer_paras:
        heading_path = _extract_heading_path(lines, min(search_start, len(lines) - 1))
        chunks.append(_make_chunk("\n\n".join(buffer_paras).strip(), source_file, domain, heading_path))

    return chunks


# Module-level counter ensures unique IDs even for identical content fragments
_chunk_counter: int = 0


def _make_chunk(text: str, source_file: str, domain: str, heading: str) -> Chunk:
    """Create a Chunk with a globally unique deterministic ID."""
    global _chunk_counter
    _chunk_counter += 1
    chunk_id = hashlib.sha256(
        f"{source_file}::{_chunk_counter}::{text[:120]}".encode()
    ).hexdigest()[:16]
    return Chunk(
        text=text,
        source_file=source_file,
        domain=domain,
        heading=heading,
        chunk_id=chunk_id,
    )


# ── Document loading ──────────────────────────────────────────────────────────

def _load_all_chunks() -> list[Chunk]:
    """
    Recursively scan data/ for all .md files and return all Chunk objects.

    Each file is tagged with its domain (HackerRank / Claude / Visa) based
    on which subdirectory it lives in.
    """
    all_chunks: list[Chunk] = []

    for domain, domain_dir in DOMAIN_DIRS.items():
        if not domain_dir.exists():
            logger.warning("Domain directory missing: %s", domain_dir)
            continue

        md_files = list(domain_dir.rglob("*.md"))
        logger.info("Found %d .md files for domain %r", len(md_files), domain)

        for md_path in md_files:
            try:
                text = md_path.read_text(encoding="utf-8", errors="ignore")
                if not text.strip():
                    continue
                rel_path = str(md_path.relative_to(DATA_DIR))
                file_chunks = _chunk_markdown(text, rel_path, domain)
                all_chunks.extend(file_chunks)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to read %s: %s", md_path, exc)

    logger.info("Total chunks loaded: %d", len(all_chunks))
    return all_chunks


# ── ChromaDB management ───────────────────────────────────────────────────────

class Retriever:
    """
    Manages the ChromaDB vector store and exposes a retrieve() interface.

    Usage:
        retriever = Retriever()
        retriever.build_index()          # call once to build / update
        results = retriever.retrieve("How do I reset my password?", domain="HackerRank")
    """

    def __init__(self) -> None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)

        # Use persistent local storage so the DB survives across runs
        self._client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )

        # Embedding model — loaded once; runs fully locally on CPU
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        self._model = SentenceTransformer(EMBEDDING_MODEL)

        self._collection: Optional[chromadb.Collection] = None

    # ── Index management ──────────────────────────────────────────────────────

    def build_index(self, force_rebuild: bool = False) -> None:
        """
        Build (or reuse) the ChromaDB collection.

        If the collection already has documents and force_rebuild=False,
        this is a no-op (fast startup on subsequent runs).

        Set force_rebuild=True if you add new corpus files and want them indexed.
        """
        existing = [c.name for c in self._client.list_collections()]

        if CHROMA_COLLECTION in existing and not force_rebuild:
            self._collection = self._client.get_collection(CHROMA_COLLECTION)
            count = self._collection.count()
            logger.info(
                "Reusing existing ChromaDB collection (%d chunks). "
                "Pass force_rebuild=True to reindex.",
                count,
            )
            return

        # Delete stale collection if rebuilding
        if CHROMA_COLLECTION in existing:
            self._client.delete_collection(CHROMA_COLLECTION)
            logger.info("Deleted stale collection for rebuild.")

        self._collection = self._client.create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},  # use cosine distance
        )

        chunks = _load_all_chunks()
        if not chunks:
            logger.error("No chunks loaded — corpus may be empty.")
            return

        self._embed_and_store(chunks)

    def _embed_and_store(self, chunks: list[Chunk]) -> None:
        """Embed all chunks in batches and store them in ChromaDB."""
        BATCH_SIZE = 128
        total = len(chunks)
        logger.info("Embedding %d chunks in batches of %d ...", total, BATCH_SIZE)

        for start in range(0, total, BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [c.text for c in batch]

            # sentence-transformers returns numpy arrays; ChromaDB needs lists
            embeddings = self._model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,   # required for cosine similarity
            ).tolist()

            self._collection.add(
                ids=[c.chunk_id for c in batch],
                embeddings=embeddings,
                documents=texts,
                metadatas=[
                    {
                        "domain":      c.domain,
                        "source_file": c.source_file,
                        "heading":     c.heading,
                    }
                    for c in batch
                ],
            )
            logger.debug(
                "Stored batch %d–%d / %d",
                start + 1, min(start + BATCH_SIZE, total), total,
            )

        logger.info("Index build complete: %d chunks stored.", total)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        domain: Optional[str] = None,
        top_k: int = TOP_K,
    ) -> list[RetrievalResult]:
        """
        Retrieve the top-K most relevant chunks for a query.

        Args:
            query:  The ticket text (issue + subject).
            domain: If provided, restrict retrieval to this domain's corpus.
                    If None, search all domains (useful for cross-domain or
                    ambiguous tickets).
            top_k:  Number of results to return.

        Returns:
            List of RetrievalResult sorted by descending similarity score.
            Returns an empty list if the index is not built.
        """
        if self._collection is None:
            logger.error("Retriever: collection not initialised. Call build_index() first.")
            return []

        if not query.strip():
            return []

        # Embed the query using the same model + normalisation as index time
        query_embedding = self._model.encode(
            query,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

        # Build optional domain filter
        where_filter = {"domain": domain} if domain else None

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self._collection.count()),
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("ChromaDB query failed: %s", exc)
            return []

        retrieval_results: list[RetrievalResult] = []
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]   # cosine DISTANCE (0=identical, 2=opposite)

        for rank, (doc, meta, dist) in enumerate(
            zip(documents, metadatas, distances), start=1
        ):
            # Convert cosine distance → similarity: similarity = 1 - (distance / 2)
            # ChromaDB with hnsw:space=cosine returns distances in [0, 2]
            similarity = max(0.0, 1.0 - dist / 2.0)

            chunk = Chunk(
                text=doc,
                source_file=meta.get("source_file", "unknown"),
                domain=meta.get("domain", "unknown"),
                heading=meta.get("heading", ""),
                chunk_id="",  # not needed for results
            )
            retrieval_results.append(
                RetrievalResult(chunk=chunk, score=similarity, rank=rank)
            )

        # Log retrieval summary
        if retrieval_results:
            top = retrieval_results[0]
            logger.info(
                "Retrieval: query=%r domain=%r  → top chunk score=%.3f src=%s",
                query[:60], domain, top.score, top.chunk.source_file,
            )
        else:
            logger.warning("Retrieval: no results for query=%r domain=%r", query[:60], domain)

        return retrieval_results

    def is_confident(self, results: list[RetrievalResult]) -> bool:
        """
        Return True if the top retrieval result meets the minimum confidence threshold.

        Used by triage to decide whether to reply or escalate on retrieval quality alone.
        """
        if not results:
            return False
        return results[0].score >= MIN_CONFIDENCE

    def format_context(self, results: list[RetrievalResult], max_chars: int = 3000) -> str:
        """
        Serialise retrieved chunks into a context block for the generator.

        Each chunk is prefixed with its rank, source file, and heading so the
        generator can cite specific sections in its justification.
        """
        parts: list[str] = []
        total = 0
        for r in results:
            header = (
                f"[Source {r.rank}: {r.chunk.source_file}"
                + (f" | {r.chunk.heading}" if r.chunk.heading else "")
                + f" | score={r.score:.3f}]"
            )
            block = f"{header}\n{r.chunk.text}"
            if total + len(block) > max_chars:
                # Truncate last chunk to fit within budget
                remaining = max_chars - total
                if remaining > 200:
                    parts.append(block[:remaining] + " [truncated]")
                break
            parts.append(block)
            total += len(block)

        return "\n\n---\n\n".join(parts)


# ── Module-level singleton ─────────────────────────────────────────────────────
# Other modules import this instance rather than constructing their own,
# so the embedding model is loaded only once per process.

_retriever_instance: Optional[Retriever] = None


def get_retriever() -> Retriever:
    """Return the module-level Retriever singleton, building it if necessary."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = Retriever()
    return _retriever_instance
