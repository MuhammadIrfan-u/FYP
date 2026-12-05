"""ingest.py - parse the PDFs, chunk them per page, embed the chunks and persist a ChromaDB index.

Usage:
    python ingest.py                 # index every PDF in knowledge_Base/
    python ingest.py --rebuild       # drop the existing collection first
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import fitz  # PyMuPDF

import config


# ---------------------------------------------------------------------------
# 1. Load: extract text page by page (page numbers preserved, OCR if needed)
# ---------------------------------------------------------------------------
def _ocr_page(page: "fitz.Page") -> str:
    """OCR a page that has no text layer (scanned page / figure-only page).

    Requires the Tesseract binary + pytesseract. If unavailable we skip OCR
    and warn, rather than failing the whole ingest.
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    import shutil
    if not shutil.which("tesseract") and Path(config.TESSERACT_CMD).exists():
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
    try:
        pix = page.get_pixmap(dpi=300)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return pytesseract.image_to_string(img)
    except Exception as exc:  # tesseract binary missing, etc.
        print(f"    [warn] OCR failed on page {page.number + 1}: {exc}")
        return ""


def load_pdf(path: Path) -> list[dict]:
    """Return [{'page': 1-based page number, 'text': str, 'ocr': bool}, ...]."""
    pages = []
    with fitz.open(path) as doc:
        for page in doc:
            text = page.get_text("text")
            used_ocr = False
            if len(text.strip()) < config.OCR_MIN_TEXT_CHARS:
                ocr_text = _ocr_page(page)
                if len(ocr_text.strip()) > len(text.strip()):
                    text, used_ocr = ocr_text, True
            pages.append({"page": page.number + 1, "text": text, "ocr": used_ocr})
    return pages


# Headings used by the two source documents: FIFA session plans number their
# exercises "PART n: ...", the IoP pack labels each unit "SESSION FOUR ...".
SECTION_RES = [
    re.compile(r"PART\s+\d+\s*:\s*[A-Z][A-Z0-9 .,'()&/+-]{4,80}"),
    re.compile(r"SESSION\s+(?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN)"
               r"\s+[A-Z][A-Z0-9 ?'()&/+-]{4,80}"),
]


def doc_title(path: Path) -> str:
    """Readable document title from the file name, used as a chunk header."""
    return re.sub(r"[\s_-]+", " ", path.stem).strip()


def detect_section(page_text: str) -> str:
    """The exercise / session heading on a page, or "" when the page has none."""
    for rx in SECTION_RES:
        m = rx.search(page_text)
        if m:
            head = re.sub(r"\s{2,}", " ", m.group(0)).strip()
            # The character class runs on into the capital that starts the next
            # sentence ("... (4V4+3) This" -> "... (4V4+3) T"); drop it.
            return re.sub(r"\s+[A-Z]$", "", head)
    return ""


def embed_text(chunk: str, title: str, section: str, page: int) -> str:
    """The chunk prefixed with where it came from ("contextual chunk headers").

    Off by default: measured on this corpus it *hurt* retrieval, because both
    documents are about passing, so the header is nearly the same string on every
    chunk and crowds out the content that distinguishes them. See
    ``config.EMBED_CHUNK_HEADER`` for the numbers. Kept so the choice can be
    re-measured once the knowledge base holds many distinct documents.
    """
    header = f"{title} - {section}" if section else title
    return f"{header} (p. {page})" + chr(10) + chunk


def clean(text: str) -> str:
    text = text.replace("­", "")                 # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)       # de-hyphenate line breaks
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)        # join wrapped lines
    return re.sub(r"\s{2,}", " ", text).strip()


# ---------------------------------------------------------------------------
# 2. Chunk: fixed-size character windows with overlap, snapped to sentence /
#    word boundaries. Chunks never cross pages, so each has one page number.
# ---------------------------------------------------------------------------
def chunk_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # prefer to end at a sentence boundary in the last 30% of the window
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut > size * 0.7:
                end = start + cut + 1
            else:
                space = window.rfind(" ")
                if space > size * 0.5:
                    end = start + space
        chunk = text[start:end].strip()
        if len(chunk) >= config.MIN_CHUNK_CHARS:
            chunks.append(chunk)
        if end >= n:
            break
        nxt = end - overlap
        # start the next chunk on a word boundary
        sp = text.find(" ", nxt)
        start = sp + 1 if 0 <= sp < end else nxt
    return chunks


def build_chunks(pdf_paths: list[Path]) -> list[dict]:
    records = []
    for path in pdf_paths:
        pages = load_pdf(path)
        title = doc_title(path)
        n_ocr = sum(p["ocr"] for p in pages)
        before = len(records)
        for p in pages:
            section = detect_section(p["text"])
            for i, chunk in enumerate(chunk_text(clean(p["text"]))):
                records.append({
                    "id": f"{path.stem}::p{p['page']}::c{i}",
                    "text": chunk,
                    "embed_text": (embed_text(chunk, title, section, p["page"])
                                   if config.EMBED_CHUNK_HEADER else chunk),
                    "metadata": {"source": path.name, "page": p["page"], "chunk": i,
                                 "ocr": p["ocr"], "title": title, "section": section},
                })
        print(f"  {path.name}: {len(pages)} pages, {len(records) - before} chunks"
              + (f" ({n_ocr} pages OCR'd)" if n_ocr else ""))
    return records


# ---------------------------------------------------------------------------
# 3. Embed + index: sentence-transformers -> persistent ChromaDB (cosine)
# ---------------------------------------------------------------------------
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


def get_collection(rebuild: bool = False):
    import chromadb
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if rebuild:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(
        config.COLLECTION,
        metadata={"hnsw:space": "cosine", "embed_model": config.EMBED_MODEL},
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse PDFs and build the vector index.")
    ap.add_argument("--pdf-dir", type=Path, default=config.PDF_DIR)
    ap.add_argument("--rebuild", action="store_true", help="delete and rebuild the collection")
    args = ap.parse_args()

    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {args.pdf_dir}")

    print(f"Loading & chunking {len(pdfs)} PDFs (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    records = build_chunks(pdfs)

    print(f"Embedding {len(records)} chunks with {config.EMBED_MODEL} ...")
    embedder = get_embedder()
    vectors = embedder.encode([r["embed_text"] for r in records], batch_size=32,
                              normalize_embeddings=True, show_progress_bar=True)

    col = get_collection(rebuild=args.rebuild)
    B = 1000
    for i in range(0, len(records), B):
        batch = records[i:i + B]
        col.upsert(
            ids=[r["id"] for r in batch],
            documents=[r["text"] for r in batch],
            metadatas=[r["metadata"] for r in batch],
            embeddings=vectors[i:i + B].tolist(),
        )
    print(f"Indexed {col.count()} chunks -> {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
