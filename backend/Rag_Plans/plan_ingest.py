"""Chunk and embed the knowledge set into this module's own ChromaDB index.

    python plan_ingest.py        # rebuilds the index from knowledge_base/*.pdf
"""
import plan_config as cfg

from ingest import build_chunks, get_embedder  # shared PDF -> chunk pipeline


def main() -> None:
    import chromadb

    pdfs = sorted(cfg.KNOWLEDGE_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {cfg.KNOWLEDGE_DIR}")
    unmapped = [p.name for p in pdfs if p.name not in cfg.DOCUMENT_AREAS]
    if unmapped:
        print("[warn] not listed in DOCUMENT_AREAS, will never be retrieved:", unmapped)

    records = build_chunks(pdfs)
    vectors = get_embedder().encode([r["embed_text"] for r in records],
                                    batch_size=32, normalize_embeddings=True)
    client = chromadb.PersistentClient(path=str(cfg.CHROMA_DIR))
    try:
        client.delete_collection(cfg.COLLECTION)
    except Exception:
        pass
    col = client.create_collection(
        cfg.COLLECTION,
        metadata={"hnsw:space": "cosine", "embed_model": cfg.shared.EMBED_MODEL})
    col.add(ids=[r["id"] for r in records],
            documents=[r["text"] for r in records],
            metadatas=[r["metadata"] for r in records],
            embeddings=vectors.tolist())
    print(f"Indexed {col.count()} chunks from {len(pdfs)} PDFs -> {cfg.CHROMA_DIR}")


if __name__ == "__main__":
    main()
