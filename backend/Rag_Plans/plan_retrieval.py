"""Hybrid (cosine + BM25, RRF) retrieval restricted to the documents of one focus area."""
from functools import lru_cache

import plan_config as cfg

from rag import BM25, Chunk, _tokenize, embed_query


@lru_cache(maxsize=1)
def _corpus():
    import chromadb
    import numpy as np

    try:
        col = chromadb.PersistentClient(path=str(cfg.CHROMA_DIR)).get_collection(cfg.COLLECTION)
    except Exception as exc:
        raise RuntimeError("Training-plan index not found - run `python plan_ingest.py` "
                           "in backend/Rag_Plans first.") from exc
    got = col.get(include=["documents", "metadatas", "embeddings"])
    return got["documents"], got["metadatas"], np.asarray(got["embeddings"], dtype="float32")


def retrieve(query: str, area: str, k: int = cfg.TOP_K) -> list[Chunk]:
    docs, metas, vectors = _corpus()
    idx = [i for i, m in enumerate(metas) if area in cfg.DOCUMENT_AREAS.get(m["source"], [])]
    if not idx:
        return []
    cosine = vectors[idx] @ embed_query(query)
    lexical = BM25([_tokenize(docs[i]) for i in idx]).scores(query)
    rrf = [0.0] * len(idx)
    for scores in (cosine, lexical):
        for rank, j in enumerate(sorted(range(len(idx)), key=lambda j: -scores[j])):
            if scores[j] > 0:
                rrf[j] += 1.0 / (cfg.shared.RRF_K + rank + 1)
    best = sorted(range(len(idx)), key=lambda j: -rrf[j])[:k]
    return [Chunk(text=docs[idx[j]], source=metas[idx[j]]["source"], page=int(metas[idx[j]]["page"]),
                  score=float(cosine[j]), rank_score=rrf[j]) for j in best]
