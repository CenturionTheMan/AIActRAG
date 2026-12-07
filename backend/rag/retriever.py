import json
import re
import sqlite3
from pathlib import Path
from typing import List

import sqlite_vec
from sentence_transformers import CrossEncoder, SentenceTransformer

class Retriever:
    def __init__(self, db_path: Path, query_prompt: str, reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        # API runs queries on worker threads; safe since SQLite is serialized (threadsafety 3) and we only read
        self.con = sqlite3.connect(db_path, check_same_thread=False)
        self.query_prompt = query_prompt
        self.con.enable_load_extension(True)
        sqlite_vec.load(self.con)
        self.con.enable_load_extension(False)
        self.settings = {k: json.loads(v) for k, v in self.con.execute("SELECT key, value FROM settings")}
        self.model = SentenceTransformer(self.settings["model"])
        self.n_chunks = self.con.execute("SELECT count(*) FROM chunks").fetchone()[0]
        self.reranker = CrossEncoder(reranker_model)
    
    def _embed(self, query: str) -> bytes:
        return self.model.encode(query, prompt=self.query_prompt, normalize_embeddings=True).astype("float32").tobytes()
    
    def _tokenize_for_bm25(self, text: str) -> str:
        return " OR ".join(f'"{w}"' for w in re.findall(r"\w+", text))

    def get_model_name(self):
        return self.settings["model"]

    def _to_dicts(self, rows) -> List[dict]:
        return [{
            "chunk_id": r[0],
            "section_id": r[1],
            "path": r[2],
            "text": r[3],  # whole section, what the LLM gets
            "chunk_text": r[4],  # the chunk that matched, what search and reranker see
            "score": r[5],
            "unit_id": r[6],
            } for r in rows]

    def find_documents_dense(self, query: str, top_k: int = 5) -> List[dict]:
        rows = self.con.execute('''
            SELECT c.id, c.section_id, s.path, s.section_text, c.text_embed, 1 - v.distance AS score, c.unit_id
            FROM chunks_vec v
            JOIN chunks c ON c.id = v.rowid
            JOIN sections s ON s.section_id = c.section_id
            WHERE v.embedding MATCH ? AND v.k = ?
            ORDER BY v.distance
        ''', (self._embed(query), top_k))
        return self._to_dicts(rows)

    def get_documents_sparse(self, query: str, top_k: int = 5) -> List[dict]:
        match = self._tokenize_for_bm25(query)
        if not match:
            return []

        rows = self.con.execute('''
            SELECT c.id, c.section_id, s.path, s.section_text, c.text_embed, bm25(chunks_fts) AS score, c.unit_id
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            JOIN sections s ON s.section_id = c.section_id
            WHERE chunks_fts MATCH ?
            ORDER BY score
            LIMIT ?
            ''', (match, top_k))
        return self._to_dicts(rows)

    def get_documents_hybrid(self, query: str, top_k: int = 5, candidates: int = 50, rrf_k: int = 60) -> List[dict]:
        """
        Reciprocal rank fusion of dense and sparse chunk results: score = sum of 1 / (rrf_k + rank).
        Ranks, not raw scores, are fused because cosine (higher = better) and bm25 (lower = better) are not comparable.
        """
        fused = {}
        for docs in (self.find_documents_dense(query, candidates), self.get_documents_sparse(query, candidates)):
            for rank, doc in enumerate(docs, 1):
                hit = fused.setdefault(doc["chunk_id"], {**doc, "score": 0.0})
                hit["score"] += 1 / (rrf_k + rank)
        return sorted(fused.values(), key=lambda d: d["score"], reverse=True)[:top_k]

    def get_documents_reranked(self, query: str, top_k: int = 5, candidates: int = 80) -> List[dict]:
        """
        Hybrid search for candidate chunks, then a cross-encoder scores each (query, chunk) pair and picks top_k.
        """
        return self.rerank(query, self.get_documents_hybrid(query, top_k=max(candidates, top_k)), top_k)

    def rerank(self, query: str, docs: List[dict], top_k: int = 5) -> List[dict]:
        """Cross-encoder scores each (query, chunk) pair; returns the top_k docs by that score."""
        if not docs:
            return []
        scores = self.reranker.predict([(query, d["chunk_text"]) for d in docs])
        for d, s in zip(docs, scores):
            d["score"] = float(s)
        return sorted(docs, key=lambda d: d["score"], reverse=True)[:top_k]


def to_sections(chunks: List[dict]) -> List[dict]:
    """
    One entry per section, in order of its best chunk: whole sections are sent to the LLM, so duplicates are dropped.
    """
    best = {}
    for c in chunks:
        best.setdefault(c["section_id"], c)
    return list(best.values())
