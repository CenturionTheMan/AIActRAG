import json
import re
import sqlite3
from pathlib import Path
from typing import List

import sqlite_vec
from sentence_transformers import SentenceTransformer

class Retriever:
    def __init__(self, db_path: Path, query_prompt: str):
        # API runs queries on worker threads; safe since SQLite is serialized (threadsafety 3) and we only read
        self.con = sqlite3.connect(db_path, check_same_thread=False)
        self.query_prompt = query_prompt
        self.con.enable_load_extension(True)
        sqlite_vec.load(self.con)
        self.con.enable_load_extension(False)
        self.settings = {k: json.loads(v) for k, v in self.con.execute("SELECT key, value FROM settings")}
        self.model = SentenceTransformer(self.settings["model"])
        self.n_chunks = self.con.execute("SELECT count(*) FROM chunks").fetchone()[0]
    
    def _embed(self, query: str) -> bytes:
        return self.model.encode(query, prompt=self.query_prompt, normalize_embeddings=True).astype("float32").tobytes()
    
    def _tokenize_for_bm25(self, text: str) -> str:
        return " OR ".join(f'"{w}"' for w in re.findall(r"\w+", text))

    def get_model_name(self):
        return self.settings["model"]

    def find_documents_dense(self, query: str, top_k: int = 5) -> List[dict]:
        rows = self.con.execute('''
            SELECT s.section_id, s.path, s.section_text, 1 - MIN(v.distance) AS score, c.unit_id
            FROM (SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?) v
            JOIN chunks c ON c.id = v.rowid
            JOIN sections s ON s.section_id = c.section_id
            GROUP BY s.section_id
            ORDER BY score DESC
            LIMIT ?
        ''', (self._embed(query), min(top_k * 71, self.n_chunks), top_k))
        return [{
            "section_id": r[0], 
            "path": r[1],
            "text": r[2],
            "score": r[3], 
            "unit_id": r[4],
            } for r in rows]
        
    def get_documents_sparse(self, query: str, top_k: int = 5) -> List[dict]:
        match = self._tokenize_for_bm25(query)
        if not match:
            return []
        
        rows = self.con.execute('''
            SELECT s.section_id, s.path, s.section_text, MIN(f.rank) AS score, c.unit_id
            FROM (SELECT rowid, rank FROM chunks_fts WHERE chunks_fts MATCH ?) f        -- rank = bm25() by default
            JOIN chunks c on c.id = f.rowid 
            JOIN sections s ON s.section_id = c.section_id
            GROUP BY s.section_id
            ORDER BY score
            LIMIT ?
            ''', (match, top_k))
        return [{
            "section_id": r[0], 
            "path": r[1],
            "text": r[2],
            "score": r[3], 
            "unit_id": r[4],
            } for r in rows]

    def get_documents_hybrid(self, query: str, top_k: int = 5, candidates: int = 50, rrf_k: int = 60) -> List[dict]:
        """
        Reciprocal rank fusion of dense and sparse results: score = sum of 1 / (rrf_k + rank).
        Ranks, not raw scores, are fused because cosine (higher = better) and bm25 (lower = better) are not comparable.
        """
        fused = {}
        for docs in (self.find_documents_dense(query, candidates), self.get_documents_sparse(query, candidates)):
            for rank, doc in enumerate(docs, 1):
                hit = fused.setdefault(doc["section_id"], {**doc, "score": 0.0})  # keeps dense unit_id when both found it
                hit["score"] += 1 / (rrf_k + rank)
        return sorted(fused.values(), key=lambda d: d["score"], reverse=True)[:top_k]