import json
import re
import sqlite3
from pathlib import Path
from typing import List

import sqlite_vec
from sentence_transformers import SentenceTransformer

QUERY_PROMPT = "Instruct: Given a question about the EU AI Act, retrieve the legal provisions that answer it\nQuery: "


class Retriever:
    def __init__(self, db_path: Path, model: SentenceTransformer | None = None):
        self.con = sqlite3.connect(db_path)
        self.con.enable_load_extension(True)
        sqlite_vec.load(self.con)
        self.con.enable_load_extension(False)
        self.settings = {k: json.loads(v) for k, v in self.con.execute("SELECT key, value FROM settings")}
        self.model = model or SentenceTransformer(self.settings["model"])
        self.n_chunks = self.con.execute("SELECT count(*) FROM chunks").fetchone()[0]
    
    def _embed(self, query: str) -> bytes:
        return self.model.encode(query, prompt=QUERY_PROMPT, normalize_embeddings=True).astype("float32").tobytes()

    def find_documents_dense(self, query: str, top_k: int = 5) -> List[dict]:
        rows = self.con.execute('''
            SELECT s.section_id, s.path, s.section_text, 1 - MIN(v.distance) AS score, c.unit_id
            FROM (SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?) v
            JOIN chunks c ON c.id = v.rowid
            JOIN sections s ON s.section_id = c.section_id
            GROUP BY s.section_id
            ORDER BY score DESC
            LIMIT ?
        ''', (self._embed(query), self.n_chunks // 2, top_k))
        return [{
            "section_id": r[0], 
            "path": r[1],
            "text": r[2],
            "score": r[3], 
            "unit_id": r[4],
            } for r in rows]



if __name__ == "__main__":
    retriever = Retriever("data/ai_act.db")
    query = "What is the stated purpose of the AI Act"
    print(retriever.find_documents_dense(query))