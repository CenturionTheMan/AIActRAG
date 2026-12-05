import json
import re
import sqlite3
from pathlib import Path
from typing import List

import sqlite_vec
from sentence_transformers import SentenceTransformer

QUERY_PROMPT = "Instruct: Given a question about the EU AI Act, retrieve the legal provisions that answer it\nQuery: "

COLUMNS = "c.id, c.section_id, c.unit_id, c.text_embed"

DENSE_SQL = f"""
    SELECT {COLUMNS}, 1 - v.distance AS score
    FROM (SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH :vec AND k = :n) v
    JOIN chunks c ON c.id = v.rowid
    ORDER BY v.distance
"""

class Retriever:
    def __init__(self, db_path: Path, model: SentenceTransformer | None = None):
        self.con = sqlite3.connect(db_path)
        self.con.enable_load_extension(True)
        sqlite_vec.load(self.con)
        self.con.enable_load_extension(False)
        self.settings = {k: json.loads(v) for k, v in self.con.execute("SELECT key, value FROM settings")}
        self.model = model or SentenceTransformer(self.settings["model"])

    def _embed(self, query: str) -> bytes:
        return self.model.encode(query, prompt=QUERY_PROMPT, normalize_embeddings=True).astype("float32").tobytes()

    def _run(self, sql: str, **params) -> List[dict]:
        return [
            {"id": r[0], "section_id": r[1], "unit_id": r[2], "text": r[3], "score": r[4]}
            for r in self.con.execute(sql, params)
        ]

    def find_dense(self, query: str, top_k: int = 10) -> List[dict]:
        return self._run(DENSE_SQL, vec=self._embed(query), n=top_k)

