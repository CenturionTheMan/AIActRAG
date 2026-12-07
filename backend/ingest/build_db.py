'''


'''

import argparse
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm

import numpy as np
from lxml import etree
from sentence_transformers import SentenceTransformer

import sqlite3
import sqlite_vec

log = logging.getLogger("build_db")

TABLE_SECTIONS = "sections"
TABLE_CHUNKS = "chunks"
TABLE_SETTINGS = "settings"
PART_TAGS = ("paragraph", "point", "subparagraph", "indent", "part")


# --------------------------------- CHUNKING ---------------------------------

def render_text(element: etree._Element, init_depth:int = 0) -> str:
    lines: list[str] = []
    
    def walk(el: etree._Element, depth: int) -> None:
        tag, num = el.tag, el.get("num") or ""
        pad = " " * depth
        text = (el.findtext("text") or "").strip()
        if tag in ("chapter", "section", "article", "annex", "part"):
            heading = (el.findtext("heading") or "").strip()
            lines.append(f"{el.get('label')} - {heading}" if heading else el.get("label"))
            depth -= 1  # contents of a heading-level element are not indented
        elif tag == "act":
            lines.append((el.findtext("title") or "").strip())
            depth -= 1
        elif tag == "closing":
            lines.append((el.text or "").strip())
        elif tag == "paragraph" or (tag == "point" and num[:1].isdigit()):
            lines.append(f"{pad}{num}. {text}" if num else f"{pad}{text}")
        elif tag in ("point", "recital"):
            lines.append(f"{pad}({num}) {text}")
        elif tag == "indent":
            lines.append(f"{pad}- {text}")
        elif tag in ("subparagraph", "source"):
            lines.append(f"{pad}{text or el.get('document', '')}")
        for child in el:
            if child.tag not in ("text", "heading", "refs", "title", "amendments") and isinstance(child.tag, str):
                walk(child, depth + 1)
    walk(element, init_depth)
    text = "\n".join(line for line in lines if re.search(r"\w", line))  # drops "—————"
    return text

def calc_path(elem: etree._Element) -> str:
    """'EU AI Act > Chapter II - PROHIBITED AI PRACTICES > Article 5 - Prohibited AI practices > Article 5(8)'"""
    path = []
    for el in (elem, *elem.iterancestors()):
        if el.tag == "act":
            path.insert(0, "EU AI Act")
            continue
        heading = el.findtext("heading")
        path.insert(0, f"{el.get('label')} - {heading}" if heading else el.get("label"))
    return " > ".join(path)


def expand_chapter_refs(text: str, chapters: dict[str, str]) -> str:
    """
    'Chapter V' -> 'Chapter V (GENERAL-PURPOSE AI MODELS)', so a passage that only cites a chapter
    by number still matches queries about its topic. References to other acts ('Chapter II of Regulation') are left alone.
    """
    def add_titles(m: re.Match) -> str:
        titles = [chapters[n] for n in re.findall(r"[IVXL]+", m.group(0)) if n in chapters]
        return f"{m.group(0)} ({'; '.join(titles)})" if titles else m.group(0)
    return re.sub(r"\bChapters? [IVXL]+(?: and [IVXL]+)?\b(?! of (?:Regulation|Directive))", add_titles, text)


def make_texts_to_embed(unit: etree._Element, tokenizer, max_tokens: int, chapters: dict[str, str], overlap: int = 50) -> list[str]:
    """
    Header (path + lead-in) + text of the unit. A unit over max_tokens is cut, by size, into
    windows that overlap by `overlap` tokens; every window gets the header.
    Chapter references in the lead-in and text are expanded with the chapter titles.
    """
    sec = unit if unit.tag in ("article", "annex") else unit.getparent()
    body = expand_chapter_refs(render_text(unit, 1), chapters)
    if not re.search(r"\w", body):
        return []  # '—————' placeholder of a deleted provision
    lead_in = unit.getprevious() if unit.tag == "point" else None
    while lead_in is not None and lead_in.tag != "subparagraph":
        lead_in = lead_in.getprevious()
    lead = f"{expand_chapter_refs(render_text(lead_in, 1), chapters)}\n" if lead_in is not None else ""
    header = f"{calc_path(sec)}\n{lead}" if unit is not sec else f"{calc_path(sec.getparent())}\n"

    budget = max_tokens - len(tokenizer(header)["input_ids"])  # header count includes special tokens
    if budget <= 2 * overlap:
        raise ValueError(f"max_tokens={max_tokens} leaves no room for text after the header of {unit.get('id')}")
    offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    texts = []
    for start in range(0, len(offsets), budget - overlap):
        window = offsets[start:start + budget]
        texts.append(header + body[window[0][0]:window[-1][1]])
        if start + budget >= len(offsets):
            break
    return texts


def build_law_chunks(xml_path: Path, model: SentenceTransformer, max_tokens: int = 512) -> Tuple[List, List]:
    root: etree._Element = etree.parse(str(xml_path)).getroot()
    chapters = {c.get("num"): (c.findtext("heading") or "").strip() for c in root.iter("chapter")}

    chunks = []
    sections = []
    sections_ids = set()
    units = []
    for sec in root.iter("article", "annex"):
        # short lists (Annex II indents) and articles amending other acts are split into useless fragments
        if sec.find("indent") is not None or re.match(r"Amendments? to (Regulation|Directive)", sec.findtext("heading") or ""):
            units.append(sec)
        else:
            units += [c for c in sec if c.tag in PART_TAGS]
    for unit in tqdm(units, desc="Calculating text... "):
        sec = unit if unit.tag in ("article", "annex") else unit.getparent()
        section_id = sec.get("id")

        if section_id not in sections_ids:
            sections.append({
                "section_id": section_id,
                "section_text": render_text(sec),
                "path": calc_path(sec),
            })
            sections_ids.add(section_id)

        for text_to_embed in make_texts_to_embed(unit, model.tokenizer, max_tokens, chapters):
            tokens_amt = len(model.tokenizer(text_to_embed)["input_ids"])
            chunks.append({
                "section_id": section_id,
                "unit_id": unit.get("id"),
                "type": sec.tag,
                "text_embed": text_to_embed,
                "tokens_amt": tokens_amt
            })
            
    return chunks, sections   

# --------------------------------- CREATING EMBEDDINGS ---------------------------------

def create_embeddings(model, batch_size, chunks) -> List:
    log.info("[Embedding %d chunks (batch size %d)...]", len(chunks), batch_size)
    start = time.perf_counter()
    
    sentences = [c["text_embed"] for c in chunks]
    embeddings = model.encode(sentences, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True,).astype(np.float32)
    
    seconds = time.perf_counter() - start
    log.info("[Embedded in %.1f s, array shape %s]", seconds, embeddings.shape)
    
    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding
    
    return chunks

# --------------------------------- DATABASE ---------------------------------

def create_db(db_path: Path, sections, chunks, settings: dict):
    """(Re)builds the database from scratch: sections, article/annex chunks and the settings it was built with."""
    log.info("[Creating database %s]", db_path)
    db_path.unlink(missing_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(db_path)
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    cursor = connection.cursor()

    cursor.execute(f"""
        CREATE TABLE {TABLE_SECTIONS} (
            section_id TEXT PRIMARY KEY,
            path TEXT,
            section_text TEXT
        );
    """)
    cursor.executemany(
        f"INSERT INTO {TABLE_SECTIONS} (section_id, path, section_text) VALUES (?, ?, ?);",
        [[s["section_id"], s["path"], s["section_text"]] for s in sections],
    )

    cursor.execute(f"""
        CREATE TABLE {TABLE_CHUNKS} (
            id INTEGER PRIMARY KEY,
            section_id TEXT REFERENCES {TABLE_SECTIONS},
            type TEXT,
            unit_id TEXT,
            text_embed TEXT,
            tokens_amt INTEGER,
            embedding BLOB
        );
    """)
    cursor.execute(f"CREATE INDEX idx_{TABLE_CHUNKS}_section ON {TABLE_CHUNKS}(section_id);")
    cursor.executemany(
        f"INSERT INTO {TABLE_CHUNKS} (section_id, type, unit_id, text_embed, tokens_amt, embedding) VALUES (?, ?, ?, ?, ?, ?);",
        [[c["section_id"], c["type"], c["unit_id"], c["text_embed"], c["tokens_amt"], c["embedding"].tobytes()] for c in chunks],
    )

    create_search_tables(connection, settings["dimension"])

    cursor.execute(f"CREATE TABLE {TABLE_SETTINGS} (key TEXT PRIMARY KEY, value TEXT);")
    cursor.executemany(f"INSERT INTO {TABLE_SETTINGS} (key, value) VALUES (?, ?);", [(k, json.dumps(v)) for k, v in settings.items()])

    connection.commit()
    connection.close()
    log.info("[Database created: %d sections, %d chunks]", len(sections), len(chunks))


def create_search_tables(connection: sqlite3.Connection, dimension: int):
    """Vector index (sqlite-vec, cosine) and full-text index (FTS5, for BM25) over the chunks table, keyed by chunks.id."""
    # VECTOR INDEX
    connection.execute(f"CREATE VIRTUAL TABLE {TABLE_CHUNKS}_vec USING vec0(embedding float[{dimension}] distance_metric=cosine);")
    connection.execute(f"INSERT INTO {TABLE_CHUNKS}_vec (rowid, embedding) SELECT id, embedding FROM {TABLE_CHUNKS};")
    
    # FTS5 INDEX (for BM25)
    connection.execute(f'''
                       CREATE VIRTUAL TABLE {TABLE_CHUNKS}_fts 
                       USING FTS5(text_embed, content='{TABLE_CHUNKS}', content_rowid='id', tokenize='porter unicode61');
                       ''')
    connection.execute(f"INSERT INTO {TABLE_CHUNKS}_fts({TABLE_CHUNKS}_fts) VALUES ('rebuild');")


# --------------------------------- CLI ---------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5", help="sentence-transformers model name or path (default: %(default)s)")
    ap.add_argument("--act-dir", type=Path, default=Path("data/xml"), help="directory containing the ia act xml files")
    ap.add_argument("--act-law-name", default="ai_act.en.xml", help="Name of the ai act xml file (law part)")
    ap.add_argument("--act-recitals-name", default="ai_act_recitals.en.xml", help="Name of the ai act xml file (recitals part)")
    ap.add_argument("--device", default=None, help="cpu, cuda, mps ... (default: auto)")
    ap.add_argument("--max-tokens", type=int, default=512, help="max tokens of a text to embed; longer ones are split (default: %(default)s)")
    ap.add_argument("--batch-size", type=int, default=4, help="encoding batch size (default: %(default)s)")
    ap.add_argument("--db-path", type=Path, default=Path("data/ai_act.db"), help="Path for database")

    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    
    for name in ("httpx", "httpx2", "sentence_transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)

    log.info("[Loading model %s]", args.model)
    model = SentenceTransformer(args.model, device=args.device)
    log.info("[Model loaded on %s, max_seq_length=%s, dimension=%s]",model.device, model.max_seq_length, model.get_embedding_dimension())
    
    chunks, sections = build_law_chunks(args.act_dir / args.act_law_name, model, args.max_tokens)
    chunks = create_embeddings(model, args.batch_size, chunks)
    
    create_db(args.db_path, sections, chunks, {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model,
        "dimension": model.get_embedding_dimension(),
        "normalized": True,
        "source_xml": str(args.act_dir / args.act_law_name),
        "max_tokens": args.max_tokens,
        "batch_size": args.batch_size,
        "n_sections": len(sections),
        "n_chunks_article": sum(c["type"] == "article" for c in chunks),
        "n_chunks_annex": sum(c["type"] == "annex" for c in chunks),
    })
    
    return 0


if __name__ == "__main__":
    sys.exit(main())