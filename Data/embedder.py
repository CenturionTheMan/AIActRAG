"""
Build one chunk per article / annex / recital from the AI Act XML, embed the chunks, and save them.

Outputs (in --out-dir, named after --name):
  <name>.chunks.jsonl     one JSON object per chunk: id, type, label, text, n_tokens
  <name>.embeddings.npy   float32 array, one row per chunk, same order as the .jsonl
  <name>.settings.json    how the embeddings were made (model, options, counts, date)

Examples:
  python embed_chunks.py
  python embed_chunks.py --model litillabs/litil-embed-0.6b --name litil
  python embed_chunks.py --batch-size 8 --preview art_5 anx_III -v
"""


from __future__ import annotations
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from typing import List
import numpy as np
from lxml import etree
import json
import sys
import logging
from pathlib import Path
import argparse
import time
from datetime import datetime, timezone


log = logging.getLogger("embed_chunks")

# MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
# ACT_XML_PATH = 'data/xml/ai_act.en.xml'
# OUT_CHUNKS_META_PATH = 'data/consolidated_chunks_meta.jsonl'
# OUT_CHUNKS_EMBEDDINGS_PATH = 'data/consolidated_chunks_embeddings.npy'
# BATCH_SIZE = 4


# model = SentenceTransformer(MODEL_NAME)
# root = etree.parse(ACT_XML_PATH).getroot()

############################## CHUNKING ##############################

def get_marker(element):
    num = element.get("num")
    if element.tag == "paragraph":
        return f"{num}. "
    if element.tag == "point":
        in_annex = any(a.tag == "annex" for a in element.iterancestors())
        if in_annex and num.replace(".", "").isdigit():
            return f"{num}. "
        return f"({num}) "
    if element.tag == "indent":
        return "- "
    return ""

def get_content(element, depth=0):
    lines = []
    for child in element:
        if child.tag == "text" and child.text:
            lines.append("  " * depth + get_marker(element) + child.text)
        elif child.tag in ("paragraph", "point", "subparagraph", "indent"):
            lines.extend(get_content(child, depth=depth+1))
    return lines
    

def get_header(element):
    parts = []
    for anc in element.iterancestors():
        if anc.tag in ("chapter", "section"):
            parts.insert(0, f"{anc.get('label')} {anc.findtext('heading') or ''}".strip())
    parts.append(f"{element.get('label')} {element.findtext('heading') or ''}".strip())
    return " > ".join(["EU AI Act"] + parts)


def build_chunks(xml_path: Path, unit_tags: list[str]) -> list[dict]:
    root = etree.parse(str(xml_path)).getroot()
    chunks = []
    for element in root.iter(*unit_tags):
        text = get_header(element) + "\n\n" + "\n".join(get_content(element))
        chunks.append({
            "id": element.get("id"),
            "type": element.tag,
            "label": element.get("label"),
            "text": text,
        })
    return chunks
    
    
############################## CLI ##############################
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", type=Path, default=Path("data/xml/ai_act.en.xml"), help="AI Act XML from download_ai_act.py (default: %(default)s)")
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B", help="sentence-transformers model name or path (default: %(default)s)")
    ap.add_argument("--name", default=None, help="output file prefix (default: model name without the organisation, e.g. Qwen3-Embedding-0.6B)")
    ap.add_argument("--out-dir", type=Path, default=Path("data/embeddings"), help="where to write the outputs (default: %(default)s)")
    ap.add_argument("--units", nargs="+", default=["article", "annex", "recital"],choices=["article", "annex", "recital"],help="which XML elements become chunks (default: all three)")
    ap.add_argument("--batch-size", type=int, default=4, help="encoding batch size (default: %(default)s)")
    ap.add_argument("--device", default=None, help="cpu, cuda, mps ... (default: auto)")
    ap.add_argument("--preview", nargs="*", default=[], metavar="ID",help="print the text of these chunks before embedding, e.g. --preview art_5 anx_III")
    ap.add_argument("--top-longest", type=int, default=5, help="log the N longest chunks (default: %(default)s)")
    ap.add_argument("--dry-run", action="store_true", help="build and check chunks, but do not embed or save")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return ap.parse_args(argv)



def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    name = args.name or args.model.rstrip("/").split("/")[-1]

    # 1. Chunks -----------------------------------------------------------
    if not args.xml.exists():
        log.error("XML not found: %s (run download_ai_act.py first)", args.xml)
        return 1
    
    log.info("Building chunks from %s (units: %s)", args.xml, ", ".join(args.units))
    chunks = build_chunks(args.xml, args.units)
    counts = {t: sum(c["type"] == t for c in chunks) for t in args.units}
    plural = {"article": "articles", "annex": "annexes", "recital": "recitals"}
    log.info("Built %d chunks: %s", len(chunks), ", ".join(f"{n} {plural[t]}" for t, n in counts.items()))
    if not chunks:
        log.error("No chunks built; check the XML")
        return 1

    for cid in args.preview:
        chunk = next((c for c in chunks if c["id"] == cid), None)
        if chunk is None:
            log.warning("Preview: no chunk with id %s", cid)
        else:
            log.info("Preview of %s:\n%s\n", cid, chunk["text"])

    # 2. Model and token counts ---------------------------------------------
    log.info("Loading model %s", args.model)
    model = SentenceTransformer(args.model, device=args.device)
    log.info("Model loaded on %s, max_seq_length=%s, dimension=%s",model.device, model.max_seq_length, model.get_sentence_embedding_dimension())

    for c in chunks:
        c["n_tokens"] = len(model.tokenizer(c["text"])["input_ids"])
    longest = sorted(chunks, key=lambda c: c["n_tokens"], reverse=True)
    log.info("Longest chunks (tokens): %s", ", ".join(f"{c['id']}={c['n_tokens']}" for c in longest[:args.top_longest]))
    too_long = [c for c in chunks if c["n_tokens"] > model.max_seq_length]
    if too_long:
        log.error("%d chunks exceed max_seq_length (%d) and would be truncated: %s", len(too_long), model.max_seq_length, ", ".join(c["id"] for c in too_long))
        return 1

    if args.dry_run:
        log.info("Dry run: stopping before embedding")
        return 0

    # 3. Embeddings -----------------------------------------------------------
    log.info("Embedding %d chunks (batch size %d)...", len(chunks), args.batch_size)
    start = time.perf_counter()
    embeddings = model.encode(
            [c["text"] for c in chunks],
            batch_size=args.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)
    seconds = time.perf_counter() - start
    log.info("Embedded in %.1f s, array shape %s", seconds, embeddings.shape)

    # 4. Save -------------------------------------------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = args.out_dir / f"{name}.chunks.jsonl"
    emb_path = args.out_dir / f"{name}.embeddings.npy"
    settings_path = args.out_dir / f"{name}.settings.json"

    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(emb_path, embeddings)
    settings = {
        "model": args.model,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_xml": str(args.xml),
        "units": args.units,
        "n_chunks": len(chunks),
        "dimension": int(embeddings.shape[1]),
        "normalized": True,
        "document_prompt": None,
        "max_seq_length": model.max_seq_length,
        "max_chunk_tokens": longest[0]["n_tokens"],
        "batch_size": args.batch_size,
        "encode_seconds": round(seconds, 1),
    }
    settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    log.info("Saved %s", chunks_path)
    log.info("Saved %s", emb_path)
    log.info("Saved %s", settings_path)
    return 0

def load(out_dir: str | Path, name: str) -> tuple[list[dict], np.ndarray, dict]:
    """Load chunks, embeddings and settings saved by this script."""
    out_dir = Path(out_dir)
    chunks = [json.loads(line) for line in open(out_dir / f"{name}.chunks.jsonl", encoding="utf-8")]
    embeddings = np.load(out_dir / f"{name}.embeddings.npy")
    settings = json.loads((out_dir / f"{name}.settings.json").read_text(encoding="utf-8"))
    assert len(chunks) == embeddings.shape[0], "chunks and embeddings are out of sync"
    return chunks, embeddings, settings


if __name__ == "__main__":
    sys.exit(main())