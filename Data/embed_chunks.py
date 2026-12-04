"""
Build one chunk per article / annex / recital from the AI Act XML, embed the chunks, and save them.

Outputs (in --out-dir, named after --name):
  <name>.chunks.jsonl     one JSON object per chunk: id, type, label, text, refs, cited_by, n_tokens
                          refs     = chunks this chunk points to (articles / annexes / recitals)
                          cited_by = chunks that point to this chunk
  <name>.refs.jsonl       one JSON object per <ref> in the XML (internal and external), with the
                          exact element it comes from and the element and chunk(s) it points to
  <name>.extra.jsonl      same format, for chunks that are stored but not embedded (--no-embed,
                          annexes by default), so they can be appended through refs
  <name>.embeddings.npy   float32 array, one row per chunk, same order as the .chunks.jsonl
  <name>.settings.json    how the embeddings were made (model, options, counts, date)

References are only stored, not embedded: the chunk text that gets embedded is unchanged.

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


############################## REFERENCES ##############################

CHUNK_TAGS = ("article", "annex", "recital")
GROUP_TAGS = ("chapter", "section")


def build_refs(xml_path: Path) -> list[dict]:
    """One edge per <ref> element inside an article, annex or recital.

    source          chunk id the reference is written in, e.g. art_6
    source_element  id of the paragraph / point / subparagraph / recital that holds it
    type            article, annex, chapter, section, external or external_act (from the XML)
    raw             the reference as written, e.g. "Article 5(1), first subparagraph, point (h)"
    target          element id it points to, e.g. art_5.par_1.pnt_h (None for external refs)
    target_chunks   chunk ids that target lies in; a chapter or section expands to its articles;
                    empty for external refs and for targets missing from the XML
    resolved        "true", "partial" or "false" as set by the XML converter
    wanted          finer element the converter could not find (only when resolved="partial")
    act             the other act, for external refs
    """
    root = etree.parse(str(xml_path)).getroot()
    by_id = {e.get("id"): e for e in root.iter() if e.get("id")}
    edges = []
    for ref in root.iter("ref"):
        holder = ref.getparent().getparent()  # <refs> sits inside a paragraph / point / ... / recital
        owner = holder if holder.tag in CHUNK_TAGS else next(
            (a for a in holder.iterancestors(*CHUNK_TAGS)), None)
        if owner is None:
            continue
        target = ref.get("target")
        edges.append({
            "source": owner.get("id"),
            "source_element": holder.get("id"),
            "type": ref.get("type"),
            "raw": ref.get("raw"),
            "target": target,
            "target_chunks": target_chunks(target, by_id),
            "resolved": ref.get("resolved"),
            "wanted": ref.get("wanted"),
            "act": ref.get("act"),
        })
    return edges


def target_chunks(target: str | None, by_id: dict) -> list[str]:
    """Chunk ids that an element id falls into."""
    if not target or target not in by_id:
        return []
    element = by_id[target]
    if element.tag in GROUP_TAGS:
        return [a.get("id") for a in element.iter("article")]
    chunk = element if element.tag in CHUNK_TAGS else next(element.iterancestors(*CHUNK_TAGS), None)
    return [chunk.get("id")] if chunk is not None else []


def attach_refs(chunks: list[dict], edges: list[dict], expand_groups: bool = False) -> int:
    """Add "refs" and "cited_by" (chunk ids, in document order of first mention) to every chunk.

    Self-references and links to chunks that were not built (see --units) are left out.
    Chapter / section references are left out unless expand_groups is set, because
    "Chapter III" alone would link to 44 articles. They stay in the edges either way.
    Returns the number of chunk-to-chunk links.
    """
    index = {c["id"]: i for i, c in enumerate(chunks)}
    refs = {c["id"]: {} for c in chunks}  # dicts keep insertion order and drop duplicates
    for e in edges:
        if e["source"] not in refs or (e["type"] in GROUP_TAGS and not expand_groups):
            continue
        for t in e["target_chunks"]:
            if t != e["source"] and t in index:
                refs[e["source"]][t] = None
    cited_by = {c["id"]: [] for c in chunks}
    for c in chunks:
        for t in refs[c["id"]]:
            cited_by[t].append(c["id"])
    for c in chunks:
        c["refs"] = list(refs[c["id"]])
        c["cited_by"] = cited_by[c["id"]]
    return sum(len(r) for r in refs.values())


def log_refs(edges: list[dict], n_links: int) -> None:
    internal = [e for e in edges if e["target"]]
    external = len(edges) - len(internal)
    by_resolved = {k: sum(e["resolved"] == k for e in internal) for k in ("true", "partial", "false")}
    log.info("Found %d references: %d internal (%s), %d to other acts; %d chunk-to-chunk links",
             len(edges), len(internal), ", ".join(f"{n} {k}" for k, n in by_resolved.items() if n),
             external, n_links)
    for e in internal:
        if not e["target_chunks"]:
            log.warning("Reference %r in %s points to %s, which is not in the XML",
                        e["raw"], e["source_element"], e["target"])


############################## CLI ##############################
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", type=Path, default=Path("data/xml/ai_act.en.xml"), help="AI Act XML from download_ai_act.py (default: %(default)s)")
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B", help="sentence-transformers model name or path (default: %(default)s)")
    ap.add_argument("--name", default=None, help="output file prefix (default: model name without the organisation, e.g. Qwen3-Embedding-0.6B)")
    ap.add_argument("--out-dir", type=Path, default=Path("data/embeddings"), help="where to write the outputs (default: %(default)s)")
    ap.add_argument("--units", nargs="+", default=["article", "annex", "recital"],choices=["article", "annex", "recital"],help="which XML elements become chunks (default: all three)")
    ap.add_argument("--no-embed", nargs="*", default=["annex"], choices=["article", "annex", "recital"], help="chunk types to store in <name>.extra.jsonl without embedding (default: annex; pass --no-embed with no value to embed everything)")
    ap.add_argument("--batch-size", type=int, default=4, help="encoding batch size (default: %(default)s)")
    ap.add_argument("--device", default=None, help="cpu, cuda, mps ... (default: auto)")
    ap.add_argument("--preview", nargs="*", default=[], metavar="ID",help="print the text of these chunks before embedding, e.g. --preview art_5 anx_III")
    ap.add_argument("--top-longest", type=int, default=5, help="log the N longest chunks (default: %(default)s)")
    ap.add_argument("--expand-groups", action="store_true", help="also link a chunk to every article of a chapter / section it cites, in the chunks' refs and cited_by")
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

    edges = build_refs(args.xml)
    n_links = attach_refs(chunks, edges, expand_groups=args.expand_groups)
    log_refs(edges, n_links)

    for cid in args.preview:
        chunk = next((c for c in chunks if c["id"] == cid), None)
        if chunk is None:
            log.warning("Preview: no chunk with id %s", cid)
        else:
            log.info("Preview of %s:\n%s\nrefs: %s\ncited_by: %s\n", cid, chunk["text"],
                     ", ".join(chunk["refs"]) or "-", ", ".join(chunk["cited_by"]) or "-")

    # 2. Model and token counts ---------------------------------------------
    log.info("Loading model %s", args.model)
    model = SentenceTransformer(args.model, device=args.device)
    log.info("Model loaded on %s, max_seq_length=%s, dimension=%s",model.device, model.max_seq_length, model.get_sentence_embedding_dimension())

    for c in chunks:
        c["n_tokens"] = len(model.tokenizer(c["text"])["input_ids"])
    to_embed = [c for c in chunks if c["type"] not in args.no_embed]
    extra = [c for c in chunks if c["type"] in args.no_embed]
    log.info("%d chunks to embed, %d stored without embedding (%s)", len(to_embed), len(extra), ", ".join(args.no_embed) or "none")
    if not to_embed:
        log.error("Nothing to embed; check --units and --no-embed")
        return 1
    longest = sorted(to_embed, key=lambda c: c["n_tokens"], reverse=True)
    log.info("Longest chunks to embed (tokens): %s", ", ".join(f"{c['id']}={c['n_tokens']}" for c in longest[:args.top_longest]))
    too_long = [c for c in to_embed if c["n_tokens"] > model.max_seq_length]
    if too_long:
        log.error("%d chunks exceed max_seq_length (%d) and would be truncated: %s", len(too_long), model.max_seq_length, ", ".join(c["id"] for c in too_long))
        return 1

    if args.dry_run:
        log.info("Dry run: stopping before embedding")
        return 0

    # 3. Embeddings -----------------------------------------------------------
    log.info("Embedding %d chunks (batch size %d)...", len(to_embed), args.batch_size)
    start = time.perf_counter()
    embeddings = model.encode(
            [c["text"] for c in to_embed],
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
    extra_path = args.out_dir / f"{name}.extra.jsonl"
    refs_path = args.out_dir / f"{name}.refs.jsonl"
    emb_path = args.out_dir / f"{name}.embeddings.npy"
    settings_path = args.out_dir / f"{name}.settings.json"

    for path, items in ((chunks_path, to_embed), (extra_path, extra)):
        with open(path, "w", encoding="utf-8") as f:
            for c in items:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(refs_path, "w", encoding="utf-8") as f:
        for e in edges:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    np.save(emb_path, embeddings)
    settings = {
        "model": args.model,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_xml": str(args.xml),
        "units": args.units,
        "no_embed": args.no_embed,
        "n_chunks": len(to_embed),
        "n_extra_chunks": len(extra),
        "dimension": int(embeddings.shape[1]),
        "normalized": True,
        "document_prompt": None,
        "max_seq_length": model.max_seq_length,
        "max_chunk_tokens": longest[0]["n_tokens"],
        "batch_size": args.batch_size,
        "encode_seconds": round(seconds, 1),
        "n_refs": len(edges),
        "n_chunk_links": n_links,
        "expand_groups": args.expand_groups,
    }
    settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    log.info("Saved %s", chunks_path)
    log.info("Saved %s", extra_path)
    log.info("Saved %s", refs_path)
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


def load_all_chunks(out_dir: str | Path, name: str) -> dict[str, dict]:
    """Every saved chunk, embedded or not, by id: for appending chunks found through refs."""
    out_dir = Path(out_dir)
    chunks = {}
    for path in (out_dir / f"{name}.chunks.jsonl", out_dir / f"{name}.extra.jsonl"):
        if path.exists():
            with open(path, encoding="utf-8") as f:
                chunks.update((c["id"], c) for c in map(json.loads, f))
    return chunks


def load_refs(out_dir: str | Path, name: str) -> list[dict]:
    """Load the reference edges saved by this script (one dict per <ref>)."""
    with open(Path(out_dir) / f"{name}.refs.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    sys.exit(main())