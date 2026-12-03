#!/usr/bin/env python3
"""
Download the AI Act sources for a RAG index and convert them to structured XML.

What it downloads
-----------------
  * AI Act, latest consolidated version (CELEX 02024R1689-YYYYMMDD), via the
    Publications Office "Cellar" API, with EUR-Lex as a fallback
  * AI Act, original OJ text (CELEX 32024R1689), used only for its recitals,
    which consolidated texts leave out (skip with --no-recitals)
  * Commission Guidelines on the definition of an AI system (PDF)
  * Commission Guidelines on prohibited AI practices (PDF)

Output layout
-------------
  <out>/
    manifest.json                       sources, versions, hashes, parse reports
    raw/ai_act_consolidated.en.html     as served
    raw/ai_act_original.en.html         as served (recitals source)
    raw/<guideline>.en.pdf              as served
    xml/ai_act.en.xml                   chapters > sections > articles > paragraphs > points,
                                        annexes, recitals; every text node with its <refs>
    xml/<guideline>.en.xml              sections > numbered paragraphs, with <refs>
                                        resolved against the act XML

The XML format is described in aiact_xml.py.

Usage
-----
  pip install requests beautifulsoup4 lxml pypdf
  python download_ai_act.py
  python download_ai_act.py --consolidated-celex 02024R1689-20260727
  python download_ai_act.py --reparse          # rebuild XML from files in raw/, no downloads
  python download_ai_act.py --no-recitals --skip-guidance

If EUR-Lex blocks the script (bot challenge), save the pages from a browser
into <out>/raw/ under the names above and run with --reparse.

Reuse / attribution
-------------------
EU legal texts may be reused provided the source is acknowledged and changes
are indicated. Only the Official Journal of the EU is authentic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import aiact_xml

log = logging.getLogger("download_ai_act")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

CELLAR_CELEX_URL = "https://publications.europa.eu/resource/celex/{celex}"
CELLAR_SPARQL_URL = "https://publications.europa.eu/webapi/rdf/sparql"
EURLEX_HTML_URL = "https://eur-lex.europa.eu/legal-content/{lang}/TXT/HTML/?uri=CELEX:{celex}"
EURLEX_PAGE_URL = "https://eur-lex.europa.eu/legal-content/{lang}/TXT/?uri=CELEX:{celex}"

LANG = "en"
LANG_CODES = {"cellar": "eng", "eurlex": "EN"}

AI_ACT_BASE_CELEX = "32024R1689"
AI_ACT_CONSOLIDATED_PREFIX = "02024R1689"

ATTRIBUTION = (
    "Source: EUR-Lex / Publications Office of the European Union, (c) European Union. "
    "Texts were downloaded and converted to structured XML for search. "
    "Only the Official Journal of the European Union is authentic."
)


@dataclass
class GuidanceDoc:
    doc_id: str
    title: str
    # Tried in order: direct PDF URLs first, then landing pages to scan for the English PDF link.
    pdf_urls: list[str] = field(default_factory=list)
    landing_pages: list[str] = field(default_factory=list)


GUIDANCE_DOCS = [
    GuidanceDoc(
        doc_id="guidelines_ai_system_definition",
        title="Commission Guidelines on the definition of an artificial intelligence system (AI Act)",
        pdf_urls=[
            "https://ai-act-service-desk.ec.europa.eu/sites/default/files/2025-08/"
            "commission_guidelines_on_the_definition_of_an_artificial_intelligence_system_"
            "established_by_regulation_eu_20241689_ai_actenglish_nf2skcqfrtjdfggjavcodopcwz4_112455.PDF",
        ],
        landing_pages=[
            "https://digital-strategy.ec.europa.eu/en/library/"
            "commission-publishes-guidelines-ai-system-definition-facilitate-first-ai-acts-rules-application",
        ],
    ),
    GuidanceDoc(
        doc_id="guidelines_prohibited_practices",
        title="Commission Guidelines on prohibited artificial intelligence practices (AI Act)",
        landing_pages=[
            "https://digital-strategy.ec.europa.eu/en/library/"
            "commission-publishes-guidelines-prohibited-artificial-intelligence-ai-practices-defined-ai-act",
            "https://digital-strategy.ec.europa.eu/en/pages/ai-act-guidelines-prohibitions",
        ],
    ),
]


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

class DownloadError(RuntimeError):
    pass


def make_session(contact: str | None) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),  # never retry the (slow) SPARQL POST
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    ua = "ActRAG-downloader/2.0 (+personal research project)"
    if contact:
        ua += f" contact: {contact}"
    session.headers["User-Agent"] = ua
    return session


def is_waf_challenge(resp: requests.Response) -> bool:
    """EUR-Lex sits behind AWS WAF, which answers scripts with a JS challenge."""
    if resp.headers.get("x-amzn-waf-action"):
        return True
    if resp.status_code in (202, 405) and len(resp.content) < 10_000:
        return True
    head = resp.text[:5000] if "text" in resp.headers.get("Content-Type", "") else ""
    return "awswaf" in head or "challenge.js" in head


# --------------------------------------------------------------------------
# Cellar: content negotiation by CELEX
# --------------------------------------------------------------------------

def _pick_from_multiple_choices(resp: requests.Response) -> str | None:
    """Cellar answers 300 Multiple Choices when a work has several content
    streams; the body lists them as links. Prefer (x)html streams."""
    soup = BeautifulSoup(resp.text, "html.parser")
    links = [urljoin(resp.url, a["href"]) for a in soup.find_all("a", href=True)]
    if not links:
        return None
    for pattern in (r"\.x?html?$", r"DOC_\d+$", r"xhtml|html"):
        for link in links:
            if re.search(pattern, link, flags=re.IGNORECASE):
                return link
    return links[0]


def fetch_legal_html(session: requests.Session, celex: str) -> tuple[str, str]:
    """Return (html, source_url) for a CELEX number."""
    cellar_url = CELLAR_CELEX_URL.format(celex=celex)
    headers = {"Accept": "application/xhtml+xml, text/html;q=0.9", "Accept-Language": LANG_CODES["cellar"]}
    page_url = EURLEX_PAGE_URL.format(lang=LANG_CODES["eurlex"], celex=celex)

    try:
        resp = session.get(cellar_url, headers=headers, timeout=(10, 60), allow_redirects=True)
        if resp.status_code == 300:
            choice = _pick_from_multiple_choices(resp)
            if choice:
                log.debug("Cellar offered several streams, picking %s", choice)
                resp = session.get(choice, headers=headers, timeout=(10, 60))
        if resp.ok and "html" in resp.headers.get("Content-Type", "").lower():
            return resp.text, page_url
        log.warning("Cellar returned HTTP %s (%s) for %s", resp.status_code, resp.headers.get("Content-Type"), celex)
    except requests.RequestException as exc:
        log.warning("Cellar request failed for %s: %s", celex, exc)

    # Fallback: the public EUR-Lex HTML endpoint. Often blocked for scripts.
    eurlex_url = EURLEX_HTML_URL.format(lang=LANG_CODES["eurlex"], celex=celex)
    resp = session.get(eurlex_url, timeout=(10, 60))
    if is_waf_challenge(resp):
        raise DownloadError(
            f"EUR-Lex served a bot challenge for {celex} and Cellar failed. Open {eurlex_url} "
            f"in a browser, save it into the raw/ folder and rerun with --reparse."
        )
    if not resp.ok:
        raise DownloadError(f"HTTP {resp.status_code} for {eurlex_url}")
    return resp.text, page_url


# --------------------------------------------------------------------------
# Cellar SPARQL: find the latest consolidated version
# --------------------------------------------------------------------------

CONSOLIDATED_QUERY = """
PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
SELECT DISTINCT ?celex WHERE {{
  ?work cdm:resource_legal_id_celex ?celex .
  FILTER(STRSTARTS(STR(?celex), "{prefix}-"))
}}
"""


def latest_consolidated_celex(session: requests.Session, prefix: str) -> str | None:
    """Return the most recent consolidated CELEX (0YYYYRNNNN-YYYYMMDD), or None."""
    log.info("Looking up the latest consolidated version (max ~45 s)...")
    try:
        resp = session.post(
            CELLAR_SPARQL_URL,
            data={"query": CONSOLIDATED_QUERY.format(prefix=prefix)},
            headers={"Accept": "application/sparql-results+json"},
            timeout=(10, 45),
        )
        resp.raise_for_status()
        rows = resp.json()["results"]["bindings"]
    except (requests.RequestException, ValueError, KeyError) as exc:
        log.warning("SPARQL lookup of consolidated versions failed: %s", exc)
        return None
    versions = sorted(
        {r["celex"]["value"] for r in rows if re.fullmatch(rf"{prefix}-\d{{8}}", r["celex"]["value"])},
        reverse=True,
    )
    if not versions:
        return None
    log.info("Found %d consolidated versions, latest: %s", len(versions), versions[0])
    return versions[0]


def consolidated_date(celex: str | None) -> str | None:
    match = re.search(r"-(\d{4})(\d{2})(\d{2})$", celex or "")
    return "-".join(match.groups()) if match else None


# --------------------------------------------------------------------------
# Guidance PDFs
# --------------------------------------------------------------------------

def find_english_pdf_link(html: str, base_url: str) -> str | None:
    """Commission library pages list one 'Download' link per language,
    each next to a label ending in '(English)', '(German)' and so on."""
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        href = a["href"]
        looks_like_file = (
            href.lower().endswith(".pdf")
            or "redirection/document" in href
            or "download" in a.get_text(" ", strip=True).lower()
        )
        if not looks_like_file:
            continue
        context = a.get_text(" ", strip=True)
        parent = a.parent
        for _ in range(3):
            if parent is None:
                break
            context = parent.get_text(" ", strip=True)
            if "(English)" in context:
                break
            parent = parent.parent
        if "(English)" in context and context.count("(") <= 3:
            return urljoin(base_url, href)
    return None


def fetch_guidance_pdf(session: requests.Session, doc: GuidanceDoc) -> tuple[bytes, str]:
    for url in doc.pdf_urls:
        try:
            resp = session.get(url, timeout=(10, 120))
            if resp.ok and resp.content[:4] == b"%PDF":
                return resp.content, url
            log.warning("Direct PDF URL did not return a PDF (HTTP %s): %s", resp.status_code, url)
        except requests.RequestException as exc:
            log.warning("Direct PDF download failed: %s", exc)

    for page in doc.landing_pages:
        try:
            resp = session.get(page, timeout=(10, 60))
            resp.raise_for_status()
        except requests.RequestException as exc:
            log.warning("Could not open landing page %s: %s", page, exc)
            continue
        link = find_english_pdf_link(resp.text, page)
        if not link:
            log.warning("No English PDF link found on %s", page)
            continue
        pdf = session.get(link, timeout=(10, 120))
        if pdf.ok and pdf.content[:4] == b"%PDF":
            return pdf.content, link
        log.warning("Link %s did not return a PDF (HTTP %s)", link, pdf.status_code)

    raise DownloadError(
        f"Could not download '{doc.title}'. Download the English PDF from "
        f"{(doc.landing_pages or doc.pdf_urls)[0]}, save it as raw/{doc.doc_id}.en.pdf and rerun with --reparse."
    )


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)


def load_manifest(out: Path) -> dict:
    p = out / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def find_saved_consolidated(raw: Path, manifest: dict) -> str | None:
    """CELEX of the consolidated text already in raw/, from the old manifest."""
    for d in manifest.get("sources", []):
        if d.get("doc_id") == "ai_act_consolidated":
            return d.get("celex")
    return None


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data"), help="output folder (default: data)")
    parser.add_argument("--consolidated-celex", help="force a consolidated version, e.g. 02024R1689-20260727")
    parser.add_argument("--no-recitals", action="store_true", help="do not fetch the original OJ text for recitals")
    parser.add_argument("--skip-guidance", action="store_true", help="do not download Commission guidelines")
    parser.add_argument("--reparse", action="store_true", help="no downloads; rebuild XML from files in raw/")
    parser.add_argument("--contact", help="e-mail added to the User-Agent (polite for public APIs)")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between requests (default: 1)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    raw_dir, xml_dir = args.out / "raw", args.out / "xml"
    old = load_manifest(args.out)
    session = None if args.reparse else make_session(args.contact)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest: dict = {
        "retrieved_at": old.get("retrieved_at") if args.reparse else now,
        "parsed_at": now,
        "attribution": ATTRIBUTION,
        "sources": [],
        "outputs": [],
        "errors": [],
    }
    old_sources = {d["doc_id"]: d for d in old.get("sources", [])}

    def get_source(doc_id: str, filename: str, fetch) -> tuple[bytes | None, dict | None]:
        """Download (or, with --reparse, read from raw/) one source file."""
        path = raw_dir / filename
        if args.reparse:
            if not path.exists():
                manifest["errors"].append({"doc_id": doc_id, "error": f"{path} not found"})
                return None, None
            data = path.read_bytes()
            info = dict(old_sources.get(doc_id, {"doc_id": doc_id}))
            info.update(file=str(path.relative_to(args.out)), sha256=sha256(data))
            manifest["sources"].append(info)
            return data, info
        try:
            data, info = fetch()
        except (DownloadError, requests.RequestException) as exc:
            log.error("%s", exc)
            manifest["errors"].append({"doc_id": doc_id, "error": str(exc)})
            return None, None
        write(path, data)
        info.update(doc_id=doc_id, file=str(path.relative_to(args.out)), sha256=sha256(data))
        manifest["sources"].append(info)
        time.sleep(args.delay)
        return data, info

    # 1. Consolidated AI Act -------------------------------------------------
    cons_celex = args.consolidated_celex or (
        find_saved_consolidated(raw_dir, old) if args.reparse else latest_consolidated_celex(session, AI_ACT_CONSOLIDATED_PREFIX)
    )
    if not cons_celex:
        msg = ("Could not determine the latest consolidated version. Find it on "
               "https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng ('Current consolidated version') "
               "and rerun with --consolidated-celex 02024R1689-YYYYMMDD.")
        log.error(msg)
        manifest["errors"].append({"doc_id": "ai_act_consolidated", "error": msg})
        write(args.out / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        return 1

    def fetch_cons():
        log.info("Downloading consolidated AI Act (CELEX %s)", cons_celex)
        html, url = fetch_legal_html(session, cons_celex)
        return html.encode("utf-8"), {
            "title": f"Regulation (EU) 2024/1689 (AI Act), consolidated text as of {consolidated_date(cons_celex)}",
            "kind": "consolidated", "celex": cons_celex, "version_date": consolidated_date(cons_celex),
            "lang": LANG, "source_url": url,
        }

    cons_html, cons_info = get_source("ai_act_consolidated", f"ai_act_consolidated.{LANG}.html", fetch_cons)
    if cons_info and args.consolidated_celex:
        cons_info.update(celex=cons_celex, version_date=consolidated_date(cons_celex))

    # 2. Original OJ text, for recitals only --------------------------------
    orig_html = None
    if not args.no_recitals:
        def fetch_orig():
            log.info("Downloading original OJ text for recitals (CELEX %s)", AI_ACT_BASE_CELEX)
            html, url = fetch_legal_html(session, AI_ACT_BASE_CELEX)
            return html.encode("utf-8"), {
                "title": "Regulation (EU) 2024/1689 (AI Act), as published in the OJ (used for recitals only)",
                "kind": "original", "celex": AI_ACT_BASE_CELEX, "lang": LANG, "source_url": url,
            }
        orig_html, _ = get_source("ai_act_original", f"ai_act_original.{LANG}.html", fetch_orig)

    # 3. Act XML --------------------------------------------------------------
    act_ids: set[str] | None = None
    if cons_html:
        meta = {
            "celex": cons_info.get("celex"), "version_date": cons_info.get("version_date"),
            "lang": LANG, "source_url": cons_info.get("source_url"),
            "retrieved_at": manifest["retrieved_at"], "attribution": ATTRIBUTION,
        }
        rec_meta = {
            "source_celex": AI_ACT_BASE_CELEX,
            "note": "Recitals of the original 2024 text. Consolidated versions do not contain recitals, "
                    "and these are not updated by later amendments; article numbers they cite follow the original text.",
        }
        root, report = aiact_xml.parse_act_html(
            cons_html.decode("utf-8"), meta, orig_html.decode("utf-8") if orig_html else None, rec_meta)
        xml_path = xml_dir / f"ai_act.{LANG}.xml"
        xml_path.parent.mkdir(parents=True, exist_ok=True)
        aiact_xml.write_xml(root, xml_path)
        act_ids = {e.get("id") for e in root.iter() if e.get("id")}
        manifest["outputs"].append({"doc_id": "ai_act", "file": str(xml_path.relative_to(args.out)), "report": report})
        log.info("Act XML: %d chapters, %d articles, %d annexes, %d recitals",
                 report["chapters"], report["articles"], report["annexes"], report["recitals"])
        for w in report["warnings"]:
            log.warning("Act check: %s", w)

    # 4. Guidelines -----------------------------------------------------------
    if not args.skip_guidance:
        for gdoc in GUIDANCE_DOCS:
            def fetch_pdf(gdoc=gdoc):
                log.info("Downloading %s", gdoc.doc_id)
                pdf, url = fetch_guidance_pdf(session, gdoc)
                return pdf, {"title": gdoc.title, "kind": "guidance", "binding": False, "lang": LANG, "source_url": url}
            pdf, info = get_source(gdoc.doc_id, f"{gdoc.doc_id}.{LANG}.pdf", fetch_pdf)
            if pdf is None:
                continue
            try:
                pages = aiact_xml.pdf_pages(pdf)
            except Exception as exc:  # pypdf raises many error types on bad files
                log.error("Could not read %s: %s", gdoc.doc_id, exc)
                manifest["errors"].append({"doc_id": gdoc.doc_id, "error": f"PDF text extraction failed: {exc}"})
                continue
            meta = {"doc_id": gdoc.doc_id, "title": gdoc.title, "binding": "false", "lang": LANG,
                    "source_url": info.get("source_url"), "retrieved_at": manifest["retrieved_at"],
                    "refs_resolved_against": cons_info.get("celex") if cons_info else None}
            root, report = aiact_xml.parse_guidance_pages(pages, meta, act_ids)
            xml_path = xml_dir / f"{gdoc.doc_id}.{LANG}.xml"
            aiact_xml.write_xml(root, xml_path)
            manifest["outputs"].append({"doc_id": gdoc.doc_id, "file": str(xml_path.relative_to(args.out)), "report": report})
            log.info("%s XML: %s", gdoc.doc_id, report)

    write(args.out / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    ok, failed = len(manifest["outputs"]), len(manifest["errors"])
    log.info("Done: %d XML files, %d problems. Manifest: %s", ok, failed, args.out / "manifest.json")
    return 0 if ok and not failed else (1 if not ok else 2)


if __name__ == "__main__":
    sys.exit(main())