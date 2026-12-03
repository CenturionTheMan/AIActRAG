#!/usr/bin/env python3
"""
Turn AI Act HTML (EUR-Lex / Cellar) and Commission guidance PDFs into
structured XML for chunking.

Act XML (one file):

  <act celex=".." version_date=".." source_url="..">
    <title>..</title>
    <amendments><amendment code="M1">Regulation (EU) 2026/..</amendment></amendments>
    <recitals source_celex="32024R1689" note="..">        (optional)
      <recital id="rct_1" num="1" label="Recital 1"><text/><refs/></recital>
    </recitals>
    <chapter id="cpt_III" num="III" label="Chapter III">
      <heading>HIGH-RISK AI SYSTEMS</heading>
      <section id="cpt_III.sct_2" num="2" label="Chapter III, Section 2">
        <heading>..</heading>
        <article id="art_10" num="10" label="Article 10" amended_by="M1">
          <heading>Data and data governance</heading>
          <paragraph id="art_10.par_3" num="3" label="Article 10(3)">
            <text>..</text>
            <refs><ref type="article" target="art_9" resolved="true" raw="Article 9"/></refs>
            <point id="art_10.par_3.pnt_a" num="a" label="Article 10(3)(a)">..</point>
            <subparagraph id="art_10.par_3.sub_2" num="2" ..>..</subparagraph>
          </paragraph>
        </article>
      </section>
    </chapter>
    <closing>..</closing>
    <annex id="anx_III" num="III" label="Annex III">
      <heading>..</heading>
      <point id="anx_III.pnt_1" num="1" ..><point id="anx_III.pnt_1.pnt_a" ../></point>
    </annex>
  </act>

Every element with text has its own <text> (only its own words, not its
children's) and, if it cites anything, a <refs> list. Internal refs carry
a `target` id that exists in the same file when resolved="true".

Usage as a script (re-parse saved files):
  python aiact_xml.py act  saved.html  out.xml --celex 02024R1689-20260727
  python aiact_xml.py act  saved.html  out.xml --recitals-html original.html
  python aiact_xml.py guidance file.pdf out.xml --act-xml out.xml
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from lxml import etree

# ==========================================================================
# 1. HTML -> flat list of text blocks
# ==========================================================================

BLOCK_TAGS = {
    "p", "div", "table", "tbody", "thead", "tfoot", "tr", "td", "th", "li", "ul", "ol",
    "h1", "h2", "h3", "h4", "h5", "h6", "dl", "dt", "dd", "section", "article",
    "blockquote", "figure", "body", "main", "header", "footer", "caption", "col", "colgroup",
}
SKIP_TAGS = {"script", "style", "noscript", "head", "img", "hr", "nav", "button", "form", "svg"}

MOD_OPEN = "►"   # ►
MOD_CLOSE = "◄"  # ◄
MOD_BLOCK = "▼"  # ▼


@dataclass
class Block:
    text: str          # cleaned text
    raw: str           # text before amendment markers were stripped
    classes: str = ""


def _norm_ws(s: str) -> str:
    s = s.replace("\xa0", " ").replace(" ", " ").replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


def _strip_mods(s: str) -> str:
    s = re.sub(rf"[{MOD_OPEN}{MOD_BLOCK}]\s?[A-Z]\d*\b\s?", "", s)
    s = s.replace(MOD_CLOSE, "")
    # Footnote numbers are removed above; drop the empty "( )" they leave behind.
    s = re.sub(r"\s*\(\s*\)", "", s)
    return _norm_ws(s)


def _remove_noise(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(SKIP_TAGS):
        tag.decompose()
    for c in soup.find_all(string=lambda x: isinstance(x, Comment)):
        c.extract()
    # Footnotes and footnote call-outs ("oj-note", "oj-note-tag", "footnote"...).
    for tag in soup.find_all(lambda t: "note" in " ".join(t.get("class") or []).lower()):
        if tag.parent is not None:  # not already removed with an ancestor
            tag.decompose()
    for a in soup.find_all("a", href=True):
        if a["href"].startswith("#nt"):
            a.decompose()
    for sup in soup.find_all(["sup", "span"]):
        if sup.parent is None:  # already removed with an ancestor
            continue
        cls = " ".join(sup.get("class") or [])
        if not (sup.name == "sup" or "super" in cls):
            continue
        content = sup.get_text()
        if not re.fullmatch(r"\s*\(?\d+\)?\s*", content):
            continue
        if _is_exponent(sup, content):
            # "10<sup>25</sup>" -> "10^25". Without this the exponent was dropped
            # as if it were a footnote number and Article 51(2) read "greater than 10".
            sup.replace_with("^" + content.strip())
        else:
            sup.decompose()


def _is_exponent(sup: Tag, content: str) -> bool:
    """Tell a power ("10<sup>25</sup>") from a footnote call-out ("…2016/943<sup>(1)</sup>").

    A footnote call-out is in parentheses, sits inside a link, or is wrapped in
    "( … )" by the surrounding text. Only powers of ten are treated as exponents,
    so a bare footnote number after an act number ("2019/1020<sup>1</sup>") is
    still removed."""
    if "(" in content or ")" in content:
        return False
    if sup.find_parent("a") is not None:
        return False
    prev = sup.find_previous(string=True)
    nxt = sup.find_next(string=True)
    prev_s = str(prev) if prev is not None else ""
    next_s = str(nxt) if nxt is not None else ""
    if prev_s.rstrip().endswith("(") or next_s.lstrip().startswith(")"):
        return False
    return bool(re.search(r"(?<![\d/.,])10$", prev_s))  # "10" right before, no space


def _has_block_desc(tag: Tag) -> bool:
    return tag.find(BLOCK_TAGS) is not None


def html_to_blocks(html: str) -> list[Block]:
    soup = BeautifulSoup(html, "lxml")
    _remove_noise(soup)
    root = soup.body or soup
    blocks: list[Block] = []

    def flush(buf: list[str], cls: str) -> None:
        raw = _norm_ws("".join(buf))
        if raw:
            blocks.append(Block(_strip_mods(raw), raw, cls))

    def walk(el: Tag) -> None:
        el_cls = " ".join(el.get("class") or [])
        buf: list[str] = []
        for ch in el.children:
            if isinstance(ch, NavigableString):
                buf.append(str(ch))
            elif not isinstance(ch, Tag):
                continue
            elif ch.name == "br":
                flush(buf, el_cls)
                buf = []
            elif ch.name in BLOCK_TAGS or _has_block_desc(ch):
                flush(buf, el_cls)
                buf = []
                if _has_block_desc(ch):
                    walk(ch)
                else:
                    flush([ch.get_text()], " ".join(ch.get("class") or []))
            else:
                # inline element; keep a space after marker spans like "1."
                buf.append(ch.get_text())
                if "no-parag" in " ".join(ch.get("class") or []):
                    flush(buf, el_cls)
                    buf = []
        flush(buf, el_cls)

    walk(root)
    return _merge_marker_blocks(blocks)


# A block that is only a marker, e.g. the "(a)" cell of an OJ table or the
# "1." span of a consolidated paragraph, gets glued to the next block.
MARKER_ONLY = re.compile(r"^(?:\d+[a-z]{0,2}\.|\d+(?:\.\d+)+\.?|\([0-9a-z]{1,5}\)|[—–-])$")


def _merge_marker_blocks(blocks: list[Block]) -> list[Block]:
    out: list[Block] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if MARKER_ONLY.match(b.text) and i + 1 < len(blocks) and not _is_mod_block(blocks[i + 1]):
            n = blocks[i + 1]
            out.append(Block(f"{b.text} {n.text}", f"{b.raw} {n.raw}", n.classes))
            i += 2
            continue
        out.append(b)
        i += 1
    return out


def _is_mod_block(b: Block) -> bool:
    return bool(re.fullmatch(rf"[{MOD_BLOCK}{MOD_OPEN}]\s*[A-Z]\d*", b.raw))


# ==========================================================================
# 2. References
# ==========================================================================

PAREN = r"\((?:\d+[a-z]{0,2}|[a-z]{1,4})\)"
ITEM = rf"(?:\d+[a-z]{{0,2}}(?:{PAREN})*|(?:{PAREN})+)"
SEP = r"(?:\s*,\s*(?:and\s+|or\s+)?|\s+and/or\s+|\s+and\s+|\s+or\s+|\s+to\s+)"
LIST = rf"{ITEM}(?:{SEP}{ITEM})*"
ROMAN_NUM = r"[IVXLC]+[a-z]?\b"
SUBPAR = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last)\s+subparagraph"

ACT = (
    r"(?:Council\s+|Commission\s+)?(?:Implementing\s+|Delegated\s+)?"
    r"(?:Regulation|Directive|Decision|Framework\s+Decision)\s*"
    r"(?:\((?:EU|EC|EEC|Euratom|EU,\s*Euratom)\)\s*)?(?:No\s*)?\d{2,4}/\d+(?:/(?:EU|EC|EEC|JHA|CFSP))?"
)
OTHER_ACT = (
    r"Treaty\s+on\s+(?:European\s+Union|the\s+Functioning\s+of\s+the\s+European\s+Union)|TFEU|TEU"
    r"|Charter(?:\s+of\s+Fundamental\s+Rights(?:\s+of\s+the\s+European\s+Union)?)?"
    r"|GDPR|LED|EUDPR|DSA|DMA|NIS2"
)
RE_ACT = re.compile(ACT)
RE_EXTERNAL_TAIL = re.compile(
    rf"^\s*,?\s*(?:of|to|in)?\s*(?:the\s+)?(?P<act>{ACT}|{OTHER_ACT}|that\s+(?:Regulation|Directive|Decision))"
)
RE_THIS_REG = re.compile(r"^\s*,?\s*(?:of|to)\s+this\s+Regulation|^\s*,?\s*(?:of\s+the\s+)?AI\s+Act")

RE_ARTICLE_REF = re.compile(
    rf"(?:(?P<pkw>[Pp]oints?|[Pp]aragraphs?)\s+(?P<plist>{LIST})\s+of\s+(?:the\s+{SUBPAR}\s+of\s+)?)?"
    rf"\bArticles?\s+(?P<alist>\d+[a-z]{{0,2}}(?:{PAREN})*(?:{SEP}(?:Articles?\s+)?{ITEM})*)"
    rf"(?P<suffix>(?:\s*,\s*(?:{SUBPAR}|points?\s+{LIST}))*)"
)
RE_ANNEX_REF = re.compile(
    rf"(?:(?P<pkw>[Pp]oints?|Sections?|Parts?)\s+(?P<plist>[A-Z0-9]+(?:{PAREN})*|{LIST})\s+of\s+)?"
    rf"\bAnnex(?:es)?\s+(?P<alist>{ROMAN_NUM}(?:{SEP}{ROMAN_NUM})*)"
    rf"(?P<suffix>(?:\s*,\s*(?:(?:Section|Part)\s+[A-Z0-9]+|points?\s+{LIST}))*)"
)
RE_CHAPTER_REF = re.compile(
    rf"(?:Section\s+(?P<sct1>\d+)\s+of\s+)?\bChapter\s+(?P<cpt>{ROMAN_NUM}|this)(?:\s*,\s*Section\s+(?P<sct2>\d+))?"
)
RE_SECTION_THIS = re.compile(r"\bSection\s+(?P<sct>\d+)\s+of\s+this\s+Chapter")
RE_REL_PARAGRAPH = re.compile(
    rf"(?:[Pp]oints?\s+(?P<plist>{LIST})\s+of\s+(?:the\s+{SUBPAR}\s+of\s+)?)?\b[Pp]aragraphs?\s+(?P<alist>{LIST})"
    rf"(?:\s*,\s*{SUBPAR})?(?:\s*,\s*points?\s+(?P<slist>{LIST}))?"
)
RE_REL_POINT = re.compile(rf"\b[Pp]oints?\s+(?P<plist>{LIST})")
RE_RECITAL_REF = re.compile(r"\b[Rr]ecitals?\s+\(?(?P<n>\d+)\)?")

ROMANS = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv"}


def _groups_of(item: str) -> tuple[str | None, list[str]]:
    m = re.match(r"(\d+[a-z]{0,2})?((?:\([^)]+\))*)$", item.strip())
    if not m:
        return None, []
    return m.group(1), re.findall(r"\(([^)]+)\)", m.group(2))


def _gkind(g: str) -> str:
    if re.fullmatch(r"\d+[a-z]{0,2}", g):
        return "num"
    if g in ROMANS:
        return "roman"
    return "letter"


def _split_list(s: str) -> list[tuple[str, str]]:
    """'6(1) and (2), 9 to 11' -> [(item, sep_before), ...]"""
    s = re.sub(r"\bArticles?\s+", "", s)
    parts = re.split(rf"({SEP})", s)
    out, sep = [], ""
    for p in parts:
        if not p:
            continue
        if re.fullmatch(SEP, p):
            sep = "to" if re.search(r"\bto\b", p) else ","
        else:
            out.append((p.strip(), sep))
            sep = ""
    return out


def _expand(items: list[tuple[str, str]]) -> list[tuple[str | None, list[str]]]:
    """Resolve bare '(2)' continuations and 'X to Y' ranges."""
    res: list[tuple[str | None, list[str]]] = []
    for item, sep in items:
        num, groups = _groups_of(item)
        if num is None and res:
            # "Article 6(1) and (2)": replace groups from the matching level
            pnum, pgroups = res[-1]
            k = next((i for i, g in enumerate(pgroups) if _gkind(g) == _gkind(groups[0])), len(pgroups))
            new = (pnum, pgroups[:k] + groups)
        else:
            new = (num, groups)
        if sep == "to" and res:
            res.extend(_range(res[-1], new))
        res.append(new)
    return res


def _range(a, b):
    an, ag = a
    bn, bg = b
    if not ag and not bg and an and bn and an.isdigit() and bn.isdigit():
        return [(str(i), []) for i in range(int(an) + 1, int(bn))]
    if an == bn and len(ag) == len(bg) and ag and ag[:-1] == bg[:-1]:
        x, y = ag[-1], bg[-1]
        if len(x) == 1 and len(y) == 1 and x.isalpha() and y.isalpha() and _gkind(x) == "letter":
            return [(an, ag[:-1] + [chr(c)]) for c in range(ord(x) + 1, ord(y))]
        if x.isdigit() and y.isdigit():
            return [(an, ag[:-1] + [str(c)]) for c in range(int(x) + 1, int(y))]
    return []


def _id_suffix(groups: list[str], first_num_is: str = "par") -> list[str]:
    parts = []
    for i, g in enumerate(groups):
        if _gkind(g) == "num" and i == 0 and first_num_is == "par":
            parts.append(f"par_{g}")
        else:
            parts.append(f"pnt_{g}")
    return parts


@dataclass
class Ref:
    type: str
    raw: str
    candidates: list[str] = field(default_factory=list)  # internal ids, best first
    act: str | None = None                                # external act
    resolved: str | None = None
    target: str | None = None


def find_refs(text: str, ctx: dict | None = None) -> list[Ref]:
    """ctx: {'article': 'art_5', 'paragraph': 'art_5.par_1', 'annex': 'anx_III', 'chapter': 'cpt_III'}"""
    ctx = ctx or {}
    refs: list[Ref] = []
    taken = [False] * len(text)
    last_act: str | None = None

    def free(m) -> bool:
        return not any(taken[m.start():m.end()])

    def take(m) -> None:
        for i in range(m.start(), m.end()):
            taken[i] = True

    def external_tail(end: int) -> str | None:
        nonlocal last_act
        if RE_THIS_REG.match(text[end:end + 40]):
            return None
        t = RE_EXTERNAL_TAIL.match(text[end:end + 160])
        if not t:
            return None
        act = t.group("act")
        if act.startswith("that ") :
            prev = list(RE_ACT.finditer(text[:end]))
            return prev[-1].group(0) if prev else last_act or act
        return act

    def extra_groups(m) -> list[list[str]]:
        """prefix 'point(s) .. of' and suffix ', point (x)' -> list of group lists"""
        lists: list[list[str]] = [[]]
        if m.groupdict().get("plist"):
            lists = [g for _, g in _expand(_split_list(m.group("plist")))] or [[]]
            pre = []
            for n, g in _expand(_split_list(m.group("plist"))):
                pre.append(([n] if n else []) + g)
            lists = pre
        suf = m.groupdict().get("suffix") or ""
        sp = re.search(rf"points?\s+({LIST})", suf)
        if sp:
            s_lists = [([n] if n else []) + g for n, g in _expand(_split_list(sp.group(1)))]
            lists = [a + b for a in lists for b in s_lists]
        return lists

    # --- Articles -------------------------------------------------------
    for m in RE_ARTICLE_REF.finditer(text):
        if not free(m):
            continue
        take(m)
        act = external_tail(m.end())
        arts = _expand(_split_list(m.group("alist")))
        extra = extra_groups(m)
        for num, groups in arts:
            if num is None:
                continue
            for ex in extra:
                g = groups + ex
                raw = m.group(0).strip()
                if act:
                    refs.append(Ref("external", raw, act=act))
                    continue
                base = f"art_{num}"
                cands = [".".join([base] + _id_suffix(g, "par")), ".".join([base] + _id_suffix(g, "pnt"))]
                refs.append(Ref("article", raw, candidates=list(dict.fromkeys(cands))))
        if act:
            last_act = act

    # --- Annexes --------------------------------------------------------
    for m in RE_ANNEX_REF.finditer(text):
        if not free(m):
            continue
        take(m)
        act = external_tail(m.end())
        raw = m.group(0).strip()
        nums = [n.strip() for n in re.split(SEP, m.group("alist")) if n and n.strip() and not re.fullmatch(SEP, n)]
        sect = None
        pts: list[list[str]] = [[]]
        pkw = (m.group("pkw") or "").lower()
        if pkw.startswith(("section", "part")):
            sect = m.group("plist")
        elif pkw.startswith("point"):
            pts = [([n] if n else []) + g for n, g in _expand(_split_list(m.group("plist")))]
        suf = m.group("suffix") or ""
        s = re.search(r"(?:Section|Part)\s+([A-Z0-9]+)", suf)
        if s:
            sect = s.group(1)
        sp = re.search(rf"points?\s+({LIST})", suf)
        if sp:
            pts = [([n] if n else []) + g for n, g in _expand(_split_list(sp.group(1)))]
        for n in nums:
            if act:
                refs.append(Ref("external", raw, act=act))
                break
            for g in pts:
                parts = [f"anx_{n}"] + ([f"sct_{sect}"] if sect else []) + [f"pnt_{x}" for x in g]
                refs.append(Ref("annex", raw, candidates=[".".join(parts)]))

    # --- Chapters / sections -------------------------------------------
    for m in RE_CHAPTER_REF.finditer(text):
        if not free(m):
            continue
        take(m)
        cpt = m.group("cpt")
        if cpt == "this":
            cpt_id = ctx.get("chapter")
            if not cpt_id:
                continue
        else:
            if external_tail(m.end()):
                refs.append(Ref("external", m.group(0), act=external_tail(m.end())))
                continue
            cpt_id = f"cpt_{cpt}"
        sct = m.group("sct1") or m.group("sct2")
        refs.append(Ref("section" if sct else "chapter", m.group(0).strip(),
                        candidates=[cpt_id + (f".sct_{sct}" if sct else "")]))

    # --- Relative: "paragraph 2", "point (a) of paragraph 1" -------------
    if ctx.get("article"):
        for m in RE_REL_PARAGRAPH.finditer(text):
            if not free(m):
                continue
            take(m)
            if external_tail(m.end()):
                continue
            pts = [[]]
            plist = m.group("plist") or m.group("slist")
            if plist:
                pts = [([n] if n else []) + g for n, g in _expand(_split_list(plist))]
            for n, g in _expand(_split_list(m.group("alist"))):
                if n is None:
                    continue
                for p in pts:
                    cid = ".".join([ctx["article"], f"par_{n}"] + [f"pnt_{x}" for x in g + p])
                    refs.append(Ref("article", m.group(0).strip(), candidates=[cid]))

    base = ctx.get("paragraph") or ctx.get("article") or ctx.get("annex")
    if base:
        for m in RE_REL_POINT.finditer(text):
            if not free(m):
                continue
            tail = text[m.end():m.end() + 40]
            if re.match(r"\s*of\s+(?:the\s+)?(?:Article|Annex|paragraph|that|Regulation|Directive)", tail):
                continue
            take(m)
            for n, g in _expand(_split_list(m.group("plist"))):
                parts = ([n] if n else []) + g
                cid = ".".join([base] + [f"pnt_{x}" for x in parts])
                cands = [cid]
                if ctx.get("article") and base != ctx["article"]:
                    cands.append(".".join([ctx["article"]] + [f"pnt_{x}" for x in parts]))
                refs.append(Ref("article" if base.startswith("art") else "annex", m.group(0).strip(), candidates=cands))

    # --- Recitals ---------------------------------------------------------
    for m in RE_RECITAL_REF.finditer(text):
        if free(m):
            take(m)
            refs.append(Ref("recital", m.group(0), candidates=[f"rct_{m.group('n')}"]))

    # --- Other acts mentioned without an article -------------------------
    for m in RE_ACT.finditer(text):
        if free(m):
            take(m)
            refs.append(Ref("external_act", m.group(0), act=m.group(0)))

    # de-duplicate
    seen, out = set(), []
    for r in refs:
        key = (r.type, tuple(r.candidates), r.act)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def resolve_refs(refs: list[Ref], ids: set[str]) -> None:
    by_prefix: dict[str, list[str]] = {}
    for i in ids:
        by_prefix.setdefault(i.split(".")[0], []).append(i)
    for r in refs:
        if not r.candidates:
            continue
        hit = next((c for c in r.candidates if c in ids), None)
        if hit:
            r.target, r.resolved = hit, "true"
            continue
        # Annex points inside a Section/Part: anx_I.pnt_1 -> anx_I.sct_A.pnt_1
        c0 = r.candidates[0]
        root, _, tail = c0.partition(".")
        if tail:
            matches = [i for i in by_prefix.get(root, []) if i.endswith("." + tail)]
            if len(matches) == 1:
                r.target, r.resolved = matches[0], "true"
                continue
        # Longest existing prefix
        parts = c0.split(".")
        while parts and ".".join(parts) not in ids:
            parts.pop()
        if parts:
            r.target, r.resolved = ".".join(parts), "partial"
        else:
            r.target, r.resolved = c0, "false"


def refs_to_xml(parent: etree._Element, refs: list[Ref], with_resolution: bool = True) -> None:
    if not refs:
        return
    box = etree.SubElement(parent, "refs")
    for r in refs:
        e = etree.SubElement(box, "ref", type=r.type, raw=_xml_safe(r.raw))
        if r.type in ("external", "external_act"):
            e.set("act", _xml_safe(r.act or ""))
        else:
            e.set("target", r.target or r.candidates[0])
            if with_resolution and r.resolved:
                e.set("resolved", r.resolved)
            if r.resolved == "partial":
                e.set("wanted", r.candidates[0])


# ==========================================================================
# 3. Act structure
# ==========================================================================

RE_CHAPTER = re.compile(r"^CHAPTER\s+([IVXLC]+[a-z]?)$", re.I)
RE_SECTION = re.compile(r"^SECTION\s+(\d+[a-z]?)$", re.I)
RE_ARTICLE = re.compile(r"^Article\s+(\d+[a-z]{0,2})$")
RE_ANNEX = re.compile(r"^ANNEX\s+([IVXLC]+[a-z]?)$", re.I)
RE_ANNEX_PART = re.compile(r"^(?:Section|Part)\s+([A-Z0-9]{1,3})\b[\s.:—–-]*(.*)$", re.I)
RE_WHEREAS = re.compile(r"^Whereas\s*:?$", re.I)
RE_ADOPTED = re.compile(r"^HAVE\s+ADOPTED\s+THIS\s+REGULATION", re.I)
RE_CLOSING = re.compile(r"^This Regulation shall be binding in its entirety")
RE_DONE_AT = re.compile(r"^Done at\b")
RE_RECITAL = re.compile(r"^\((\d+)\)\s+(.*)$")

RE_M_PARA = re.compile(r"^(\d+[a-z]{0,2})\.\s+(.*)$")
RE_M_DOTTED = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+(.*)$")
RE_M_PAREN = re.compile(r"^\(([0-9]{1,3}[a-z]{0,2}|[a-z]{1,4})\)\s*(.*)$")
RE_M_DASH = re.compile(r"^[—–-]\s+(.*)$")
STRUCTURAL = (RE_CHAPTER, RE_SECTION, RE_ARTICLE, RE_ANNEX, RE_CLOSING, RE_DONE_AT)


def _roman_succ(r: str) -> str | None:
    order = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv"]
    return order[order.index(r) + 1] if r in order[:-1] else None


def _letter_succ(l: str) -> str:
    # 'a'->'b', 'ba'->'bb' (inserted points), 'z'->'aa'
    if len(l) == 1:
        return "aa" if l == "z" else chr(ord(l) + 1)
    return l[:-1] + chr(ord(l[-1]) + 1)


def _ordinal(n: int) -> str:
    words = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]
    return words[n - 1] if n <= len(words) else f"{n}th"


def _xml_safe(s: str) -> str:
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", s)


def _mark_inline_mods(el: etree._Element, raw: str) -> None:
    """'►M1 new words ◄' inside a block marks the element as partly amended."""
    codes = re.findall(rf"{MOD_OPEN}\s*([A-Z]\d+)", raw)
    if codes:
        have = (el.get("amended_by") or "").split()
        el.set("amended_by", " ".join(dict.fromkeys(have + codes)))


class ContentBuilder:
    """Nests paragraphs / points / subparagraphs inside one article, annex or annex part."""

    RANK = {"para": 1.0, "num": 2.0, "letter": 3.0, "roman": 4.0, "dash": 5.0}

    def __init__(self, parser: "ActParser", container: etree._Element, kind: str):
        self.p = parser
        self.container = container
        self.kind = kind  # "article" | "annex"
        self.stack: list[tuple[float, str, etree._Element]] = []  # (rank, marker kind, element)
        self.sub_counts: dict[str, int] = Counter()
        self.dash_counts: dict[str, int] = Counter()

    def _classify(self, tok: str, next_tok: str | None) -> str:
        if re.fullmatch(r"\d+[a-z]{0,2}", tok):
            return "num"
        last_roman = next((e.get("num") for r, k, e in reversed(self.stack) if k == "roman"), None)
        last_letter = next((e.get("num") for r, k, e in reversed(self.stack) if k == "letter"), None)
        if tok in ROMANS and last_roman and _roman_succ(last_roman) == tok:
            return "roman"
        if last_letter and _letter_succ(last_letter) == tok:
            if tok == "i" and next_tok == "ii":
                return "roman"
            if tok in ("v", "x") and next_tok == _roman_succ(tok):
                return "roman"
            return "letter"
        if tok in ROMANS and (last_letter or tok == "i" and next_tok == "ii"):
            return "roman"
        return "letter"

    def add(self, block: Block, next_tok: str | None, next_marked: str | None = None) -> None:
        t = block.text
        m_kind, num, rest = None, None, t
        if m := RE_M_DOTTED.match(t):
            m_kind, num, rest = "dotted", m.group(1), m.group(2)
        elif m := RE_M_PARA.match(t):
            m_kind, num, rest = "para", m.group(1), m.group(2)
        elif m := RE_M_PAREN.match(t):
            num, rest = m.group(1), m.group(2)
            m_kind = self._classify(num, next_tok)
        elif m := RE_M_DASH.match(t):
            m_kind, rest = "dash", m.group(1)

        if m_kind is None:
            self._add_subparagraph(block, next_marked)
            return

        rank = 1.0 + 0.1 * num.count(".") if m_kind == "dotted" else self.RANK[m_kind]
        while self.stack and self.stack[-1][0] >= rank:
            self.stack.pop()
        parent = self.stack[-1][2] if self.stack else self.container

        if m_kind == "dash":
            self.dash_counts[parent.get("id")] += 1
            num = str(self.dash_counts[parent.get("id")])
            tag, suffix = "indent", f"ind_{num}"
        elif m_kind == "para" and self.kind == "article":
            tag, suffix = "paragraph", f"par_{num}"
        else:
            tag, suffix = "point", f"pnt_{num}"

        el = self.p.new_element(parent, tag, suffix, num, self._label(parent, tag, num))
        self.p.add_text(el, rest)
        _mark_inline_mods(el, block.raw)
        self.stack.append((rank, "para" if m_kind in ("para", "dotted") else m_kind, el))

    def _peek_rank(self, text: str | None) -> float:
        """Rank of the next marked block: 0 for a new article/annex/end, 1 for '2.', 3 for '(b)'..."""
        if text is None or any(r.match(text) for r in STRUCTURAL):
            return 0.0
        if m := RE_M_DOTTED.match(text):
            return 1.0 + 0.1 * m.group(1).count(".")
        if RE_M_PARA.match(text):
            return self.RANK["para"]
        if m := RE_M_PAREN.match(text):
            return self.RANK[self._classify(m.group(1), None)]
        if RE_M_DASH.match(text):
            return self.RANK["dash"]
        return 0.0

    def _add_subparagraph(self, block: Block, next_marked: str | None = None) -> None:
        """Place unmarked text. It belongs to the outermost element that the next
        marker will close: before '(b)' that is point (a); before '2.' it is
        paragraph 1; before the next article it is the top-level item."""
        text = block.text
        if self.stack:
            r = self._peek_rank(next_marked)
            closing = [k for k, (rank, _, _) in enumerate(self.stack) if rank >= r]
            k = closing[0] if closing else len(self.stack) - 1
            self.stack = self.stack[:k + 1]
            parent = self.stack[-1][2]
        else:
            parent = self.container
        pid = parent.get("id")
        self.sub_counts[pid] += 1
        # A paragraph's or point's own opening text is its first subparagraph.
        n = self.sub_counts[pid] + (1 if parent.tag in ("paragraph", "point") else 0)
        label = f"{parent.get('label')}, {_ordinal(n)} subparagraph"
        el = self.p.new_element(parent, "subparagraph", f"sub_{n}", str(n), label)
        self.p.add_text(el, text)
        _mark_inline_mods(el, block.raw)

    def _label(self, parent: etree._Element, tag: str, num: str) -> str:
        pl = parent.get("label")
        if tag == "indent":
            return f"{pl}, indent {num}"
        if tag == "paragraph" or parent.tag in ("paragraph", "point"):
            return f"{pl}({num})"
        return f"{pl}, point {num}" if self.kind == "annex" else f"{pl}, point ({num})"


class ActParser:
    def __init__(self, meta: dict):
        self.root = etree.Element("act", **{k: str(v) for k, v in meta.items() if v})
        self.ids: set[str] = set()
        self.pending: list[tuple[etree._Element, list[Ref]]] = []
        self.ctx: dict[str, str] = {}
        self.current_mod: str | None = None
        self.stats: Counter = Counter()

    # -- element helpers ---------------------------------------------------
    def new_element(self, parent, tag, suffix, num, label) -> etree._Element:
        pid = parent.get("id")
        eid = f"{pid}.{suffix}" if pid and parent.tag not in ("chapter", "section", "act", "recitals") else suffix
        base, k = eid, 2
        while eid in self.ids:
            eid = f"{base}_{k}"
            k += 1
        self.ids.add(eid)
        el = etree.SubElement(parent, tag, id=eid, num=str(num), label=label)
        if self.current_mod and self.current_mod != "B":
            el.set("amended_by", self.current_mod)
        self.stats[tag] += 1
        if tag == "paragraph":
            self.ctx["paragraph"] = eid
        return el

    def add_text(self, el: etree._Element, text: str, inline_mods: list[str] | None = None) -> None:
        t = etree.SubElement(el, "text")
        t.text = _xml_safe(text)
        if el.tag == "point" and el.getparent().tag == "article":
            # definitions in Article 3: (1) 'AI system' means ...
            m = re.match(r"^[‘'\"“]([^’'\"”]{1,120})[’'\"”]\s+means\b", text)
            if m:
                el.set("term", m.group(1))
        ctx = dict(self.ctx)
        if el.tag == "paragraph":
            ctx["paragraph"] = el.get("id")
        elif el.tag in ("point", "subparagraph", "indent"):
            # nearest paragraph ancestor
            anc = el.getparent()
            while anc is not None and anc.tag not in ("paragraph", "article", "annex"):
                anc = anc.getparent()
            if anc is not None and anc.tag == "paragraph":
                ctx["paragraph"] = anc.get("id")
            else:
                ctx.pop("paragraph", None)
        refs = find_refs(text, ctx)
        if refs:
            self.pending.append((el, refs))

    # -- main loop ---------------------------------------------------------
    def parse(self, blocks: list[Block]) -> etree._Element:
        mode = "preamble"
        chapter = section = None
        builder: ContentBuilder | None = None
        annex_el = None
        title_parts: list[str] = []
        amendments = etree.SubElement(self.root, "amendments")
        pending_mod_code = None
        expect_heading: etree._Element | None = None

        def next_marked(i: int) -> str | None:
            """Text of the next block that starts with a marker or a new structural unit."""
            for b2 in blocks[i + 1:]:
                if _is_mod_block(b2) or not b2.text:
                    continue
                if any(r.match(b2.text) for r in STRUCTURAL) or RE_M_DOTTED.match(b2.text) \
                        or RE_M_PARA.match(b2.text) or RE_M_PAREN.match(b2.text) or RE_M_DASH.match(b2.text):
                    return b2.text
            return None

        def toks_after(i: int) -> str | None:
            for b in blocks[i + 1:i + 6]:
                m = RE_M_PAREN.match(b.text)
                if m:
                    return m.group(1)
                if RE_ARTICLE.match(b.text) or RE_ANNEX.match(b.text):
                    return None
            return None

        for i, b in enumerate(blocks):
            t = b.text

            # Amendment markers ("▼M1" before a block)
            if mm := re.fullmatch(rf"[{MOD_BLOCK}]\s*([A-Z]\d*)", b.raw):
                self.current_mod = mm.group(1)
                continue
            if mode == "preamble":
                if mm := re.fullmatch(rf"[{MOD_OPEN}]\s*([A-Z]\d+)", b.raw):
                    pending_mod_code = mm.group(1)
                    continue
                if pending_mod_code:
                    a = etree.SubElement(amendments, "amendment", code=pending_mod_code)
                    a.text = _xml_safe(t)
                    pending_mod_code = None
                    continue
            if not t:
                continue

            # Headings expected right after "Article N" / "CHAPTER I" ...
            if expect_heading is not None:
                is_struct = any(r.match(t) for r in (RE_CHAPTER, RE_SECTION, RE_ARTICLE, RE_ANNEX))
                if not is_struct and not RE_M_PARA.match(t) and not RE_M_PAREN.match(t) and len(t) < 300:
                    h = etree.SubElement(expect_heading, "heading")
                    h.text = _xml_safe(t)
                    expect_heading = None
                    continue
                expect_heading = None

            if mode == "preamble":
                if RE_WHEREAS.match(t):
                    mode = "recitals"
                    continue
                if t.startswith(("REGULATION (EU)", "Regulation (EU)")) and not title_parts:
                    title_parts.append(t)
                    continue
                if title_parts and len(title_parts) < 3 and not RE_CHAPTER.match(t) and (
                        t.startswith(("of ", "laying down")) or "laying down" in t[:60]):
                    title_parts.append(t)
                    continue
            if mode == "recitals":
                if RE_ADOPTED.match(t):
                    mode = "preamble"
                    continue
                if m := RE_RECITAL.match(t):
                    self.add_recital(m.group(1), m.group(2))
                elif (rec := self.root.find("recitals")) is not None and len(rec):
                    self.add_text(rec[-1], t)  # continuation paragraph of a recital
                continue

            if m := RE_CHAPTER.match(t):
                if mode == "annexes":
                    builder.add(b, toks_after(i), next_marked(i))
                    continue
                mode = "articles"
                chapter = etree.SubElement(self.root, "chapter", id=f"cpt_{m.group(1)}", num=m.group(1),
                                           label=f"Chapter {m.group(1)}")
                self.ids.add(chapter.get("id"))
                self.ctx = {"chapter": chapter.get("id")}
                section, builder = None, None
                expect_heading = chapter
                continue
            if (m := RE_SECTION.match(t)) and mode == "articles" and chapter is not None:
                sid = f"{chapter.get('id')}.sct_{m.group(1)}"
                section = etree.SubElement(chapter, "section", id=sid, num=m.group(1),
                                           label=f"Chapter {chapter.get('num')}, Section {m.group(1)}")
                self.ids.add(sid)
                builder = None
                expect_heading = section
                continue
            if (m := RE_ARTICLE.match(t)) and mode in ("articles", "preamble"):
                mode = "articles"
                parent = section if section is not None else (chapter if chapter is not None else self.root)
                art = self.new_element(parent, "article", f"art_{m.group(1)}", m.group(1), f"Article {m.group(1)}")
                self.ctx = {"chapter": chapter.get("id") if chapter is not None else "", "article": art.get("id")}
                builder = ContentBuilder(self, art, "article")
                expect_heading = art
                continue
            if m := RE_ANNEX.match(t):
                mode = "annexes"
                annex_el = self.new_element(self.root, "annex", f"anx_{m.group(1)}", m.group(1), f"Annex {m.group(1)}")
                self.ctx = {"annex": annex_el.get("id")}
                builder = ContentBuilder(self, annex_el, "annex")
                expect_heading = annex_el
                continue

            if mode == "articles" and RE_CLOSING.match(t):
                c = etree.SubElement(self.root, "closing")
                c.text = _xml_safe(t)
                mode = "signatures"
                builder = None
                continue
            if mode == "articles" and RE_DONE_AT.match(t):
                mode = "signatures"
                builder = None
                continue
            if mode == "signatures":
                continue

            if mode == "annexes" and annex_el is not None and len(t) < 200 and (m := RE_ANNEX_PART.match(t)) \
                    and not RE_M_PARA.match(t):
                num, rest = m.group(1).upper(), m.group(2).strip()
                part = self.new_element(annex_el, "part", f"sct_{num}", num,
                                        f"Annex {annex_el.get('num')}, Section {num}")
                if rest:
                    h = etree.SubElement(part, "heading")
                    h.text = _xml_safe(rest)
                else:
                    expect_heading = part
                builder = ContentBuilder(self, part, "annex")
                continue

            if builder is not None:
                builder.add(b, toks_after(i), next_marked(i))
            elif mode == "articles":
                self.stats["orphan_blocks"] += 1

        if title_parts:
            te = etree.Element("title")
            te.text = _xml_safe(" ".join(title_parts))
            self.root.insert(0, te)
        if not len(amendments):
            self.root.remove(amendments)
        return self.root

    def add_recital(self, num: str, text: str) -> None:
        rec = self.root.find("recitals")
        if rec is None:
            rec = etree.SubElement(self.root, "recitals")
        saved, self.current_mod = self.current_mod, None
        el = self.new_element(rec, "recital", f"rct_{num}", num, f"Recital {num}")
        self.current_mod = saved
        self.add_text(el, text)

    def finish(self) -> None:
        all_refs = [r for _, refs in self.pending for r in refs]
        resolve_refs(all_refs, self.ids)
        for el, refs in self.pending:
            # put <refs> right after <text> (before child points)
            tmp = etree.Element("tmp")
            refs_to_xml(tmp, refs)
            box = tmp.find("refs")
            texts = el.findall("text")
            idx = list(el).index(texts[-1]) + 1 if texts else 0
            el.insert(idx, box)
        for r in all_refs:
            self.stats[f"refs_{r.type}"] += 1
            if r.resolved:
                self.stats[f"refs_resolved_{r.resolved}"] += 1


def _move_recitals_first(root: etree._Element) -> None:
    rec = root.find("recitals")
    if rec is not None:
        root.remove(rec)
        anchor = root.find("chapter")
        if anchor is None:
            root.append(rec)
        else:
            anchor.addprevious(rec)


def check_act(root: etree._Element, stats: Counter) -> list[str]:
    """Sanity checks, returned as human-readable warnings."""
    warnings = []
    arts = root.findall(".//article")
    nums = [int(re.match(r"\d+", a.get("num")).group()) for a in arts]
    if nums:
        missing = sorted(set(range(1, max(nums) + 1)) - set(nums))
        if missing:
            warnings.append(f"article numbers missing: {missing[:20]}")
    for a in arts:
        if a.find("heading") is None:
            warnings.append(f"{a.get('label')} has no heading")
        if not any(c.tag in ("paragraph", "point", "subparagraph") for c in a):
            warnings.append(f"{a.get('label')} has no content")
    if not root.findall("annex"):
        warnings.append("no annexes found")
    # Superscripts lost in conversion, e.g. Article 51(2) reading "greater than 10".
    for t in root.iter("text"):
        if t.text and "floating point operations" in t.text and re.search(r"\b10\b(?!\^)", t.text):
            owner = t.getparent()
            warnings.append(f"{owner.get('label')}: FLOP threshold without exponent ('10' instead of '10^NN')")
    if stats.get("orphan_blocks"):
        warnings.append(f"{stats['orphan_blocks']} text blocks outside any article")
    return warnings


def parse_act_html(html: str, meta: dict, recitals_html: str | None = None,
                   recitals_meta: dict | None = None) -> tuple[etree._Element, dict]:
    parser = ActParser(meta)
    parser.parse(html_to_blocks(html))
    if recitals_html and parser.root.find("recitals") is None:
        rp = ActParser({})
        rp.parse(html_to_blocks(recitals_html))
        src = rp.root.find("recitals")
        if src is not None:
            for k, v in (recitals_meta or {}).items():
                src.set(k, str(v))
            parser.root.append(src)
            for r in src.iter("recital"):
                parser.ids.add(r.get("id"))
            # re-run reference detection for recitals against the consolidated ids
            for el in src.iter("recital"):
                for t in el.findall("text"):
                    refs = find_refs(t.text or "", {})
                    if refs:
                        parser.pending.append((el, refs))
            _move_recitals_first(parser.root)
    parser.finish()
    warnings = check_act(parser.root, parser.stats)
    report = {
        "chapters": len(parser.root.findall("chapter")),
        "articles": len(parser.root.findall(".//article")),
        "annexes": len(parser.root.findall("annex")),
        "recitals": len(parser.root.findall(".//recital")),
        **{k: v for k, v in parser.stats.items() if k.startswith("refs") or k in ("paragraph", "point", "subparagraph")},
        "warnings": warnings,
    }
    return parser.root, report


# ==========================================================================
# 4. Guidance PDFs
# ==========================================================================

RE_G_HEADING = re.compile(r"^(\d+\.(?:\d+\.?)*)\s+(\S.{1,160})$")
RE_G_PARA = re.compile(r"^\((\d{1,3})\)\s+(.*)$")
RE_G_BULLET = re.compile(r"^(?:[•▪◦●\-–—]|\([a-z]\)|[a-z]\))\s+")
RE_TOC = re.compile(r"\.{4,}\s*\d+$")


def pdf_pages(data: bytes) -> list[str]:
    from io import BytesIO
    from pypdf import PdfReader
    return [p.extract_text() or "" for p in PdfReader(BytesIO(data)).pages]


def parse_guidance_pages(pages: list[str], meta: dict, act_ids: set[str] | None = None) -> tuple[etree._Element, dict]:
    page_lines = [[_norm_ws(l) for l in p.splitlines()] for p in pages]
    page_lines = [[l for l in ls if l] for ls in page_lines]

    # Running headers / footers: lines that repeat on many pages.
    shape = lambda l: re.sub(r"\d+", "#", l)
    edges = lambda ls: ls[:2] + ls[-2:]  # headers/footers live at the top or bottom of a page
    freq = Counter(s for ls in page_lines for s in {shape(l) for l in edges(ls)})
    limit = max(3, int(len(pages) * 0.4))
    noise = {s for s, c in freq.items() if c >= limit and len(s) < 120}

    root = etree.Element("guidance", **{k: str(v) for k, v in meta.items() if v is not None})
    stack: list[tuple[int, etree._Element]] = [(0, root)]
    cur: dict | None = None
    paras: list[dict] = []
    lengths = sorted(len(l) for ls in page_lines for l in ls) or [80]
    typical = lengths[int(len(lengths) * 0.75)]

    def start_para(page, num=None, text=""):
        nonlocal cur
        # create the element now so document order is kept; text is filled in later
        el = etree.SubElement(stack[-1][1], "para", page=str(page))
        cur = {"page": page, "num": num, "lines": [text] if text else [], "el": el}
        paras.append(cur)

    for pno, lines in enumerate(page_lines, 1):
        for li, line in enumerate(lines):
            at_edge = li < 2 or li >= len(lines) - 2
            if (at_edge and shape(line) in noise) or re.fullmatch(r"\d{1,3}", line) or RE_TOC.search(line):
                continue
            if (m := RE_G_HEADING.match(line)) and not line.endswith((".", ";", ",")) and m.group(2)[0].isupper():
                depth = m.group(1).rstrip(".").count(".") + 1
                while stack and stack[-1][0] >= depth:
                    stack.pop()
                num = m.group(1).rstrip(".")
                sec = etree.SubElement(stack[-1][1], "section", id=f"sec_{num}", num=num, page=str(pno))
                h = etree.SubElement(sec, "heading")
                h.text = _xml_safe(m.group(2))
                stack.append((depth, sec))
                cur = None
                continue
            if m := RE_G_PARA.match(line):
                start_para(pno, m.group(1), m.group(2))
                continue
            if cur is None or RE_G_BULLET.match(line):
                start_para(pno, None, line)
                continue
            prev = cur["lines"][-1] if cur["lines"] else ""
            if prev and prev.endswith((".", ":")) and len(prev) < 0.8 * typical and line[:1].isupper() \
                    and not any(p["num"] for p in paras):
                start_para(pno, None, line)  # no numbered paragraphs: split on short last lines
                continue
            cur["lines"].append(line)

    stats: Counter = Counter()
    for i, p in enumerate(paras, 1):
        text = ""
        for l in p["lines"]:
            text = text[:-1] + l if text.endswith("-") and text[-2:-1].isalpha() and l[:1].islower() else \
                (f"{text} {l}" if text else l)
        el = p["el"]
        el.set("id", f"p_{p['num']}" if p["num"] else f"b_{i}")  # b_ = unnumbered block
        if p["num"]:
            el.set("num", p["num"])
        t = etree.SubElement(el, "text")
        t.text = _xml_safe(text)
        refs = find_refs(text, {})
        if act_ids is not None:
            resolve_refs(refs, act_ids)
        refs_to_xml(el, refs, with_resolution=act_ids is not None)
        stats["paras"] += 1
        stats["refs"] += len(refs)
    stats["sections"] = len(root.findall(".//section"))
    return root, dict(stats)


# ==========================================================================
# 5. Output
# ==========================================================================

def write_xml(root: etree._Element, path) -> None:
    etree.ElementTree(root).write(str(path), encoding="utf-8", xml_declaration=True, pretty_print=True)


def act_ids_from_xml(path) -> set[str]:
    return {e.get("id") for e in etree.parse(str(path)).iter() if e.get("id")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("act")
    a.add_argument("html")
    a.add_argument("out")
    a.add_argument("--celex")
    a.add_argument("--recitals-html", help="original OJ HTML to take recitals from")
    g = sub.add_parser("guidance")
    g.add_argument("pdf")
    g.add_argument("out")
    g.add_argument("--act-xml", help="resolve article refs against this act XML")
    args = ap.parse_args()

    if args.cmd == "act":
        html = open(args.html, encoding="utf-8").read()
        rec = open(args.recitals_html, encoding="utf-8").read() if args.recitals_html else None
        root, report = parse_act_html(html, {"celex": args.celex}, rec, {"source_celex": "32024R1689"} if rec else None)
        write_xml(root, args.out)
    else:
        ids = act_ids_from_xml(args.act_xml) if args.act_xml else None
        root, report = parse_guidance_pages(pdf_pages(open(args.pdf, "rb").read()), {}, ids)
        write_xml(root, args.out)
    import json
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()