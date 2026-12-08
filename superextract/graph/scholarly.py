"""Scholarly front-matter, bibliography parsing, and inline citation linking."""

from __future__ import annotations

import re
from typing import Any

from .model import (
    BibMetadata,
    BibReference,
    CitationLink,
    DocumentGraph,
    GraphEdge,
    GraphNode,
    union_bboxes,
)

_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
_YEAR_PAREN_RE = re.compile(r"\(((?:19|20)\d{2})[a-z]?\)")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")

_REF_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:references|bibliography|works\s+cited|literature\s+cited)\s*:?$",
    re.IGNORECASE,
)
_REF_STOP_HEADING_RE = re.compile(
    r"^(?:appendix(?:\s+[a-z0-9]+)?|supplementary(?:\s+\w+)?|acknowledg(?:e)?ments?)\s*:?$",
    re.IGNORECASE,
)
_ABSTRACT_HEADING_RE = re.compile(r"^abstract\s*[:.]?$", re.IGNORECASE)
_ABSTRACT_INLINE_RE = re.compile(r"^abstract\s*[:.\-\u2013\u2014]\s*(.+)$", re.IGNORECASE | re.DOTALL)

_NUM_REF_BRACKET_RE = re.compile(r"^\[(\d{1,3})\]\s+(.+)$")
_NUM_REF_DOT_RE = re.compile(r"^(\d{1,3})\.\s+([A-Z].+)$")
_AY_REF_START_RE = re.compile(r"^([A-Z][A-Za-z'\u2019-]+),\s+[A-Z]")

_DATE_LINE_RE = re.compile(
    r"^(?:"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:(?:,?\s+\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s+\d{4}))?"
    r"|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*(?:,?\s+\d{4})?"
    r"|(?:spring|summer|autumn|fall|winter)(?:\s+\d{4})?"
    r"|\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|(?:19|20)\d{2}"
    r"|(?:submitted|accepted|received|revised|published|preprint|date|version|draft)\b.*"
    r")$",
    re.IGNORECASE,
)
_AFFIL_OR_META_RE = re.compile(
    r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|https?://|\bdoi\s*:|\barxiv\s*:|\bkeywords?\b|"
    r"\b(?:university|universidad|universit[äée]|institute|department|laboratory|"
    r"hospital|cl[ií]nica|pharmacy\s+service|psychiatry|clinical\s+psychology|"
    r"school\s+of|faculty\s+of|college\s+of)\b)",
    re.IGNORECASE,
)
_FRONTMATTER_STOP_RE = re.compile(
    r"^(?:highlights|graphical\s+abstract|keywords?\s*[:.]|correspondence\s*[:.]|"
    r"(?:received|accepted|revised|published|open\s+access)\s*[:.]|[•◦▪]\s+)",
    re.IGNORECASE,
)
_ARTICLE_BADGE_PREFIX_RE = re.compile(
    r"^(?:Review|Article|Communication|Letter|Perspective|Research\s+Article|Original\s+Article)\s+",
)
_ARXIV_STAMP_RE = re.compile(r"^\s*arXiv:\S+", re.IGNORECASE)
_FOOTNOTE_MARK_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹*†‡§]+")
_PARENS_META_RE = re.compile(
    r"^\s*\((?:Dated|Electronic\s+mail|Received|Accepted|Published|Preprint)\b",
    re.IGNORECASE,
)
_AFFIL_START_RE = re.compile(r"^\s*(?:\d+\)\s*[A-Z]|\d+\s*[A-Z][a-z]+|[a-z][A-Z][A-Za-z]+.*;)")
_INLINE_AFFIL_SEP_RE = re.compile(r"(?<=[A-Za-z.])\s+[a-z](?:,[a-z])*\s+(?=[A-Z])")
_TRAILING_AFFIL_LETTER_RE = re.compile(r"\s+[a-z](?:,[a-z])*$")
_REVTEX_MARKER_RE = re.compile(r"(?:,\s*)?[a-z]\)(?=\s|,|$)")
_PROSE_STOPWORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "have", "has", "with", "that", "this",
        "for", "from", "which", "often", "require", "achieve", "achieves",
        "results", "paper", "we", "our", "here", "in", "of", "to", "a", "an",
    }
)

_NUMERIC_CITE_RE = re.compile(
    r"(?<![A-Za-z0-9_])\[(\d{1,3}(?:\s*[-–,]\s*\d{1,3})*)\]"
)
_AY_CLAUSE = (
    r"(?:[A-Z]{2,}|[A-Z][A-Za-z'\u2019-]{1,})"
    r"(?:\s+(?:and|&)\s+(?:[A-Z]{2,}|[A-Z][A-Za-z'\u2019-]{1,})|\s+et\s+al\.?)?"
    r",?\s+(?:19|20)\d{2}[a-z]?"
)
_AUTHOR_YEAR_CITE_RE = re.compile(rf"\(({_AY_CLAUSE}(?:\s*;\s*{_AY_CLAUSE})*)\)")
_BRACKET_AUTHOR_YEAR_CITE_RE = re.compile(
    rf"(?<![A-Za-z0-9_])\[({_AY_CLAUSE}(?:\s*;\s*{_AY_CLAUSE})*)\]"
)
_AY_REF_BRACKET_RE = re.compile(
    rf"^\[({_AY_CLAUSE}(?:\s*;\s*{_AY_CLAUSE})*)\]\s+(.+)$"
)
_AY_CLAUSE_EXTRACT_RE = re.compile(
    r"([A-Z][A-Za-z'\u2019-]{1,}).*?((?:19|20)\d{2})[a-z]?"
)


def _clean_doi(raw_doi: str) -> str:
    doi = raw_doi.strip()
    while doi and doi[-1] in ".,;:":
        doi = doi[:-1]
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1]
    return doi


def _extract_doi(text: str) -> str | None:
    m = _DOI_RE.search(text)
    if not m:
        return None
    cleaned = _clean_doi(m.group(0))
    return cleaned or None


def _extract_year(text: str) -> int | None:
    m_par = _YEAR_PAREN_RE.findall(text)
    if m_par:
        return int(m_par[-1])
    m_all = _YEAR_RE.findall(text)
    if m_all:
        return int(m_all[-1])
    return None


def _looks_like_prose_paragraph(text: str) -> bool:
    """Return True for unheaded abstract/body prose so it never leaks into authors."""
    tokens = text.split()
    if len(tokens) < 14:
        return False
    if not re.search(r"[a-z]{4,}[.!?](?:\s|$)", text):
        return False
    lower_words = {tok.strip(".,;:()[]{}\"'").lower() for tok in tokens}
    return len(lower_words & _PROSE_STOPWORDS) >= 2


def _looks_like_affiliation_block(text: str) -> bool:
    """Return True for institutional affiliations, email, or dated front-matter blocks."""
    s = text.strip()
    if not s:
        return False
    return bool(
        _AFFIL_OR_META_RE.search(s)
        or _PARENS_META_RE.match(s)
        or _DATE_LINE_RE.match(s)
        or _AFFIL_START_RE.match(s)
    )


_PIPE_OR_SEMI_SPLIT_RE = re.compile(r"\s*[;|]\s*|\s+(?:and|&)\s+")
_AUTHOR_SUP_DIGITS_RE = re.compile(
    r"(?<=[A-Za-z\u00C0-\u024F.])\s*\d{1,2}(?:\s*,\s*\d{1,2})*(?=\s*(?:[,;|]|$))"
)
_AUTHOR_SUP_LETTER_RE = re.compile(
    r"(?<=[A-Za-z\u00C0-\u024F.])\s+[a-f](?:\s*,\s*[a-f])*(?=\s*(?:[,;|](?!\s*[a-z])|$))"
)


def _split_author_candidates(raw_text: str) -> list[str]:
    """Split an author block into individual cleaned author names, dropping dates/affiliations."""
    # Pre-clean each line and rejoin names wrapped across line breaks (e.g. "I.A.\nCosta").
    pre_lines: list[str] = []
    for raw_line in raw_text.replace("\u00ad", "").splitlines():
        line = _REVTEX_MARKER_RE.sub("", _FOOTNOTE_MARK_RE.sub("", raw_line)).strip()
        line = re.sub(r",\s*,+", ", ", line)
        line = _AUTHOR_SUP_DIGITS_RE.sub("", line)
        ends_with_affil = bool(_TRAILING_AFFIL_LETTER_RE.search(line))
        line = _AUTHOR_SUP_LETTER_RE.sub("", line)
        line = re.sub(r",\s*,+", ", ", line).strip()
        if ends_with_affil and line:
            line = line.rstrip(" ,;|") + ";"
        if not line:
            continue
        if _DATE_LINE_RE.match(line) or _looks_like_affiliation_block(line):
            continue
        if pre_lines and not pre_lines[-1].endswith((",", ";", "|")) and re.match(r"^[A-Z]", line):
            prev = pre_lines[-1]
            prev_ends_initial = bool(re.search(r"(?:^|[\s.])[A-Z]\.$", prev))
            one_word_wrap = len(prev.split()) == 1 or len(line.split()) == 1
            if prev_ends_initial or one_word_wrap:
                pre_lines[-1] = f"{prev} {line}"
                continue
        pre_lines.append(line)

    candidates: list[str] = []
    for line in pre_lines:
        line = re.sub(r"^(?:and|&)\s+", "", line, flags=re.IGNORECASE).strip()
        if not line:
            continue
        if len(_INLINE_AFFIL_SEP_RE.findall(line)) >= 2:
            line = _INLINE_AFFIL_SEP_RE.sub("; ", line)
        # Split on ';', '|', or ' and ' / ' & ' first.
        parts = _PIPE_OR_SEMI_SPLIT_RE.split(line)
        for part in parts:
            part = part.strip(" ,")
            if not part:
                continue
            # Split comma-separated names only if comma separates full multi-letter names
            # (preserve "Smith, A." format).
            sub_parts = [p.strip() for p in part.split(",")]
            if len(sub_parts) > 1 and all(
                len(sp.split()) >= 2 and len(sp.replace(".", "")) >= 4 for sp in sub_parts if sp
            ):
                candidates.extend(sp for sp in sub_parts if sp)
            else:
                candidates.append(part)

    cleaned: list[str] = []
    for cand in candidates:
        if _DATE_LINE_RE.match(cand) or _AFFIL_OR_META_RE.search(cand):
            continue
        c = re.sub(r"^(?:and|&)\s+", "", cand, flags=re.IGNORECASE).strip(" ,.;|")
        if len(c.split()) >= 2:
            c = _TRAILING_AFFIL_LETTER_RE.sub("", c).strip(" ,.;|")
        c = re.sub(r"\d+$", "", c).strip(" ,.;|")
        if not c or len(c) < 3 or any(ch.isdigit() for ch in c):
            continue
        if _DATE_LINE_RE.match(c) or _AFFIL_OR_META_RE.search(c):
            continue
        if not (" " in c or "," in c or "." in c):
            continue
        if c not in cleaned:
            cleaned.append(c)
    return cleaned


def _expand_numeric_cite(inner: str) -> list[str]:
    out: list[str] = []
    for part in inner.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok or "–" in tok:
            bounds = re.split(r"\s*[-–]\s*", tok, maxsplit=1)
            if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
                lo, hi = int(bounds[0]), int(bounds[1])
                if 1 <= lo <= hi and (hi - lo) <= 30:
                    for val in range(lo, hi + 1):
                        sval = str(val)
                        if sval not in out:
                            out.append(sval)
                    continue
        if tok.isdigit() and tok not in out:
            out.append(tok)
    return out


def _parse_references(
    ref_nodes: list[GraphNode],
) -> tuple[list[BibReference], dict[str, str]]:
    """Parse numbered or author-year bibliography nodes into ``BibReference`` objects."""
    if not ref_nodes:
        return [], {}

    # Flatten reference nodes into (line_text, page, bbox, node_id) entries so wrapped
    # continuation blocks (like a standalone DOI or "(2021)." line) merge cleanly.
    line_items: list[tuple[str, int, Any, str]] = []
    for node in ref_nodes:
        if node.kind in {"table", "image", "equation"}:
            continue
        for ln in node.text.splitlines():
            s = ln.strip()
            if s:
                line_items.append((s, node.page, node.bbox, node.node_id))

    if not line_items:
        return [], {}

    has_numbered = any(
        _NUM_REF_BRACKET_RE.match(txt) or _NUM_REF_DOT_RE.match(txt)
        for txt, _, _, _ in line_items
    )
    has_bracket_ay = any(_AY_REF_BRACKET_RE.match(txt) for txt, _, _, _ in line_items)

    entries: list[dict[str, Any]] = []
    if has_numbered:
        for txt, page, bbox, nid in line_items:
            m = _NUM_REF_BRACKET_RE.match(txt) or _NUM_REF_DOT_RE.match(txt)
            if m:
                entries.append(
                    {
                        "ref_id": m.group(1),
                        "lines": [txt],
                        "page": page,
                        "bboxes": [bbox] if bbox is not None else [],
                        "node_id": nid,
                    }
                )
            elif entries:
                entries[-1]["lines"].append(txt)
                if bbox is not None:
                    entries[-1]["bboxes"].append(bbox)
    elif has_bracket_ay:
        for idx, (txt, page, bbox, nid) in enumerate(line_items):
            m = _AY_REF_BRACKET_RE.match(txt)
            if m:
                cm = _AY_CLAUSE_EXTRACT_RE.search(m.group(1))
                rid = f"{cm.group(1)}{cm.group(2)}" if cm else f"ref_{len(entries) + 1}"
                entries.append(
                    {
                        "ref_id": rid,
                        "lines": [txt],
                        "page": page,
                        "bboxes": [bbox] if bbox is not None else [],
                        "node_id": nid,
                    }
                )
            elif entries:
                entries[-1]["lines"].append(txt)
                if bbox is not None:
                    entries[-1]["bboxes"].append(bbox)
    else:
        for idx, (txt, page, bbox, nid) in enumerate(line_items):
            if not entries or _AY_REF_START_RE.match(txt):
                entries.append(
                    {
                        "ref_id": f"ref_{len(entries) + 1}",
                        "lines": [txt],
                        "page": page,
                        "bboxes": [bbox] if bbox is not None else [],
                        "node_id": nid,
                    }
                )
            else:
                entries[-1]["lines"].append(txt)
                if bbox is not None:
                    entries[-1]["bboxes"].append(bbox)

    refs: list[BibReference] = []
    ref_node_map: dict[str, str] = {}
    for idx, entry in enumerate(entries, start=1):
        raw = " ".join(entry["lines"]).strip()
        if not raw:
            continue
        year = _extract_year(raw)
        doi = _extract_doi(raw)
        ref_id = str(entry["ref_id"])
        if not has_numbered and not has_bracket_ay:
            m_sur = _AY_REF_START_RE.match(raw)
            if m_sur and year is not None:
                ref_id = f"{m_sur.group(1)}{year}"
            elif m_sur:
                ref_id = f"{m_sur.group(1)}_{idx}"
        refs.append(
            BibReference(
                ref_id=ref_id,
                raw=raw,
                page=int(entry["page"]),
                bbox=union_bboxes(entry["bboxes"]),
                doi=doi,
                year=year,
            )
        )
        ref_node_map[ref_id] = str(entry["node_id"])

    return refs, ref_node_map


def extract_scholarly_metadata(graph: DocumentGraph) -> DocumentGraph:
    """Extract title, authors, abstract, DOI, references, and inline citation links into ``graph``."""
    active_nodes = [n for n in graph.sorted_nodes() if n.kind not in {"header", "footer"}]
    if not active_nodes:
        graph.bib_metadata = BibMetadata()
        graph.citations = []
        return graph

    # 1. Locate References / Bibliography section range.
    ref_heading_idx: int | None = None
    ref_end_idx = len(active_nodes)
    for idx, node in enumerate(active_nodes):
        txt = node.text.strip()
        if _REF_HEADING_RE.match(txt):
            ref_heading_idx = idx
            for j in range(idx + 1, len(active_nodes)):
                if active_nodes[j].kind == "heading" and _REF_STOP_HEADING_RE.match(
                    active_nodes[j].text.strip()
                ):
                    ref_end_idx = j
                    break
            break

    ref_node_indices: set[int] = set()
    ref_nodes: list[GraphNode] = []
    if ref_heading_idx is not None:
        ref_node_indices.add(ref_heading_idx)
        for idx in range(ref_heading_idx + 1, ref_end_idx):
            ref_node_indices.add(idx)
            ref_nodes.append(active_nodes[idx])

    references, ref_node_map = _parse_references(ref_nodes)
    ref_by_id = {ref.ref_id: ref for ref in references}

    # 2. Extract Title (first non-stamp, non-masthead H1 or top-half page-1 heading).
    title: str | None = None
    title_idx: int | None = None
    page1_h = 792.0
    for ps in graph.page_summaries:
        if ps.page == 1 and ps.height > 0:
            page1_h = ps.height
            break

    def _node_max_font_size(gn: GraphNode) -> float:
        if not gn.spans:
            return 0.0
        sizes = [float(sp.size) for sp in gn.spans if getattr(sp, "size", 0) > 0]
        return max(sizes) if sizes else 0.0

    def _is_implausible_title_text(t: str) -> bool:
        s = t.lstrip("#").strip()
        if not s:
            return True
        if _ARXIV_STAMP_RE.match(s) or _FRONTMATTER_STOP_RE.match(s) or _ABSTRACT_HEADING_RE.match(s):
            return True
        if re.fullmatch(r"[\d\s.,;:|\-–—]+", s):
            return True
        if re.fullmatch(r"(?:background|methods|results|conclusions?|objective|objectives|highlights|article|review|original\s+article|open\s+access)\s*:?", s, re.IGNORECASE):
            return True
        return False

    def _is_skip_title_candidate(node: GraphNode) -> bool:
        t = node.text.lstrip("#").strip()
        if _is_implausible_title_text(t):
            return True
        if (
            len(t.split()) == 1
            and node.bbox is not None
            and node.bbox[3] <= 0.12 * page1_h
        ):
            return True
        return False

    page1_headings = [
        (idx, node)
        for idx, node in enumerate(active_nodes)
        if node.page == 1 and node.kind == "heading"
    ]
    has_non_skipped_h1 = any(
        node.level == 1 and not _is_skip_title_candidate(node) for _, node in page1_headings
    )

    for idx, node in page1_headings:
        if node.level == 1 and (not has_non_skipped_h1 or not _is_skip_title_candidate(node)):
            title = node.text.lstrip("#").strip()
            title_idx = idx
            break

    if title is None or _is_implausible_title_text(title):
        # Fallback 1: largest-font-size multi-word node in top 55% of page 1 (catches multi-line
        # titles classified as paragraphs in Wiley, MDPI, Springer, and arXiv layouts).
        best_p1_idx: int | None = None
        best_p1_key: tuple[float, int] = (0.0, 0)
        for idx, node in enumerate(active_nodes):
            if node.page != 1 or node.kind in {"table", "image", "equation", "caption"}:
                continue
            if node.bbox is not None and node.bbox[1] > 0.55 * page1_h:
                continue
            t_cand = " ".join(node.text.lstrip("#").split()).strip()
            if _is_implausible_title_text(t_cand) or len(t_cand.split()) < 4 or len(t_cand) > 360:
                continue
            if _looks_like_affiliation_block(t_cand) or _looks_like_prose_paragraph(t_cand):
                continue
            fs = _node_max_font_size(node)
            if fs >= 11.5:
                key = (round(fs, 1), -idx)
                if key > best_p1_key:
                    best_p1_key = key
                    best_p1_idx = idx
        if best_p1_idx is not None:
            title = " ".join(active_nodes[best_p1_idx].text.lstrip("#").split()).strip()
            title_idx = best_p1_idx

    if title is None:
        has_non_skipped_top = any(
            not _ABSTRACT_HEADING_RE.match(node.text.strip())
            and not _is_skip_title_candidate(node)
            and (node.bbox is None or node.bbox[1] <= 0.50 * page1_h)
            for _, node in page1_headings
        )
        for idx, node in page1_headings:
            if not _ABSTRACT_HEADING_RE.match(node.text.strip()):
                if has_non_skipped_top and _is_skip_title_candidate(node):
                    continue
                if node.bbox is None or node.bbox[1] <= 0.50 * page1_h:
                    title = node.text.lstrip("#").strip()
                    title_idx = idx
                    break

    # Coalesce split multi-line title blocks immediately following title_idx (e.g. arXiv 3-line title
    # where middle line is a paragraph and 3rd line is heading lvl 1 at the same font size).
    if title is not None and title_idx is not None:
        title_fs = _node_max_font_size(active_nodes[title_idx])
        cur_t_bbox = active_nodes[title_idx].bbox
        while title_idx + 1 < len(active_nodes):
            nxt = active_nodes[title_idx + 1]
            if nxt.page != 1 or nxt.kind in {"table", "image", "equation", "caption"}:
                break
            nxt_fs = _node_max_font_size(nxt)
            if title_fs <= 0.0 or nxt_fs <= 0.0:
                break
            same_title_size = abs(nxt_fs - title_fs) / max(title_fs, nxt_fs) <= 0.12
            v_close = (
                cur_t_bbox is not None
                and nxt.bbox is not None
                and -4.0 <= (nxt.bbox[1] - cur_t_bbox[3]) <= max(24.0, 2.0 * title_fs)
            )
            nxt_txt = " ".join(nxt.text.lstrip("#").split()).strip()
            if (
                same_title_size
                and v_close
                and nxt_txt
                and not _ABSTRACT_HEADING_RE.match(nxt_txt)
                and not _looks_like_affiliation_block(nxt_txt)
            ):
                title = f"{title} {nxt_txt}".strip()
                cur_t_bbox = nxt.bbox
                title_idx += 1
            else:
                break

    if title is not None:
        m_badge = _ARTICLE_BADGE_PREFIX_RE.match(title)
        if m_badge is not None:
            trimmed_title = title[m_badge.end() :].strip()
            if len(trimmed_title.split()) >= 4:
                title = trimmed_title

    # 3. Extract Authors (front-matter blocks right after title, before Abstract / Section 1 / prose).
    authors: list[str] = []
    if title_idx is not None:
        author_chunks: list[str] = []
        seen_post_author_meta = False
        for idx in range(title_idx + 1, len(active_nodes)):
            if idx in ref_node_indices:
                break
            node = active_nodes[idx]
            if node.page > 6 or (node.page > 1 and not author_chunks):
                break
            txt = node.text.strip()
            if node.kind == "heading":
                break
            if (
                _ABSTRACT_HEADING_RE.match(txt)
                or _ABSTRACT_INLINE_RE.match(txt)
                or _FRONTMATTER_STOP_RE.match(txt)
                or _looks_like_prose_paragraph(txt)
            ):
                break
            if node.kind in {"table", "equation", "caption", "image"}:
                continue
            if author_chunks and _looks_like_affiliation_block(txt):
                seen_post_author_meta = True
                continue
            if seen_post_author_meta:
                break
            author_chunks.append(txt)
        if author_chunks:
            authors = _split_author_candidates("\n".join(author_chunks))

    # Deduplicate authors preserving order.
    dedup_authors: list[str] = []
    for a in authors:
        if a not in dedup_authors:
            dedup_authors.append(a)
    authors = dedup_authors

    # 4. Extract Abstract.
    abstract: str | None = None
    for idx, node in enumerate(active_nodes):
        if idx in ref_node_indices or node.page > 2:
            continue
        txt = node.text.strip()
        if node.kind == "heading" and _ABSTRACT_HEADING_RE.match(txt):
            abs_parts: list[str] = []
            for j in range(idx + 1, len(active_nodes)):
                if j in ref_node_indices:
                    break
                nxt = active_nodes[j]
                if nxt.kind == "heading":
                    break
                if nxt.kind in {"table", "equation", "caption", "image"}:
                    continue
                if nxt.text.strip():
                    abs_parts.append(nxt.text.strip())
            if abs_parts:
                abstract = "\n\n".join(abs_parts)
            break
        m_abs = _ABSTRACT_INLINE_RE.match(txt)
        if m_abs and node.kind == "paragraph":
            abs_parts = [m_abs.group(1).strip()]
            for j in range(idx + 1, len(active_nodes)):
                if j in ref_node_indices:
                    break
                nxt = active_nodes[j]
                if nxt.kind == "heading" or nxt.page > 2:
                    break
                if nxt.kind in {"table", "equation", "caption", "image"}:
                    continue
                if nxt.text.strip():
                    abs_parts.append(nxt.text.strip())
            abstract = "\n\n".join(p for p in abs_parts if p)
            break

    # 5. Extract document DOI from PDF metadata, page-1 headers/footers, or front/body non-reference nodes.
    doc_doi: str | None = None
    pdf_meta = graph.metadata.get("pdf_metadata") or {}
    for meta_val in pdf_meta.values():
        if isinstance(meta_val, str) and meta_val:
            found = _extract_doi(meta_val)
            if found:
                doc_doi = found
                break
    if doc_doi is None:
        for node in graph.sorted_nodes():
            if node.page == 1 and node.kind in {"header", "footer"}:
                found = _extract_doi(node.text)
                if found:
                    doc_doi = found
                    break
    if doc_doi is None:
        for idx, node in enumerate(active_nodes):
            if idx in ref_node_indices:
                continue
            found = _extract_doi(node.text)
            if found:
                doc_doi = found
                break

    # 6. Scan non-reference prose/caption nodes for inline numeric & author-year citations.
    citations: list[CitationLink] = []
    cites_edges: list[GraphEdge] = []
    seen_cite_edges: set[tuple[str, str]] = set()

    for idx, node in enumerate(active_nodes):
        if idx in ref_node_indices:
            continue
        if node.kind not in {"paragraph", "caption"}:
            continue
        txt = node.text
        if not txt:
            continue

        # Numeric citations: [1], [1, 3], [2–5]
        for m in _NUMERIC_CITE_RE.finditer(txt):
            expanded = _expand_numeric_cite(m.group(1))
            if not expanded:
                continue
            if ref_by_id:
                target_ids = [rid for rid in expanded if rid in ref_by_id]
                if not target_ids:
                    continue
            else:
                target_ids = expanded
            bbox = node.locate_char_span_bbox(m.start(), m.end())
            citations.append(
                CitationLink(
                    marker=" ".join(m.group(0).split()),
                    page=node.page,
                    node_id=node.node_id,
                    target_ref_ids=target_ids,
                    bbox=bbox,
                    style="numeric",
                )
            )
            for rid in target_ids:
                tgt_nid = ref_node_map.get(rid, f"ref:{rid}")
                key = (node.node_id, tgt_nid)
                if key not in seen_cite_edges:
                    seen_cite_edges.add(key)
                    cites_edges.append(
                        GraphEdge(
                            source_id=node.node_id,
                            target_id=tgt_nid,
                            relation="cites",
                            confidence=1.0,
                        )
                    )

        # Author-year citations: (Smith et al., 2023) AND bracketed [Smith et al., 2023], [FDA, 2022]
        for ay_pat in (_AUTHOR_YEAR_CITE_RE, _BRACKET_AUTHOR_YEAR_CITE_RE):
            for m in ay_pat.finditer(txt):
                inner = m.group(1)
                target_ids = []
                for clause in inner.split(";"):
                    cm = _AY_CLAUSE_EXTRACT_RE.search(clause.strip())
                    if not cm:
                        continue
                    surname = cm.group(1).lower()
                    yr = int(cm.group(2))
                    for ref in references:
                        if surname in ref.raw.lower() and (ref.year is None or ref.year == yr):
                            if ref.ref_id not in target_ids:
                                target_ids.append(ref.ref_id)
                bbox = node.locate_char_span_bbox(m.start(), m.end())
                citations.append(
                    CitationLink(
                        marker=m.group(0),
                        page=node.page,
                        node_id=node.node_id,
                        target_ref_ids=target_ids,
                        bbox=bbox,
                        style="author_year",
                    )
                )
                for rid in target_ids:
                    tgt_nid = ref_node_map.get(rid, f"ref:{rid}")
                    key = (node.node_id, tgt_nid)
                    if key not in seen_cite_edges:
                        seen_cite_edges.add(key)
                        cites_edges.append(
                            GraphEdge(
                                source_id=node.node_id,
                                target_id=tgt_nid,
                                relation="cites",
                                confidence=1.0,
                            )
                        )

    graph.bib_metadata = BibMetadata(
        title=title,
        authors=authors,
        abstract=abstract,
        doi=doc_doi,
        references=references,
    )
    graph.citations = citations
    graph.edges = [e for e in graph.edges if e.relation != "cites"] + cites_edges
    return graph
