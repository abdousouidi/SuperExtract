"""Post-hoc sensitivity analyses on frozen saved Pub-Eval outputs (no re-extraction, frozen files untouched).

Computes:
1. Position-sensitive (row, col, case-sensitive text) cell-placement F1 and case-sensitive HTML TEDS
   across all 7 extractors on all 27 Pub-Eval papers, with paired 95% bootstrap CIs (B=10,000, seed=42).
2. Adapter-fixed Claim F1 and Selective Precision for cached SuperExtract Ultra and Universal outputs
   (fixing the compare_baselines.py key mismatch `property` -> `property_name` and preserving review_flags).
3. Matched-coverage binding vs. abstention decomposition for Apex M6.4 vs. Pre-Binder M3B on Pub-Eval
   (and exact gold admission funnel counts from benchmarks/v12_pub/gold.json).
"""
from __future__ import annotations

import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
V9 = ROOT / "benchmarks/v9_unseen"
V12 = ROOT / "benchmarks/v12_pub"
sys.path[:0] = [str(V9), str(ROOT)]

import score as scoring
from superextract.eval.metrics import (
    _HTMLTreeNode,
    _cell_edit_cost,
    _max_weight_matching,
    _postorder_tree,
)
from superextract.graph.adapters import _parse_html_table

_WS_RE = re.compile(r"\s+")


def _norm_cs(s: str) -> str:
    """Case-sensitive whitespace-normalized cell text (preserves mW vs MW)."""
    return _WS_RE.sub(" ", str(s or "").strip())


def pos_table_pair_f1(pred_rows: list[list[str]], ref_rows: list[list[str]]) -> float:
    """Exact position-sensitive, case-sensitive (row, col, text) cell F1.

    Swapping two columns with distinct values scores 0 on the swapped cells.
    """
    p_cells = {
        (r, c, _norm_cs(val))
        for r, row in enumerate(pred_rows)
        for c, val in enumerate(row)
        if _norm_cs(val)
    }
    g_cells = {
        (r, c, _norm_cs(val))
        for r, row in enumerate(ref_rows)
        for c, val in enumerate(row)
        if _norm_cs(val)
    }
    if not p_cells and not g_cells:
        return 1.0
    if not p_cells or not g_cells:
        return 0.0
    hits = len(p_cells & g_cells)
    return 2.0 * hits / (len(p_cells) + len(g_cells))


def macro_pos_table_f1(pred_tables: list[list[list[str]]], ref_tables: list[list[list[str]]]) -> float:
    if not pred_tables and not ref_tables:
        return 1.0
    if not pred_tables or not ref_tables:
        return 0.0
    weights = [[pos_table_pair_f1(p, g) for g in ref_tables] for p in pred_tables]
    matches = _max_weight_matching(weights)
    total = sum(weights[i][j] for i, j in matches)
    return 2.0 * total / (len(pred_tables) + len(ref_tables))


from dataclasses import dataclass, field


@dataclass
class _CSNode:
    tag: str
    attrs: tuple[tuple[str, str], ...] = ()
    text: str = ""
    children: list["_CSNode"] = field(default_factory=list)


def _build_cs_html_tree(html_s: str) -> _CSNode:
    """Build case-sensitive HTML table tree matching PubTabNet TEDS structure (preserves mW vs MW)."""
    from html.parser import HTMLParser

    class _P(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows: list[list[tuple[tuple[tuple[str, str], ...], list[str]]]] = []
            self.cur_row: list | None = None
            self.cur_cell: tuple | None = None

        def handle_starttag(self, tag, attrs):
            t = tag.lower()
            if t == "tr":
                self.cur_row = []
            elif t in ("td", "th") and self.cur_row is not None:
                ad = dict(attrs)
                sp = []
                for k in ("colspan", "rowspan"):
                    v = str(ad.get(k, "")).strip()
                    if v.isdigit() and int(v) > 1:
                        sp.append((k, v))
                self.cur_cell = (tuple(sp), [])
                self.cur_row.append(self.cur_cell)

        def handle_endtag(self, tag):
            t = tag.lower()
            if t in ("td", "th"):
                self.cur_cell = None
            elif t == "tr" and self.cur_row is not None:
                if self.cur_row:
                    self.rows.append(self.cur_row)
                self.cur_row = None

        def handle_data(self, data):
            if self.cur_cell is not None:
                self.cur_cell[1].append(data)

    p = _P()
    p.feed(html_s or "")
    tbody_children = []
    for r in p.rows:
        tr_children = [
            _CSNode(tag="td", attrs=attrs, text=_norm_cs("".join(parts)))
            for attrs, parts in r
        ]
        tbody_children.append(_CSNode(tag="tr", children=tr_children))
    tbody = _CSNode(tag="tbody", children=tbody_children)
    return _CSNode(tag="table", children=[tbody])


def _cs_teds_pair(pred_html: str, ref_html: str) -> float:
    """Case-sensitive Zhang-Shasha HTML table TEDS (preserves mW vs MW)."""
    t1 = _build_cs_html_tree(pred_html)
    t2 = _build_cs_html_tree(ref_html)
    n1, lmd1 = _postorder_tree(t1)
    n2, lmd2 = _postorder_tree(t2)
    m, n = len(n1), len(n2)
    if m <= 2 and n <= 2:
        return 1.0
    if m <= 2 or n <= 2:
        return 0.0

    def _keyroots(lmds: list[int]) -> list[int]:
        seen: set[int] = set()
        kr: list[int] = []
        for idx in range(len(lmds) - 1, -1, -1):
            if lmds[idx] not in seen:
                seen.add(lmds[idx])
                kr.append(idx)
        kr.reverse()
        return kr

    def _cost(a: _HTMLTreeNode, b: _HTMLTreeNode, cache: dict) -> float:
        if a.tag != b.tag or a.attrs != b.attrs:
            return 1.0
        if a.tag == "td" and (a.text or b.text):
            return _cell_edit_cost(a.text, b.text, cache)
        return 0.0

    kr1, kr2 = _keyroots(lmd1), _keyroots(lmd2)
    td = [[0.0] * (n + 1) for _ in range(m + 1)]
    cache: dict[tuple[str, str], float] = {}
    for i in kr1:
        for j in kr2:
            li, lj = lmd1[i], lmd2[j]
            rows_fd, cols_fd = i - li + 2, j - lj + 2
            fd = [[0.0] * cols_fd for _ in range(rows_fd)]
            for di in range(1, rows_fd):
                fd[di][0] = fd[di - 1][0] + 1.0
            for dj in range(1, cols_fd):
                fd[0][dj] = fd[0][dj - 1] + 1.0
            for di in range(1, rows_fd):
                ii = li + di - 1
                for dj in range(1, cols_fd):
                    jj = lj + dj - 1
                    if lmd1[ii] == li and lmd2[jj] == lj:
                        c = _cost(n1[ii], n2[jj], cache)
                        fd[di][dj] = min(fd[di - 1][dj] + 1.0, fd[di][dj - 1] + 1.0, fd[di - 1][dj - 1] + c)
                        td[ii + 1][jj + 1] = fd[di][dj]
                    else:
                        pi = lmd1[ii] - li
                        pj = lmd2[jj] - lj
                        fd[di][dj] = min(fd[di - 1][dj] + 1.0, fd[di][dj - 1] + 1.0, fd[pi][pj] + td[ii + 1][jj + 1])
    return max(0.0, 1.0 - td[m][n] / max(m, n))


def macro_cs_teds(pred_htmls: list[str], ref_htmls: list[str]) -> float:
    if not pred_htmls and not ref_htmls:
        return 1.0
    if not pred_htmls or not ref_htmls:
        return 0.0
    weights = [[_cs_teds_pair(p, g) for g in ref_htmls] for p in pred_htmls]
    matches = _max_weight_matching(weights)
    total = sum(weights[i][j] for i, j in matches)
    return 2.0 * total / (len(pred_htmls) + len(ref_htmls))


def adapt_cached_measurement(m: dict) -> dict:
    """Fixed adapter preserving `property_name`, `review_flags`, and `binding`."""
    flags = list(m.get("review_flags") or [])
    if not (m.get("entity") or "").strip() and "scope_binding_abstained" not in flags:
        flags.append("scope_binding_abstained")
    return {
        "entity": m.get("entity"),
        "property_name": m.get("property_name") or m.get("property"),
        "value": m.get("value"),
        "unit": m.get("unit"),
        "condition": m.get("condition"),
        "page": m.get("page"),
        "bbox": m.get("bbox"),
        "review_flags": flags,
        "binding": m.get("binding") or {},
        "auto_accept": bool(m.get("auto_accept", False)),
    }


def boot_ci(diffs: list[float], n_boot: int = 10000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(diffs)
    obs = sum(diffs) / n
    samples = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [obs, samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)]]


def main() -> None:
    # 0. Sanity-check both new metrics and fixed adapter on controlled fixtures
    swap_pred = [["Param", "V (V)", "I (mA)"], ["A", "10", "5"]]
    swap_ref = [["Param", "V (V)", "I (mA)"], ["A", "5", "10"]]
    assert pos_table_pair_f1(swap_pred, swap_ref) < 1.0, "Position-sensitive F1 must penalize swapped columns"
    assert _cs_teds_pair("<table><tr><td>mW</td></tr></table>", "<table><tr><td>MW</td></tr></table>") < 1.0, (
        "Case-sensitive TEDS must penalize mW vs MW"
    )
    synth_gold = [{"entity": "Cell A", "property": "Voc", "header": ["Voc"], "value": 1.12, "unit": "V", "condition": "", "page": 1, "bbox": [10, 10, 30, 20]}]
    synth_pred = [adapt_cached_measurement({"entity": "Cell A", "property_name": "Voc", "value": 1.12, "unit": "V", "condition": "", "page": 1, "bbox": [10, 10, 30, 20], "source": "table"})]
    assert scoring.claim_score(synth_pred, synth_gold)["f1"] == 1.0, "Fixed adapter must score synthetic match as 1.0"
    assert scoring.claim_score([], synth_gold)["f1"] == 0.0, "No-op negative control must score 0.0"

    manifest = json.loads((V12 / "manifest.json").read_text())["papers"]
    gold = json.loads((V12 / "gold.json").read_text())

    # Exact admission funnel counts from gold.json
    total_tables = sum(len(g["tables"]) for g in gold.values())
    admitted_tables = sum(
        1 for g in gold.values() for t in g["tables"]
        if t.get("grounded_candidates", 0) >= 3 and t.get("grounded_candidates", 0) == len(t.get("items", []))
    )
    total_candidate_items = sum(len(t.get("items", [])) for g in gold.values() for t in g["tables"])
    admitted_claims = sum(len(g["claims"]) for g in gold.values())
    claim_papers = sum(1 for g in gold.values() if g["claims"])

    extractors = [
        "superextract_apex_m6_4",
        "superextract_m3b",
        "superextract_ultra",
        "superextract_universal",
        "docling",
        "pymupdf4llm",
        "pdfplumber",
    ]
    per_ex_pos: dict[str, dict[str, float]] = {ex: {} for ex in extractors}
    per_ex_csteds: dict[str, dict[str, float]] = {ex: {} for ex in extractors}
    cached_claims_fixed: dict[str, dict[str, dict]] = {"superextract_ultra": {}, "superextract_universal": {}}

    # Matched-coverage decomposition accumulators for Apex M6.4 vs M3B
    m3b_all_c = m3b_all_e = m3b_kept_c = m3b_kept_e = m64_kept_c = m64_kept_e = total_gold = 0
    m64_abstained_total = m64_auto_accepted = 0

    for p in manifest:
        pmc = p["pmcid"]
        truth = gold[pmc]
        gt_html = [t["html"] for t in truth["tables"]]
        gt_rows = [_parse_html_table(t)[0] for t in gt_html]

        # Apex M6.4 and M3B from raw/<pmc>/{m6_4_on,m3b}.json
        for ex, fname in (("superextract_apex_m6_4", "m6_4_on.json"), ("superextract_m3b", "m3b.json")):
            raw_g = json.loads((OUT / "raw" / pmc / fname).read_text())["graph"]
            apex = scoring.apex_records(raw_g)
            per_ex_pos[ex][pmc] = macro_pos_table_f1(apex["rows"], gt_rows)
            per_ex_csteds[ex][pmc] = macro_cs_teds(apex["html"], gt_html)

        # Matched-coverage decomposition on claim-scored papers
        if truth["claims"]:
            g6 = json.loads((OUT / "raw" / pmc / "m6_4_on.json").read_text())["graph"]
            g3 = json.loads((OUT / "raw" / pmc / "m3b.json").read_text())["graph"]
            c6 = scoring.scoped_claims(scoring.apex_records(g6)["claims"], truth["regions"])
            c3 = scoring.scoped_claims(scoring.apex_records(g3)["claims"], truth["regions"])

            def _is_abstained(rec: dict) -> bool:
                return bool(
                    "scope_binding_abstained" in rec.get("review_flags", ())
                    or (rec.get("binding") or {}).get("unresolved_fields")
                )

            def _cell_key(rec: dict) -> tuple:
                bb = rec.get("bbox")
                bb_k = tuple(round(float(x), 1) for x in bb) if bb else None
                return (rec.get("page"), bb_k, round(float(rec.get("value", 0.0)), 6), str(rec.get("unit") or ""))

            kept6 = [r for r in c6 if not _is_abstained(r)]
            kept_keys = {_cell_key(r) for r in kept6}
            c3_kept = [r for r in c3 if _cell_key(r) in kept_keys]

            s3_all = scoring.claim_score(c3, truth["claims"])
            s3_kept = scoring.claim_score(c3_kept, truth["claims"])
            s6_kept = scoring.claim_score(kept6, truth["claims"])
            s6_all = scoring.claim_score(c6, truth["claims"])

            m3b_all_c += s3_all["correct"]
            m3b_all_e += s3_all["emitted"]
            m3b_kept_c += s3_kept["correct"]
            m3b_kept_e += s3_kept["emitted"]
            m64_kept_c += s6_kept["correct"]
            m64_kept_e += s6_kept["emitted"]
            m64_abstained_total += s6_all["abstained"]
            m64_auto_accepted += s6_all["accepted"]
            total_gold += s6_all["gold"]

        # Other 5 baselines from baselines_raw/<ex>/<pmc>.json
        for ex in ("superextract_ultra", "superextract_universal", "docling", "pymupdf4llm", "pdfplumber"):
            rec = json.loads((OUT / "baselines_raw" / ex / f"{pmc}.json").read_text())
            per_ex_pos[ex][pmc] = macro_pos_table_f1(rec.get("row_tables") or [], gt_rows)
            per_ex_csteds[ex][pmc] = macro_cs_teds(rec.get("html_tables") or [], gt_html)
            if ex in cached_claims_fixed and truth["claims"]:
                raw_m = [m for m in (rec.get("measurements") or []) if str(m.get("source", "")).startswith("table")]
                adapted = [adapt_cached_measurement(m) for m in raw_m]
                scoped = scoring.scoped_claims(adapted, truth["regions"])
                cached_claims_fixed[ex][pmc] = scoring.claim_score(scoped, truth["claims"])

    # Summarize position-sensitive F1 and case-sensitive TEDS
    table_summary = {}
    for ex in extractors:
        table_summary[ex] = {
            "pos_table_f1": statistics.mean(per_ex_pos[ex].values()),
            "cs_html_teds": statistics.mean(per_ex_csteds[ex].values()),
        }

    pmcs = [p["pmcid"] for p in manifest]
    paired_pos = {}
    for base in ("docling", "pymupdf4llm", "pdfplumber", "superextract_universal", "superextract_ultra"):
        paired_pos[f"apex_minus_{base}"] = {
            "pos_table_f1": boot_ci([per_ex_pos["superextract_apex_m6_4"][k] - per_ex_pos[base][k] for k in pmcs]),
            "cs_html_teds": boot_ci([per_ex_csteds["superextract_apex_m6_4"][k] - per_ex_csteds[base][k] for k in pmcs]),
        }

    # Summarize fixed Ultra & Universal claims
    fixed_claims_summary = {}
    for ex in ("superextract_ultra", "superextract_universal"):
        vals = list(cached_claims_fixed[ex].values())
        c = sum(v["correct"] for v in vals)
        e = sum(v["emitted"] for v in vals)
        g = sum(v["gold"] for v in vals)
        a = sum(v["abstained"] for v in vals)
        acc = sum(v["accepted"] for v in vals)
        fixed_claims_summary[ex] = {
            "claim_papers": len(vals),
            "correct": c,
            "emitted": e,
            "gold": g,
            "abstained": a,
            "accepted": acc,
            "claim_f1_pooled": 2 * c / max(1, e + g),
            "claim_f1_macro": statistics.mean(v["f1"] for v in vals),
            "selective_precision": c / max(1, e - a),
            "coverage": (e - a) / max(1, e),
            "gold_recall": c / max(1, g),
        }

    decomp = {
        "gold": total_gold,
        "m3b_all_emitted": m3b_all_e,
        "m3b_all_correct": m3b_all_c,
        "m3b_all_precision": m3b_all_c / max(1, m3b_all_e),
        "m3b_matched_emitted": m3b_kept_e,
        "m3b_matched_correct": m3b_kept_c,
        "m3b_matched_precision": m3b_kept_c / max(1, m3b_kept_e),
        "m64_non_abstained_emitted": m64_kept_e,
        "m64_non_abstained_correct": m64_kept_c,
        "m64_non_abstained_precision": m64_kept_c / max(1, m64_kept_e),
        "m64_abstained": m64_abstained_total,
        "m64_auto_accepted": m64_auto_accepted,
        "m64_output_coverage": m64_kept_e / max(1, m3b_all_e),
        "m64_gold_recall": m64_kept_c / max(1, total_gold),
        "abstention_selection_lift_pp": 100.0 * (m3b_kept_c / max(1, m3b_kept_e) - m3b_all_c / max(1, m3b_all_e)),
        "binding_at_matched_coverage_lift_pp": 100.0 * (m64_kept_c / max(1, m64_kept_e) - m3b_kept_c / max(1, m3b_kept_e)),
    }

    payload = {
        "funnel": {
            "total_papers": len(manifest),
            "total_jats_tables": total_tables,
            "admitted_claim_tables": admitted_tables,
            "claim_papers": claim_papers,
            "total_candidate_items": total_candidate_items,
            "admitted_gold_claims": admitted_claims,
        },
        "position_and_case_sensitive_tables": table_summary,
        "paired_pos_and_cs_ci": paired_pos,
        "adapter_fixed_cached_claims": fixed_claims_summary,
        "matched_coverage_decomposition": decomp,
    }
    out_path = OUT / "posthoc_sensitivity.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
