#!/usr/bin/env python3
"""Post-hoc IJDAR statistical tests (paired Wilcoxon signed-rank, Win/Tie/Loss,
10,000-draw paired bootstrap CIs) and GriTS (GriTS_Top, GriTS_Con) on the
frozen 27-paper Pub-Eval (v12_pub) archived outputs.

Zero fabrication: operates strictly on archived outputs in
results/milestone_6_4_v12_pub/ and benchmarks/v12_pub/gold.json.
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import re
from difflib import SequenceMatcher
from html.parser import HTMLParser
from typing import Dict, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
PUB_DIR = ROOT / "results" / "milestone_6_4_v12_pub"
GOLD_PATH = ROOT / "benchmarks" / "v12_pub" / "gold.json"
OUT_PATH = PUB_DIR / "ijdar_stats_and_grits.json"


# ---------------------------------------------------------------------------
# 1. Exact HTML Table -> 2D Grid of (text, rowspan, colspan)
# ---------------------------------------------------------------------------

class _HTMLGridParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: List[List[Tuple[str, int, int]]] = []
        self._cur_row: List[Tuple[str, int, int]] | None = None
        self._in_cell = False
        self._cell_text: List[str] = []
        self._rs = 1
        self._cs = 1

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("td", "th") and self._cur_row is not None:
            self._in_cell = True
            self._cell_text = []
            amap = {k.lower(): (v or "") for k, v in attrs}
            try:
                self._rs = max(1, int(re.sub(r"\D", "", amap.get("rowspan", "1")) or "1"))
            except ValueError:
                self._rs = 1
            try:
                self._cs = max(1, int(re.sub(r"\D", "", amap.get("colspan", "1")) or "1"))
            except ValueError:
                self._cs = 1

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell and self._cur_row is not None:
            txt = " ".join("".join(self._cell_text).split())
            self._cur_row.append((txt, self._rs, self._cs))
            self._in_cell = False
        elif t == "tr" and self._cur_row is not None:
            if self._cur_row:
                self.rows.append(self._cur_row)
            self._cur_row = None


def html_to_grid(html: str) -> Tuple[List[List[str]], List[List[Tuple[int, int, int, int]]]]:
    """Return (text_grid, topo_grid) where topo_grid[r][c] = (r_rel_start, c_rel_start, r_rel_end, c_rel_end)."""
    p = _HTMLGridParser()
    p.feed(html or "")
    if not p.rows:
        return [], []
    # Expand rowspans / colspans into a rectangular grid
    occupied: Dict[Tuple[int, int], Tuple[str, Tuple[int, int, int, int]]] = {}
    max_r = 0
    max_c = 0
    for r_idx, row in enumerate(p.rows):
        c_idx = 0
        for txt, rs, cs in row:
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            rs = min(rs, 50)
            cs = min(cs, 50)
            for dr in range(rs):
                for dc in range(cs):
                    # Relative box offsets per Smock et al. GriTS_Top
                    rel = (-dr, -dc, rs - dr, cs - dc)
                    occupied[(r_idx + dr, c_idx + dc)] = (txt, rel)
                    max_r = max(max_r, r_idx + dr + 1)
                    max_c = max(max_c, c_idx + dc + 1)
            c_idx += cs
    if max_r == 0 or max_c == 0:
        return [], []
    text_grid = [[""] * max_c for _ in range(max_r)]
    topo_grid = [[(0, 0, 1, 1)] * max_c for _ in range(max_r)]
    for (r, c), (txt, rel) in occupied.items():
        text_grid[r][c] = txt
        topo_grid[r][c] = rel
    return text_grid, topo_grid


def cells_to_grid(cells: List[dict]) -> Tuple[List[List[str]], List[List[Tuple[int, int, int, int]]]]:
    """Build (text_grid, topo_grid) directly from cell dicts carrying (row, col, rowspan, colspan, text)."""
    if not cells:
        return [], []
    occupied: Dict[Tuple[int, int], Tuple[str, Tuple[int, int, int, int]]] = {}
    max_r = 0
    max_c = 0
    for c in cells:
        if not isinstance(c, dict):
            continue
        r0 = max(0, int(c.get("row", 0)))
        c0 = max(0, int(c.get("col", 0)))
        rs = max(1, min(50, int(c.get("rowspan", 1) or 1)))
        cs = max(1, min(50, int(c.get("colspan", 1) or 1)))
        txt = " ".join(str(c.get("text") or "").split())
        for dr in range(rs):
            for dc in range(cs):
                rel = (-dr, -dc, rs - dr, cs - dc)
                occupied[(r0 + dr, c0 + dc)] = (txt, rel)
                max_r = max(max_r, r0 + dr + 1)
                max_c = max(max_c, c0 + dc + 1)
    if max_r == 0 or max_c == 0:
        return [], []
    text_grid = [[""] * max_c for _ in range(max_r)]
    topo_grid = [[(0, 0, 1, 1)] * max_c for _ in range(max_r)]
    for (r, c), (txt, rel) in occupied.items():
        text_grid[r][c] = txt
        topo_grid[r][c] = rel
    return text_grid, topo_grid


def rows_to_grid(rows: List[List[str]]) -> Tuple[List[List[str]], List[List[Tuple[int, int, int, int]]]]:
    if not rows:
        return [], []
    max_c = max((len(r) for r in rows), default=0)
    if max_c == 0:
        return [], []
    text_grid = []
    topo_grid = []
    for r in rows:
        padded = [" ".join(str(x or "").split()) for x in r] + [""] * (max_c - len(r))
        text_grid.append(padded)
        topo_grid.append([(0, 0, 1, 1)] * max_c)
    return text_grid, topo_grid


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _lcs_str_sim(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def _factored_2d_lcs(
    A: List[List],
    B: List[List],
    sim_fn,
) -> float:
    """Factored 2D-MSS (Smock et al., ICDAR 2023 GriTS):
    1) Align rows by 1D-LCS of row vectors (each pair scored by 1D-LCS of cells),
    2) Align columns by 1D-LCS of column vectors,
    3) Evaluate sum of cell similarities on the induced sub-grid, normalized to F1."""
    if not A or not B or not A[0] or not B[0]:
        return 0.0
    ra, ca = len(A), len(A[0])
    rb, cb = len(B), len(B[0])
    # Cap huge degenerate tables for speed
    if ra > 80:
        A, ra = A[:80], 80
    if rb > 80:
        B, rb = B[:80], 80
    if ca > 30:
        A, ca = [r[:30] for r in A], 30
    if cb > 30:
        B, cb = [r[:30] for r in B], 30

    def lcs_1d(seq1: List, seq2: List) -> Tuple[float, List[Tuple[int, int]]]:
        n, m = len(seq1), len(seq2)
        dp = [[0.0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            s1 = seq1[i - 1]
            row_dp = dp[i]
            prev_dp = dp[i - 1]
            for j in range(1, m + 1):
                v = prev_dp[j - 1] + sim_fn(s1, seq2[j - 1])
                up = prev_dp[j]
                left = row_dp[j - 1]
                row_dp[j] = v if (v >= up and v >= left) else (up if up >= left else left)
        # Backtrack matched indices
        pairs: List[Tuple[int, int]] = []
        i, j = n, m
        while i > 0 and j > 0:
            if dp[i][j] == dp[i - 1][j]:
                i -= 1
            elif dp[i][j] == dp[i][j - 1]:
                j -= 1
            else:
                pairs.append((i - 1, j - 1))
                i -= 1
                j -= 1
        pairs.reverse()
        return dp[n][m], pairs

    # Row-level alignment using fast 1D-LCS row similarity
    row_sim_mat = [[0.0] * rb for _ in range(ra)]
    for i in range(ra):
        for j in range(rb):
            s, _ = lcs_1d(A[i], B[j])
            row_sim_mat[i][j] = s

    # 1D-LCS over rows
    dp_r = [[0.0] * (rb + 1) for _ in range(ra + 1)]
    for i in range(1, ra + 1):
        for j in range(1, rb + 1):
            v = dp_r[i - 1][j - 1] + row_sim_mat[i - 1][j - 1]
            dp_r[i][j] = max(v, dp_r[i - 1][j], dp_r[i][j - 1])
    row_pairs: List[Tuple[int, int]] = []
    i, j = ra, rb
    while i > 0 and j > 0:
        if dp_r[i][j] == dp_r[i - 1][j]:
            i -= 1
        elif dp_r[i][j] == dp_r[i][j - 1]:
            j -= 1
        else:
            row_pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
    row_pairs.reverse()
    if not row_pairs:
        return 0.0

    # Column-level alignment restricted to matched rows
    col_sim_mat = [[0.0] * cb for _ in range(ca)]
    for c1 in range(ca):
        for c2 in range(cb):
            col_sim_mat[c1][c2] = sum(sim_fn(A[r1][c1], B[r2][c2]) for r1, r2 in row_pairs)

    dp_c = [[0.0] * (cb + 1) for _ in range(ca + 1)]
    for c1 in range(1, ca + 1):
        for c2 in range(1, cb + 1):
            v = dp_c[c1 - 1][c2 - 1] + col_sim_mat[c1 - 1][c2 - 1]
            dp_c[c1][c2] = max(v, dp_c[c1 - 1][c2], dp_c[c1][c2 - 1])

    best_sum = dp_c[ca][cb]
    denom = (ra * ca) + (rb * cb)
    return (2.0 * best_sum / denom) if denom > 0 else 0.0


def _hungarian_max(weights: List[List[float]]) -> List[Tuple[int, int]]:
    """Exact O(n^3) Kuhn-Munkres maximum-weight bipartite matching."""
    n = len(weights)
    m = len(weights[0]) if n else 0
    if n == 0 or m == 0:
        return []
    transposed = False
    if n > m:
        weights = [[weights[i][j] for i in range(n)] for j in range(m)]
        n, m = m, n
        transposed = True
    max_w = max((max(r) for r in weights), default=0.0)
    cost = [[max_w - w for w in r] for r in weights]
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    res: List[Tuple[int, int]] = []
    for j in range(1, m + 1):
        if p[j] > 0:
            i_idx, j_idx = p[j] - 1, j - 1
            res.append((j_idx, i_idx) if transposed else (i_idx, j_idx))
    return res


def score_paper_grits(
    pred_grids: List[Tuple[List[List[str]], List[List[Tuple[int, int, int, int]]]]],
    gold_grids: List[Tuple[List[List[str]], List[List[Tuple[int, int, int, int]]]]],
) -> Tuple[float, float]:
    """Exact optimal one-to-one Hungarian matching per paper returning (GriTS_Top, GriTS_Con)."""
    if not gold_grids:
        return (1.0, 1.0) if not pred_grids else (0.0, 0.0)
    if not pred_grids:
        return (0.0, 0.0)
    n_p, n_g = len(pred_grids), len(gold_grids)
    con_mat = [[0.0] * n_g for _ in range(n_p)]
    top_mat = [[0.0] * n_g for _ in range(n_p)]
    for i in range(n_p):
        pt, ptopo = pred_grids[i]
        for j in range(n_g):
            gt, gtopo = gold_grids[j]
            con_mat[i][j] = _factored_2d_lcs(pt, gt, _lcs_str_sim)
            top_mat[i][j] = _factored_2d_lcs(ptopo, gtopo, _box_iou)
    # Match tables optimally by combined content + small topology tie-breaker
    w_mat = [[con_mat[i][j] + 1e-4 * top_mat[i][j] for j in range(n_g)] for i in range(n_p)]
    matches = _hungarian_max(w_mat)
    sum_con = sum(con_mat[i][j] for i, j in matches)
    sum_top = sum(top_mat[i][j] for i, j in matches)
    denom = max(n_p, n_g)
    return sum_top / denom, sum_con / denom


# ---------------------------------------------------------------------------
# 2. Exact Paired Wilcoxon Signed-Rank Test & Bootstrap CI
# ---------------------------------------------------------------------------

def wilcoxon_signed_rank(x: List[float], y: List[float]) -> Dict[str, float | int]:
    diffs = [a - b for a, b in zip(x, y)]
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = len(diffs) - wins - losses
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return {"W": 0.0, "z": 0.0, "p_two_sided": 1.0, "wins": wins, "ties": ties, "losses": losses, "n_nonzero": 0}
    abs_nz = [(abs(d), 1 if d > 0 else -1) for d in nz]
    abs_nz.sort(key=lambda t: t[0])
    # Assign midranks for ties
    ranks = []
    tie_counts = []
    i = 0
    while i < n:
        j = i
        while j < n and abs(abs_nz[j][0] - abs_nz[i][0]) <= 1e-12:
            j += 1
        midrank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks.append((midrank, abs_nz[k][1]))
        if j - i > 1:
            tie_counts.append(j - i)
        i = j
    w_plus = sum(r for r, s in ranks if s > 0)
    w_minus = sum(r for r, s in ranks if s < 0)
    W = min(w_plus, w_minus)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    for t in tie_counts:
        var_w -= (t ** 3 - t) / 48.0
    if var_w <= 0:
        return {"W": W, "z": 0.0, "p_two_sided": 1.0, "wins": wins, "ties": ties, "losses": losses, "n_nonzero": n}
    # Continuity-corrected normal approximation
    z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    p = math.erfc(z / math.sqrt(2.0))
    return {
        "W": round(W, 2),
        "z": round(z, 4),
        "p_two_sided": round(p, 6),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "n_nonzero": n,
    }


def paired_bootstrap_ci(x: List[float], y: List[float], n_boot: int = 10000, seed: int = 42) -> Dict[str, float]:
    """Match benchmarks/v9_unseen/score.py paired_ci convention (rng.choices, 0-indexed [249, 9749])."""
    diffs = [a - b for a, b in zip(x, y)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot) - 1]
    hi = boots[int(0.975 * n_boot) - 1]
    return {"mean_diff": round(mean_d, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)}


def load_system_grids(system: str, pmcid: str) -> List[Tuple[List[List[str]], List[List[Tuple[int, int, int, int]]]]]:
    if system in ("superextract_apex_m6_4", "superextract_m3b"):
        fname = "m6_4_on.json" if system == "superextract_apex_m6_4" else "m3b.json"
        p = PUB_DIR / "raw" / pmcid / fname
        d = json.loads(p.read_text())
        tables = (d.get("graph") or {}).get("tables", [])
        grids = []
        for n in tables:
            html = n.get("html") or ""
            cells = n.get("cells") or []
            if html and "<tr" in html.lower():
                g = html_to_grid(html)
            elif cells:
                g = cells_to_grid(cells)
            else:
                g = rows_to_grid(n.get("rows") or [])
            if g[0]:
                grids.append(g)
        return grids
    else:
        p = PUB_DIR / "baselines_raw" / system / f"{pmcid}.json"
        d = json.loads(p.read_text())
        htmls = d.get("html_tables") or []
        rows_list = d.get("row_tables") or []
        grids = []
        if htmls:
            for h in htmls:
                g = html_to_grid(h)
                if g[0]:
                    grids.append(g)
        elif rows_list:
            for r in rows_list:
                g = rows_to_grid(r)
                if g[0]:
                    grids.append(g)
        return grids


def main() -> None:
    bc = json.loads((PUB_DIR / "baselines_comparison.json").read_text())
    ps = json.loads((PUB_DIR / "posthoc_sensitivity.json").read_text())
    gold = json.loads(GOLD_PATH.read_text())
    papers = list(bc["per_extractor"]["superextract_apex_m6_4"].keys())
    systems = [
        "superextract_apex_m6_4",
        "superextract_m3b",
        "superextract_ultra",
        "superextract_universal",
        "docling",
        "pymupdf4llm",
        "pdfplumber",
    ]

    # Build gold grids
    gold_grids_by_paper = {}
    for pmcid in papers:
        gt_tbls = gold[pmcid].get("tables") or []
        gg = []
        for t in gt_tbls:
            h = t.get("html") or ""
            if h and "<tr" in h.lower():
                g = html_to_grid(h)
            else:
                g = rows_to_grid(t.get("rows") or [])
            if g[0]:
                gg.append(g)
        gold_grids_by_paper[pmcid] = gg

    # Score GriTS across all 7 systems x 27 papers
    grits_per_sys: Dict[str, Dict[str, Dict[str, float]]] = {}
    grits_summary: Dict[str, Dict[str, float]] = {}
    for sys_name in systems:
        per_p = {}
        tops, cons = [], []
        for pmcid in papers:
            pg = load_system_grids(sys_name, pmcid)
            gt_top, gt_con = score_paper_grits(pg, gold_grids_by_paper[pmcid])
            per_p[pmcid] = {"grits_top": round(gt_top, 4), "grits_con": round(gt_con, 4)}
            tops.append(gt_top)
            cons.append(gt_con)
        grits_per_sys[sys_name] = per_p
        grits_summary[sys_name] = {
            "grits_top": round(sum(tops) / len(tops), 4),
            "grits_con": round(sum(cons) / len(cons), 4),
        }

    # Wilcoxon + Bootstrap CI for Apex vs every other system across Table F1, HTML TEDS, GriTS_Top, GriTS_Con
    pe = bc["per_extractor"]
    paired_stats: Dict[str, Dict[str, Dict]] = {}
    apex_tf1 = [pe["superextract_apex_m6_4"][p]["table_f1"] for p in papers]
    apex_teds = [pe["superextract_apex_m6_4"][p]["html_teds"] for p in papers]
    apex_gtop = [grits_per_sys["superextract_apex_m6_4"][p]["grits_top"] for p in papers]
    apex_gcon = [grits_per_sys["superextract_apex_m6_4"][p]["grits_con"] for p in papers]

    for b in systems[1:]:
        b_tf1 = [pe[b][p]["table_f1"] for p in papers]
        b_teds = [pe[b][p]["html_teds"] for p in papers]
        b_gtop = [grits_per_sys[b][p]["grits_top"] for p in papers]
        b_gcon = [grits_per_sys[b][p]["grits_con"] for p in papers]
        paired_stats[b] = {
            "table_f1": {**paired_bootstrap_ci(apex_tf1, b_tf1), **wilcoxon_signed_rank(apex_tf1, b_tf1)},
            "html_teds": {**paired_bootstrap_ci(apex_teds, b_teds), **wilcoxon_signed_rank(apex_teds, b_teds)},
            "grits_top": {**paired_bootstrap_ci(apex_gtop, b_gtop), **wilcoxon_signed_rank(apex_gtop, b_gtop)},
            "grits_con": {**paired_bootstrap_ci(apex_gcon, b_gcon), **wilcoxon_signed_rank(apex_gcon, b_gcon)},
        }

    out = {
        "n_papers": len(papers),
        "grits_summary": grits_summary,
        "paired_apex_vs_baselines": paired_stats,
        "grits_per_paper": grits_per_sys,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_PATH}\n")
    print("=== POST-HOC GriTS SUMMARY (27 frozen Pub-Eval papers, 102 JATS tables) ===")
    for s in systems:
        g = grits_summary[s]
        print(f"  {s:24s}  GriTS_Top={g['grits_top']:.4f}  GriTS_Con={g['grits_con']:.4f}")
    print("\n=== PAIRED WILCOXON & WIN/TIE/LOSS (Apex M6.4 minus Baseline, n=27) ===")
    for b, mdict in paired_stats.items():
        print(f"  vs {b}:")
        for mname in ("table_f1", "html_teds", "grits_top", "grits_con"):
            st = mdict[mname]
            print(f"    {mname:10s}: diff={st['mean_diff']:+.4f} CI=[{st['ci95_low']:+.4f},{st['ci95_high']:+.4f}]  p={st['p_two_sided']:.4f}  W/T/L={st['wins']}/{st['ties']}/{st['losses']}")


if __name__ == "__main__":
    main()
