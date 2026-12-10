"""Single-command reproducibility driver for SuperExtract Milestone 6.4 paper artifacts."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
V8_DIR = ROOT / "benchmarks/blind_holdout_v8"
V8_ADDENDUM = ROOT / "benchmarks/v8_jats_audited/si_addendum.json"
V8_ADDENDUM_SHA = "a300529efd411890327558cdfa5df05ef8f90e6b870cdeb412758e045c7c38cf"

ENV = {
    **os.environ,
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_step(label: str, cmd: list[str]) -> None:
    print(f"=== {label} ===", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=ENV, check=True)


def verify_locked_hashes() -> None:
    if not V8_ADDENDUM.is_file():
        raise SystemExit(
            f"Missing locked addendum: {V8_ADDENDUM}. Suites 'verify' and 'all' "
            "require the original v8 audit inputs, which are not distributed. "
            "See --help for the portable Pub-Eval procedure."
        )
    actual = _sha256(V8_ADDENDUM)
    if actual != V8_ADDENDUM_SHA:
        raise SystemExit(f"Locked addendum SHA-256 mismatch: {actual} != {V8_ADDENDUM_SHA}")
    paths = json.loads(V8_ADDENDUM.read_text(encoding="utf-8"))["sha256"]
    if len(paths) != 24:
        raise SystemExit(f"Expected 24 locked v8 files, found {len(paths)}")
    for rel, expected in paths.items():
        target = (ROOT / rel).resolve()
        if not target.is_relative_to(V8_DIR.resolve()) or not target.is_file():
            raise SystemExit(f"Missing locked v8 input: {rel}")
        if _sha256(target) != expected:
            raise SystemExit(f"Locked SHA-256 mismatch for {rel}")
    print(f"Verified {len(paths) + 1}/25 locked v8 / v8_jats_audited SHA-256 hashes.", flush=True)


def verify_pub_eval_seal(reference_root: Path | None) -> None:
    v12 = ROOT / "benchmarks/v12_pub"
    freeze = ROOT / "results/milestone_6_4_v12_pub/freeze.json"
    seal = json.loads(freeze.read_text(encoding="utf-8"))
    inputs = {
        "manifest": v12 / "manifest.json",
        "gold": v12 / "gold.json",
        "scorer": ROOT / "benchmarks/v9_unseen/score.py",
    }
    for name, path in inputs.items():
        if not path.is_file():
            raise SystemExit(
                f"Missing frozen Pub-Eval {name}: {path}. Follow the README steps "
                "to fetch checked inputs and rebuild gold before replay."
            )
        if _sha256(path) != seal["inputs"][name]:
            raise SystemExit(f"Pub-Eval frozen {name} hash mismatch: {path}")

    trees = {"m6_4": ROOT / "superextract"}
    if reference_root is not None:
        trees["m3b"] = reference_root / "superextract"
    for arm, tree in trees.items():
        fingerprints = {
            path.relative_to(tree).as_posix(): _sha256(path) for path in tree.rglob("*.py")
        }
        if fingerprints != seal[arm]:
            raise SystemExit(f"Pub-Eval {arm} module tree differs from the freeze: {tree}")


def _score_claims(scoring, pred: list[dict], truth: list[dict]) -> dict:
    """Retain the sealed all-record score; independently match the retained set."""
    full = scoring.claim_score(pred, truth)
    # Same abstention definition as the frozen scorer; do not alter its source seal.
    retained = [
        p for p in pred
        if "scope_binding_abstained" not in p.get("review_flags", ())
        and not (p.get("binding") or {}).get("unresolved_fields")
    ]
    if len(retained) != full["emitted"] - full["abstained"]:
        raise ValueError("Retained-set predicate disagrees with the frozen scorer")
    scored = scoring.claim_score(retained, truth)
    return {**full, "retained": len(retained), "retained_correct": scored["correct"]}


def _pooled_claim_summary(claims: list[dict]) -> dict:
    counts = {
        k: sum(c[k] for c in claims)
        for k in ("correct", "emitted", "gold", "abstained", "accepted", "retained", "retained_correct")
    }
    # Undefined conditional ratios are JSON null, not zero (nor a fabricated denominator).
    return {
        **counts,
        "claim_f1_macro": statistics.mean(c["f1"] for c in claims) if claims else 0.0,
        "claim_f1_pooled": 2 * counts["correct"] / max(1, counts["gold"] + counts["emitted"]),
        "selective_precision": counts["retained_correct"] / counts["retained"] if counts["retained"] else None,
        "retained_reference_recall": counts["retained_correct"] / counts["gold"] if counts["gold"] else None,
        "coverage": counts["retained"] / counts["emitted"] if counts["emitted"] else None,
    }


def run_pub_eval_portable(out_dir: Path, reference_root: Path | None = None) -> None:
    """Run a verified current or historical Apex arm on the frozen Pub-Eval corpus."""
    if sys.version_info < (3, 11):
        raise SystemExit("Pub-Eval needs Python 3.11+ for its frozen worker; use Python 3.12 as in the README.")
    verify_pub_eval_seal(reference_root)
    v12 = ROOT / "benchmarks/v12_pub"
    v9 = ROOT / "benchmarks/v9_unseen"
    replay_path = ROOT / "results/milestone_5/replay.py"
    sys.path[:0] = [str(v9), str(ROOT)]
    spec = spec_from_file_location("milestone_5_replay", replay_path)
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)
    import score as scoring
    from superextract.graph.adapters import _parse_html_table

    worker_mode = "on" if reference_root is None else "reference"
    worker_env = ENV.copy()
    if reference_root is not None:
        worker_env["SUPEREXTRACT_M5_REFERENCE"] = str(reference_root.resolve())

    papers = json.loads((v12 / "manifest.json").read_text(encoding="utf-8"))["papers"]
    gold = json.loads((v12 / "gold.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    per_paper: dict[str, dict] = {}
    for idx, paper in enumerate(papers, 1):
        pmc = paper["pmcid"]
        pdf_path = v12 / "sources" / pmc / "article.pdf"
        if not pdf_path.is_file():
            raise SystemExit(f"Missing Pub-Eval PDF: {pdf_path}")
        if _sha256(pdf_path) != paper["pdf_sha256"]:
            raise SystemExit(f"SHA-256 mismatch for {pmc}")
        target = raw_dir / f"{pmc}.json"
        stats_path = target.with_suffix(".stats.json")
        t0 = time.monotonic()
        with target.with_suffix(".log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, str(replay_path), "--worker", worker_mode, str(pdf_path), str(target)],
                cwd=ROOT,
                env=worker_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=300,
                check=True,
            )
        elapsed = time.monotonic() - t0
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        stats["seconds"] = elapsed
        graph = json.loads(target.read_text(encoding="utf-8"))["graph"]
        truth = gold[pmc]
        html = [t["html"] for t in truth["tables"]]
        rows = [_parse_html_table(t)[0] for t in html]
        apex = scoring.apex_records(graph)
        drops = [
            a
            for a in graph.get("metadata", {}).get("conservation_audit", {}).get("alarms", [])
            if a["code"] == "SILENT_MEASUREMENT_DROP"
        ]
        item = {
            **stats,
            "family": paper["family"],
            "table_f1": scoring.table_structural_f1(apex["rows"], rows)["f1"],
            "html_teds": scoring.tables_macro_html_teds(apex["html"], html),
            "drop_alarms": len(drops),
            "flagged_cells": sum(a["numeric_body_cells"] for a in drops),
        }
        if truth["claims"]:
            pred = scoring.scoped_claims(apex["claims"], truth["regions"])
            item["claims"] = _score_claims(scoring, pred, truth["claims"])
        per_paper[pmc] = item
        print(
            f"[{idx:02d}/{len(papers)}] [{paper['family']}] {pmc}: "
            f"table_f1={item['table_f1']:.3f} teds={item['html_teds']:.3f} "
            f"{elapsed:.2f}s parent={item['parent_peak_mib']:.1f}MiB worker={item['worker_peak_mib']:.1f}MiB",
            flush=True,
        )

    all_rows = list(per_paper.values())
    claims = [r["claims"] for r in all_rows if "claims" in r]
    summary = {
        "arm": "m6_4_on" if reference_root is None else "m3b",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "papers": len(all_rows),
        "claim_papers": len(claims),
        "table_f1": statistics.mean(r["table_f1"] for r in all_rows),
        "html_teds": statistics.mean(r["html_teds"] for r in all_rows),
        **_pooled_claim_summary(claims),
        "total_time_s": sum(r["seconds"] for r in all_rows),
        "p95_s": replay.percentile([r["seconds"] for r in all_rows]),
        "median_parent_peak_mib": statistics.median(r["parent_peak_mib"] for r in all_rows),
        "max_parent_peak_mib": max(r["parent_peak_mib"] for r in all_rows),
        "max_worker_peak_mib": max(r["worker_peak_mib"] for r in all_rows),
        "drop_alarms": sum(r["drop_alarms"] for r in all_rows),
        "flagged_cells": sum(r["flagged_cells"] for r in all_rows),
        "failed_pages": sum(len(r["failed_pages"]) for r in all_rows),
    }
    out_json = out_dir / "pub_eval_portable.json"
    out_json.write_text(json.dumps({"summary": summary, "per_paper": per_paper}, indent=2) + "\n", encoding="utf-8")
    print("Pub-Eval portable summary:", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce SuperExtract Milestone 6.4 benchmarks and paper artifacts.",
        epilog=(
            "No arguments: show this guide; no checks are run. "
            "For the public 27-paper replay, use Python 3.12, fetch the frozen inputs "
            "and rebuild the gold as described in the README, then run: "
            "python reproduce_paper.py --suite pub_eval --out-dir replay/apex. "
            "Suites verify and all additionally require the original, undistributed v8 audit inputs."
        ),
    )
    parser.add_argument(
        "--suite",
        choices=("verify", "worker_tests", "core", "pub_eval", "artifacts", "all"),
        help=(
            "verify: v8 SHA-256 locks, perf_guard, and the full test suite; "
            "worker_tests: isolated PageWorker test module; "
            "core: 20-doc benchmark_v1; "
            "pub_eval: portable 27-paper frozen Pub-Eval (Apex M6.4); "
            "artifacts: regenerate paper/tables/*.tex and paper/figures/*.tex from verified JSONs; "
            "all: verify + core + pub_eval + artifacts."
        ),
    )
    parser.add_argument(
        "--out-dir",
        default="",
        help="Optional output directory override for core / pub_eval runs.",
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        help="With --suite pub_eval, replay the sealed M3B module tree in this directory.",
    )
    if len(sys.argv) == 1:
        parser.print_help()
        return
    args = parser.parse_args()
    if args.suite is None:
        parser.error("select --suite (or run without arguments for the replay guide)")
    if args.reference_root is not None and args.suite != "pub_eval":
        parser.error("--reference-root requires --suite pub_eval")

    if args.suite in ("verify", "all"):
        verify_locked_hashes()
        run_step("Performance guardrails (10/10)", [sys.executable, "benchmarks/perf_guard.py"])
        run_step(
            "Unit & regression test suite",
            [sys.executable, "-m", "pytest", "-W", "error::FutureWarning", "tests", "-q"],
        )

    if args.suite == "worker_tests":
        run_step(
            "PageWorker tests",
            [sys.executable, "-m", "pytest", "-W", "error::FutureWarning", "tests/test_page_worker.py", "-q"],
        )

    if args.suite in ("core", "all"):
        out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "results/milestone_6_4_regen/v1_core")
        out_dir.mkdir(parents=True, exist_ok=True)
        run_step(
            "Core 20-doc benchmark_v1",
            [sys.executable, "benchmarks/benchmark_v1.py", "--suite", "all", "--out-dir", str(out_dir)],
        )

    if args.suite in ("pub_eval", "all"):
        default_dir = ROOT / ("results/milestone_6_4_linux/pub_eval" if platform.system() == "Linux" else "results/milestone_6_4_portable/pub_eval")
        if args.reference_root is not None:
            default_dir = default_dir.with_name("pub_eval_m3b")
        out_dir = Path(args.out_dir) if args.out_dir else default_dir
        run_pub_eval_portable(out_dir, args.reference_root)

    if args.suite in ("artifacts", "all"):
        art_script = ROOT / "paper/build_artifacts.py"
        if not art_script.is_file():
            raise SystemExit(f"Missing {art_script}")
        run_step("Build deterministic LaTeX tables & vector figures", [sys.executable, str(art_script)])

    print("Reproducibility run complete.", flush=True)


if __name__ == "__main__":
    main()
