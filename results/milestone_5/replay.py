"""Matched M4E.1 and Milestone 5 replay using the frozen scoring functions."""

from collections import Counter, defaultdict
import ctypes
from hashlib import file_digest, sha256
import importlib.util
from itertools import permutations
import json
import math
import os
from pathlib import Path
import platform
import resource
from statistics import mean
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
V8 = ROOT / "benchmarks/blind_holdout_v8"
V9 = ROOT / "benchmarks/v9_unseen"
BASE = V9
ADDENDUM = ROOT / "benchmarks/v8_jats_audited/si_addendum.json"
ADDENDUM_SHA = "a300529efd411890327558cdfa5df05ef8f90e6b870cdeb412758e045c7c38cf"
ARMS = ("reference", "off", "on")
sys.path.insert(0, str(ROOT))


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


sha = digest


def check(mapping):
    for path, expected in mapping.items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f"Frozen input verification failed for {path}")


def verify_locked():
    actual = digest(ADDENDUM)
    if actual != ADDENDUM_SHA:
        raise RuntimeError("The locked audited addendum changed")
    paths = json.loads(ADDENDUM.read_text())["sha256"]
    if len(paths) != 24:
        raise RuntimeError("Unexpected number of frozen files")
    for relative, expected in paths.items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(V8) or "v10" in str(path).lower() or digest(path) != expected:
            raise RuntimeError(f"Locked input verification failed: {relative}")
    return {"v8": paths, "v8_audited": actual}


def worker(mode, pdf, target):
    if mode == "reference":
        sys.path.insert(0, os.environ["SUPEREXTRACT_M5_REFERENCE"])
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    from superextract import Pipeline

    import superextract.pipeline as pipeline_module
    import superextract.metrology.verifier as verifier_module
    verify=verifier_module.calibrate_and_verify_graph
    def serial_verify(*args, **kwargs):
        kwargs["max_workers"]=1
        return verify(*args, **kwargs)
    verifier_module.calibrate_and_verify_graph=serial_verify
    pipeline_module.calibrate_and_verify_graph=serial_verify
    options = {} if mode == "reference" else {"table_binding_mode": mode}
    result = Pipeline(preset="apex", **options).run(pdf)
    graph = result.graph
    semantics = graph.metadata.get("schema_binder", {})
    runs=graph.runtime_stats.get("schema_binder_runs",[]) if hasattr(graph,"runtime_stats") else []
    profiles={}
    for run in runs:
        for table,profile in run["profiles"].items():
            dest=profiles.setdefault(table,{key:0.0 for key in profile})
            for key,value in profile.items():dest[key]+=value
    binder={"profiles":profiles,"counts":semantics.get("counts",{}),"total_ms":sum(run["total_ms"] for run in runs)}
    exit_event=graph.runtime_stats.get("geometry_worker_exit",{}) if hasattr(graph,"runtime_stats") else {}
    with target.open("w") as stream:
        json.dump({"graph": graph.to_dict(), "si_quantities": [{"value": q.value, "unit": q.unit}
                                                              for q in result.quantities]},
                  stream, ensure_ascii=False)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dump(target.with_suffix(".stats.json"), {
        "geometry_worker_exit": exit_event,
        "parent_peak_mib": peak / (2**20 if platform.system() == "Darwin" else 2**10),
        "worker_peak_mib": (graph.metadata.get("page_transactions", {}).get("worker_peak_rss_bytes") or 0) / 2**20,
        "failed_pages": graph.metadata.get("failed_pages") or [],
        "binder_profiles": binder.get("profiles", {}),
        "binder_document_total_ms": binder.get("total_ms", 0),
        "counts": binder.get("counts", {}),
    })


class _MemoryTimeline:
    """External same-interval RSS sampler. It records a lower bound on the peak."""

    def __init__(self, path, start):
        self.stream = path.open("w")
        self.stream.write("elapsed_ms,read_window_us,parent_bytes,active_descendant_bytes,pids\n")
        self.start = start
        self.last = start
        self.max_interval = 0.0
        self.peak = 0
        self.count = 0
        if platform.system() == "Darwin":
            lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            task = lib.proc_pidinfo
            task.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
            task.restype = ctypes.c_int
            children = lib.proc_listchildpids
            children.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            children.restype = ctypes.c_int
            memory = (ctypes.c_uint64 * 12)()
            pids = (ctypes.c_int * 128)()

            def rss(pid):
                return int(memory[1]) if task(pid, 4, 0, memory, ctypes.sizeof(memory)) == ctypes.sizeof(memory) else 0

            def descendants(pid):
                n = children(pid, pids, ctypes.sizeof(pids))
                return tuple(pids[:max(0, min(n, len(pids)))])

            self.rss, self.children = rss, descendants
        else:
            import psutil
            def rss(pid):
                try:
                    return psutil.Process(pid).memory_info().rss
                except psutil.NoSuchProcess:
                    return 0
            def descendants(pid):
                try:
                    return tuple(p.pid for p in psutil.Process(pid).children())
                except psutil.NoSuchProcess:
                    return ()
            self.rss, self.children = rss, descendants

    def sample(self, pid):
        begin = time.monotonic()
        parent = self.rss(pid)
        active = []
        seen = {pid}
        todo = list(self.children(pid))
        while todo:
            child = todo.pop()
            if child not in seen:
                seen.add(child)
                active.append((child, self.rss(child)))
                todo.extend(self.children(child))
        child_bytes = sum(size for _, size in active)
        end = time.monotonic()
        self.peak = max(self.peak, parent + child_bytes)
        self.max_interval = max(self.max_interval, begin - self.last)
        self.last = begin
        self.count += 1
        listed = ";".join(str(p) for p, size in active if size)
        self.stream.write(f"{(begin - self.start) * 1000:.3f},{(end - begin) * 1e6:.1f},{parent},{child_bytes},{listed}\n")

    def close(self):
        self.stream.close()


def replay():
    verify_locked()
    orders = tuple(permutations(ARMS))
    for corpus, manifest, arms in (
        ("v9_dev", json.loads((V9 / "manifest.json").read_text())["papers"], ARMS),
        ("v8", json.loads((V8 / "manifest.json").read_text())["papers"], ARMS),
    ):
        for index, article in enumerate(manifest):
            pmc = article["pmcid"]
            pdf = Path(article["pdf_path"]).resolve()
            allowed = V8 if corpus == "v8" else V9
            if not pdf.is_relative_to(allowed) or "v10" in str(pdf).lower():
                raise RuntimeError(f"Unexpected benchmark input: {pdf}")
            dest = OUT / "raw" / corpus / pmc
            dest.mkdir(parents=True, exist_ok=True)
            order = orders[index % len(orders)] if len(arms) == 3 else arms[::1 if index % 2 == 0 else -1]
            for arm in order:
                output = dest / f"{arm}.json"
                metadata = output.with_suffix(".stats.json")
                if metadata.exists() and "seconds" in json.loads(metadata.read_text()):
                    continue
                start = time.monotonic()
                monitor = _MemoryTimeline(output.with_suffix(".rss.csv"), start)
                try:
                    with output.with_suffix(".log").open("w") as log:
                        with subprocess.Popen(
                            [sys.executable, __file__, "--worker", arm, str(pdf), str(output)],
                            cwd=ROOT, stdout=log, stderr=log,
                        ) as process:
                            while process.poll() is None:
                                monitor.sample(process.pid)
                                if time.monotonic() - start > 300:
                                    process.kill()
                                    raise TimeoutError(f"{corpus} {pmc} {arm}")
                                time.sleep(.005)
                            if process.returncode:
                                raise RuntimeError(f"{corpus} {pmc} {arm} exited {process.returncode}")
                finally:
                    monitor.close()
                stats = json.loads(metadata.read_text())
                exit_event=stats.get("geometry_worker_exit",{})
                if exit_event.get("monotonic_ns"):
                    event_ms=(exit_event["monotonic_ns"] / 1e9-start)*1000
                    with output.with_suffix(".rss.csv").open("a") as trace:
                        trace.write(f"{event_ms:.3f},0,0,0,worker_exit:{exit_event['pid']}\n")
                    stats["geometry_worker_exit_elapsed_ms"]=event_ms
                stats["seconds"] = time.monotonic() - start
                stats.update(concurrent_sampled_rss_mib=monitor.peak / 2**20, rss_samples=monitor.count,
                             largest_interval_ms=monitor.max_interval * 1000)
                dump(metadata, stats)
                print(corpus, pmc, arm, round(stats["seconds"], 2), flush=True)


def percentile(values, fraction=0.95):
    order = sorted(values)
    return order[max(0, math.ceil(fraction * len(order)) - 1)] if order else None



def _contracts(graph, arm):
    from superextract.metrology.observation_ids import (
        canonical_observation_id, canonical_observation_key as _identity, canonical_observations,
    )

    table_readings = [m for m in graph["measurements"] if m["source"].startswith("table")]
    identities = []
    for m, ordinal in canonical_observations(table_readings):
        computed = canonical_observation_id(m, ordinal)
        assert m.get("observation_id") == computed, (arm, m.get("node_id"), m.get("bbox"))
        identities.append(m["observation_id"])
    readings = sorted((_identity(m) for m in table_readings), key=repr)
    labels = sorted(((_identity(m), m.get("property_name")) for m in table_readings), key=repr)
    repair = graph["metadata"].get("conservation_repair", {})
    return {
        "grids": sha256(json.dumps(graph["tables"], sort_keys=True).encode()).hexdigest(),
        "observations": sha256(repr(readings).encode()).hexdigest(),
        "observation_ids": sha256(repr(sorted(identities, key=repr)).encode()).hexdigest(),
        "dispositions": sha256(json.dumps(repair, sort_keys=True).encode()).hexdigest(),
        "canonical_labels": sha256(repr(labels).encode()).hexdigest(),
    }


def _upper(errors, n):
    if not n or errors == n:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(40):
        p = (low + high) / 2
        if sum(math.comb(n, x) * p**x * (1 - p)**(n - x) for x in range(errors + 1)) > .05:
            low = p
        else:
            high = p
    return high


def _risk(v9, examples, bases, threshold, *, verified):
    accepted = errors = tables = unsafe_tables = total = clusters = unsafe_clusters = 0
    for pred, truth, certs in examples:
        by_table = defaultdict(list)
        by_cluster = defaultdict(list)
        for m in pred:
            total += 1
            sources = [certs[wid] for wid in m.get("witness_ids", ()) if wid in certs]
            lifted = tuple(sorted({c["lift_id"] for c in sources if c["basis"] == "primary_key_projection"}))
            basis = "primary_key_projection" if lifted else m.get("entity_basis")
            if (basis in bases and (m.get("polarity_margin") or 0) >= threshold
                    and not m.get("unresolved_fields")
                    and (not verified or m.get("verification_status") == "verified")):
                by_table[m["node_id"]].append(m)
                by_cluster[m["node_id"], tuple(sorted(c["id"] for c in sources)) or (m["observation_id"],)].append(m)
        for group in by_table.values():
            bad = len(group) - v9.claim_score(group, truth)["correct"]
            accepted += len(group)
            errors += bad
            tables += 1
            unsafe_tables += bool(bad)
        for group in by_cluster.values():
            clusters += 1
            unsafe_clusters += v9.claim_score(group, truth)["correct"] != len(group)
    return {
        "eligible_verified_only": verified, "threshold": threshold, "accepted": accepted,
        "claim_errors": errors, "claims_in_scope": total, "coverage": accepted / max(1, total),
        "claim_error_rate": errors / accepted if accepted else None, "claim_upper95": _upper(errors, accepted),
        "accepted_tables": tables, "tables_with_errors": unsafe_tables, "table_upper95": _upper(unsafe_tables, tables),
        "clusters": clusters, "clusters_with_errors": unsafe_clusters,
        "cluster_upper95": _upper(unsafe_clusters, clusters),
    }


def score():
    from benchmarks import eval_blind_holdout as v8
    from benchmarks.si_addendum import load_si_addendum

    spec = importlib.util.spec_from_file_location("v9_scoring", V9 / "score.py")
    v9 = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(V9))
    spec.loader.exec_module(v9)
    locked = verify_locked()
    audit = load_si_addendum(ADDENDUM, V8)
    gold9 = json.loads((V9 / "gold.json").read_text())
    gold8 = json.loads((V8 / "exhaustive_gold.json").read_text())
    labeled = [pmc for pmc, val in gold9.items() if val["claims"]]
    assert all(v9.claim_score([], gold9[pmc]["claims"])["f1"] == 0 for pmc in labeled)
    reading = {"value": 3.0, "unit": "eV"}
    assert all(not v9.same_value(reading, {"value": value, "unit": "eV"}) for value in (1.5, 0.0))
    papers8 = {p["pmcid"]: p for p in json.loads((V8 / "manifest.json").read_text())["papers"]}
    validation = {"calibration": [], "evaluation": []}
    out = {"v9_dev": {}, "v8": {}, "locked_hashes": locked}
    per_doc = {"v9_dev": {}, "v8": {}}
    for corpus, articles in (("v9_dev", gold9), ("v8", papers8)):
        for mode in ARMS:
            documents = per_doc[corpus][mode] = {}
            emissions = {}
            for pmc, paper in articles.items():
                path = OUT / "raw" / corpus / pmc / f"{mode}.json"
                payload = json.loads(path.read_text())
                stats = json.loads(path.with_suffix(".stats.json").read_text())
                graph = payload["graph"]
                evidence = graph["metadata"].get("schema_binder", {})
                documents[pmc] = info = {
                    **stats, "hashes": _contracts(graph, mode),
                    "mechanism_counts": dict(Counter(m.get("entity_basis") or "abstained" for m in graph["measurements"] if m["source"].startswith("table"))),
                    "witness_counts": dict(Counter(
                        (c["basis"] + ":" + c["role"]) for c in evidence.get("witnesses", {}).values()
                    )),
                }
                pred = v9.apex_records(graph)
                if corpus == "v9_dev":
                    if pmc not in labeled:
                        continue
                    records = v9.scoped_claims(pred["claims"], paper["regions"])
                    info["claims"] = v9.claim_score(records, paper["claims"])
                    info["mechanisms"] = {basis: v9.claim_score([m for m in records if (m.get("entity_basis") or "abstained")==basis], paper["claims"])
                                          for basis in ("structural", "structural_key", "caption_subject_witness", "primary_key_projection", "abstained")}
                    if mode == "on":
                        split = "calibration" if labeled.index(pmc) % 2 == 0 else "evaluation"
                        validation[split].append((records, paper["claims"], evidence.get("witnesses", {})))
                    continue
                xml = Path(paper["nxml_path"]).resolve()
                if not xml.is_relative_to(V8):
                    raise RuntimeError(f"Unexpected locked JATS input {xml}")
                truth = v8.parse_pmc_jats_ground_truth(xml, doc_id=pmc)
                jats = v8._parse_xml_tolerant(xml.read_text())
                html = [v8._jats_table_to_html(node) for wrap in jats.findall(".//table-wrap")
                        if (node := wrap.find(".//table")) is not None]
                si = truth.get("si_quantities") or []
                audited = audit[pmc].apply(si) if pmc in audit else si
                drops = [a for a in graph["metadata"].get("conservation_audit", {}).get("alarms", ())
                         if a["code"] == "SILENT_MEASUREMENT_DROP"]
                info.update({
                    "table_f1": round(v8.table_structural_f1(pred["rows"], truth["tables"])["f1"], 4),
                    "html_teds": round(v8.tables_macro_html_teds(pred["html"], html, structure_only=False), 4),
                    "frozen_si_f1": round(v8.si_quantity_f1("", si, pred_quantities=payload["si_quantities"])["f1"], 4),
                    "audited_si_f1": round(v8.si_quantity_f1("", audited, pred_quantities=payload["si_quantities"])["f1"], 4),
                    "drop_alarms": len(drops),
                    "flagged_numeric_cells": sum(a.get("numeric_body_cells", 0) for a in drops),
                })
                emissions[pmc] = {"measurements": graph["measurements"]}
            rows = list(documents.values())
            claims = [d["claims"] for d in rows if "claims" in d]
            counts = Counter()
            witnesses = Counter()
            profiles = []
            for row in rows:
                counts.update(row["counts"])
                witnesses.update(row["witness_counts"])
                profiles.extend(row["binder_profiles"].values())
            metrics = out[corpus][mode] = {
                "p95_s": percentile([d["seconds"] for d in rows]),
                "max_concurrent_sampled_rss_mib": max(d["concurrent_sampled_rss_mib"] for d in rows),
                "max_concurrent_sampling_gap_ms": max(d["largest_interval_ms"] for d in rows),
                "max_parent_ru_maxrss_mib": max(d["parent_peak_mib"] for d in rows),
                "max_worker_ru_maxrss_mib": max(d["worker_peak_mib"] for d in rows),
                "failed_pages": sum(len(d["failed_pages"]) for d in rows),
                "binder_counts": dict(counts),
                "witness_counts": dict(witnesses),
                "binder_table_count": len(profiles),
                "binder_p95_ms": {stage: percentile([p[stage] for p in profiles])
                                  for stage in ("setup_ms", "factorization_ms", "bridge_ms", "linkage_ms", "witness_ms", "identity_ms", "materialization_ms", "total_ms")}
                                  if profiles else None,
                "binder_total_p95_ms": percentile([p["total_ms"] for p in profiles]),
            }
            if claims:
                metrics.update(f1=mean(c["f1"] for c in claims),
                               **{k: sum(c[k] for c in claims) for k in ("correct", "emitted", "gold", "abstained")})
            if corpus == "v8":
                metrics.update({k: round(mean(d[k] for d in rows), 4)
                                for k in ("table_f1", "html_teds", "frozen_si_f1", "audited_si_f1")})
                metrics["claims"] = v8._evaluate_exhaustive_claims(papers8, emissions, gold8)
                for k in ("drop_alarms", "flagged_numeric_cells"):
                    metrics[k] = sum(d[k] for d in rows)

    for arm in ARMS:
        mechanism = {}
        for basis in ("structural", "structural_key", "caption_subject_witness", "primary_key_projection", "abstained"):
            rows = [p["mechanisms"][basis] for p in per_doc["v9_dev"][arm].values() if "mechanisms" in p]
            mechanism[basis] = {k: sum(row[k] for row in rows) for k in ("correct", "emitted", "abstained")}
        out["v9_dev"][arm]["mechanisms"] = mechanism
    out["paired"] = {}
    for corpus, arms in per_doc.items():
        summary = out["paired"][corpus] = {}
        for against in ("reference", "off"):
            a, b = arms["on"], arms[against]
            summary[against] = {
                "p95_relative_change": out[corpus]["on"]["p95_s"] / out[corpus][against]["p95_s"] - 1,
                "equal_hashes": {field: sum(a[pmc]["hashes"][field] == b[pmc]["hashes"][field] for pmc in a)
                                 for field in next(iter(a.values()))["hashes"]},
                "papers": len(a),
            }
            if corpus == "v9_dev":
                summary[against]["paired_bootstrap95"] = v9.paired_ci([
                    a[pmc]["claims"]["f1"] - b[pmc]["claims"]["f1"] for pmc in labeled
                ])

    maximum = max(((m.get("polarity_margin") or 0) for group in validation.values()
                   for pred, _, _ in group for m in pred), default=0)
    curve = out["risk_coverage"] = {
        split: {
            name: [_risk(v9, group, bases, threshold, verified=verified)
                   for threshold in range(1, max(1, maximum) + 2) for verified in (True, False)]
            for name, bases in (("direct", {"caption_subject_witness"}), ("lifted", {"primary_key_projection"}))
        }
        for split, group in validation.items()
    }
    valid = []
    for direct, lifted in zip(curve["calibration"]["direct"], curve["calibration"]["lifted"]):
        if direct["eligible_verified_only"] and any(
            x["accepted"] and max(x["claim_upper95"], x["table_upper95"], x["cluster_upper95"]) <= .05
            for x in (direct, lifted)
        ):
            valid.append((direct["accepted"] + lifted["accepted"], direct["threshold"]))
    candidate = max(valid)[1] if valid else None
    out["calibration_threshold_nominated"] = candidate
    out["evaluation_threshold_passes"] = candidate is not None and any(
        row["threshold"] == candidate and row["eligible_verified_only"] and row["accepted"]
        and max(row["claim_upper95"], row["table_upper95"], row["cluster_upper95"]) <= .05
        for rows in curve["evaluation"].values() for row in rows
    )
    out["empty_binder_negative_control_f1"] = 0.0
    out["signed_and_relative_matching_controls_passed"] = True
    out["production_auto_accept_threshold"] = None
    out["papers"] = per_doc
    dump(OUT / "metrics.json", out)
    print("Locked hashes reverified. Paired metrics written.", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
    elif sys.argv[1:] == ["--score"]:
        score()
    else:
        replay()
        score()
