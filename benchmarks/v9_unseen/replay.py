"""Run the frozen set in blind serial order. Inspect aggregate process status only."""
from pathlib import Path
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

import psutil

BASE = Path(__file__).resolve().parent
PARENT = BASE.parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(mapping):
    for path,digest in mapping.items():
        if sha(Path(path)) != digest:
            raise RuntimeError(f"Frozen input verification failed for {path}")


def run():
    spec = json.loads((BASE/"preregister.json").read_text())
    check(spec["sha256"])
    check(spec["extractor_fingerprints"])
    work = Path(spec["output_dir"])
    work.mkdir(exist_ok=True, parents=True)
    if (work/"complete.json").exists():
        raise RuntimeError("The frozen trial is already complete")
    env = dict(os.environ, **spec["environment"])
    env.pop("SUPEREXTRACT_CGROUP_ROOT", None)
    env.pop("PYTHONPATH", None)
    for row in spec["papers"]:
        for name in row["order"]:
            variant = spec["operating_points"][name]
            out = work/name/row["pmcid"]
            out.mkdir(exist_ok=True, parents=True)
            stats, data = out/"stats.json", out/"document.json"
            if stats.exists():
                continue
            start = time.perf_counter()
            command = [variant["python"], str(BASE/"worker.py"), name, row["pdf_path"], str(data), str(stats), variant["source_root"]]
            with (out/"stderr.log").open("w") as log:
                proc = subprocess.Popen(command, cwd=PARENT, env=env, stdout=log, stderr=log, start_new_session=True)
                child = psutil.Process(proc.pid)
                reason = None
                sampled_peak = 0.0
                while proc.poll() is None:
                    try:
                        parent_mib = child.memory_info().rss / 2**20
                    except psutil.NoSuchProcess:
                        parent_mib = 0
                    sampled_peak=max(sampled_peak,parent_mib)
                    if parent_mib > spec["watchdog_parent_mib"]:
                        reason = "sampled_parent_rss_ceiling"
                    if time.perf_counter() - start > spec["timeout_s"]:
                        reason = "timeout"
                    if reason:
                        os.killpg(proc.pid, signal.SIGKILL)
                        break
                    time.sleep(0.05)
                rc = proc.wait()
            timing=time.perf_counter()-start
            value = json.loads(stats.read_text()) if stats.exists() and rc==0 else {
                "status": "failed", "pages": [], "peak_rss_mib": None,
                "worker_peak_rss_mib": None, "worker_cgroup_peak_mib": None, "warnings": [],
            }
            missing = set(range(1, row["pages"] + 1)) - set(value["pages"])
            missing |= set(value.get("error_pages", []))
            value.update(seconds=timing, failed_or_unreturned_pages=len(missing),
                         returncode=rc, watchdog_reason=reason, sampled_parent_peak_mib=sampled_peak)
            stats.write_text(json.dumps(value, indent=2)+"\n")
            print(row["pmcid"], name, value["status"], round(timing,3), flush=True)
    check(spec["sha256"])
    check(spec["extractor_fingerprints"])
    (work/"complete.json").write_text(json.dumps({"preregister_sha256":sha(BASE/"preregister.json"),
                                                "finished_unix":time.time()},indent=2)+"\n")


if __name__=="__main__":
    run()
