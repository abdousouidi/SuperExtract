"""Milestone 1 falsification tests through the supported Apex entry point."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pymupdf
import pytest

from superextract import Pipeline

ROOT = Path(__file__).resolve().parents[1]
OUTLIER = ROOT / "benchmarks/blind_holdout_v8/papers/PMC13658891/article.pdf"


def test_over_budget_frame_never_publishes_geometry(tmp_path: Path) -> None:
    from superextract.graph.page_worker import PageResourceError, _capture_page

    class Geometry:
        def get_bboxlog(self) -> list[object]:
            return []

        def get_cdrawings(self, *, callback: Callable[[dict[str, Any]], None]) -> None:
            callback({"items": [("l", (0.0, 0.0), (1.0, 1.0))]})

    packet = tmp_path / "page.bin"
    with pytest.raises(PageResourceError, match="quota"):
        _capture_page(Geometry(), packet, 16)
    assert list(tmp_path.iterdir()) == []


def test_worker_replay_preserves_transformed_vector_geometry(tmp_path: Path) -> None:
    from superextract.graph.page_worker import PageWorker

    path = tmp_path / "form.pdf"
    with pymupdf.open() as drawing, pymupdf.open() as document:
        form = drawing.new_page(width=200, height=100)
        form.draw_rect((15, 15, 100, 70), color=(1, 0, 0), fill=(0, 1, 0))
        form.draw_line((30, 20), (30, 65))
        page = document.new_page()
        page.show_pdf_page(pymupdf.Rect(50, 100, 450, 300), drawing, 0)
        page.set_rotation(90)
        document.save(path)

    with pymupdf.open(path) as document, PageWorker(path, None, None) as worker:
        source = document[0]
        replay = worker.page(source)
        assert list(replay.get_cdrawings()) == source.get_cdrawings()
        assert list(replay.get_drawings()) == source.get_drawings()
        assert replay.get_bboxlog() == source.get_bboxlog()
        assert list(replay.get_cdrawings()) == source.get_cdrawings()


def test_apex_commits_selected_pages_with_original_provenance(tmp_path: Path) -> None:
    source = tmp_path / "continued.pdf"
    with pymupdf.open() as doc:
        for index in range(3):
            page = doc.new_page()
            page.insert_text(
                (72, 100), f"Sample {index + 1} has a measured mass of {index + 2}.0 kg.",
            )
        doc.save(source)

    result = Pipeline(preset="apex", verify_numbers=False).run(source, pages="1,3")
    assert result.graph is not None
    assert {(record.page, record.value) for record in result.measurements} == {(1, 2.0), (3, 4.0)}
    assert all(record.bbox for record in result.measurements)
    transaction = result.graph.metadata.get("page_transactions")
    assert transaction is not None, "Apex ran native extraction without page transactions"
    assert transaction["committed_pages"] == [1, 3]
    assert transaction["worker_peak_rss_bytes"] <= 384 * 1024**2
    if os.environ.get("SUPEREXTRACT_CGROUP_ROOT"):
        assert 0 < transaction["cgroup_peak_bytes"] <= 384 * 1024**2


def test_real_dense_pdf_respects_worker_and_parent_limits(tmp_path: Path) -> None:
    if not OUTLIER.is_file():
        pytest.skip("Optional third-party dense PDF outlier not present in public release")
    script = tmp_path / "measure.py"
    script.write_text(
        """
import json
import resource
import sys
from superextract import Pipeline

if __name__ == "__main__":
    result = Pipeline(preset="apex", verify_numbers=False).run(sys.argv[1])
    graph = result.graph
    rss_before_output = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with open(sys.argv[2], "w") as output:
        json.dump(graph.to_dict(), output)
    scale = 1 if sys.platform == "darwin" else 1024
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({
        "rss": rss * scale,
        "serialization_growth": (rss - rss_before_output) * scale,
        "tables": [t.page for t in graph.tables],
        "claims_on_four": sum(m.page == 4 for m in graph.measurements),
        "pages": [p.page for p in graph.page_summaries],
        "transaction": graph.metadata.get("page_transactions"),
    }))
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(OUTLIER), str(tmp_path / "result.json")],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=240,
        check=True,
    )
    observed = json.loads(proc.stdout.strip().splitlines()[-1])
    parent_limit_mib = 256 if sys.platform == "darwin" else 384
    assert 0 < observed["rss"] <= parent_limit_mib * 1024**2, observed
    assert observed["serialization_growth"] <= 16 * 1024**2, observed
    assert observed["transaction"]["worker_peak_rss_bytes"] <= 384 * 1024**2
    assert observed["pages"] == list(range(1, 20))
    assert 4 in observed["tables"]
    assert observed["claims_on_four"] >= 21
