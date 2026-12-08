"""Serial, bounded native geometry transactions for Apex PDF ingestion."""

from __future__ import annotations

import ctypes
import inspect
import gc
import json
import os
import pickle
import resource
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Iterator

if TYPE_CHECKING:
    import pymupdf

_MIB = 1024**2
_RSS_LIMIT = 384 * _MIB
_WATCHDOG_LIMIT = 320 * _MIB
_MAX_RECORD = 2 * _MIB
_MAX_SPOOL = 512 * _MIB
_PAGE_SECONDS = 45.0
_SIZE = struct.Struct("!I")
_DRAWING_KEYS = (
    "closePath", "fill", "color", "width", "lineCap", "lineJoin", "dashes",
    "stroke_opacity", "fill_opacity", "even_odd",
)


class PageResourceError(RuntimeError):
    """The requested page could not be extracted within the declared budget."""


def _peak_rss() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def _resident_reader() -> Callable[[int], int]:
    if sys.platform == "darwin":
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        task_info = libproc.proc_pidinfo
        task_info.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        task_info.restype = ctypes.c_int
        # proc_taskinfo has 96 bytes. pti_resident_size is its second uint64.
        buffer = (ctypes.c_uint64 * 12)()

        def resident(pid: int) -> int:
            size = task_info(pid, 4, 0, buffer, ctypes.sizeof(buffer))
            return int(buffer[1]) if size == ctypes.sizeof(buffer) else 0

        return resident
    if sys.platform.startswith("linux"):
        page_size = os.sysconf("SC_PAGE_SIZE")

        def resident(pid: int) -> int:
            try:
                fields = Path(f"/proc/{pid}/statm").read_text().split()
            except (FileNotFoundError, ProcessLookupError):
                return 0
            return int(fields[1]) * page_size if len(fields) >= 2 else 0

        return resident
    raise PageResourceError(f"Apex geometry RSS watchdog is unavailable on {sys.platform}")


def _write_record(file: BinaryIO, record: object, remaining: int) -> int:
    payload = pickle.dumps(record, protocol=5)
    size = len(payload) + _SIZE.size
    if len(payload) > _MAX_RECORD or size > remaining:
        raise PageResourceError("geometry spool record or document quota exceeded")
    file.write(_SIZE.pack(len(payload)))
    file.write(payload)
    return size


def _record_length(file: BinaryIO) -> int:
    size = file.read(_SIZE.size)
    if len(size) != _SIZE.size:
        raise PageResourceError("truncated geometry spool frame")
    (length,) = _SIZE.unpack(size)
    if length > _MAX_RECORD:
        raise PageResourceError("geometry spool frame exceeds the read budget")
    return length


def _read_record(file: BinaryIO) -> Any:
    length = _record_length(file)
    payload = file.read(length)
    if len(payload) != length:
        raise PageResourceError("truncated geometry spool record")
    # The private spool is written only by our worker, never by the input.
    return pickle.loads(payload)


class _DrawingStream:
    def __init__(self, packet: Path, count: int, *, rich: bool = False) -> None:
        self.packet = packet
        self.count = count
        self.rich = rich

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[dict[str, Any]]:
        with self.packet.open("rb") as file:
            file.seek(_record_length(file), os.SEEK_CUR)  # bbox log header
            for _ in range(self.count):
                drawing = _read_record(file)
                yield _rich_drawing(drawing) if self.rich else drawing


def _rich_drawing(drawing: dict[str, Any]) -> dict[str, Any]:
    """Mirror PyMuPDF's coordinate conversion, one path at a time."""
    from pymupdf import Point, Quad, Rect

    drawing["rect"] = Rect(drawing["rect"])
    items = []
    for kind, *coordinates in drawing["items"]:
        if kind == "re":
            item = (kind, Rect(coordinates[0]).normalize(), coordinates[1])
        elif kind == "qu":
            item = (kind, Quad(coordinates[0]))
        else:
            item = (kind, *(Point(point) for point in coordinates))
        items.append(item)
    drawing["items"] = items
    if drawing["type"] in ("f", "s"):
        for key in _DRAWING_KEYS:
            drawing.setdefault(key, None)
    return drawing


class GeometryPage:
    """Delegate the text layer to the original page and replay worker geometry."""

    def __init__(self, source: pymupdf.Page, packet: Path, count: int) -> None:
        self._source = source
        self._packet = packet
        self._count = count

    def __getattr__(self, name: str) -> Any:
        return getattr(self._source, name)

    def get_bboxlog(self) -> list[Any]:
        with self._packet.open("rb") as file:
            return _read_record(file)

    def get_cdrawings(self) -> _DrawingStream:
        return _DrawingStream(self._packet, self._count)

    def get_drawings(self) -> _DrawingStream:
        return _DrawingStream(self._packet, self._count, rich=True)


class PageWorker:
    """Own one spawned interpreter and its atomic, document-private spool."""

    def __init__(self, source: Path, password: str | None, patched: bytes | None) -> None:
        self._cgroup_root = os.environ.get("SUPEREXTRACT_CGROUP_ROOT")
        if self._cgroup_root and not sys.platform.startswith("linux"):
            raise PageResourceError("SUPEREXTRACT_CGROUP_ROOT requires Linux cgroup v2")
        self._resident = _resident_reader()
        if not self._resident(os.getpid()):
            raise PageResourceError("Apex geometry RSS watchdog could not read process memory")
        self._spool = tempfile.TemporaryDirectory(prefix="superextract-geometry-")
        self._root = Path(self._spool.name)
        self._source = source.resolve()
        self._password = password
        self._proc: subprocess.Popen[str] | None = None
        self._group: Path | None = None
        self._log: BinaryIO | None = None
        self._committed: dict[int, int] = {}
        self._bytes = 0
        self._peak = 0
        self._recycles = 0
        self._events: list[dict[str, Any]] = []
        self._charged_peak = 0
        self._sealed = False
        self.exit_monotonic_ns: int | None = None
        self.exit_pid: int | None = None
        if patched is not None:
            self._source = self._root / "repaired.pdf"
            self._source.write_bytes(patched)

    def __enter__(self) -> PageWorker:
        return self

    def __exit__(self, *_: object) -> None:
        try:
            self._stop(force=True)
        finally:
            self._spool.cleanup()

    def _send(self, command: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(command) + "\n")
        self._proc.stdin.flush()

    def _start(self) -> None:
        self._log = (self._root / "worker.log").open("ab")
        env = dict(os.environ)
        package_root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(
            entry for entry in (package_root, env.get("PYTHONPATH")) if entry
        )
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "superextract.graph.page_worker", str(self._root)],
            stdin=subprocess.PIPE,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            env=env,
        )
        if self._cgroup_root:
            parent = Path(self._cgroup_root)
            if not (parent / "cgroup.controllers").is_file():
                raise PageResourceError(f"{parent} is not a delegated cgroup v2")
            group = parent / f"superextract-{self._root.name}"
            group.mkdir()
            self._group = group
            try:
                (group / "memory.max").write_text(str(_RSS_LIMIT))
                (group / "memory.swap.max").write_text("0")
                (group / "cgroup.procs").write_text(str(self._proc.pid))
            except OSError as exc:
                raise PageResourceError(f"cannot configure Apex worker cgroup: {exc}") from exc
        self._send({"source": str(self._source), "password": self._password})

    def _stop(self, *, force: bool) -> None:
        if self._proc is not None:
            proc, self._proc = self._proc, None
            if proc.stdin is not None:
                proc.stdin.close()
            if force and proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if proc.returncode is None:
                raise PageResourceError("geometry worker was not synchronously reaped")
            self.exit_pid = proc.pid
            self.exit_monotonic_ns = time.monotonic_ns()
        if self._log is not None:
            self._log.close()
            self._log = None
        if self._group is not None:
            group, self._group = self._group, None
            if (group / "memory.peak").is_file():
                sample = int((group / "memory.peak").read_text())
                self._charged_peak = max(self._charged_peak, sample)
            group.rmdir()

    def _capture(self, page_index: int, packet: Path) -> dict[str, Any]:
        if self._proc is None:
            self._start()
        assert self._proc is not None
        response = packet.with_suffix(".json")
        self._send({"page": page_index, "remaining": _MAX_SPOOL - self._bytes})
        deadline = time.monotonic() + _PAGE_SECONDS
        while True:
            sample = self._resident(self._proc.pid)
            self._peak = max(self._peak, sample)
            if sample >= _WATCHDOG_LIMIT:
                raise PageResourceError(f"RSS watchdog reached {sample / _MIB:.1f} MiB")
            if response.exists():
                reply = json.loads(response.read_text())
                self._peak = max(self._peak, int(reply["peak_rss"]))
                if "error" in reply:
                    raise PageResourceError(reply["error"])
                if int(reply["peak_rss"]) > _RSS_LIMIT:
                    raise PageResourceError("worker exceeded the peak RSS budget")
                return reply
            if self._proc.poll() is not None:
                with (self._root / "worker.log").open("rb") as file:
                    file.seek(max(0, file.seek(0, os.SEEK_END) - 512))
                    tail = file.read().decode(errors="replace").strip()
                raise PageResourceError(f"worker exited ({self._proc.returncode}) {tail}")
            if time.monotonic() >= deadline:
                raise PageResourceError("native geometry deadline exceeded")
            time.sleep(0.004)

    def page(self, source: pymupdf.Page) -> GeometryPage:
        index = source.number
        packet = self._root / f"{index}.bin"
        if index not in self._committed:
            if self._sealed:
                raise PageResourceError("requested page outside the committed geometry transaction")
            for attempt in range(2):
                try:
                    reply = self._capture(index, packet)
                except (PageResourceError, BrokenPipeError) as exc:
                    error = str(exc)
                    if self._group is not None:
                        events_file = self._group / "memory.events.local"
                        if events_file.is_file():
                            events = dict(line.split() for line in events_file.read_text().splitlines())
                            if int(events.get("oom", "0")) and int(events.get("oom_kill", "0")):
                                limit = (self._group / "memory.max").read_text().strip()
                                error = f"worker exceeded the cgroup memory budget ({limit} bytes)"
                    self._stop(force=True)
                    packet.unlink(missing_ok=True)
                    packet.with_suffix(".json").unlink(missing_ok=True)
                    self._events.append({"page": index + 1, "attempt": attempt + 1, "error": error})
                    if attempt:
                        raise PageResourceError(f"Apex page {index + 1}: {error}") from exc
                    self._recycles += 1
                else:
                    self._committed[index] = int(reply["drawings"])
                    self._bytes += packet.stat().st_size
                    break
        return GeometryPage(source, packet, self._committed[index])

    def prepare(self, document: Any, indices: Any) -> None:
        """Commit selected pages before assembly, then reap without deleting packets."""
        for index in indices:
            self.page(document[index])
        self._stop(force=False)
        gc.collect()
        self._sealed = True

    def summary(self) -> dict[str, Any]:
        self._stop(force=False)
        return {
            "committed_pages": [index + 1 for index in self._committed],
            "worker_peak_rss_bytes": self._peak,
            "spooled_bytes": self._bytes,
            "worker_recycles": self._recycles,
            "reaped_before_assembly": self._sealed,
            "events": self._events,
            **({"cgroup_peak_bytes": self._charged_peak} if self._cgroup_root else {}),
        }


def _capture_page(page: pymupdf.Page, packet: Path, remaining: int) -> int:
    count = 0
    error: PageResourceError | None = None
    previous: dict[str, Any] | None = None
    pending = packet.with_suffix(".pending")
    try:
        with pending.open("wb") as file:
            remaining -= _write_record(file, page.get_bboxlog(), remaining)

            def write_path(drawing: dict[str, Any]) -> None:
                nonlocal count, remaining, error
                try:
                    if len(drawing["items"]) > 32_768:
                        raise PageResourceError("native path exceeds the per-record item budget")
                    remaining -= _write_record(file, drawing, remaining)
                except PageResourceError as exc:
                    # Do not unwind through the native callback. The parent still
                    # enforces time and RSS while MuPDF finishes the operation.
                    error = exc
                    return
                count += 1

            def receive_path(drawing: dict[str, Any]) -> bool:
                nonlocal previous
                if error is not None:
                    return True
                # Bulk MuPDF merges a stroke into the immediately preceding
                # fill of the same path. Its callback emits both separately.
                if (
                    previous is not None
                    and previous.get("type") == "f"
                    and drawing.get("type") == "s"
                    and previous["items"] == drawing["items"]
                ):
                    for key, value in drawing.items():
                        previous.setdefault(key, value)
                    previous["type"] = "fs"
                    return True
                if previous is not None:
                    write_path(previous)
                previous = drawing
                return True

            if "callback" in inspect.signature(page.get_cdrawings).parameters:
                page.get_cdrawings(callback=receive_path)
                if previous is not None and error is None:
                    write_path(previous)
            else:
                # Older supported PyMuPDF releases are still contained within
                # the watchdog. A native allocation failure cannot commit.
                for drawing in page.get_cdrawings():
                    write_path(drawing)
            if error is not None:
                raise error
        pending.replace(packet)
    finally:
        pending.unlink(missing_ok=True)
    return count


def _serve(root: Path) -> None:
    import pymupdf

    setup = json.loads(sys.stdin.readline())
    with pymupdf.open(setup["source"]) as doc:
        if doc.needs_pass and not doc.authenticate(setup["password"] or ""):
            raise ValueError("PDF is encrypted and requires a valid password")
        for line in sys.stdin:
            request = json.loads(line)
            index = int(request["page"])
            packet = root / f"{index}.bin"
            reply: dict[str, Any]
            try:
                reply = {"drawings": _capture_page(doc[index], packet, request["remaining"])}
            except (OSError, RuntimeError, ValueError) as exc:
                reply = {"error": str(exc)}
            reply["peak_rss"] = _peak_rss()
            pending = packet.with_suffix(".reply")
            pending.write_text(json.dumps(reply), encoding="utf-8")
            pending.replace(packet.with_suffix(".json"))


if __name__ == "__main__":
    _serve(Path(sys.argv[1]))
