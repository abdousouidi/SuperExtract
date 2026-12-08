"""Shared OOXML namespace and guarded XML-part helpers for the native ``.docx`` adapter."""

from __future__ import annotations

from typing import Any
import xml.etree.ElementTree as ET
import zipfile

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
DC_NS = "http://purl.org/dc/elements/1.1/"

MAX_XML_BYTES = 48 * 1024 * 1024
_FORBIDDEN_MARKERS = (b"<!doctype", b"<!entity")


def w(tag: str) -> str:
    """Return a fully qualified WordprocessingML tag name."""
    return f"{{{W_NS}}}{tag}"


def m(tag: str) -> str:
    """Return a fully qualified OMML math tag name."""
    return f"{{{M_NS}}}{tag}"


def local(tag: Any) -> str:
    """Return the local name of a possibly namespaced ElementTree tag."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def is_on(value: str | None) -> bool:
    """Interpret OOXML boolean attribute values."""
    return str(value or "").strip().lower() in {"1", "on", "true"}


def read_xml_part(
    zf: zipfile.ZipFile,
    name: str,
    *,
    required: bool = True,
    max_bytes: int = MAX_XML_BYTES,
) -> ET.Element | None:
    """Read and parse one OOXML XML part under a size cap and entity-declaration ban.

    Returns ``None`` for a missing optional part. Every failure is a ``ValueError``
    naming the part so callers can wrap it with package-level context.
    """
    try:
        info = zf.getinfo(name)
    except KeyError:
        if required:
            raise
        return None
    if info.file_size > max_bytes:
        raise ValueError(
            f"{name} is too large ({info.file_size} bytes; limit {max_bytes})"
        )
    with zf.open(name) as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(
            f"{name} exceeds decompressed size limit ({max_bytes} bytes)"
        )
    lowered_bytes = data.lower()
    lowered_text = data.decode("utf-8", errors="ignore").replace("\x00", "").lower()
    if any(marker in lowered_bytes for marker in _FORBIDDEN_MARKERS) or any(
        marker.decode("ascii") in lowered_text for marker in _FORBIDDEN_MARKERS
    ):
        raise ValueError(f"{name} contains forbidden entity declarations")
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"malformed XML in {name}: {exc}") from exc


__all__ = [
    "DC_NS",
    "M_NS",
    "MAX_XML_BYTES",
    "W_NS",
    "is_on",
    "local",
    "m",
    "read_xml_part",
    "w",
]
