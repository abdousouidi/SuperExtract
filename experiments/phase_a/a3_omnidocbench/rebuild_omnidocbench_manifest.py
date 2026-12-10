"""Reconstruct OmniDocBench v1_0 tables locally; do not redistribute the resulting file as MIT."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True,
                        help="Official OmniDocBench.json, dataset revision v1_0")
    parser.add_argument("--pdf-root", type=Path, required=True,
                        help="Local copy of dataset root containing ori_pdfs/ (needed for PDF replay)")
    parser.add_argument("--output", type=Path, default=HERE / "manifest_v10.json",
                        help="Private manifest to create; never overwrites an existing file")
    args = parser.parse_args()
    idx = json.loads((HERE / "manifest_v10_index.json").read_text(encoding="utf-8"))
    docs = json.loads(args.annotations.read_text(encoding="utf-8"))
    if not isinstance(docs, list) or len(docs) != idx["counts"]["total_omnidocbench_pages"]:
        raise SystemExit("Unexpected page count or annotation format; use OmniDocBench v1_0.")
    wanted = {p["image_path"] for p in idx["pages"]}
    by_image = {}
    for doc in docs:
        key = doc.get("page_info", {}).get("image_path")
        if key in wanted:
            if key in by_image:
                raise SystemExit("Duplicate upstream page ID: " + key)
            by_image[key] = doc
    pages = []
    for p in idx["pages"]:
        key = p["image_path"]
        if key not in by_image:
            raise SystemExit("Upstream page missing: " + key)
        doc = by_image[key]
        attr = doc["page_info"]["page_attribute"]
        tables = []
        for block in doc.get("layout_dets") or []:
            html = str(block.get("html") or "")
            if str(block.get("category_type") or "").lower() == "table" and "<tr" in html.lower():
                tables.append(html)
        if [sha256_text(t) for t in tables] != p["table_html_sha256"]:
            raise SystemExit("Table annotation hash/order differs: " + key)
        pages.append(dict(stem=p["stem"], image_path=key, repo_pdf_path=p["repo_pdf_path"],
                          language=str(attr.get("language") or ""), tables_html=tables,
                          page_attribute=attr, local_pdf=str((args.pdf_root / p["repo_pdf_path"]).resolve())))
    data = {"source_dataset": idx["source_dataset"], **idx["counts"], "pages": pages}
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    count = sum(len(p["tables_html"]) for p in pages)
    print(f"Verified {count} ordered table hashes on {len(pages)} pages. Private manifest: {args.output}")


if __name__ == "__main__":
    main()
