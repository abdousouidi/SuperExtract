"""Evaluate the sealed replay. No extractor or reference code changes during scoring."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import statistics
import sys
from xml.etree import ElementTree

import pymupdf

from annotations import norm, source_tables
from replay import BASE, check, sha
from benchmarks.eval_blind_holdout import _docling_table_to_html_and_rows, _table_node_to_html
from superextract.eval.metrics import _canonicalize_unit, _max_weight_matching, table_structural_f1, tables_macro_html_teds
from superextract.graph.adapters import _convert_docling_bbox, _parse_html_table
from superextract.graph.model import DocumentGraph
from superextract.normalize.si import extract_si_quantities
from superextract.metrology.measurements import _extract_table_measurements
from superextract.metrology.scope_binding import ScopeProgram


def docling_records(document):
    quantities = []
    records = []
    htm, rows = [], []
    pages = document.get("pages") or {}
    for block in document.get("texts",[]):
        if block.get("label") not in {"page_header","page_footer","reference"}:
            quantities.extend({"value":q.value,"unit":q.unit} for q in extract_si_quantities(block.get("text","")))
    for n,table in enumerate(document.get("tables",[])):
        html, grid = _docling_table_to_html_and_rows(table)
        if not grid: continue
        htm.append(html)
        rows.append(grid)
        prov=table.get("prov") or []
        page=prov[0]["page_no"] if prov else 0
        height=(pages.get(str(page),{}).get("size") or {}).get("height",0)
        model={}
        occupied=set()
        for c in table.get("data",{}).get("table_cells",[]):
            r,z=int(c.get("start_row_offset_idx",0)),int(c.get("start_col_offset_idx",0))
            er,ez=int(c.get("end_row_offset_idx",r+1)),int(c.get("end_col_offset_idx",z+1))
            model[r,z]=c
            occupied.update((a,b) for a in range(r,er) for b in range(z,ez) if (a,b)!=(r,z))
        root=ElementTree.Element("root")
        wrap=ElementTree.SubElement(root,"table-wrap",{"id":str(n)})
        elt=ElementTree.SubElement(wrap,"table")
        for r,row in enumerate(grid):
            tr=ElementTree.SubElement(elt,"tr")
            for c,text in enumerate(row):
                if (r,c) in occupied: continue
                raw=model.get((r,c),{})
                tag="th" if raw.get("column_header") or r==0 else "td"
                attrs={k:str(int(raw.get(v,r+1 if k=="rowspan" else c+1))-offset)
                       for k,v,offset in (("rowspan","end_row_offset_idx",r),("colspan","end_col_offset_idx",c))}
                ElementTree.SubElement(tr,tag,attrs).text=text
        for out_table in source_tables(root):
            for q in out_table["items"]:
                raw=model.get((q["row"],q["column"]),{})
                bbox=_convert_docling_bbox(raw.get("bbox"),height) if height else None
                records.append({**q,"page":page,"bbox":bbox,"node_id":f"docling_{n}","property_name":q["property"]})
                quantities.append({"value":q["value"],"unit":q["unit"]})
        # Include explicitly written value/unit pairs inside cells.
        for row in grid[1:]:
            for text in row:
                quantities.extend({"value":q.value,"unit":q.unit} for q in extract_si_quantities(text))
    return {"html":htm,"rows":rows,"si":quantities,"claims":records}


def apex_records(data):
    graph=DocumentGraph.from_dict(data)
    return {
        "html":[_table_node_to_html(t) for t in graph.tables],
        "rows":[t.flattened_rows() for t in graph.tables],
        "si":[{"value":m.value,"unit":m.unit} for m in graph.measurements],
        "claims":[m.to_dict() for m in graph.measurements if m.source.startswith("table")],
        "alarms":graph.metadata.get("conservation_audit",{}).get("alarm_counts",{}),
        "repair":graph.metadata.get("conservation_repair",{}),
    }


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def overlap(a,b):
    if a is None or b is None:
        return 0
    return area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))


def same_value(p,g):
    return (_canonicalize_unit(p["unit"])==_canonicalize_unit(g["unit"])
            and math.isclose(p["value"],g["value"],rel_tol=1e-4,abs_tol=0))


def quantity_f1(pred, gold):
    """One-to-one canonical-unit matches with relative-only numeric tolerance."""
    def grouped(records):
        buckets=defaultdict(list)
        for q in records:
            buckets[_canonicalize_unit(q["unit"])].append(q["value"])
        return buckets
    by_unit, truth=grouped(pred),grouped(gold)
    hits=0
    for unit in by_unit.keys() & truth.keys():
        left,right=sorted(by_unit[unit]),sorted(truth[unit])
        i=j=0
        while i<len(left) and j<len(right):
            if math.isclose(left[i],right[j],rel_tol=1e-4,abs_tol=0):
                hits+=1
                i+=1
                j+=1
            elif left[i]<right[j]:
                i+=1
            else:
                j+=1
    return 2*hits/(len(pred)+len(gold)) if pred or gold else 1.0


def binding(p,g):
    aliases={norm(x) for x in [g["property"], " : ".join(g["header"]),*g.get("property_aliases",[])]}
    ent={norm(x) for x in [g["entity"],*g.get("entity_aliases",[])]}
    conditions={norm(x) for x in g.get("condition_aliases",[g.get("condition") or ""])}
    ent_condition={norm(x) for x in g.get("entity_with_condition_aliases",[])}
    observed_entity=norm(p.get("entity") or "")
    observed_condition=norm(p.get("condition") or "")
    return norm(p.get("property_name") or "") in aliases and (
        (observed_entity in ent and observed_condition in conditions)
        or (observed_entity in ent_condition and not observed_condition)
    )


def grounds(p,g):
    pred=p.get("bbox")
    truth=g["bbox"]
    return (p["page"]==g["page"] and overlap(pred,truth) >= 0.8*area(truth)
            and pred is not None and area(pred)<=max(40*area(truth), 4000))


def scoped_claims(records, regions):
    return [p for p in records if any(p["page"]==r["page"] and
            (p.get("bbox") is None or overlap(p["bbox"],r["bbox"])>0) for r in regions)]


def claim_score(pred, truth):
    weights=[[0.0]*len(pred) for _ in truth]
    for i,g in enumerate(truth):
        for j,p in enumerate(pred):
            if same_value(p,g) and grounds(p,g):
                weights[i][j]=2 if binding(p,g) else 1
    matches=[(i,j) for i,j in _max_weight_matching(weights) if weights[i][j]>0] if pred and truth else []
    correct={j for i,j in matches if weights[i][j]==2}
    grounded={j for _,j in matches}
    accepted=[j for j,p in enumerate(pred) if p.get("auto_accept") is True]
    abstained=[j for j,p in enumerate(pred) if "scope_binding_abstained" in p.get("review_flags",())
                or (p.get("binding") or {}).get("unresolved_fields")]
    return {
        "f1":2*len(correct)/max(1,len(pred)+len(truth)), "correct":len(correct),
        "emitted":len(pred), "gold":len(truth),
        "accepted":len(accepted),"accepted_correct":sum(j in correct for j in accepted),
        "abstained":len(abstained),"abstained_value_grounded":sum(j in grounded for j in abstained),
        "abstained_correct":sum(j in correct for j in abstained),
        "unmatched_gold":[g for i,g in enumerate(truth) if all(k!=i or j not in correct for k,j in matches)],
    }


def scope_ablation(graph_data, gold):
    graph=DocumentGraph.from_dict(graph_data)
    tables=[]
    for region in gold["regions"]:
        eligible=[t for t in graph.tables if (region["page"]==t.page or region["page"] in t.stitched_pages)
                  and overlap(t.bbox,region["bbox"])>0]
        for t in eligible:
            if t.node_id not in {x.node_id for x in tables}: tables.append(t)
    native=ScopeProgram.bind
    tied=[]
    for t in tables:
        regular=[m.to_dict() for m in _extract_table_measurements(t)]
        try:
            ScopeProgram.bind=lambda *args,**kwargs: None
            ablated=[m.to_dict() for m in _extract_table_measurements(t)]
        finally:
            ScopeProgram.bind=native
        truth=[g for g in gold["claims"] if any(grounds(m,g) for m in regular)]
        if not truth: continue
        right=claim_score(regular,truth)
        left=claim_score(ablated,truth)
        tied.append({"table_id":t.node_id,"on_correct":right["correct"],"off_correct":left["correct"],
                     "on_abstained":right["abstained"],"grounded_abstained":right["abstained_value_grounded"]})
    return tied


def recovery_audit(pred,source,paper,graph):
    figure_boxes=[(f.get("page"),f.get("bbox")) for f in graph.get("figure_regions",[]) if f.get("bbox")]
    recovered=[r for r in pred["claims"] if "native_recovery_pending_verification" in r.get("review_flags",())]
    ledger=[]
    with pymupdf.open(paper["pdf_path"]) as pdf:
        for r in recovered:
            box=r.get("bbox")
            p=r["page"]
            evidence=pdf[p-1].get_text("text",clip=box) if box and 1<=p<=len(pdf) else ""
            owners=[{**q,"jats_table_id":t["id"]} for t in source["tables"] for q in t["items"]
                    if q.get("bbox") and grounds(r,q)]
            matching=[q for q in owners if same_value(r,q)]
            if any(p==pg and overlap(box,b)>0 for pg,b in figure_boxes):
                status="figure_overlap"
            elif matching and any(binding(r,q) for q in matching):
                status="verified"
            elif matching:
                status="scope_disagreement"
            elif owners:
                status="value_unit_disagreement"
            elif not evidence or norm(r["raw"]) not in norm(evidence):
                status="unverified_value"
            else:
                status="unverified_ownership"
            ledger.append({"status":status,"measurement":r,"source_matches":owners,"pdf_clip":evidence})
    return ledger


def paired_ci(values,seed=42):
    if not values: return None
    rng=random.Random(seed)
    n=len(values)
    sample=sorted(sum(rng.choices(values,k=n))/n for _ in range(10000))
    return [statistics.mean(values),sample[249],sample[9749]]


def main():
    spec=json.loads((BASE/"preregister.json").read_text())
    work=Path(spec["output_dir"])
    if json.loads((work/"complete.json").read_text())["preregister_sha256"]!=sha(BASE/"preregister.json"):
        raise RuntimeError("Scoring requires a completed frozen trial")
    check(spec["sha256"])
    check(spec["extractor_fingerprints"])
    gold=json.loads((BASE/"gold.json").read_text())
    findings={}
    for paper in spec["papers"]:
        pmc=paper["pmcid"]
        sg=gold[pmc]
        ref_rows=[]
        html=[t["html"] for t in sg["tables"]]
        for h in html:
            rows,count,labels,_=_parse_html_table(h)
            ref_rows.append([labels,*rows[count:]] if count>1 and labels else rows)
        findings[pmc]={}
        for name in spec["operating_points"]:
            out=work/name/pmc
            stats=json.loads((out/"stats.json").read_text())
            f=out/"document.json"
            raw=json.loads(f.read_text()) if stats["returncode"]==0 and f.is_file() else None
            pred=(docling_records(raw) if name=="docling" else apex_records(raw)) if raw else dict(html=[],rows=[],claims=[],si=[])
            perf={"seconds":stats["seconds"],"rss_mib":stats["peak_rss_mib"], "worker_rss_mib":stats["worker_peak_rss_mib"],
                  "failed_or_unreturned_pages":stats["failed_or_unreturned_pages"],"status":stats["status"]}
            findings[pmc][name]={
                **perf,"table_f1":table_structural_f1(pred["rows"],ref_rows)["f1"],
                "html_teds":tables_macro_html_teds(pred["html"],html,structure_only=False),
                "si_f1":quantity_f1(pred["si"],sg["audited_si"]),
                "legacy_si_f1":quantity_f1(pred["si"],sg["legacy_si"]),
                "claims":claim_score(scoped_claims(pred["claims"],sg["regions"]),sg["claims"]) if sg["claims"] else None,
                "alarms":pred.get("alarms"),"repair":pred.get("repair"),
            }
            if raw and name=="new":
                findings[pmc][name]["scope_ablation"]=scope_ablation(raw,sg)
                findings[pmc][name]["recovery_audit"]=recovery_audit(pred,sg,paper,raw)
    reports={name:{} for name in spec["operating_points"]}
    for name,s in reports.items():
        data=[d[name] for d in findings.values()]
        for field in ("table_f1","html_teds","si_f1","legacy_si_f1"):
            s[field]=statistics.mean(d[field] for d in data)
        s["claim_f1"]=statistics.mean(c["claims"]["f1"] for c in data if c["claims"])
        successful=[d for d in data if d["rss_mib"] is not None]
        if successful:
            s["median_s"]=statistics.median(d["seconds"] for d in successful)
            s["p95_s"]=sorted(d["seconds"] for d in successful)[math.ceil(.95*len(successful))-1]
            s["peak_rss_mib"]=max(d["rss_mib"] for d in successful)
        s["missing_pages"]=sum(d["failed_or_unreturned_pages"] for d in data)
        for field in ("correct","emitted","gold","accepted","accepted_correct","abstained","abstained_value_grounded","abstained_correct"):
            s[field]=sum(d["claims"][field] for d in data if d["claims"])
        s["recovery_audit"]=dict(Counter(a["status"] for d in data for a in d.get("recovery_audit",[])))
        s["alarm_counts"]=dict(sum((Counter(d.get("alarms") or {}) for d in data),Counter()))
    ci={}
    for control in ("old","docling"):
        ci[control]={m:paired_ci([d["new"][m]-d[control][m] for d in findings.values()]) for m in ("table_f1","html_teds","si_f1")}
        ci[control]["claim_f1"]=paired_ci([d["new"]["claims"]["f1"]-d[control]["claims"]["f1"]
                                                 for d in findings.values() if d["new"]["claims"]])
        for m in ("seconds","rss_mib"):
            ci[control][m]=paired_ci([d["new"][m]-d[control][m] for d in findings.values()
                                      if d["new"]["rss_mib"] is not None and d[control]["rss_mib"] is not None])
    report={"versions":reports,"paired_new_minus":ci,"papers":findings}
    out=Path(spec["result_path"])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({"versions":reports,"paired_new_minus":ci},indent=2))


if __name__=="__main__":
    main()
