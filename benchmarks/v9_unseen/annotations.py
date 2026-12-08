"""Prepare source-only JATS and PDF gold with table-cell traceability."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unicodedata

import pymupdf

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.external_eval import _jats_table_to_html, _parse_xml_tolerant, parse_pmc_jats_ground_truth
from superextract.graph.adapters import _parse_html_table
from superextract.normalize.si import extract_header_unit, extract_si_quantities, extract_table_si_quantities, parse_recognized_unit, parse_table_cell_with_unit


def norm(s):
    return "".join(unicodedata.normalize("NFKC",s).casefold().split()).replace("−","-").replace("–","-")


def txt(element):
    content=[]
    if element.text: content.append(element.text)
    for c in element:
        value=txt(c)
        if c.tag=="sup" and re.fullmatch(r"[−–+-]?\d+",value):
            value=value.translate(str.maketrans("−–-+0123456789","⁻⁻⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹"))
        content.append(value)
        if c.tail: content.append(c.tail)
    return " ".join("".join(content).split())


def unit_atom(raw):
    key="".join(raw.strip().split()).replace(".","")
    if key.casefold() in {"wt%","vol%","mol%","at%"}:
        return key.casefold()
    return parse_recognized_unit(raw.strip())


def label_unit(label):
    for format_re in (r"(?s)(.*?)[\[(]([^\[\]()]+)[\])]$", r"(.*?)[/,]\s*([^,]+)$"):
        m=re.fullmatch(format_re,label.strip())
        if m and (u:=unit_atom(m[2])):
            return m[1].strip().rstrip(",;"),u
    if label.endswith("%") and not label.endswith(("wt%","mol%","vol%","at%")):
        return label[:-1].strip(), "%"
    return label.strip(),None


def caption_unit(label):
    # Parenthetical symbols such as 'frequency exponent (S)' are variables.
    # Require an explicit unit introducer or a standalone caption declaration.
    potential=[unit_atom(s) for s in re.findall(
        r"(?i)\b(?:expressed in|given in|reported in|units?\s*(?:of|:|=)?)\s*[\[(]([^()\[\]]+)[)\]]",label
    )]
    suffix=re.sub(r"(?:\[\d+\])?[. ]*$","",label).rsplit(",",1)
    if len(suffix)==2:
        potential.append(unit_atom(suffix[-1].strip("., ")))
    # Concentration-family aliases cannot denote a scientific variable.
    potential += [unit_atom(s) for s in re.findall(
        r"(?i)(?:wt|mol|vol|at)[. ]*%", label
    ) if not re.search(r"(?i)\d\s*" + re.escape(s), label)]
    if re.search(r"(?i)\b(?:in|units?)\s+(?:mass|weight)\s*%",label):
        potential.append("wt%")
    units={x for x in potential if x}
    return units.pop() if len(units)==1 else None


def source_tables(xml):
    for wrap in xml.findall(".//table-wrap"):
        elt=wrap.find(".//table")
        if elt is None: continue
        rows=elt.findall(".//tr")
        if not rows: continue
        caption=wrap.find("caption")
        label=wrap.find("label")
        # Keep row/column coverage from the publisher, including shared headers.
        matrix={}
        header_rows=[]
        for ri,row in enumerate(rows):
            header_rows.append(any(c.tag=="th" for c in row) and
                               (all(c.tag=="th" for c in row) or ri==0))
            ci=0
            for cell in row:
                if cell.tag not in {"td","th"}: continue
                while (ri,ci) in matrix: ci+=1
                rs,cs=int(cell.get("rowspan","1")),int(cell.get("colspan","1"))
                for r in range(ri,ri+rs):
                    for c in range(ci,ci+cs): matrix[r,c]=(ri,ci,cell)
                ci+=cs
        if not matrix: continue
        width=max(c for _,c in matrix)+1
        nhead=0
        for header in header_rows:
            if not header: break
            nhead+=1
        if not nhead: nhead=1
        cap=txt(caption) if caption is not None else ""
        root_unit=caption_unit(cap)
        cols=[]
        for ci in range(width):
            props=[]; inherited=None; declarations=[]
            for ri in range(nhead):
                cover=matrix.get((ri,ci))
                if cover is None: continue
                cell=cover[2]
                prop,u=label_unit(txt(cell))
                if prop and prop not in props: props.append(prop)
                if u:
                    inherited=u
                    declarations.append((u,int(cell.get("colspan","1")),txt(cell)))
                if prop.casefold() in {"dimensionless","unitless"}:
                    inherited=None
            cols.append((props,inherited,declarations))
        if any(scope[1] for scope in cols):
            root_unit=None
        items=[]
        for ri in range(nhead,len(rows)):
            row0=matrix.get((ri,0))
            row_text=txt(row0[2]) if row0 else ""
            for ci in range(width):
                coord=matrix.get((ri,ci))
                if not coord or coord[:2]!=(ri,ci): continue
                cell=coord[2]
                raw=txt(cell)
                labels,inherited,decls=cols[ci]
                if not labels or labels[-1].casefold().strip(".") in {"ref","refs","reference","references","citation","citations","source","id","index","no"}:
                    continue
                if ci==0 and not inherited: continue
                prop=labels[-1]
                entity=row_text if ci else (txt(matrix[ri,1][2]) if (ri,1) in matrix else "")
                condition=None
                # A literal qualifier is part of the condition when explicitly assigned.
                m=re.fullmatch(r"(.*?)\s*[\[(]([^()\[\]]+=.+)[)\]]",prop)
                if m: prop,condition=m[1].strip(),m[2].strip()
                rule="leaf"
                unit=inherited
                if unit and decls and decls[-1][1]>1: rule="spanning"
                if not unit and root_unit and ci and not any(
                    x.casefold() in {"dimensionless","unitless","ratio","count","number","n"} for x in labels
                ):
                    rule="caption"; unit=root_unit
                reading=raw
                suffix=cell.find("sup")
                if unit and unit.isalpha() and suffix is not None and (m:=re.fullmatch(r"[−–-](\d+)",txt(suffix))):
                    base=(cell.text or "").strip()
                    if re.fullmatch(r"[+−-]?\d+(?:[.]\d+)?",base):
                        exponent="⁻"+m[1].translate(str.maketrans("0123456789","⁰¹²³⁴⁵⁶⁷⁸⁹"))
                        if powered:=unit_atom(unit+exponent):
                            unit,reading,rule=powered,base,"split_exponent"
                if unit:
                    qty=parse_table_cell_with_unit(reading,unit,page=None,decimal_comma="auto")
                    if qty:
                        items.append(dict(value=qty.value,unit=qty.unit,raw=raw,reading=reading,row=ri,column=ci,
                                          entity=entity,property=prop,condition=condition,header=labels,
                                          rule=rule,source="table_header_inherited",
                                          range_min=qty.range_min,range_max=qty.range_max))
        yield dict(id=wrap.get("id"),label=txt(label) if label is not None else "",caption=cap,
                   html=_jats_table_to_html(elt),items=items)


def row_evidence(pdf):
    result=[]
    for i,page in enumerate(pdf,1):
        groups=[]
        for word in sorted(page.get_text("words"), key=lambda w: ((w[1]+w[3])/2,w[0])):
            y=(word[1]+word[3])/2
            if not groups or abs(groups[-1][0]-y)>2.8:
                groups.append((y,[word]))
            else: groups[-1][1].append(word)
        for y, words in groups:
            words.sort()
            result.append((i,y,words,norm(" ".join(w[4] for w in words))))
    return result


def ground(item,bands):
    row=norm(item["entity"]); token=norm(item["raw"])
    if not row or not token or len(row)<2 or re.fullmatch(r"[\d.,±+\-×()%*]+",row):
        return None
    choices=[]
    for p,_,words,line in bands:
        if row not in line or token not in line:
            continue
        for start,w in enumerate(words):
            current=""
            for end in range(start,min(start+5,len(words))):
                current+=norm(words[end][4])
                if not token.startswith(current): break
                if current==token:
                    region=words[start:end+1]
                    if any(words[k+1][0]-words[k][2]>4 for k in range(start,end)): break
                    box=(min(w[0] for w in region),min(w[1] for w in region),
                         max(w[2] for w in region),max(w[3] for w in region))
                    choices.append((p,box))
                    break
    return choices[0] if len(choices)==1 else None


def get_gold(paper):
    p=paper["pmcid"]
    xml=_parse_xml_tolerant(Path(paper["nxml_path"]).read_text())
    legacy=parse_pmc_jats_ground_truth(paper["nxml_path"],doc_id=p)
    tables=list(source_tables(xml))
    edits=[]
    ref=Counter((q["value"],q["unit"],q["source"]) for q in legacy["si_quantities"])
    # Per-source, one-to-one overlay. Only explicitly scoped additions
    # and superscript corrections enter this view.
    for table in tables:
        rows, header_rows, headers, _ = _parse_html_table(table["html"])
        flattened = [headers, *rows[header_rows:]] if header_rows > 1 and headers and len(headers)==len(rows[0]) else rows
        existing = Counter((q.value,q.unit,q.source) for q in extract_table_si_quantities(flattened))
        for c in table["items"]:
            if c["rule"] != "leaf":
                continue
            key = c["value"], c["unit"], c["source"]
            if existing[key]:
                existing[key] -= 1
        for item in table["items"]:
            if item["rule"]=="leaf": continue
            key=item["value"],item["unit"],"table_header_inherited"
            if existing[key]:
                existing[key]-=1
                continue
            if item["rule"]=="split_exponent":
                unit=label_unit(item["header"][-1])[1]
                old=parse_table_cell_with_unit(item["raw"],unit,page=None,decimal_comma="auto") if unit else None
                if old:
                    wrong=old.value,old.unit,old.source
                    if ref[wrong]:
                        ref[wrong]-=1
                        edits.append({"remove":wrong,"table":table["id"],"evidence":item})
            ref[key]+=1
            edits.append({"add":key,"table":table["id"],"evidence":item})
    with pymupdf.open(paper["pdf_path"]) as pdf:
        bands=row_evidence(pdf)
        for t in tables:
            for row in t["items"]:
                hit=ground(row,bands)
                if hit:
                    row["page"],row["bbox"]=hit
    return {"tables":tables,"legacy_si":legacy["si_quantities"],
            "audited_si":[{"value":v,"unit":u,"source":s} for (v,u,s), n in ref.items() for _ in range(n)],
            "si_audit":edits}


if __name__=="__main__":
    manifest=json.loads((BASE/"manifest.json").read_text())["papers"]
    gold={p["pmcid"]:get_gold(p) for p in manifest}
    for pmc,r in gold.items():
        print(pmc,[(t["id"],len(t["items"]),sum("bbox" in i for i in t["items"])) for t in r["tables"]],
              "SI edits",len(r["si_audit"]))
    (BASE/"gold.json").write_text(json.dumps(gold,ensure_ascii=False,indent=2)+"\n")
