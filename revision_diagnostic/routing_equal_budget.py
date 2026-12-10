#!/usr/bin/env python3
"""Reproduce the retrospective, equal-page-budget structural routing diagnostic.

Replay the packaged aggregate scores: python3 routing_equal_budget.py
Rebuild its de-identified aggregate input from local project caches:
  /path/to/SuperExtract/.venv/bin/python -B routing_equal_budget.py \
      --project /path/to/SuperExtract --out-dir ./routing-rebuild
No PDF content/boxes are written. This is not an end-to-end deployment run.
"""
import argparse,csv,hashlib,json,random,statistics,sys
from fractions import Fraction
from pathlib import Path
from decimal import Decimal
HERE=Path(__file__).resolve().parent
CSV=HERE/"routing_page_scores.csv"

def rebuild(root):
    root=root.resolve()
    base=root/"experiments/phase_a/a3_omnidocbench"
    paths=[base/"results.json",base/"cache/apex_warm.json",base/"cache/docling_warm.json"]
    r, A, D=[json.loads(p.read_text()) for p in paths]
    a,d=A["results"],D["results"]
    native=r["per_page_scores"]["superextract_apex"]
    visual=r["per_page_scores"]["docling_2_152_0"]
    hybrid=r["per_page_scores"]["hybrid_unconditional_replace"]
    ids=sorted(native)
    alarm=set(r["alarmed_stems"])
    assert len(ids)==58 and len(alarm)==22 and alarm=={k for k in ids if a[k]["drop_alarms"]}
    assert set(ids)==set(a)==set(d)==set(visual)
    sys.path[:0]=[str(root/s) for s in ("benchmarks","paper","results/milestone_6_4_v12_pub","benchmarks/v9_unseen",".")]
    import eval_blind_holdout as ebh
    import compute_ijdar_stats_and_grits as gm
    def is_valid(t):
        h,rows=ebh._docling_table_to_html_and_rows(t)
        return bool(rows and gm.html_to_grid(h)[0])
    ok={k:any(is_valid(t) for t in d[k]["doc_dict"].get("tables",[])) for k in ids}
    assert sum(ok.values())==56
    assert all(hybrid[k]==(visual if k in alarm and ok[k] else native)[k] for k in ids)
    meta={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return [dict(rank=i,alarm=int(k in alarm),native_tables=a[k]["n_tables"],visual_valid=int(ok[k]),
                 native_s=A["total_warm_s"],visual_init_s=D["init_s"],visual_page_s=d[k]["elapsed_s"],
                 **{f"{typ}_{m}": values[k][m] for typ,values in (("n",native),("v",visual)) for m in sorted(native[k])})
            for i,k in enumerate(ids,1)],meta

def analyze(rows):
    ids=list(range(len(rows))); k=22; N=len(ids)
    assert N==58 and [int(r["rank"]) for r in rows]==list(range(1,59))
    alarm={i for i,r in enumerate(rows) if int(r["alarm"])}
    assert len(alarm)==k
    few=set(sorted(ids,key=lambda i:(int(rows[i]["native_tables"]),int(rows[i]["rank"])))[:k])
    ans={"calls":k,"pages":N,"alarm_count_rule_overlap":len(alarm&few),"metrics":{}}
    scale=10000
    u=lambda x:int(Decimal(str(x))*scale)
    for m in sorted(k[2:] for k in rows[0] if k.startswith("n_")):
        n=[u(r["n_"+m]) for r in rows]; v=[u(r["v_"+m]) for r in rows]
        g=[v[i]-n[i] if int(r["visual_valid"]) else 0 for i,r in enumerate(rows)]
        z=sum(n); den=N*scale
        obs=sum(g[i] for i in alarm)
        score=lambda add:float(Fraction(z+add,den))
        ans["metrics"][m]={"native":score(0),"full_visual":sum(v)/den,"alarm":score(obs),
             "uniform_random_expected":score(Fraction(k*sum(g),N)),"fewest_native_tables":score(sum(g[i] for i in few))}
        if m=="html_teds":
            zeros=[i for i,r in enumerate(rows) if int(r["native_tables"])==0]
            ones=[i for i,r in enumerate(rows) if int(r["native_tables"])==1]
            assert len(zeros)==9 and len(ones)==39 and not (set(zeros)&alarm)
            ans["html_teds_count_rule_ties"]={"zero_table_pages":len(zeros),"alarm_zero_table_pages":len(set(zeros)&alarm),
                "one_table_pages":len(ones),"uniform_boundary_expected":score(sum(g[i] for i in zeros)+Fraction((k-len(zeros))*sum(g[i] for i in ones),len(ones)))}
            rng=random.Random(42); draws=sorted(sum(rng.sample(g,k)) for _ in range(100000))
            ans["html_teds_random_reference"]={"seed":42,"draws":len(draws),"at_least_alarm":sum(x>=obs for x in draws),
                  "central_95": [score(draws[2499]),score(draws[97499])]}
    fixed=float(rows[0]["native_s"])+float(rows[0]["visual_init_s"])
    tt=[float(r["visual_page_s"]) for r in rows]
    ans["component_time_estimates_s"]={"alarm":fixed+sum(tt[i] for i in alarm),
        "uniform_random_expected":fixed+k/N*sum(tt),"fewest_native_tables":fixed+sum(tt[i] for i in few)}
    return ans

def archived_csv_terminator():
    # Git archives the CSV with LF; the journal supplement uses CRLF. Preserve
    # only the mirror's text convention, never its scores, when rebuilding.
    if CSV.is_file():
        with CSV.open("rb") as f:
            if f.readline().endswith(b"\r\n"):
                return "\r\n"
    return "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--project", type=Path, metavar="ROOT",
                   help="Rebuild the aggregate from the original project's private caches.")
    p.add_argument("--out-dir", type=Path, metavar="NEW_DIR",
                   help="New directory for regenerated files (default: ./routing-rebuild).")
    args = p.parse_args(argv)
    if args.project is None:
        if args.out_dir is not None:
            p.error("--out-dir requires --project; normal replay only prints JSON.")
        with CSV.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(json.dumps(analyze(rows), indent=2, sort_keys=True))
        return

    dest = args.out_dir if args.out_dir is not None else Path("routing-rebuild")
    if dest.exists() or dest.is_symlink():
        p.error(f"Destination already exists: {dest}. Choose a new --out-dir; nothing is overwritten.")
    try:
        rows, meta = rebuild(args.project)
    except FileNotFoundError as e:
        p.error(f"Cache rebuild requires the original project and caches: {e.filename}")

    result_text = json.dumps(analyze(rows), indent=2, sort_keys=True)
    terminator = archived_csv_terminator()
    # Claim a *new* workspace after input validation. Never modify a shipped
    # file or overwrite a prior rebuild, including if another run races us.
    try:
        dest.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error(f"Destination already exists: {dest}. Choose a new --out-dir.")
    with (dest / CSV.name).open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator=terminator)
        w.writeheader()
        w.writerows(rows)
    for name, contents in (("routing_source_hashes.json", json.dumps(meta, indent=2)),
                           ("routing_equal_budget.json", result_text)):
        with (dest / name).open("x", encoding="utf-8", newline="\n") as f:
            f.write(contents + "\n")
    print(result_text)


if __name__ == "__main__":
    main()
