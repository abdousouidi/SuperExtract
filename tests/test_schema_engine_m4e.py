"""M4E falsification controls, frozen before implementation.

Real PDFs use the public Apex entry point. Synthetic controls use original
cell owners, never semantic subject dictionaries or numerical prose joins.
"""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from superextract import Pipeline
from superextract.graph.model import DocumentGraph, GraphNode, TableCellNode, TableNode

ROOT = Path(__file__).resolve().parents[1]

def pdf(corpus, article, pages):
    path = ROOT / 'benchmarks' / corpus / 'papers' / article / 'article.pdf'
    if not path.is_file():
        pytest.skip(f"Optional third-party corpus not present in public release: {corpus}/{article}")
    return Pipeline(preset="apex", verify_numbers=False).run(path, pages=pages).graph

def records(graph, table):
    return [m for m in graph.measurements if m.node_id == table.node_id and m.source.startswith('table')]

def table(rows, *, name='t', caption=None, spans=(), headers=None, hr=1):
    cells = [TableCellNode(r, c, v, (c*40., r*10., (c+1)*40., (r+1)*10.),
                          is_header=r<hr) for r,row in enumerate(rows) for c,v in enumerate(row) if v]
    for r,c,rs,cs in spans:
        cell = next(x for x in cells if (x.row,x.col)==(r,c)); cell.rowspan=rs;cell.colspan=cs
    return TableNode(name,1,rows,cells=cells,caption=caption,header_rows=hr,col_headers=headers or [])

def run(*tables, prose=(), mode='on'):
    graph=DocumentGraph(source_path='', tables=list(tables), nodes=[
        GraphNode('p'+str(i),'paragraph',1,text) for i,text in enumerate(prose)])
    # This helper remains runnable on M3B for a meaningful RED comparison.
    pipeline=Pipeline(verify_numbers=False)
    if hasattr(pipeline, 'table_binding_mode'):pipeline.table_binding_mode=mode
    pipeline.run_on_graph(graph)
    return graph

def factorial():
    return table([['Item','State','P (V)'],['A','B','1'],['A','D','2'],['C','B','3'],['C','D','4']],
                 caption='Table 1. P by Item and State')

def test_observation_id_includes_final_range_uncertainty():
    from superextract.metrology.observation_ids import canonical_observation_id

    graph = run(table([["Item", "Length (m)"], ["A", "2–4"]]))
    reading, = graph.to_dict()["measurements"]
    assert reading["uncertainty"] == 1.0
    assert reading["observation_id"] == canonical_observation_id(reading, 0)

def test_01_outcomes_and_owned_coordinates():
    g=pdf('v9_unseen','PMC13325005','14');t=next(t for t in g.tables if 'Voc (V)' in t.col_headers)
    rr=records(g,t);assert len(rr)==28
    assert next(m for m in rr if m.value==1.2 and m.unit=='V').condition is None
    g=pdf('blind_holdout_v8','PMC13658891','4');t=g.tables[0];rr=records(g,t)
    selected=[m for m in rr if m.unit=='min' and m.value==15 and m.condition is not None]
    assert {m.condition for m in selected}=={'Speed = 1000 rpm','Speed = 2000 rpm'}
    assert all(not m.condition for m in rr if m.unit=='rpm')
    assert all('+ PTFE' not in a.text for m in selected if '2000' in m.condition for a in m.structural_key)
    flat=run(table([['Item','F (rpm)','P (V)'],['A','1000','1'],['B','2000','2'],['C','3000','3']]))
    assert all(m.condition is None for m in flat.measurements)
    assert all(m.polarity_margin==0 for m in flat.measurements)

def test_02_interleaved_lane_and_outer_owner():
    g=pdf('blind_holdout_v8','PMC10914993','12');t=g.tables[0];rr=records(g,t)
    assert len(rr)==39
    m=next(m for m in rr if m.value==32.8 and m.unit=='nm');assert m.entity=='Calligonum comosum L'
    assert m.structural_key
    before={m.value:m for m in rr};changed=deepcopy(g);ct=changed.tables[0]
    next(c for c in ct.cells if c.row==2 and c.col==3).text='Replacement'
    Pipeline(verify_numbers=False).run_on_graph(changed)
    after={m.value:m for m in records(changed,ct)}
    assert before[32.8].structural_context==after[32.8].structural_context
    assert before[86.].structural_context!=after[86.].structural_context
    assert any(a.text=='Replacement' for a in after[86.].structural_context)
    trailing=table([['Item','P (V)','State'],['A','1','B'],['C','2','D']])
    rr=run(trailing).measurements
    assert all(not m.structural_context for m in rr)
    associated=deepcopy(trailing);associated.cells[-1].metadata['associated_columns']=[1]
    assert any(a.text=='D' for a in run(associated).measurements[-1].structural_context)

def test_03_foreign_key_review_projection_and_vetoes():
    g=pdf('v9_unseen','PMC13717772','6,8');t=next(t for t in g.tables if (t.caption or '').startswith('Table 3.'))
    rr=records(g,t);assert len(rr)==40
    assert len({m.entity for m in rr})==10
    assert all(m.entity_basis=='primary_key_projection' and m.auto_accept is False and m.condition is None for m in rr)
    source=table([['test object #','Track'],['A','X'],['B','X'],['C','Y'],['D','Y']],name='source',caption='Table 2. Objects')
    target=table([['# record','Track','P (g)'],['A','X','1'],['B','X','2'],['C','Y','3'],['D','Y','4']],name='target',caption='Table 3. P of Objects')
    assert all(m.entity_basis=='primary_key_projection' for m in run(source,target).measurements)
    standalone=run(deepcopy(target));assert all(m.entity is None for m in standalone.measurements)
    for fault in ('id','group','competing'):
        s,t=deepcopy(source),deepcopy(target);tables=[s,t]
        if fault=='id':s.rows.pop();s.cells=[c for c in s.cells if c.row<4]
        elif fault=='group':s.rows[2][1]='Z';next(c for c in s.cells if c.row==2 and c.col==1).text='Z'
        else:
            other=deepcopy(s);other.node_id='competitor';other.rows[2][1]='Z';next(c for c in other.cells if c.row==2 and c.col==1).text='Z';tables.append(other)
        assert all(m.entity_basis!='primary_key_projection' for m in run(*tables).measurements)

def test_04_spanning_facets_both_orientations():
    t=table([['LPAL','VOC [V]',''],['[nm]','Flat','300'],['90','0.61','0.62']],hr=2,
            headers=['LPAL [nm]','VOC [V]: Flat','VOC [V]: 300'])
    rr=run(t).measurements;branch=[m for m in rr if m.unit=='V']
    assert [(m.value,m.property_name,m.condition) for m in branch]==[(.61,'VOC','Flat'),(.62,'VOC','300')]
    assert branch[0].conditions[0]['anchors']!=branch[1].conditions[0]['anchors']
    transposed=table([['Property','A','C'],['VOC [V]: Flat','0.61','0.62'],['VOC [V]: 300','0.63','0.64']])
    rr=run(transposed).measurements
    assert {m.condition for m in rr}=={'Flat','300'}
    repeated=table([['Item','X','X','Y','Y'],['','P (V)','Q (g)','P (V)','Q (g)'],['A','1','2','3','4']],
                   spans=[(0,1,1,2),(0,3,1,2)],hr=2,headers=['Item','X: P (V)','X: Q (g)','Y: P (V)','Y: Q (g)'])
    assert [m.condition for m in run(repeated).measurements]==['X','X','Y','Y']
    conflict=deepcopy(t);conflict.cells.append(TableCellNode(1,1,'Other',(40,10,80,20),is_header=True))
    cr=run(conflict).measurements
    assert next(m for m in cr if m.value==.61).condition is None
    assert [(m.value,m.unit) for m in cr]==[(m.value,m.unit) for m in run(deepcopy(t)).measurements]

def test_05_symmetry_and_prose_clause_abstention():
    t=factorial();g=run(t);assert all(m.polarity_margin==0 for m in g.measurements)
    for rows in (list(reversed(t.rows[1:])), [t.rows[i] for i in (2,4,1,3)]):
        changed=table([t.rows[0]]+rows,caption=t.caption)
        assert all(m.polarity_margin==0 for m in run(changed).measurements)
    swapped=table([[r[1],r[0],r[2]] for r in t.rows],caption=t.caption)
    assert all(m.polarity_margin==0 for m in run(swapped).measurements)
    phrase='Table 1. P of A under B.'
    for mode in ("on", "off"):
        assert all(m.polarity_margin == 0 for m in run(deepcopy(t), prose=[phrase], mode=mode).measurements)
    import sys
    from unittest.mock import patch
    with patch.object(sys, "path", [str(ROOT / "benchmarks/v9_unseen"), *sys.path]):
        from benchmarks.v9_unseen.score import claim_score
    assert claim_score([], [{'value':1,'unit':'V'}])['f1']==0

def test_06_reap_before_assembly_and_timer_coverage(tmp_path,monkeypatch):
    import pymupdf
    from superextract.graph.page_worker import PageWorker
    path=tmp_path/'geometry.pdf'
    with pymupdf.open() as doc:
        for _ in range(2):
            p=doc.new_page();p.insert_text((72,100),'The mass of A is 2 kg.');p.draw_rect((30,30,50,50))
        doc.save(path)
    events=[];original=PageWorker.page
    def page(self,source):
        events.append((source.number,self._proc is None,len(self._committed)))
        return original(self,source)
    monkeypatch.setattr(PageWorker,'page',page)
    g=Pipeline(preset='apex',verify_numbers=False).run(path).graph
    assert g.metadata['page_transactions']['reaped_before_assembly'] is True
    assert events[-1][1] is True and events[-1][2]==2
    profile=run(factorial()).runtime_stats['schema_binder']['profiles']['t']
    assert 0<=profile['witness_ms']<=profile['total_ms']<5
    assert all(k in profile for k in ('setup_ms','linkage_ms','bridge_ms','identity_ms','materialization_ms'))
