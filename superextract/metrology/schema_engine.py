"""Two-layer, table-local role projection over immutable scalar observations.

Structural coordinates never imply semantic polarity. Only bounded independent
caption subjects can break a role tie; primary-key bridges remain review-only.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import re
from time import perf_counter
from unicodedata import normalize
from ..graph.model import BindingAnchor, DocumentGraph, MeasurementBinding, TableNode
from ..normalize.si import extract_si_quantities
from .scope_binding import compile_scope, scope_header_unit, is_non_data_header
from .observation_ids import canonical_observation_id, canonical_observations

_WORD = re.compile(r"\w+(?:[-']\w+)*|#", re.UNICODE)
_SCALAR = re.compile(r'^[+−-]?\d+(?:[.,]\d+)?(?:\s*[%±].*)?$')
_IDENTIFIER = re.compile(r'(?:\b(?:id|identifier|index|number)\b|\bno\.(?=\s|$)|#)', re.I)


def norm(text):
    return ' '.join(_WORD.findall(str(text).casefold()))


def head(text):
    words=[w for w in norm(text).split() if w not in {'id','identifier','index','number','no','#','the','test','tested'}]
    if not words:return ''
    word=words[-1]
    return word[:-3]+'y' if word.endswith('ies') else word[:-1] if word.endswith('s') and not word.endswith('ss') else word


def scalar(text):
    text=str(text).strip()
    if _SCALAR.fullmatch(text):return True
    quantities=extract_si_quantities(text)
    return len(quantities)==1 and not text[:quantities[0].start].strip() and not text[quantities[0].end:].strip()



@dataclass(slots=True)
class Cell:
    anchor: BindingAnchor
    rowspan: int=1
    colspan: int=1
    conflict: bool=False
    associations: tuple[int,...]=()


class Scope:
    def __init__(self, table, *, normalize_spans=False):
        from .measurements import _resolve_table_headers
        self.table=table
        self.headers,self.start=_resolve_table_headers(table) if table.rows else ([],0)
        self.width=len(self.headers)
        self.cells={}
        self.outer_spans = []
        explicit_spans = []
        for c in table.cells:
            if c.row >= self.start and c.rowspan > 1 and c.colspan == 1:
                explicit_spans.append((c.row, c.col, c.rowspan))
                if c.col == 0:
                    self.outer_spans.append((c.row, c.rowspan))
            if not str(c.text).strip():continue
            key=(c.row,c.col)
            anchor=BindingAnchor(c.row,c.col,c.page or table.page,c.bbox,str(c.text).strip())
            if key in self.cells:
                if self.cells[key].anchor.text!=anchor.text:self.cells[key].conflict=True
            else:self.cells[key]=Cell(anchor,max(1,c.rowspan),max(1,c.colspan),False,tuple(c.metadata.get('associated_columns',())))
        for r,row in enumerate(table.rows):
            for c,text in enumerate(row):
                if text and (r,c) not in self.cells:
                    self.cells[r,c]=Cell(BindingAnchor(r,c,table.page,None,str(text).strip()))
        self.body=range(self.start,len(table.rows))
        self.owners={}
        self.header_paths=[]
        for c in range(self.width):
            path=[]
            for r in range(self.start):
                options=[cell for (rr,cc),cell in self.cells.items() if rr==r and cc<=c<cc+cell.colspan]
                # Flattened paths provide association when there is no span cell.
                if not options and r==0 and ':' in self.headers[c]:
                    text=self.headers[c].split(':',1)[0].strip()
                    options=[Cell(BindingAnchor(r,c,table.page,None,text))]
                path.extend(options)
            self.header_paths.append(tuple(path))
        for (r,c),cell in self.cells.items():
            if r>=self.start:
                for rr in range(r,min(len(table.rows),r+cell.rowspan)):
                    self.owners.setdefault((rr,c),cell)
        if normalize_spans:
            for row, col, size in explicit_spans:
                interval = range(row, min(len(table.rows), row + size))
                cells = [self.cells[r, col] for r in interval if (r, col) in self.cells]
                if not cells or any(c.conflict for c in cells) or len({c.anchor.text for c in cells}) != 1:
                    continue
                source = cells[0]
                for r in interval:
                    self.owners[r, col] = source
        self.cat={}
        for c in range(self.width):
            values=[self.at(r,c) for r in self.body]
            present=[v for v in values if v and not v.conflict]
            self.cat[c]=bool(present) and all(not scalar(v.anchor.text) for v in present)
        self.idcols={c for c,h in enumerate(self.headers) if _IDENTIFIER.search(h)}
        self.facets=self._facets()
        self.program=compile_scope(table,self.start)
        # Only the outer stub may continue implicitly. A panel/page transition
        # or a printed conflicting owner closes that continuation.
        self.panels = {}
        previous=None;panel=None
        for r in self.body:
            state=self.program.rows.get(r)
            if state is None:
                previous=None;panel=None;continue
            row_cells=[cell for (rr,_),cell in self.cells.items() if rr==r]
            page=next((cell.anchor.page for cell in row_cells),table.page)
            current=(page,id(state.columns))
            if current!=panel:previous=None
            panel=current
            self.panels[r] = panel
            outer=self.owners.get((r,0))
            if outer is not None:
                previous=None if outer.conflict else outer
            elif previous is not None and any(c and str(v).strip() for c,v in enumerate(table.rows[r])):
                self.owners[r,0]=previous

    def align_centered_outer_groups(self, rows, inner_col):
        """Realign centered anchors when identical inner sequences prove group bounds."""
        if inner_col == 0 or len(self.outer_spans) < 2 or not rows:
            return
        size = self.outer_spans[0][1]
        if len(rows) != size * len(self.outer_spans) or rows != list(range(rows[0], rows[-1] + 1)):
            return
        groups = [rows[i:i + size] for i in range(0, len(rows), size)]
        first_group = None
        assignments = []
        for group, (anchor_row, printed_size) in zip(groups, self.outer_spans):
            # Some readers anchor the span on its middle row and clip the
            # recorded length at the bottom even when the grid is intact.
            if anchor_row != group[(size - 1) // 2] or self.cells.get((anchor_row, 0)) is None:
                return
            if printed_size != min(size, len(self.table.rows) - anchor_row):
                return
            outer = [self.cells[r, 0] for r in group if (r, 0) in self.cells]
            inner = [self.at(r, inner_col) for r in group]
            if len(outer) != 1 or outer[0].conflict or any(not c or c.conflict for c in inner):
                return
            keys = tuple(c.anchor.text for c in inner)
            if len(set(keys)) != size or (first_group is not None and keys != first_group):
                return
            first_group = keys
            assignments.append((group, outer[0]))
        if len({cell.anchor.text for _, cell in assignments}) != len(groups):
            return
        for group, owner in assignments:
            for row in group:
                self.owners[row, 0] = owner

    def at(self,r,c):return self.owners.get((r,c)) or self.cells.get((r,c))

    def _facets(self):
        from .measurements import _strip_header_unit, _is_header_condition_token
        result={};prefixes=defaultdict(list)
        for c,h in enumerate(self.headers):
            if ':' not in h:continue
            left,right=map(str.strip,h.split(':',1))
            prefixes[left].append((c,right))
        # A common unit-bearing stem with distinct branches.
        for stem,leaves in prefixes.items():
            if not scope_header_unit(stem) or len({v for _,v in leaves})<2:continue
            for c,branch in leaves:
                # Ordinary property leaves retain the frozen canonical label.
                if not (_is_header_condition_token(branch) or _SCALAR.fullmatch(branch)):
                    continue
                anchors=tuple(x.anchor for x in self.header_paths[c] if norm(x.anchor.text)==norm(branch))
                if not anchors:
                    anchors=(BindingAnchor(self.start-1,c,self.table.page,None,branch),)
                conflict=any(x.conflict for x in self.header_paths[c])
                result[c]=(_strip_header_unit(stem),branch,anchors,conflict)
        # Repeated ordered property/unit leaves under separate branch headers.
        signatures=defaultdict(list)
        for branch,leaves in prefixes.items():
            if scope_header_unit(branch) or not leaves:continue
            signature=tuple((_strip_header_unit(leaf),scope_header_unit(leaf)) for _,leaf in leaves)
            if all(u for _,u in signature):signatures[signature].append((branch,leaves))
        for groups in signatures.values():
            if len(groups)<2:continue
            for branch,leaves in groups:
                for c,leaf in leaves:
                    anchors=tuple(x.anchor for x in self.header_paths[c] if norm(x.anchor.text)==norm(branch))
                    if not anchors:anchors=(BindingAnchor(0,c,self.table.page,None,branch),)
                    result[c]=(None,branch,anchors,any(x.conflict for x in self.header_paths[c]))
        return result

    def interval(self,r,c):
        cell=self.at(r,c)
        return range(cell.anchor.row,min(len(self.table.rows),cell.anchor.row+cell.rowspan)) if cell else range(r,r+1)

    def controlled(self):
        """Route A is a proof about original owner intervals, never row count alone."""
        allowed={}
        for (r,c),owner in self.cells.items():
            if c!=0 or r<self.start or owner.rowspan<2 or owner.conflict:continue
            group=list(self.interval(r,0));f=1
            child_values={self.at(rr,1).anchor.text for rr in group if self.at(rr,1)}
            if self.cat.get(1):
                if len(child_values)>1:continue
                f=2
            vals=[self.at(rr,f) for rr in group]
            if not vals or any(not v or v.conflict or not scalar(v.anchor.text) for v in vals):continue
            if len({v.anchor.text for v in vals})!=len(group):continue
            for rr in group:allowed[rr,f]=vals[group.index(rr)]
        return allowed

    def replicated(self):
        """Route B stays structural until a directional declaration promotes it."""
        out=set()
        for c in range(self.width-2):
            if not self.cat.get(c+1) or c in self.idcols:continue
            levels=defaultdict(set)
            for r in self.body:
                f,desc=self.at(r,c),self.at(r,c+1)
                if f and desc and scalar(f.anchor.text):levels[f.anchor.text].add(desc.anchor.row)
            if len(levels)>=2 and all(len(rows)>=2 for rows in levels.values()):out.add(c)
        return out

    def descriptor_window(self,c):
        # Narrowest printed enclosing span, then a same-depth replacement.
        spans=[(x.colspan,x.anchor.col,x.anchor.col+x.colspan) for x in self.header_paths[c] if x.colspan>1]
        end=min(spans)[2] if spans else self.width
        for cc in range(c+1,end):
            if self.cat.get(cc) and not is_non_data_header(self.headers[cc]) and cc not in self.idcols:
                return cc
        return end

    def bridge_rows(self):
        if len(self.idcols)!=1:return None
        col=next(iter(self.idcols));rows={}
        for r in self.body:
            cell=self.at(r,col)
            if not cell:continue
            key=norm(cell.anchor.text)
            if scalar(cell.anchor.text) or key in rows:return None
            rows[key]=r
        return (col,rows) if len(rows)>=2 else None


def _bridge(target,scopes):
    ids=target.bridge_rows()
    if ids is None:return {}
    tc,tr=ids
    population=re.findall(r'\b(?:of|for)\s+(.+?)(?:[.;]|$)',target.table.caption or '',re.I)
    if len(population)!=1:return {}
    population_head=head(population[0]);candidates=[];veto=False
    for source in scopes:
        if source is target:continue
        ids=source.bridge_rows()
        if ids is None:continue
        sc,sr=ids
        if head(source.headers[sc])!=population_head:continue
        # Every potential population source participates in the conflict veto.
        if not set(tr)<=set(sr):veto=True;continue
        tracks=[]
        for c,h in enumerate(target.headers):
            if c==tc or not target.cat.get(c):continue
            matched=[d for d,sh in enumerate(source.headers) if norm(sh)==norm(h) and source.cat.get(d)]
            if len(matched)!=1:continue
            d=matched[0]
            tv=[norm(target.at(r,c).anchor.text) if target.at(r,c) else '' for r in tr.values()]
            sv=[norm(source.at(sr[k],d).anchor.text) if source.at(sr[k],d) else '' for k in tr]
            if len(set(tv))>1 and len(set(tv))<len(tr):
                if tv!=sv:veto=True
                else:tracks.append((c,d))
        if not tracks:continue
        candidates.append((source,sc,sr,tracks))
    if veto or len(candidates)!=1:return {}
    source,sc,sr,tracks=candidates[0]
    return {r:(target.at(r,tc).anchor,source.at(sr[k],sc).anchor,
               *(a for c,d in tracks for a in (target.at(r,c).anchor,source.at(sr[k],d).anchor))) for k,r in tr.items()}


_CAPTION_PREFIX = re.compile(r"^\s*(?:table|tab\.)\s*(?:[SA]?\d+|[IVXLC]+)\b[.:\s–—-]*", re.I)
_SUBJECT_START = re.compile(r"\b(?:of|for)\b", re.I)
_SUBJECT_END = re.compile(r"\b(?:on|under|at|with|versus|vs|in|by|of|for)\b|[,]|\.(?!\d)", re.I)
_NEGATION = re.compile(r"\b(?:not|no|neither|nor|without|except|unlike|against|but)\b", re.I)
_STOPWORDS = frozenset("a an the of for and or to by both pure more less".split())


def _subject_tokens(text):
    return set(re.findall(r"[^\W_]+", normalize("NFKC", text).casefold()))


def _caption_subject(scope, axes, values):
    caption = scope.table.caption or ""
    if len(axes) < 2 or not caption or _NEGATION.search(caption):
        return None
    text = _CAPTION_PREFIX.sub("", caption, count=1)
    start = _SUBJECT_START.search(text)
    subject = _SUBJECT_END.split(text[start.end():] if start else text, maxsplit=1)[0]
    tokens = _subject_tokens(subject) - _STOPWORDS
    winners = []
    coordinated = set()
    parts = re.split(r"\b(?:and|or)\b", subject, flags=re.I)
    for col in axes:
        vocabulary = _subject_tokens(head(scope.headers[col]))
        for cell_text in values[col].values():
            member = _subject_tokens(cell_text)
            vocabulary.update(member)
            if len(parts) > 1 and any(member == _subject_tokens(part) for part in parts):
                coordinated.add(col)
        if tokens & (vocabulary - _STOPWORDS):
            winners.append(col)
    if len(winners) != 1 or coordinated - set(winners):
        return None
    col = winners[0]
    key = sha256(repr((scope.table.node_id, caption, col)).encode()).hexdigest()
    return {"id": key, "table_id": scope.table.node_id, "entity_col": col,
            "source_node_id": scope.table.caption_node_id, "text": caption,
            "subject": subject.strip(), "basis": "caption_subject_witness", "role": "entity"}


def _collision_rows(groups, companions):
    """Return rows where a companion reduces collisions with reused levels."""
    informative = []
    for rows in groups.values():
        if len(rows) < 2:
            continue
        levels = {companions[r] for r in rows if r in companions}
        if len(levels) >= 2:
            informative.append((rows, levels))
    return {
        row for i, (rows, levels) in enumerate(informative)
        if any(len(levels & other) >= 2 for j, (_, other) in enumerate(informative) if i != j)
        for row in rows if row in companions
    }


def _condition_projection(scope, readings, lanes, bridge):
    """Resolve structural conditions per property lane and printed panel."""
    rows_by_panel = scope.panels
    measured = {m.source_col for m in readings if m.source_col is not None}
    if not measured:
        return {}, {}
    first, final = min(measured), max(measured)
    descriptors = [
        col for col, label in enumerate(scope.headers)
        if col not in measured and col not in scope.idcols and not is_non_data_header(label)
    ]
    column_units = {col: scope_header_unit(scope.headers[col]) for col in descriptors}
    lane_rows = defaultdict(set)
    for m in readings:
        row, col = m.source_row, m.source_col
        if m.column_property and row in rows_by_panel and col is not None:
            lane_rows[rows_by_panel[row], col].add(row)

    panel_rows = defaultdict(set)
    for (panel, _), rows in lane_rows.items():
        panel_rows[panel].update(rows)
    changes, certificates = {}, {}
    from .measurements import _strip_header_unit

    for panel, rows in panel_rows.items():
        cells = {
            col: {row: cell for row in rows if (cell := scope.at(row, col)) and not cell.conflict}
            for col in descriptors
        }
        values = {col: {row: cell.anchor.text for row, cell in track.items()} for col, track in cells.items()}
        categorical = {col for col in descriptors if scope.cat[col] and len(set(values[col].values())) > 1}
        axes = [col for col in categorical if col < first]
        witness = _caption_subject(scope, axes, values) if not bridge else None
        if witness:
            certificates[witness["id"]] = witness
            scope.align_centered_outer_groups(sorted(rows), witness["entity_col"])
            if 0 in cells:
                cells[0] = {row: cell for row in rows if (cell := scope.at(row, 0)) and not cell.conflict}
                values[0] = {row: cell.anchor.text for row, cell in cells[0].items()}

        owned = {
            row: value for row, value in values.get(0, {}).items()
            if cells[0][row].anchor.row == row and lanes[row][0] == value
        }
        flat_key = not scope.outer_spans and len(owned) == len(rows) == len(set(owned.values()))
        if witness:
            entities = values[witness["entity_col"]]
        else:
            entities = {row: lanes[row][0] for row in rows if lanes[row][0]}

        trailing = {
            col for col in descriptors if col > final
            and (col in categorical or (column_units[col] and all(scalar(v) for v in values[col].values())))
            and 2 <= len(set(values[col].values())) < len(rows)
        }
        for (lane_panel, lane), lane_members in lane_rows.items():
            if panel != lane_panel:
                continue
            active = {
                col for col in categorical
                if col < first or col < lane < scope.descriptor_window(col) or col in trailing
                or any(lane in cell.associations for cell in cells[col].values())
            }
            entity_col = witness["entity_col"] if witness else 0
            active.discard(entity_col)
            groups = defaultdict(list)
            for row in sorted(lane_members):
                if row in entities:
                    groups[entities[row]].append(row)
            qualified = defaultdict(set)
            if not bridge:
                for col in active:
                    for row in _collision_rows(groups, values[col]):
                        qualified[row].add(col)
                if flat_key and not witness and len(rows) >= 4:
                    candidates = []
                    for col in active:
                        frequencies = Counter(v for row, v in values[col].items() if row in lane_members)
                        n = len(lane_members)
                        if n >= 4 and 2 <= len(frequencies) <= max(2, n // 3) and min(frequencies.values()) >= 2:
                            candidates.append(col)
                    if len(candidates) == 1:
                        for row in lane_members:
                            qualified[row].add(candidates[0])
                for row in lane_members:
                    qualified[row].update(trailing)
            for row in lane_members:
                conditions = []
                for col in sorted(qualified[row]):
                    cell = cells[col].get(row)
                    if not cell:
                        continue
                    unit = column_units[col]
                    value = cell.anchor.text
                    if unit:
                        quantities = extract_si_quantities(value)
                        if len(quantities) == 1 and quantities[0].unit == unit:
                            unit = None  # Printed value already includes the unit.
                    conditions.append({"header": _strip_header_unit(scope.headers[col]), "value": value,
                                       "unit": unit, "anchors": [asdict(cell.anchor)]})
                bearer = cells[entity_col].get(row) if witness else None
                if conditions or bearer or flat_key:
                    changes[row, lane] = (conditions, bearer, witness if bearer else None, flat_key)
    return changes, certificates


def _unique_row_stubs(scope, measured):
    if any(cell.rowspan > 1 or cell.colspan > 1 for cell in scope.table.cells):
        return {}
    descriptors = [
        col for col in range(1, scope.width)
        if col not in measured and scope.cat.get(col) and not is_non_data_header(scope.headers[col])
    ]
    panels = defaultdict(list)
    for row, panel in scope.panels.items():
        panels[panel].append(row)
    stubs = {}
    for rows in panels.values():
        if any(
            any(cell.anchor.text != first for row in rows
                if (cell := scope.at(row, col)))
            for col in descriptors
            if (first := next((cell.anchor.text for row in rows
                               if (cell := scope.at(row, col))), None)) is not None
        ):
            continue
        cells = [scope.at(row, 0) for row in rows]
        if len(rows) >= 3 and all(
            cell and not cell.conflict and cell.anchor.row == row
            and cell.anchor.text and cell.rowspan == cell.colspan == 1
            for row, cell in zip(rows, cells)
        ) and len({cell.anchor.text for cell in cells}) == len(rows):
            stubs.update((row, cell.anchor) for row, cell in zip(rows, cells))
    return stubs


def bind_graph(graph:DocumentGraph, *, mode='on', table_ids=None):
    if mode not in {'off','on'}:raise ValueError('table_binding_mode must be off or on')
    started=perf_counter();by_table=defaultdict(list)
    for m in graph.measurements:
        if m.source.startswith('table') and (table_ids is None or m.node_id in table_ids):by_table[m.node_id].append(m)
    scopes=[];scope_costs={}
    for table in graph.tables:
        if table.node_id not in by_table and mode!='on':continue
        tick=perf_counter();scope=Scope(table, normalize_spans=mode=='on');scopes.append(scope)
        scope_costs[table.node_id]=(perf_counter()-tick)*1000
    setup=(perf_counter()-started)*1000 - sum(scope_costs.values())
    profiles={};certificates={};counts=Counter()
    shared_setup=setup/max(1,len(scopes))
    for scope in scopes:
        t0=perf_counter();table=scope.table;rr=by_table.get(table.node_id,[])
        profile={'setup_ms':shared_setup+scope_costs[table.node_id]}
        controlled=scope.controlled();replicated=scope.replicated()
        by_row_controlled=defaultdict(list)
        for (r,c),cell in controlled.items():by_row_controlled[r].append((c,cell))
        profile['factorization_ms']=(perf_counter()-t0)*1000
        tick=perf_counter();bridge=_bridge(scope,scopes) if mode=='on' else {}
        profile['bridge_ms']=(perf_counter()-tick)*1000
        tick=perf_counter();row_context={};lanes={}
        measured={m.source_col for m in rr if m.source_col is not None}
        first=min(measured) if measured else scope.width
        unique_stubs = _unique_row_stubs(scope, measured) if mode == "on" and first > 0 and rr and not controlled else {}
        prefix=[c for c in range(first) if scope.cat.get(c) and c not in scope.idcols and not is_non_data_header(scope.headers[c])]
        case_u=False
        if 0 in scope.idcols and first>1 and prefix==list(range(1,first)):
            tuples=[tuple(scope.at(r,c).anchor.text if scope.at(r,c) else '' for c in prefix) for r in scope.body]
            numeric=all(scope.at(r,0) and scope.at(r,0).anchor.text.isdecimal() for r in scope.body)
            dependent=all(len({key[j] for key in tuples if key[i]==value})==1
                          for i in range(len(prefix)) for j in range(len(prefix))
                          for value in {key[i] for key in tuples})
            case_u=numeric and bool(tuples) and all(all(key) for key in tuples) and len(set(tuples))==len(tuples) and dependent
            if case_u:prefix=[0,*prefix]
        # Descriptor windows depend on lanes, never on target observation values.
        windows=[(c,scope.descriptor_window(c)) for c in range(scope.width) if scope.cat.get(c) and c>=first
                 and c not in scope.idcols and not is_non_data_header(scope.headers[c])]
        for r in scope.body:
            outer=scope.at(r,0)
            key=tuple(scope.at(r,c).anchor for c in prefix if scope.at(r,c))
            outer_label=outer.anchor.text if outer and scope.cat.get(0) and 0 not in scope.idcols else None
            if outer_label:
                same=[cell for (rrr,c),cell in scope.cells.items() if c==0 and rrr>=scope.start and cell.anchor.text==outer_label]
                if len(same)>1 and any(cell.rowspan>1 for cell in same) and len(key)>1:outer_label='; '.join(a.text for a in key)
            if case_u:outer_label='; '.join(a.text for a in key)
            for c in measured:
                context=[]
                for d,end in windows:
                    cell=scope.at(r,d)
                    if cell and not cell.conflict and (d<c<end or c in cell.associations):context.append(cell.anchor)
                for d in replicated:
                    if d<c and scope.at(r,d):context.append(scope.at(r,d).anchor)
                row_context[r,c]=tuple(context)
            lanes[r]=(outer_label,key)
        profile['linkage_ms']=(perf_counter()-tick)*1000
        tick = perf_counter()
        projection, witnesses = _condition_projection(scope, rr, lanes, bridge) if mode == "on" else ({}, {})
        certificates.update(witnesses)
        profile["witness_ms"] = (perf_counter() - tick) * 1000

        identity_ms=0.;materialization_ms=0.
        for m,ordinal in canonical_observations(rr):
            tick=perf_counter();oid=canonical_observation_id(m,ordinal)
            identity_ms+=(perf_counter()-tick)*1000
            tick=perf_counter();r,c=m.source_row,m.source_col
            if r is None or c is None:
                matches=[(rrr,cc) for (rrr,cc),cell in scope.cells.items() if rrr>=scope.start and cell.anchor.bbox==m.bbox]
                if len(matches)==1:r,c=matches[0]
            entity,key=lanes.get(r,(None,()))
            context=row_context.get((r,c),());conditions=[];basis='structural' if entity else None
            binding=m.binding;prop=m.property_name;unresolved=[];margin=0.;wids=()
            if r is not None and c is not None:
                row_property = binding.row_header if binding and not m.column_property else None
                # Existing header bytecode remains the canonical label renderer.
                from .measurements import _clean_table_entity,_strip_header_unit,_split_header_entity_condition,_is_header_condition_token,_strip_citation_superscripts
                scope.program.bind(m,r,c,row_text=scope.table.rows[r][0] if scope.table.rows[r] else '',
                    flat_header=scope.headers[c],clean_entity=_clean_table_entity,clean_property=_strip_header_unit,
                    split_entity=_split_header_entity_condition,column_property=m.column_property)
                prop=m.property_name;binding=m.binding
                if (row_property and 0 < row_property.col < c
                        and _SCALAR.fullmatch(scope.headers[c]) and scope_header_unit(row_property.text)):
                    prop = _strip_header_unit(row_property.text)
                    anchors = [asdict(cell.anchor) for cell in scope.header_paths[c]]
                    conditions.append({'header':'','value':scope.headers[c],'unit':None,'anchors':anchors})
                    binding = replace(binding, row_header=row_property)
                elif not m.column_property:
                    header=scope.headers[c]
                    entity,header_condition=_split_header_entity_condition(header)
                    entity=_clean_table_entity(entity) if entity else lanes.get(r,(None,()))[0]
                    if header_condition is None and header and scope_header_unit(scope.headers[0]):
                        header_condition=header
                    if header_condition:
                        anchors=[asdict(cell.anchor) for cell in scope.header_paths[c]]
                        if not anchors:anchors=[asdict(BindingAnchor(0,c,table.page,None,header))]
                        conditions.append({'header':'','value':_strip_citation_superscripts(header_condition),'unit':None,'anchors':anchors})
                    # A unit-bearing coordinate header before entity columns is
                    # explicitly oriented by the property-row schema.
                    for d in range(1,first):
                        coordinate=scope.at(r,d);unit=scope_header_unit(scope.headers[d])
                        if unit and d not in measured and coordinate and not coordinate.conflict and scalar(coordinate.anchor.text):
                            conditions.append({'header':_strip_header_unit(scope.headers[d]),'value':coordinate.anchor.text,
                                               'unit':unit,'anchors':[asdict(coordinate.anchor)]})
                    basis='structural'
                    raw=scope.at(r,0)
                    if raw and ':' in raw.anchor.text:
                        stem,branch=map(str.strip,raw.anchor.text.split(':',1))
                        if scope_header_unit(stem) and (_is_header_condition_token(branch) or _SCALAR.fullmatch(branch)):
                            prop=_strip_header_unit(stem)
                            conditions.append({'header':'','value':branch,'unit':None,'anchors':[asdict(raw.anchor)]})
                if c in scope.facets:
                    p,b,anchors,conflict=scope.facets[c]
                    if p is not None:prop=p
                    if not conflict:conditions.append({'header':'','value':b,'unit':None,'anchors':[asdict(a) for a in anchors]})
                    else:unresolved.append('condition')
                # Route A: attach only later readings inside this printed owner.
                for d,cell in by_row_controlled.get(r,()):
                    if c>d:
                        context=tuple(dict.fromkeys((*context,cell.anchor)))
                        conditions.append({'header':_strip_header_unit(scope.headers[d]),'value':cell.anchor.text,
                                           'unit':scope_header_unit(scope.headers[d]),'anchors':[asdict(cell.anchor)]})
                if r in bridge:
                    anchors=bridge[r];entity=anchors[0].text;basis='primary_key_projection'
                    key=tuple(dict.fromkeys((*key,*anchors)));conditions=[]
                if (r, c) in projection and basis != "primary_key_projection" and m.column_property:
                    qualifiers, bearer, witness, flat_key = projection[r, c]
                    if bearer:
                        entity = bearer.anchor.text
                        basis = "caption_subject_witness"
                        margin = 1
                        wids = (witness["id"],)
                    elif flat_key and entity is not None:
                        basis = "structural_key"
                    existing = {q["header"] for q in conditions}
                    conditions.extend(q for q in qualifiers if q["header"] not in existing)
            if entity is None:unresolved.append('entity')
            if binding and binding.unresolved_fields:unresolved.extend(binding.unresolved_fields)
            if entity is None and m.column_property and (stub := unique_stubs.get(r)):
                entity = stub.text
                basis = "unique_row_stub"
                key = (stub, *key) if stub not in key else key
                unresolved = [field for field in unresolved if field != "entity"]
                if binding:
                    binding = replace(binding, unresolved_fields=tuple(
                        field for field in binding.unresolved_fields if field != "entity"
                    ))
                m.review_flags = [flag for flag in m.review_flags
                                  if flag not in {"fallback_entity", "weak_entity"}
                                  and (flag != "scope_binding_abstained" or unresolved)]
            condition='; '.join((str(x['header'])+' = ' if x['header'] else '')+str(x['value'])+
                               (' '+x['unit'] if x['unit'] else '') for x in conditions) or None
            # The sole committed role projection. No reading or canonical unit changes.
            m.observation_id=oid;m.structural_key=key;m.structural_context=context
            m.entity=entity;m.property_name=prop;m.conditions=tuple(conditions);m.condition=condition;m.binding=binding
            m.entity_basis=basis;m.polarity_margin=margin;m.witness_ids=wids
            m.unresolved_fields=tuple(sorted(set(unresolved)));m.auto_accept=False
            if m.unresolved_fields and 'scope_binding_abstained' not in m.review_flags:m.review_flags.append('scope_binding_abstained')
            counts[basis or 'abstained']+=1
            materialization_ms+=(perf_counter()-tick)*1000
        profile['identity_ms']=identity_ms;profile['materialization_ms']=materialization_ms
        profile['total_ms']=profile['setup_ms']+(perf_counter()-t0)*1000
        profiles[table.node_id]=profile
        del unique_stubs, projection, witnesses, row_context, lanes, controlled, replicated, by_row_controlled
    if table_ids is not None:
        previous=graph.metadata.get('schema_binder',{}).get('witnesses',{})
        certificates={**{wid:cert for wid,cert in previous.items() if cert['table_id'] not in table_ids},**certificates}
        counts=Counter(m.entity_basis or 'abstained' for m in graph.measurements if m.source.startswith('table'))
    summary={'mode':mode,'profiles':profiles,'counts':dict(counts),'witnesses':certificates,
             'automation_threshold':None,'total_ms':(perf_counter()-started)*1000}
    graph.runtime_stats.setdefault('schema_binder_runs',[]).append(summary)
    graph.runtime_stats['schema_binder']=summary
    graph.metadata['schema_binder']={key:value for key,value in summary.items() if key not in {'profiles','total_ms'}}
    graph.device_scenarios=[]
    for key in ('device_scenario_count','pv_residuals','conformal_gate'):
        graph.metadata.pop(key,None)
    return summary
