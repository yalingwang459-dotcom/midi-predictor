"""Exact float32 causal-input alias diagnostics; no generation or quality labels."""
import struct,hashlib
from collections import defaultdict,Counter

def input_bytes(view):
    if not view or any(len(row)!=9 for row in view):raise ValueError('Expected nonempty nine-feature observed input')
    return struct.pack('<I',len(view))+b''.join(struct.pack('<f',float(x)) for row in view for x in row)

def alias_summary(rows,views):
    if len(rows)!=len(views):raise ValueError('Mismatched rows and inputs')
    groups=defaultdict(list)
    for i,(row,view) in enumerate(zip(rows,views)):groups[(row['canonical_work'],row['source_line'],input_bytes(view))].append(i)
    witnesses=[];best_correct=0
    for (_,_,key),ids in groups.items():
        labels=Counter(rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'] for i in ids);best_correct+=max(labels.values())
        if len(labels)>1:witnesses.append(dict(record_indices=ids,input_sha256=hashlib.sha256(key).hexdigest(),pitch_intervals=dict(labels)))
    return dict(n=len(rows),distinct_inputs=len(groups),conflicting_pitch_input_groups=len(witnesses),positions_in_conflicts=sum(len(w['record_indices']) for w in witnesses),maximum_source_pitch_agreement_correct=best_correct,maximum_source_pitch_agreement_fraction=best_correct/len(rows) if rows else None,witnesses=witnesses)
