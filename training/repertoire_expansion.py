"""Leakage and frozen-evaluation invariants for training-only repertoire expansion."""

def validate_expansion(old,new,old_rows,new_rows,old_hash):
    if new['parent_manifest_sha256']!=old_hash:raise ValueError('Wrong data parent')
    for split in ('validation','test'):
        if new['files'][split+'.jsonl']!=old['files'][split+'.jsonl'] or new_rows[split]!=old_rows[split]:raise ValueError('Evaluation changed')
    original=old_rows['train']
    if new_rows['train'][:len(original)]!=original:raise ValueError('Original train prefix changed')
    old_groups={w['composition_id'] for w in old['works']}
    old_fps={w['melody_fingerprint'] for w in old['works'] if w.get('melody_fingerprint')}
    additions=new['expansion']['new_works'];seen=set();fps=set()
    for w in additions:
        key=w['composition_id'];fp=w['melody_fingerprint']
        if w['split']!='train' or key in old_groups or key in seen or not fp or fp in old_fps or fp in fps:raise ValueError('Overlapping or nontraining addition')
        seen.add(key);fps.add(fp)
    if {r['composition_id'] for r in new_rows['train'][len(original):]}!=seen:raise ValueError('Added roster/sample mismatch')
