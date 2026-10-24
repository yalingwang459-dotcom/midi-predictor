"""Replay only original training quartets; preserve the frozen v11 test byte-for-byte."""
import argparse,json,shutil,warnings
from pathlib import Path
from music21 import converter
from .cross_style_data import digest,make_rows,score_material


def prepare(source,quartets,original_split,out):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    parent=json.loads((source/'manifest.json').read_text());split_info=json.loads(original_split.read_text())
    partitions=split_info['works'];info=json.loads((quartets/'converted.json').read_text())
    if info['commit']!=split_info['commit'] or info['license']!='CC0-1.0':raise ValueError('Unreviewed original corpus')
    rows={};works=list(parent['works']);added=[];seen={w['composition_id']:w['split'] for w in works}
    for split in ('train','validation','test'):
        path=source/(split+'.jsonl')
        if digest(path)!=parent['files'][path.name]:raise ValueError('Frozen input changed')
        rows[split]=[json.loads(l) for l in path.read_text().splitlines()]
    for entry in info['scores']:
        split=partitions[entry['work_id']]
        if split=='test':continue # never use the original held-out quartet for replay
        group='quartet:'+entry['work_id']
        if group in seen:raise ValueError('Replay composition already present in a frozen partition')
        path=quartets/entry['file']
        if digest(path)!=entry['sha256']:raise ValueError('Source changed')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');score=converter.parse(str(path),forceSource=True)
        if len(score.parts)!=4:raise ValueError('Wrong original quartet part count')
        notes,timing,bounds=score_material(score,0);ident='quartet:'+entry['id'];items,dropped=make_rows(notes,timing,bounds,ident)
        if not items:raise ValueError('No source replay samples')
        for r in items:r.update(song_id=ident,composition_id=group,style='classical',domain='classical_quartet')
        rows[split].extend(items)
        meta=dict(composition_id=group,song_id=ident,style='classical',domain='classical_quartet',split=split,samples=len(items),title=entry['work_id'],
                  source=str(path),source_sha256=digest(path),role='Violin I candidate, not verified lead',dropped=dropped,
                  style_evidence='Previously used original CC0 quartet cohort, train/validation partitions retained')
        works.append(meta);added.append(meta);seen[group]=split
    checked_groups={}
    for split,items in rows.items():
        for row in items:
            group=row['composition_id']
            if group in checked_groups and checked_groups[group]!=split:raise ValueError('Composition crosses replay partitions')
            checked_groups[group]=split
    out.mkdir(parents=True,exist_ok=True);files={}
    for split in ('train','validation','test'):
        path=out/(split+'.jsonl')
        if split=='test':shutil.copyfile(source/path.name,path)
        else:path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows[split]))
        files[path.name]=digest(path)
    if files['test.jsonl']!=parent['files']['test.jsonl']:raise ValueError('Test not identical')
    from collections import Counter
    report=dict(parent,dataset='cross-style-replay-personal-v12',files=files,works=works,
                sample_counts={s:len(r) for s,r in rows.items()},style_counts={s:dict(Counter(r['style'] for r in rs)) for s,rs in rows.items()},
                parent_manifest_sha256=digest(source/'manifest.json'),replay_original_split_sha256=digest(original_split),replay_sources=added,
                replay_policy='Original train9quartets replay in train; original validation1quartet in validation; original test quartet excluded; v11test copied byte-for-byte')
    (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('quartets',type=Path);p.add_argument('original_split',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();r=prepare(a.source,a.quartets,a.original_split,a.out);print(json.dumps(r['style_counts'],indent=2))
