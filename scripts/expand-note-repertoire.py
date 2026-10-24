#!/usr/bin/env python3
"""Add training works only; retain frozen validation/test bytes and original train prefix."""
import argparse,json,sys,warnings
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from music21 import converter
from training.cross_style_data import digest,title_key,rank,fingerprint,midi_material,score_material,make_rows,pop_index
from training.train import load_data


def novel(ident,fp,groups,fingerprints):
    return ident not in groups and bool(fp) and fp not in fingerprints


def prepare(parent,pop,folk,out,count=60):
    if count<1:raise ValueError('Positive work budget required')
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    old,rows,parent_hash=load_data(parent)
    provenance=old['provenance']
    if digest(pop/'README.md')!=provenance['pop_readme_sha256'] or digest(pop/'LICENSE')!=provenance['pop_license_sha256']:raise ValueError('POP provenance changed')
    if digest(folk.parent/'license.txt')!=provenance['folk_corpus_license_sha256']:raise ValueError('Folk license changed')
    import music21
    if music21.__version__!=provenance['folk_music21_version']:raise ValueError('Folk version changed')
    groups={w['composition_id'] for w in old['works']};fps={w['melody_fingerprint'] for w in old['works'] if w.get('melody_fingerprint')}
    new=[];rejected=[];index={}
    for r in pop_index(pop/'POP909/index.xlsx'):
        if r.get('song_id') and r.get('name'):index.setdefault(title_key(r['name']),[]).append(r)
    for key,versions in sorted(index.items(),key=lambda z:rank('pop:'+z[0])):
        ident='pop:'+key
        if ident in groups:continue
        r=sorted(versions,key=lambda z:z['song_id'])[0];number=str(r['song_id']).zfill(3);path=pop/'POP909'/number/(number+'.mid')
        try:
            notes,timing,bounds=midi_material(path);fp=fingerprint(notes)
            if not novel(ident,fp,groups,fps):continue
            samples,dropped=make_rows(notes,timing,bounds,'pop:'+number)
            if len(samples)<16:raise ValueError('Fewer than16clean samples')
            new.append(dict(composition_id=ident,song_id='pop:'+number,style='pop_song',domain='pop_song',title=r['name'],artist=r.get('artist'),
                            source=str(path),source_sha256=digest(path),melody_fingerprint=fp,reserved_ids=[v['song_id'] for v in versions],
                            role='Explicit MELODY track',split='train',rows=samples,dropped=dropped))
            groups.add(ident);fps.add(fp)
        except Exception as exc:rejected.append(dict(source=str(path),reason=str(exc)))
        if len(new)==count:break
    if len(new)!=count:raise ValueError('Insufficient novel pop works')
    candidates=[]
    for name in ('0001-0050.abc','0051-0100.abc','0101-0200.abc'):
        path=folk/name
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');opus=converter.parse(str(path),format='abc',forceSource=True)
        for score in opus.scores:
            key=title_key(score.metadata.title or '');candidates.append((rank('folk:'+key),key,score,path))
    for _,key,score,path in sorted(candidates,key=lambda z:z[0]):
        ident='folk:'+key
        if not key or ident in groups:continue
        try:
            if len(score.parts)!=1:raise ValueError('Require single part')
            notes,timing,bounds=score_material(score);fp=fingerprint(notes)
            if not novel(ident,fp,groups,fps):continue
            number=str(score.metadata.number);samples,dropped=make_rows(notes,timing,bounds,'folk:'+number)
            if len(samples)<16:raise ValueError('Fewer than16clean samples')
            new.append(dict(composition_id=ident,song_id='folk:'+number,style='traditional_tune',domain='traditional_tune',title=score.metadata.title,
                            source=str(path),source_sha256=digest(path),source_tune_number=number,melody_fingerprint=fp,
                            role='Only notated part',split='train',rows=samples,dropped=dropped))
            groups.add(ident);fps.add(fp)
        except Exception as exc:rejected.append(dict(source=str(path),tune=str(score.metadata.number),reason=str(exc)))
        if len(new)==2*count:break
    if len(new)!=2*count:raise ValueError('Insufficient novel folk works')
    additions=[];works=[]
    for w in new:
        for r in w['rows']:
            r.update({k:w[k] for k in ('composition_id','song_id','style','domain')});additions.append(r)
        works.append({**{k:v for k,v in w.items() if k!='rows'},'samples':len(w['rows'])})
    out.mkdir(parents=True,exist_ok=True)
    (out/'train.jsonl').write_bytes((parent/'train.jsonl').read_bytes()+''.join(json.dumps(r,separators=(',',':'))+'\n' for r in additions).encode())
    for split in ('validation','test'):(out/(split+'.jsonl')).write_bytes((parent/(split+'.jsonl')).read_bytes())
    report={**old,'dataset':'expanded-repertoire-personal-v16','parent_manifest_sha256':parent_hash,'works':old['works']+works,
            'files':{s+'.jsonl':digest(out/(s+'.jsonl')) for s in rows},
            'sample_counts':{s:len(v)+(len(additions) if s=='train' else 0) for s,v in rows.items()},
            'style_counts':{s:dict(Counter(r['style'] for r in v+(additions if s=='train' else []))) for s,v in rows.items()},
            'expansion':dict(works_per_new_repertoire=count,new_works=works,rejected=rejected,
                            selection='Source-title hash order before inference; skip every existing work group and full transposition fingerprint; all new works TRAINONLY',
                            evaluation='Validation/test byte identical to parent; test already inspected, not fresh',
                            limitations='Title/full-melody fingerprint does not detect all aliases or partial quotations; no new phrase labels or commercial clearance')}
    (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');load_data(out)
    print(json.dumps(dict(sample_counts=report['sample_counts'],style_counts=report['style_counts']),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--pop',type=Path,required=True);p.add_argument('--folk',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();prepare(a.parent,a.pop,a.folk,a.out)
