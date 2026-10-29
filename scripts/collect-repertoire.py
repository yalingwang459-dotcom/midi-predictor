#!/usr/bin/env python3
"""Source-first personal corpus expansion; no optimizer/model-output selection."""
import hashlib,json,sys,warnings,subprocess
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import music21
from music21 import converter,corpus
from training.cross_style_data import digest,title_key,rank,fingerprint,midi_material,score_material,make_rows,pop_index,POP_REVISION
from training.train import load_data
ROOT=Path(__file__).resolve().parent.parent

def partition(group):
 n=int(rank('repertoire-v45:'+group)[:8],16)%10
 return 'validation' if n==0 else 'test' if n==1 else 'train'

def main():
 warnings.filterwarnings('ignore');parent=ROOT/'training/data/source-integrity-personal-v29';old,oldrows,dh=load_data(parent)
 pop=ROOT/'training/raw/pop909-v45';folk=Path(music21.__file__).parent/'corpus/oneills1850';out=ROOT/'training/data/repertoire-collection-personal-v45'
 if out.exists():raise ValueError('Never overwrite collected/split research data')
 assert music21.__version__=='9.7.1'
 assert subprocess.check_output(['git','-C',str(pop),'rev-parse','HEAD'],text=True).strip()==POP_REVISION
 assert digest(pop/'LICENSE')==old['provenance']['pop_license_sha256'] and digest(pop/'README.md')==old['provenance']['pop_readme_sha256']
 assert digest(folk.parent/'license.txt')==old['provenance']['folk_corpus_license_sha256']
 groups={w['composition_id'] for w in old['works']};fps={w['melody_fingerprint'] for w in old['works'] if w.get('melody_fingerprint')};folk_numbers={str(w.get('source_tune_number')) for w in old['works'] if w['style']=='traditional_tune'}
 handles={};works=[];rejected=[];counts=Counter();out.mkdir(parents=True)
 for split in ('train','validation','test'):handles[split]=(out/(split+'.jsonl')).open('w')
 def add(group,song,style,domain,path,notes,timing,bounds,metadata):
  fp=fingerprint(notes)
  if group in groups or fp in fps:
   counts['existing_or_duplicate']+=1;return False
  rows,dropped=make_rows(notes,timing,bounds,song,maximum=256)
  if len(rows)<16:
   rejected.append(dict(source=str(path),song=song,reason='Fewer than16 source-valid note targets',dropped=dropped));return False
  split=partition(group);meta=dict(composition_id=group,song_id=song,style=style,domain=domain,split=split,source=str(path),source_sha256=digest(path),melody_fingerprint=fp,samples=len(rows),source_notes=len(notes),dropped=dropped,**metadata)
  for row in rows:
   row.update({k:meta[k] for k in ('composition_id','song_id','style','domain')});handles[split].write(json.dumps(row,separators=(',',':'))+'\n')
  # Preserve complete extracted source material, not only capped target windows.
  with (out/'source-melodies.jsonl').open('a') as f:f.write(json.dumps(dict(**meta,notes=notes),ensure_ascii=False)+'\n')
  works.append(meta);groups.add(group);fps.add(fp);counts[(split,style)]+=1
  if len(works)%100==0:print(json.dumps(dict(accepted=len(works),latest=song)),flush=True)
  return True
 index={}
 for r in pop_index(pop/'POP909/index.xlsx'):
  if r.get('song_id') and r.get('name'):index.setdefault(title_key(r['name']),[]).append(r)
 for key,versions in sorted(index.items(),key=lambda x:rank('pop:'+x[0])):
  group='pop:'+key
  if group in groups:continue
  r=sorted(versions,key=lambda v:v['song_id'])[0];number=str(r['song_id']).zfill(3);path=pop/'POP909'/number/(number+'.mid')
  try:
   notes,timing,bounds=midi_material(path);add(group,'pop:'+number,'pop_song','pop_song',path,notes,timing,bounds,dict(title=r['name'],artist=r.get('artist'),role='Exactly one named MELODY track',reserved_ids=[v['song_id'] for v in versions]))
  except Exception as exc:rejected.append(dict(source=str(path),reason=f'{type(exc).__name__}: {exc}'))
 for path in sorted(folk.glob('*.abc')):
  try:opus=converter.parse(str(path),format='abc',forceSource=True)
  except Exception as exc:rejected.append(dict(source=str(path),reason=str(exc)));continue
  for score in (opus.scores if isinstance(opus,music21.stream.Opus) else [opus]):
   key=title_key(score.metadata.title or '');number=str(score.metadata.number);group='folk:'+key
   if not key or group in groups or number in folk_numbers:continue
   try:
    if len(score.parts)!=1:raise ValueError('Not a single notated part')
    notes,timing,bounds=score_material(score)
    if add(group,'folk:'+number,'traditional_tune','traditional_tune',path,notes,timing,bounds,dict(title=score.metadata.title,source_tune_number=number,role='Only notated part')):folk_numbers.add(number)
   except Exception as exc:rejected.append(dict(source=str(path),tune=number,reason=str(exc)))
 # Explicit SATB chorales only; the soprano is a melody source, not a four-part lesson.
 # Group all harmonizations of the same normalized hymn title before splitting.
 catalogue=music21.corpus.chorales.ChoraleListRKBWV().byBWV
 for path in sorted(corpus.getComposer('bach')):
  try:
   score=converter.parse(str(path));names=[(p.partName or p.id or '').lower() for p in score.parts]
   if len(names)!=4 or names!=['soprano','alto','tenor','bass']:continue
   title=score.metadata.title or catalogue.get(Path(path).stem.removeprefix('bwv'),{}).get('title','')
   if not title:raise ValueError('No source title for chorale family grouping')
   group='bach-hymn:'+title_key(title)
   notes,timing,bounds=score_material(score,0)
   add(group,'bach:'+Path(path).stem,'classical','classical_chorale_soprano',path,notes,timing,bounds,dict(title=title,role='Explicit Soprano in four-part SATB score; not all voices',family_grouping='Normalized source hymn title plus transposition-invariant full melody hash; aliases/partial variants not guaranteed'))
  except Exception as exc:rejected.append(dict(source=str(path),reason=f'{type(exc).__name__}: {exc}'))
 for f in handles.values():f.close()
 report=dict(dataset='repertoire-collection-personal-v45',parent_data_hash=dh,files={s+'.jsonl':digest(out/(s+'.jsonl')) for s in handles},sample_counts={s:sum(w['samples'] for w in works if w['split']==s) for s in handles},works=works,rejected=rejected,old_holdouts_unchanged={s:digest(parent/(s+'.jsonl')) for s in ('validation','test')},provenance=dict(pop_revision=POP_REVISION,pop_readme_sha256=digest(pop/'README.md'),pop_license_sha256=digest(pop/'LICENSE'),music21_version=music21.__version__,music21_corpus_license_sha256=digest(folk.parent/'license.txt')),selection='All eligible remaining canonical POP909 songs, all installed ONeill books, explicit SATB Bach soprano; source-only deterministic hash80/10/10before model inference, max256 evenly spaced targets/work, >=16clean targets; all old work titles/full melody fingerprints excluded.',limitations=['Personal noncommercial research only; repository/software licenses do not clear all underlying compositions/encodings','Not jazz/RnB coverage; coarse source repertoires only','Title/full transposition-rhythm hash does not guarantee alias/partial quotation isolation; fresh sets need near-duplicate audit before training','Preserves natural repeated notes; no automatic aesthetic positive label or phrase-function annotation','Bach soprano extraction does not teach vertical harmony and is not human music-quality certification'],optimizer_updates=0,installed_in_desktop=False,music_quality_verified=False)
 (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');load_data(out)
 (ROOT/'training/reports/repertoire-collection-personal-v45.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(works=len(works),work_counts={s:dict(Counter(w['style'] for w in works if w['split']==s)) for s in handles},samples=report['sample_counts'],rejected=len(rejected)),indent=2))
if __name__=='__main__':main()
