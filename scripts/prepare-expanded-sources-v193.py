#!/usr/bin/env python3
"""Re-observe four historically TRAIN-candidate Public Domain melodies causally."""
import gzip,hashlib,importlib.util,json,re,subprocess,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import lilypond
from training.staff_notation_observer import staff_observer_source,read_staff_export
from training.source_repeat_execution import unfold_scores
from training.source_repeat_markers import code_mask
from training.causal_attack_examples import next_attack_examples
from training.visible_current_note import visible_history
from training.score_reference import read_monophonic_midi

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 folder=ROOT/'training/research-archives/expanded-sources-v193';folder.mkdir(exist_ok=True);run=ROOT/'training/runs/expanded-sources-v193';run.mkdir(exist_ok=True)
 s=importlib.util.spec_from_file_location('compiler112',ROOT/'scripts/prepare-fresh-evaluation-v112.py');h=importlib.util.module_from_spec(s);s.loader.exec_module(h)
 specs=[dict(slug=f'division-violin-{n}',variable='violin',group='Playford:DivisionViolin:1685',work=f'Anonymous:Playford1685:DivisionViolin:{n}',domain='violin_over_separately_notated_ground_bass') for n in ('02','04','23')]+[dict(slug='purcell-cold-song',variable='voice',group='PurcellH:Z628:complete-opera-all-editions',work='PurcellH:Z628:ColdSong',domain='accompanied_bass_vocal_line')]
 protected={x['group'] for x in json.loads((ROOT/'training/evaluation-reserved/fresh-melodies-v112/protocol.json').read_text())['sources']}|{'BoismortierJBd:Op40:complete-collection','GriegE:Op5:collection'}
 protocol=dict(date='2026-11-16',sources=specs,protected_groups=sorted(protected),policy='Historical TRAIN candidates, all chosen editions explicitly Public Domain; whole Playford collection and Purcell opera stay TRAIN. All development/reserved groups excluded. Select named complete violin/voice, no highest-note extraction or hand-edited successors. Compiler unfolding only explicit source repeats. No models loaded or optimizer updates in preparation. Accompanied melody lines are not certified standalone or cross-style.',revision='2144afd6f52d56c5b6995b8b589ef1268b3139f0')
 pp=ROOT/'training/reports/expanded-sources-v193-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 out=[];evidence=[]
 for spec in specs:
  assert spec['group'] not in protected;workdir=run/spec['slug'];workdir.mkdir(exist_ok=True)
  if spec['variable']=='violin':
   base=ROOT/'training/source-candidates'/spec['slug'];candidate=json.loads((base/'candidate.json').read_text());assert candidate['source_edition_license']=='Public Domain';raw=base/(spec['slug']+'.ly');assert sha(raw)==candidate['source_sha256'];assert 'Public Domain' in raw.read_text()
   result=subprocess.run([str(lilypond.executable('convert-ly')),str(raw)],capture_output=True,check=True);(workdir/'converted.ly').write_bytes(result.stdout);(workdir/'conversion.log').write_bytes(result.stderr);text=result.stdout.decode()
   # Historical Playford files use \context GrandStaff, while the existing
   # narrow unfold helper only accepts \new/<<. Insert the same LilyPond
   # unfold expression at verified score roots; do not change any music.
   masked=code_mask(text);roots=list(re.finditer(r'\\score\s*\{',masked));assert len(roots)==2
   full=text
   for match in reversed(roots):
    assert masked[match.end():].lstrip().startswith('\\context GrandStaff')
    full=full[:match.end()]+' \\unfoldRepeats '+full[match.end():]
   # Whole original compiler-unfolded score and named complete violin must agree.
   prefix=text[:re.search(r'\\(?:book|score)\s*\{',code_mask(text)).start()]
   primary=prefix+'\n\\score { \\unfoldRepeats \\new Staff = "melody" { \\violin } \\layout {} \\midi {} }\n'
   source_identity=dict(path=str(raw.relative_to(ROOT)),sha256=sha(raw),edition_license='Public Domain',repository_path=candidate['source_path'])
  else:
   archive=ROOT/'training/research-archives/complete-vocal-v127/compiler-evidence.tar.gz'
   with tarfile.open(archive) as tar:primary=tar.extractfile('complete-vocal-v127/purcell-cold-song/primary-baseline.ly').read().decode()
   assert 'Public Domain' in primary;full=None;source_identity=dict(archive=str(archive.relative_to(ROOT)),sha256=sha(archive),edition_license='Public Domain',prior_full_score_identity_report='training/reports/complete-vocal-v127-verification.json')
  streams={};midi_pairs=0
  for name,text in [('primary',primary)]+([] if full is None else [('full',full)]):
   baseline=workdir/(name+'-baseline');observed=workdir/(name+'-observed');tsv=workdir/(name+'.tsv')
   h.compile_source(text,baseline.with_suffix('.ly'),baseline,workdir)
   end=re.search(r'\\version\s+"[^"]+"',text).end();instrumented=text[:end]+'\n'+staff_observer_source(tsv.resolve())+text[end:]
   h.compile_source(instrumented,observed.with_suffix('.ly'),observed,workdir)
   before=sorted(workdir.glob(name+'-baseline*.midi'));after=sorted(workdir.glob(name+'-observed*.midi'));assert before and len(before)==len(after) and all(h.equal_midi(a,b) for a,b in zip(before,after));midi_pairs+=len(before);streams[name]=read_staff_export(tsv)[0]
  leads=[e for e in streams['primary'].values() if any(n['kind']=='note' for n in e)];assert len(leads)==1;events=leads[0]
  if full is not None:assert sum(h.music_signature(e)==h.music_signature(events) for e in streams['full'].values())==1
  midi=read_monophonic_midi(workdir/'primary-baseline.midi');history=visible_history(events);assert [n['pitch'] for n in history]==[n['pitch'] for n in midi['notes']]
  data=next_attack_examples(events,spec['work']);assert len(history)==len(data['rows'])+1;assert all(row['target']['pitch']==history[i+1]['pitch'] for i,row in enumerate(data['rows']))
  line=dict(**spec,line=spec['slug']+':'+spec['variable'],split='train_candidate',**data);out.append(line)
  evidence.append(dict(**spec,source=source_identity,attacks=len(history),queries=len(data['rows']),midi_observer_pairs=midi_pairs,primary_tsv_sha256=sha(workdir/'primary.tsv'),named_whole_line_match=True,melody_midi_pitch_order_exact=True));print(spec['slug'],len(data['rows']),'causal source queries',flush=True)
 blob=gzip.compress(json.dumps(out,separators=(',',':')).encode(),mtime=0);(folder/'candidates.json.gz').write_bytes(blob)
 with tarfile.open(folder/'compiler-evidence.tar.gz','w:gz') as tar:
  for p in sorted(run.rglob('*')):
   if p.is_file():tar.add(p,arcname=str(p.relative_to(run)))
 report=dict(complete=True,optimizer_updates=0,protocol_sha256=sha(pp),candidate_sha256=sha(folder/'candidates.json.gz'),evidence=evidence,additional_works=4,additional_groups=2,additional_queries=sum(len(x['rows']) for x in out),models_loaded=False,installed=False)
 (ROOT/'training/reports/expanded-sources-v193.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',report['additional_queries'],'new source queries; 0 optimizer updates',flush=True)
if __name__=='__main__':main()
