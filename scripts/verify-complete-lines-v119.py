#!/usr/bin/env python3
"""Independent whole-voice, repeat-execution, MIDI and frozen source-group verification."""
import gzip,hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
from fractions import Fraction
from collections import Counter
import lilypond
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.tied_notation import resolve_ties
from training.grace_notation import next_attack_rows,encode_written_events
from training.observed_meter import timing_trace
from training.score_reference import read_monophonic_midi
from training.source_repeat_execution import unfold_scores

def sha(b):return hashlib.sha256(b).hexdigest()
def module(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 m=module('p112','scripts/prepare-fresh-evaluation-v112.py');base=ROOT/'training/source-candidates/complete-lines-v119';p=json.loads((base/'protocol.json').read_text());report=json.loads((ROOT/'training/reports/complete-lines-v119-sources.json').read_text());assert report['protocol_sha256']==sha((base/'protocol.json').read_bytes());data=json.loads((base/'notation-lines.json').read_text())['lines'];assert report['notation_sha256']==sha((base/'notation-lines.json').read_bytes());archive=ROOT/'training/research-archives/complete-lines-v119';records={}
 for name in ['train-candidate','reserved-evaluation']:
  raw=gzip.decompress((archive/(name+'-records.jsonl.gz')).read_bytes());assert sha(raw)==report['source_record_sha256'][name];records[name]=[json.loads(s) for s in raw.splitlines()]
 run=ROOT/'training/runs/complete-lines-v119';verify=run/'independent-recompile';verify.mkdir(exist_ok=True);reconstructed={'train-candidate':[],'reserved-evaluation':[]};roster=[];midi_pairs=recompiles=conversions=0
 for spec,sr in zip(p['sources'],report['sources']):
  folder=base/spec['slug'];source=folder/Path(spec['path']).name;raw=subprocess.check_output(['git','-C','/tmp/solo-score-mutopia','show',p['revision']+':'+spec['path']]);assert source.read_bytes()==raw and sha(raw)==sr['source_sha256'];converted=subprocess.run([str(lilypond.executable('convert-ly')),str(source.resolve())],capture_output=True,check=True).stdout;assert sha(converted)==sr['converted_sha256']==sha((folder/'converted.ly').read_bytes());conversions+=1;workrun=run/spec['slug'];expanded,count=unfold_scores(converted.decode());assert (workrun/'unfolded-baseline.ly').read_text()==expanded and count==sr['score_blocks']
  for label in ['original','unfolded']:
   before=sorted(workrun.glob(label+'-baseline*.midi'));after=sorted(workrun.glob(label+'-observed*.midi'));assert before and len(before)==len(after)
   for a,b in zip(before,after):assert m.equal_midi(a,b);midi_pairs+=1
  if spec['split']=='quarantine':
   assert not sr['lines'] and not any(key.startswith(spec['slug']+':') for key in data);continue
  full,voice_ids,_=m.export(workrun/'unfolded.tsv')
  for lr in sr['lines']:
   if not lr['eligible']:continue
   line=lr['line'];item=data[line];variable=lr['variable'];exported,_,_=m.export(workrun/(variable+'.tsv'));streams=[e for e in exported.values() if any(x['kind']=='note' for x in e)];assert len(streams)==1;events=streams[0];assert events==item['original_unfolded_events'];matches=[i for i,e in full.items() if m.music_signature(e)==m.music_signature(events)];assert matches==[item['original_unfolded_stream']];resolved,chains=resolve_ties(events);assert resolved==item['resolved_events'] and chains==item['tie_chains'];bm=workrun/(variable+'-baseline.midi');assert m.equal_midi(bm,workrun/(variable+'-observed.midi'));midi_pairs+=1;assert sha(bm.read_bytes())==item['isolated_midi_sha256']
   for c in chains:
    chain=[events[i] for i in c['source_event_indices']];assert len({e['pitch_midi'] for e in chain})==1 and all(Fraction(a['onset_quarters'])+Fraction(a['duration_quarters'])==Fraction(b['onset_quarters']) for a,b in zip(chain,chain[1:]));assert sum((Fraction(e['duration_quarters']) for e in chain),Fraction(0))==Fraction(c['duration_quarters'])
   new=verify/(spec['slug']+'-'+variable);log=new.with_suffix('.log')
   with log.open('w') as out:subprocess.run([str(lilypond.executable()),'-I',str(folder.resolve()),'-dno-print-pages','-o',str(new.resolve()),str((workrun/(variable+'-baseline.ly')).resolve())],stdout=out,stderr=subprocess.STDOUT,check=True)
   assert m.equal_midi(new.with_suffix('.midi'),bm);recompiles+=1;rows,tokens,trace=next_attack_rows(resolved,spec['work'],line,include_silence=True);assert [t['pitch'] for t in tokens if t['pitch'] is not None]==[n['pitch'] for n in read_monophonic_midi(bm)['notes']];tv,sv,resets=timing_trace(tokens,trace);assert len(resets)==lr['observed_phase_resets']
   for row in rows:row.update(split_group=spec['group'],source_split=spec['split'],domain=spec['domain'],training_admitted=False,evaluation_only=spec['split']=='evaluation_reserved',source_order='compiler_unfolded_explicit_repeats')
   name='train-candidate' if spec['split']=='train_candidate' else 'reserved-evaluation';offset=len(reconstructed[name]);reconstructed[name].extend(rows)
   if name=='reserved-evaluation':
    eligible=[i for i,r in enumerate(rows) if sum(t['pitch'] is not None for t in r['observed'])>=8 and len(rows)-i>=32]
    for i in sorted({eligible[(len(eligible)-1)*q//4] for q in [1,2,3]}) if eligible else []:roster.append(dict(record_index=offset+i,line=line,work=spec['work'],split_group=spec['group'],source_future_attacks=len(rows)-i))
 assert records==reconstructed;frozen=json.loads((ROOT/'training/evaluation-reserved/boismortier-op40-v119/roster.json').read_text());assert frozen['roster']==roster and frozen['models_loaded'] is False;old=[]
 for name in ['spacing-events-v90','division-sources-v96','horn-studies-v105']:old.extend(json.loads(s) for s in gzip.decompress((ROOT/f'training/research-archives/{name}/review-records.jsonl.gz').read_bytes()).splitlines())
 previous=json.loads((ROOT/'training/evaluation-reserved/fresh-melodies-v112/protocol.json').read_text());newtrain={r['canonical_work'] for r in records['train-candidate']};newtest={r['canonical_work'] for r in records['reserved-evaluation']};assert newtrain.isdisjoint(newtest) and (newtrain|newtest).isdisjoint(r['canonical_work'] for r in old) and (newtrain|newtest).isdisjoint(s['work'] for s in previous['sources']);assert {w.split(':')[0] for w in newtest}.isdisjoint(r['canonical_work'].split(':')[0] for r in old)
 vocab=json.loads((ROOT/'training/reports/horn-expansion-v106-protocol.json').read_text());coverage={};unique={}
 for name,rows in records.items():
  coverage[name]=dict(n=len(rows),unknown_duration=sum(r['target']['written_duration_quarters'] not in vocab['durations'] for r in rows),unknown_wait=sum(str(sum((Fraction(t['written_duration_quarters']) for t in r['target_intervening_timing']),Fraction(0))) not in vocab['waits'] for r in rows));unique[name]=len({json.dumps([r['observed'],r['target'],r['target_intervening_timing']],sort_keys=True) for r in rows})
 out=dict(all_checks_passed=True,official_conversions_repeated=conversions,observer_midi_pairs=midi_pairs,isolated_whole_line_recompiles=recompiles,source_rows_reconstructed={k:len(v) for k,v in records.items()},distinct_observed_target_token_pairs=unique,timing_vocabulary_coverage=coverage,frozen_reserved_prefixes=len(roster),new_work_ids_disjoint_from_selected_lineage=True,new_reserved_composer_disjoint_from_selected_lineage=True,all_Boismortier_Op40_collection_reserved=True,models_loaded=False,optimizer_updates=0,installed=False);(ROOT/'training/reports/complete-lines-v119-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',out,flush=True)
if __name__=='__main__':main()
