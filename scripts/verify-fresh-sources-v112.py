#!/usr/bin/env python3
"""Independent source/tie/MIDI/roster checks before frozen-model evaluation."""
import gzip,hashlib,importlib.util,json,re,subprocess,sys
from pathlib import Path
from fractions import Fraction
import lilypond
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.grace_notation import next_attack_rows,encode_written_events
from training.tied_notation import resolve_ties
from training.score_reference import read_monophonic_midi
from training.observed_meter import timing_trace

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 spec=importlib.util.spec_from_file_location('prepare',ROOT/'scripts/prepare-fresh-evaluation-v112.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);base=m.BASE;p=json.loads((base/'protocol.json').read_text());report=json.loads((ROOT/'training/reports/fresh-heldout-v112-sources.json').read_text());data=json.loads((base/'notation-lines.json').read_text());roster=json.loads((base/'roster.json').read_text());raw=gzip.decompress((ROOT/'training/research-archives/fresh-heldout-v112/evaluation-records.jsonl.gz').read_bytes());rows=[json.loads(s) for s in raw.splitlines()];assert sha(raw)==report['source_records_sha256']==roster['source_records_sha256'];assert sha((base/'roster.json').read_bytes())==report['roster_sha256'];assert sha((base/'notation-lines.json').read_bytes())==report['notation_sha256'];assert sha((base/'protocol.json').read_bytes())==roster['protocol_sha256'];old=[]
 for name in ['spacing-events-v90','division-sources-v96','horn-studies-v105']:old.extend(json.loads(s) for s in gzip.decompress((ROOT/f'training/research-archives/{name}/review-records.jsonl.gz').read_bytes()).splitlines())
 assert {r['canonical_work'] for r in rows}.isdisjoint({r['canonical_work'] for r in old});assert {r['split_group'] for r in rows}.isdisjoint({r['split_group'] for r in old});assert {r['canonical_work'].split(':')[0] for r in rows}.isdisjoint({r['canonical_work'].split(':')[0] for r in old});expected=[];chosen=[];converted_count=midi_pairs=recompiled=0;run=ROOT/'training/runs/fresh-heldout-v112';verify=run/'independent-recompile';verify.mkdir(exist_ok=True)
 for source,source_report in zip(p['sources'],report['sources']):
  assert source_report['error'] is None;folder=ROOT/'training/source-candidates/fresh-heldout-v112'/source['slug'];source_run=run/source['slug'];entry=Path(source['path']).name;version=re.search(r'\\version\s+"([^"]+)"',(folder/'original'/entry).read_text(encoding='utf-8-sig')).group(1)
  for item in source_report['files']:
   original=folder/'original'/item['name'];assert sha(original.read_bytes())==item['source_sha256'];assert sha((folder/'converted'/item['name']).read_bytes())==item['converted_sha256'];text=original.read_text(encoding='utf-8-sig');v=re.search(r'\\version\s+"([^"]+)"',text);result=subprocess.run([str(lilypond.executable('convert-ly')),'--from='+(v.group(1) if v else version),str(original.resolve())],capture_output=True,check=True);assert sha(result.stdout)==item['converted_sha256'];converted_count+=1
  before=sorted(source_run.glob('original-baseline*.midi'));after=sorted(source_run.glob('original-observed*.midi'));assert len(before)==len(after) and before
  for a,b in zip(before,after):assert m.equal_midi(a,b);midi_pairs+=1
  original_streams,ids,_=m.export(source_run/'original.tsv')
  for variable in source['variables']:
   line=source['slug']+':'+variable;item=data['lines'][line];assert item['evaluation_only'] and not item['training_admitted'];events=item['original_events'];original=original_streams[item['original_score_stream']]
   if not item['parallel_original_dynamic_skips']:assert m.music_signature(original)==m.music_signature(events)
   else:
    assert source['voice_id'] is not None and ids[item['original_score_stream']]==source['voice_id'];assert [x for x in m.music_signature(original) if x[0]!='skip']==[x for x in m.music_signature(events) if x[0]!='skip']
   resolved,chains=resolve_ties(events);assert resolved==item['resolved_events'] and chains==item['tie_chains'];regenerated,tokens,trace=next_attack_rows(resolved,source['work'],line,include_silence=True);timing_trace(tokens,trace)
   for chain in chains:
    parts=[events[i] for i in chain['source_event_indices']];assert len({e['pitch_midi'] for e in parts})==1 and all(e['kind']=='note' and not e['is_grace'] for e in parts);assert sum((Fraction(e['duration_quarters']) for e in parts),Fraction(0))==Fraction(chain['duration_quarters']);assert all(Fraction(b['onset_quarters'])==Fraction(a['onset_quarters'])+Fraction(a['duration_quarters']) for a,b in zip(parts,parts[1:]))
   bm=source_run/(variable+'-baseline.midi');om=source_run/(variable+'-observed.midi');assert m.equal_midi(bm,om);midi_pairs+=1;notes=read_monophonic_midi(bm);assert [t['pitch'] for t in tokens if t['role'] in ['note','grace']]==[n['pitch'] for n in notes['notes']]
   output=verify/(source['slug']+'-'+variable)
   with output.with_suffix('.log').open('w') as log:subprocess.run([str(lilypond.executable()),'-I',str((folder/'converted').resolve()),'-dno-print-pages','-o',str(output.resolve()),str((source_run/(variable+'-baseline.ly')).resolve())],stdout=log,stderr=subprocess.STDOUT,check=True)
   assert m.equal_midi(bm,output.with_suffix('.midi'));recompiled+=1
   for row in regenerated:row.update(split_group=source['group'],evaluation_only=True,domain=source['domain'])
   offset=len(expected);expected.extend(regenerated);eligible=[i for i,r in enumerate(regenerated) if sum(t['pitch'] is not None for t in r['observed'])>=8 and len(regenerated)-i>=32]
   for i in sorted({eligible[(len(eligible)-1)*n//4] for n in [1,2,3]}) if eligible else []:chosen.append(dict(record_index=offset+i,work=source['work'],line=line,split_group=source['group'],domain=source['domain'],source_target_event_index=regenerated[i]['source_target_event_index'],source_future_available=len(regenerated)-i))
 assert expected==rows and chosen==roster['roster'];assert len(rows)==1927 and len(chosen)==30;out=dict(all_checks_passed=True,source_rows_reconstructed=len(rows),frozen_prefixes=len(chosen),official_conversions_repeated=converted_count,observer_midi_pairs=midi_pairs,isolated_midi_recompiles=recompiled,composers_works_and_groups_disjoint_from_selected_training_lineage=True,models_loaded=False,optimizer_updates=0,installed=False);(ROOT/'training/reports/fresh-heldout-v112-source-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':main()
