#!/usr/bin/env python3
"""Independently reconstruct natural labels, recompile added sources, cold-check frozen END scores."""
import gzip,hashlib,importlib.util,json,re,subprocess,sys
from pathlib import Path
from collections import Counter
from fractions import Fraction
import torch,lilypond,mido
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.learned_score_end import LearnedEndModel
from training.notation_events import engraver_source,parse_export

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def midi_equal(a,b):
 a,b=mido.MidiFile(a),mido.MidiFile(b);return a.ticks_per_beat==b.ticks_per_beat and [[m.dict() for m in t] for t in a.tracks]==[[m.dict() for m in t] for t in b.tracks]

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);p=ROOT/'training/reports/terminal-contexts-v116-preparation.json';prep=json.loads(p.read_text());raw=gzip.decompress((ROOT/prep['archive']).read_bytes());assert hashlib.sha256(raw).hexdigest()==prep['uncompressed_sha256'];rows=[json.loads(s) for s in raw.splitlines()];assert len(rows)==11278
 for path,h in prep['input_sha256'].items():assert sha(ROOT/path)==h
 assert len({s['work'] for s in prep['sources']})==26 and len({s['group'] for s in prep['sources']})==4;reserved=json.loads((ROOT/'training/evaluation-reserved/fresh-melodies-v112/protocol.json').read_text());assert {s['work'] for s in prep['sources']}.isdisjoint(s['work'] for s in reserved['sources']);mainrows=[]
 for name,report,key in [('spacing-events-v90','spacing-events-v90-audit.json','uncompressed_sha256'),('division-sources-v96','division-sources-v96-audit.json','uncompressed_sha256'),('horn-studies-v105','horn-studies-v105-audit.json','uncompressed_sha256')]:
  b=gzip.decompress((ROOT/f'training/research-archives/{name}/review-records.jsonl.gz').read_bytes());assert hashlib.sha256(b).hexdigest()==json.loads((ROOT/'training/reports'/report).read_text())[key];mainrows.extend(json.loads(s) for s in b.splitlines())
 mainlookup={(r['canonical_work'],r['source_line'],r['source_previous_event_index']):r for r in mainrows}
 for source in prep['sources']:
  chunk=rows[source['offset']:source['offset']+source['rows']];assert len(chunk)==source['rows'] and sum(r['label'] for r in chunk)==1 and chunk[-1]['label']==1;assert sum(r['near_end'] for r in chunk)==32
  for rank,row in enumerate(chunk[:-1]):
   original=mainlookup[row['work'],row['line'],row['source_previous_event_index']];assert row['observed']==original['observed'] and row['source_target_event_index']==original['source_target_event_index'];assert row['attacks_to_terminal']==len(chunk)-1-rank and row['near_end']==(len(chunk)-1-rank<=32)
  assert not (chunk[-1]['work'],chunk[-1]['line'],chunk[-1]['source_previous_event_index']) in mainlookup
  assert all(len(v)==9 for r in chunk for v in r['view'])
 excluded=next(e for e in prep['exclusions'] if e['work']=='KoppraschG:Op6:29');assert excluded['evidence'][0]['text']=='Da Capo';assert not any(r['work']=='KoppraschG:Op6:29' for r in rows)
 # Recompile the THREE added whole sources, not a cropped tail.
 run=ROOT/'training/runs/terminal-contexts-v116';run.mkdir(parents=True,exist_ok=True);midi_pairs=0;recompiled=[]
 for slug in ['bach-1005-allegro','quantz-capricio','division-violin-04']:
  folder=ROOT/'training/source-candidates'/slug;meta=json.loads((folder/'candidate.json').read_text());file=folder/Path(meta['source_path']).name;assert sha(file)==meta['source_sha256'];converted=subprocess.run([str(lilypond.executable('convert-ly')),'--to=2.24.3',str(file.resolve())],capture_output=True,check=True).stdout;assert hashlib.sha256(converted).hexdigest()==meta['converted_sha256'];workrun=run/slug;workrun.mkdir(parents=True,exist_ok=True);text=converted.decode();(workrun/'converted.ly').write_bytes(converted)
  for label in ['baseline','observed']:
   source=text
   if label=='observed':
    match=re.search(r'\\version\s*"[^"]+"',source);source=source[:match.end()]+'\n'+engraver_source((workrun/'events.tsv').resolve(),include_silence=True)+source[match.end():]
   f=workrun/(label+'.ly')
   if f.exists():assert f.read_text()==source
   else:f.write_text(source)
   with (workrun/(label+'.log')).open('w') as log:subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str((workrun/label).resolve()),str(f.resolve())],stdout=log,stderr=subprocess.STDOUT,check=True)
  before=sorted(workrun.glob('baseline*.midi'));after=sorted(workrun.glob('observed*.midi'));assert before and len(before)==len(after)
  for a,b in zip(before,after):assert midi_equal(a,b);midi_pairs+=1
  exported=parse_export((workrun/'events.tsv').read_text());archived=json.loads((folder/'notation-events-quarantined.json').read_text())['streams']['0'];assert [e for e in exported[0] if e['kind'] not in ['skip','multirest']]==[e for e in archived if e['kind'] not in ['skip','multirest']];assert any(e['kind']=='bar' and e['mark']=='|.' for e in exported[0]);recompiled.append(slug)
 # Cold single-prefix checks, keeping batched float-rounding tolerance explicit.
 af=ROOT/'training/reports/terminal-contexts-v116-audit.json';audit=json.loads(af.read_text());protocol=json.loads((ROOT/'training/reports/terminal-contexts-v116-protocol.json').read_text());assert audit['protocol_sha256']==sha(ROOT/'training/reports/terminal-contexts-v116-protocol.json') and protocol['preparation_sha256']==sha(p);training=json.loads((ROOT/'training/reports/learned-end-v115-training.json').read_text());ds=training['protocol']['base_protocol']['durations'];ws=training['protocol']['base_protocol']['waits'];s=importlib.util.spec_from_file_location('audit116',ROOT/'scripts/audit-terminal-contexts-v116.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);replays=[]
 for arm in audit['results']:
  spec=next(a for a in protocol['models'] if a['seed']==arm['seed'] and a['variant']==arm['variant']);path=ROOT/spec['weight_path'];assert sha(path)==spec['weight_sha256'];model=LearnedEndModel(len(ds),len(ws));model.load_state_dict(load_file(str(path)));model.eval();pred=arm['predictions'];prob=arm['end_probabilities'];assert m.metrics(rows,list(range(len(rows))),pred,prob)==arm['summary'];chosen=[]
  for g in sorted({r['split_group'] for r in rows}):
   ids=[i for i,r in enumerate(rows) if r['split_group']==g];chosen.extend([ids[0],next(i for i in ids if rows[i]['near_end']),next(i for i in ids if rows[i]['label']==1)])
  with torch.no_grad():
   for i in chosen:
    x=torch.tensor([rows[i]['view']]);model(x,torch.tensor([len(rows[i]['view'])]));prediction=int(model.last_end.argmax(-1)[0]);probability=float(model.last_end.softmax(-1)[0,1]);assert prediction==pred[i] and abs(probability-prob[i])<1e-6;replays.append(dict(seed=arm['seed'],variant=arm['variant'],record_index=i,decision_exact=True,probability_delta=probability-prob[i]))
  assert sha(path)==spec['weight_sha256']
 out=dict(all_checks_passed=True,natural_rows_reconstructed=len(rows),actual_end_rows=sum(r['label'] for r in rows),near_end_continue_rows=sum(r['near_end'] for r in rows),score_returns_study29_quarantined=True,added_full_sources_recompiled=recompiled,observer_midi_pairs=midi_pairs,cold_single_prefix_replays=replays,cold_replay_count=len(replays),all_four_weight_hashes_unchanged=True,optimizer_updates=0,installed=False);(ROOT/'training/reports/terminal-contexts-v116-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',len(rows),'MIDI pairs',midi_pairs,'cold decisions',len(replays))
if __name__=='__main__':main()
