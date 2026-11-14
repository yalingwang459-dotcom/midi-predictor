#!/usr/bin/env python3
"""Freeze prospective work allocation and re-observe historical whole source lines."""
import gzip,hashlib,importlib.util,json,re,sys,tarfile
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.staff_notation_observer import staff_observer_source,read_staff_export
from training.causal_attack_examples import next_attack_examples
from training.causal_tie_attacks import causal_tie_attacks
from training.visible_current_note import visible_history,visible_vector
from training.score_reference import read_monophonic_midi
from training.tied_notation import resolve_ties

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 specs=[dict(batch='barline-execution-v120',slug='quantz-allegro',line='quantz-allegro:staffFlute',split='train_candidate',full='executed'),dict(batch='vocal-expansion-v120',slug='grieg-op5-no3',line='grieg-op5-no3:sopNotes',split='development',full='unfolded'),dict(batch='vocal-expansion-v120-additional',slug='foster-slumber',line='foster-slumber:MEL',split='train_candidate',full='unfolded')]
 protocol=dict(version=186,train_groups=['BeethovenL:Romances:Op40+Op50','BachJS:BWV1013:all-editions','QuantzJJ:GieddesI17:mu6310.0860','FosterSC:SlumberMyDarling:all-arrangements'],development_groups=['GriegE:Op5:collection'],sources=specs,protected='Existing v112 evaluation and all Boismortier Op40 unchanged; no training admission.',history='All additional sources historically used as TRAIN in earlier research. Current v173-v185 fresh Op50/Bach lineage has not optimized Grieg/Quantz/Foster. Prospective development split, not historically untouched or final blind test.',rules='Freeze before loading new source model outputs. Entire groups/editions stay together, no dev labels for class construction or optimization; unknown timing labels explicitly masked in evaluation. Accompanied lines retain source role; not certified unaccompanied melodies. No source retrieval at prediction.',optimizer_updates=0,installed=False)
 pp=ROOT/'training/reports/cross-composer-v186-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 sp=importlib.util.spec_from_file_location('compiler112',ROOT/'scripts/prepare-fresh-evaluation-v112.py');h=importlib.util.module_from_spec(sp);sp.loader.exec_module(h)
 run=ROOT/'training/runs/cross-composer-v186';run.mkdir(parents=True,exist_ok=True);out=ROOT/'training/research-archives/cross-composer-v186';out.mkdir(exist_ok=True)
 reports=[];data=[]
 for spec in specs:
  batch,slug=spec['batch'],spec['slug'];base=ROOT/'training/source-candidates'/batch
  old=json.loads((base/'notation-lines.json').read_text())['lines'][spec['line']]
  group=old['split_group'];assert group in protocol['development_groups' if spec['split']=='development' else 'train_groups']
  source_archive=ROOT/'training/research-archives'/batch/'compiler-evidence.tar.gz';folder=run/slug;folder.mkdir(exist_ok=True)
  streams_by_mode={};hashes={}
  with tarfile.open(source_archive) as tar:
   for mode in ('primary',spec['full']):
    text=tar.extractfile(f'{batch}/{slug}/{mode}-baseline.ly').read().decode();baseline=folder/(mode+'-baseline');observed=folder/(mode+'-observed');tsv=folder/(mode+'.tsv')
    h.compile_source(text,baseline.with_suffix('.ly'),baseline,folder)
    end=re.search(r'\\version\s+"[^"]+"',text).end();instrumented=text[:end]+'\n'+staff_observer_source(tsv.resolve())+text[end:]
    h.compile_source(instrumented,observed.with_suffix('.ly'),observed,folder)
    before=sorted(folder.glob(mode+'-baseline*.midi'));after=sorted(folder.glob(mode+'-observed*.midi'))
    assert before and len(before)==len(after) and all(h.equal_midi(a,b) for a,b in zip(before,after))
    streams_by_mode[mode]=read_staff_export(tsv)[0];hashes[mode]=dict(tsv_sha256=sha(tsv),midi_pairs=len(before))
  lines=[e for e in streams_by_mode['primary'].values() if any(x['kind']=='note' for x in e)];assert len(lines)==1;events=lines[0]
  matches=[k for k,e in streams_by_mode[spec['full']].items() if h.music_signature(e)==h.music_signature(events)];assert len(matches)==1
  resolved,chains=resolve_ties(events);history=visible_history(events);midi=read_monophonic_midi(folder/'primary-baseline.midi');assert [e['pitch'] for e in history]==[n['pitch'] for n in midi['notes']]
  examples=next_attack_examples(events,old['work']);trace=causal_tie_attacks(events)['trace'];key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']))
  for i,row in enumerate(examples['rows']):
   moment=key(trace[row['source_current_index']]);prefix=visible_history([e for e in events if key(e)<=moment]);assert prefix[-1]['pitch']==history[i]['pitch'];assert visible_vector(prefix[-1])==visible_vector(history[i])
  prior=old.get('original_unfolded_events',old.get('original_executed_events'));assert events==prior
  result=dict(line=spec['line'],work=old['work'],group=group,domain=old['domain'],split=spec['split'],rows=len(examples['rows']),attacks=len(history),ties=len(chains),prefix_checks=len(examples['rows']),old_events_identical=True,full_score_match_unique=True,native_pitch_order_identical=True,source_archive_sha256=sha(source_archive),compiler=hashes)
  reports.append(result);data.append(dict(line=spec['line'],work=old['work'],group=group,split=spec['split'],domain=old['domain'],**examples));print(result,flush=True)
 blob=gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0);(out/'candidates.json.gz').write_bytes(blob)
 with tarfile.open(out/'compiler-evidence.tar.gz','w:gz') as tar:
  for path in sorted(run.rglob('*')):
   if path.is_file():tar.add(path,arcname=str(path.relative_to(run)))
 write(ROOT/'training/reports/cross-composer-v186.json',dict(complete=True,protocol_sha256=sha(pp),candidate_sha256=sha(out/'candidates.json.gz'),results=reports,optimizer_updates=0,models_loaded=False,training_admitted=False,installed=False))
if __name__=='__main__':main()
