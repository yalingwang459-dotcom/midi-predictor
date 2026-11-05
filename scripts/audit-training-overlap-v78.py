#!/usr/bin/env python3
"""Offline training-source overlap, covering shifted long phrases without output edits."""
import sys,json,gzip,hashlib,statistics,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.source_overlap import SuffixIndex,melody_tokens,join_source_windows,audit_match
ROOT=Path(__file__).resolve().parents[1]
def main():
 start=time.time();folder=ROOT/'training/research-archives/contiguous-v70';integrity=json.loads((folder/'archive-integrity.json').read_text());path=folder/'train.jsonl.gz';assert hashlib.sha256(path.read_bytes()).hexdigest()==integrity[path.name]['sha256'];raw=gzip.decompress(path.read_bytes());assert hashlib.sha256(raw).hexdigest()==integrity[path.name]['uncompressed_sha256'];rows=[json.loads(line) for line in raw.splitlines()];documents=join_source_windows(rows);manifest=json.loads((folder/'manifest.json').read_text());edges=sum(len(d['notes'])-1 for d in documents);assert edges==manifest['splits']['train']['counts']['unique_edges'];assert len(documents)==manifest['splits']['train']['counts']['segments'];indices={mode:SuffixIndex() for mode in ('exact','interval')}
 for mode,index in indices.items():
  for i,d in enumerate(documents):index.add_document(i,melody_tokens(d['notes'],mode))
 print(json.dumps(dict(indexed_documents=len(documents),unique_training_edges=edges,seconds=time.time()-start)),flush=True)
 # A fixed known32note copied/transposed positive control must be recognized.
 control_doc=next(d for d in documents if len(d['notes'])>=40 and max(n[2] for n in d['notes'][5:37])<=122);source=control_doc['notes'][5:37];origin=source[0][0];copy=[(n[0]-origin,n[1],n[2]+5,n[3],n[4]) for n in source];control={mode:audit_match(index,documents,copy,mode) for mode,index in indices.items()};assert control['exact']['matched_notes']==32
 jitter=[tuple(n) for n in copy];n=jitter[16];jitter[16]=(n[0],n[1],n[2],n[3]+1,n[4]);jitter=[n if i<=16 else (n[0]+1,*n[1:]) for i,n in enumerate(jitter)];near={mode:audit_match(index,documents,jitter,mode) for mode,index in indices.items()};assert near['interval']['matched_notes']==32 and near['exact']['matched_notes']<32
 queries=[]
 sampled=json.loads((ROOT/'training/reports/stable-proposal-v73-verification.json').read_text())
 for run in sampled['results']:
  for c in run['cases']:queries.append(dict(kind='direct_distribution_v73',id=c['id'],seed=run['seed'],events=c['events']))
 baseline=json.loads((ROOT/'training/reports/long-path-v64-pilot.json').read_text());retrieved=next(r for r in baseline['results'] if r['train_horizon']==32 and r['horizon']==32)
 for c in retrieved['cases']:queries.append(dict(kind='historical_source_retrieval_v64',id=c['id'],events=c['events']))
 reference=json.loads((ROOT/'training/reference-scores/solo-flute/bwv1013-sarabande-midi-events.json').read_text());tpq=reference['ticks_per_quarter'];ref=[(n['onset_tick']*24//tpq,0,n['pitch'],n['duration_tick']*24//tpq,n['velocity']) for n in reference['notes'][:103]];assert all(n['onset_tick']*24%tpq==0 and n['duration_tick']*24%tpq==0 for n in reference['notes'][:103]);queries.append(dict(kind='reserved_BWV1013_reference',id='BWV1013:Sarabande:first_section',events=ref))
 cases=[]
 for q in queries:
  matches={mode:audit_match(index,documents,q['events'],mode) for mode,index in indices.items()};cases.append({k:v for k,v in q.items() if k!='events'}|dict(matches=matches))
 summary={}
 for kind in sorted({c['kind'] for c in cases}):
  values=[c for c in cases if c['kind']==kind];summary[kind]=dict(queries=len(values),longest_shared_notes={mode:dict(median=statistics.median(c['matches'][mode]['matched_notes'] for c in values),maximum=max(c['matches'][mode]['matched_notes'] for c in values)) for mode in indices})
 report=dict(source_corpus='contiguous-v70 train ONLY',source_sha256=integrity[path.name]['uncompressed_sha256'],documents=len(documents),unique_edges=edges,controls=dict(known_transposed_32note_copy=control,same_copy_with_1tick_rhythm_perturbation=near),summary=summary,cases=cases,optimizer_updates=0,outputs_changed=False,used_as_generation_filter=False,music_quality_verified=False,installed=False,limitations=['Only latest verified source corpus indexed; earlier warm-start lineage and all worldwide music are not exhaustively covered.','Exact interval/rhythm or interval-only contiguous matching; nonuniform pitch changes, time dilation and semantic resemblance are not exhaustively detected.','One source witness per longest match; short common scales/arpeggios/repeated notes are not automatically copying or a legal judgment.','Low overlap is not music quality, originality certification, or proof of learning composition.','Only generated future notes are queried; user-provided prefixes excluded.','Offline diagnostic index is not a runtime melody database or candidate-generation mechanism.']);(ROOT/'training/reports/training-overlap-v78-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
