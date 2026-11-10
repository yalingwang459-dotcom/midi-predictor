#!/usr/bin/env python3
"""TRAIN-candidate only repeated-input/source-successor audit; reserved music not inspected."""
import gzip,hashlib,json,sys
from pathlib import Path
from fractions import Fraction
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.grace_notation import encode_written_events
from training.observed_meter import timing_trace
from training.adjacent_written_attack import adjacent_features
from training.observed_input_aliases import alias_summary

def main():
 file=ROOT/'training/research-archives/complete-lines-v119/train-candidate-records.jsonl.gz';raw=gzip.decompress(file.read_bytes());rows=[json.loads(s) for s in raw.splitlines()];lines=json.loads((ROOT/'training/source-candidates/complete-lines-v119/notation-lines.json').read_text())['lines'];cache={};views=[];history=[]
 for key,item in lines.items():
  if item['source_split']!='train_candidate':continue
  tokens,trace=encode_written_events(item['resolved_events'],include_silence=True);tv,_,_=timing_trace(tokens,trace);counts=[];n=0
  for t in tokens:n+=t['pitch'] is not None;counts.append(n)
  cache[key]=tokens,trace,tv,counts
 for row in rows:
  ts,tr,tv,counts=cache[row['source_line']];at=row['source_previous_event_index'];s=max(0,at-63);assert ts[s:at+1]==row['observed'];views.append([a+b+[0. if t['pitch'] is None else t['pitch']/127.] for a,b,t in zip(adjacent_features(row['observed']),tv[s:at+1],row['observed'])]);history.append(dict(line=row['source_line'],source_previous_event_index=at,observed_attack_count=counts[at],observed_onset_quarters=tr[at]['onset_quarters'],next_target=row['target']))
 report=alias_summary(rows,views)
 for witness in report['witnesses']:witness['source_instances']=[history[i] for i in witness['record_indices']]
 out=dict(source_record_sha256=hashlib.sha256(raw).hexdigest(),scope='TRAINcandidate only. Identical current9feature float32inputs/length under same work/line. Full observed attack count/onset are audit metadata, not model inputs. No reserved target analysis, learned weights, optimizer or generation.',summary=report,optimizer_updates=0,models_loaded=False,installed=False,limitations='Different genuine source successors for a repeated context are not bad music or corrupt labels. Agreement bound is about reproducing this source trace from this finite input, not musical quality or all valid continuations. Small alias count does not prove the cause of widespread looping; no repeat-count or progress feature is added.');(ROOT/'training/reports/complete-lines-v119-input-aliases.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in report.items() if k!='witnesses'})
if __name__=='__main__':main()
