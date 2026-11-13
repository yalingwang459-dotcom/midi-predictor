#!/usr/bin/env python3
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.source_context_candidate import candidate_contexts

def main():
 spec=importlib.util.spec_from_file_location('contexthelper',ROOT/'scripts/prepare-fresh-evaluation-v112.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);parent_path=ROOT/'training/reports/source-execution-v152-verification.json';assert json.loads(parent_path.read_text())['performed_note_order_verified'];items=[];counts=Counter();resets=Counter();statuses=Counter()
 for i in range(1,9):
  streams,ids,_=h.export(ROOT/f'training/research-archives/source-execution-v152/full-movement{i}.tsv')
  for stream,events in streams.items():
   if not any(e['kind']=='note' for e in events):continue
   result=candidate_contexts(events);items.append(dict(movement=i,source_stream=stream,source_voice_id=ids[stream],candidate=result))
   for r in result['contexts']:
    counts['source_groups']+=1;counts['input_candidates']+=r['input'] is not None;counts['target_candidates']+=r['target'] is not None;statuses[r['source_link_status']]+=1
    if r['context_reset']:resets[r['context_reset']]+=1
 folder=ROOT/'training/research-archives/source-contexts-v153';folder.mkdir(exist_ok=True);path=folder/'candidates.json.gz';path.write_bytes(gzip.compress(json.dumps(items,separators=(',',':')).encode(),mtime=0));out=dict(date='2026-11-13',parent_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),archive=str(path.relative_to(ROOT)),archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),counts=dict(counts),source_contexts=len(items),source_link_statuses=dict(statuses),context_resets=dict(resets),training_ready=False,models_queried=0,optimizer_updates=0,installed=False,scope='Native nine-feature candidate inputs; no vocabulary admission/weights/role inference or invented END targets.')
 (ROOT/'training/reports/source-contexts-v153.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
