#!/usr/bin/env python3
"""Mine complete observed source runs; no generated prefix/expert future pairing."""
import hashlib,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.native_note_records import unpack_record
ROOT=Path(__file__).resolve().parent.parent

def main():
 src=ROOT/'training/data/native-history-personal-v51';manifest=json.loads((src/'manifest.json').read_text());out=ROOT/'training/data/run-plans-personal-v53';out.mkdir(exist_ok=False);report={};vocab=set()
 for split in ('train','validation'):
  counts=Counter();lengths=Counter();seen=set();h=hashlib.sha256()
  with (src/(split+'.jsonl')).open('rb') as f,(out/(split+'.jsonl')).open('w') as dest:
   for line in f:
    h.update(line);r=json.loads(line);notes,target=unpack_record(r)
    if target[2]==notes[-1][2]:counts['target_still_inside_run']+=1;continue
    start=len(notes)-1
    while start>0 and notes[start-1][2]==notes[-1][2]:start-=1
    if start==0:counts['unknown_left_boundary']+=1;continue
    key=(r['composition_id'],r['source_target_start'])
    if key in seen:continue
    seen.add(key);total=len(notes)-start;pitch=notes[-1][2];delta=target[2]-pitch;jump=delta+127 if delta<0 else delta+126
    def rhythm(previous,n):return [max(0,n[0]-previous[0]-previous[3]),n[3],min(15,n[4]//8)]
    record=dict(note_context=notes[:start+1],observed_timing=r['observed_timing'][:start+1],context_notes=start+1,run_length=total,jump=jump,exit=rhythm(notes[-1],target),repeat=rhythm(notes[start],notes[start+1]) if total>1 else None,immediate_target=notes[start+1] if total>1 else target,composition_id=r['composition_id'],song_id=r['song_id'],style=r['style'],domain=r['domain'],source_target_start=r['source_target_start'])
    dest.write(json.dumps(record,separators=(',',':'))+'\n');counts['episodes']+=1;lengths[total]+=1
    if split=='train':vocab.add(total)
  assert h.hexdigest()==manifest['splits'][split]['sha256'];report[split]=dict(counts=dict(counts),length_counts=dict(lengths),sha256=hashlib.sha256((out/(split+'.jsonl')).read_bytes()).hexdigest());print(json.dumps(dict(split=split,**report[split])),flush=True)
 result=dict(dataset='run-plans-personal-v53',splits=report,length_vocabulary=sorted(vocab),scope='Complete source same-pitch runs with observed different predecessor AND exit. Source labels only; left-censored/all-constant prefixes excluded, not assigned invented run ends. Vocabulary is empirical, not a manual repetition cap; unseen longer runs outside these stored64note windows remain a limitation. New TESTuntouched; personal research.',optimizer_updates=0)
 (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');(ROOT/'training/reports/run-plan-v53-data.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
