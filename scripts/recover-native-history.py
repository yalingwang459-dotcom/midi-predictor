#!/usr/bin/env python3
"""Recover validated past history without the legacy26-quarter POS clipping."""
import hashlib,itertools,json,re,sys
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.interval_note_model import unpack
from training.native_note_records import recover_history,batch
ROOT=Path(__file__).resolve().parent.parent

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  while b:=f.read(1024*1024):h.update(b)
 return h.hexdigest()

def main():
 parent=ROOT/'training/data/repertoire-cleared-personal-v45';meta=json.loads((parent/'manifest.json').read_text());out=ROOT/'training/data/native-history-personal-v51';out.mkdir(exist_ok=False);source_path=ROOT/'training/data/repertoire-collection-personal-v45/source-melodies.jsonl';source_offsets={}
 # Index source group IDs without decoding sealed-test note arrays.
 with source_path.open('rb') as f:
  while True:
   offset=f.tell();line=f.readline()
   if not line:break
   match=re.match(rb'\{"composition_id":\s*("(?:[^"\\]|\\.)*")',line);assert match
   source_offsets[json.loads(match.group(1))]=offset
 source=source_path.open('rb');reports={}
 for split in ('train','validation'):
  assert digest(parent/(split+'.jsonl'))==meta['files'][split+'.jsonl'];counter=Counter();before_groups=defaultdict(set);after_groups=defaultdict(set)
  def stream():
   with (parent/(split+'.jsonl')).open() as f:
    for line in f:yield json.loads(line)
  with (out/(split+'.jsonl')).open('w') as dest:
   for group,records in itertools.groupby(stream(),key=lambda r:r['composition_id']):
    rows=list(records);source.seek(source_offsets[group]);material=json.loads(source.readline());lookup={(round(n['start_beat'],8),n['pitch']):n for n in material['notes']};predecessors=defaultdict(set);timing={}
    for row in rows:
     notes,_=unpack(row);keys=[(round(t,8),n[2]) for t,n in zip(row['source_context_onsets'],notes)]
     for k,phase in zip(keys,row['observed_timing']):
      phase=list(phase)
      if k not in timing:timing[k]=phase
      elif timing[k]!=phase:timing[k]=None
     for a,b in zip(keys,keys[1:]):predecessors[b].add(a)
    for row in rows:
     native=recover_history(row,lookup,predecessors,timing);old_notes,old_target=unpack(row);x,y=batch([native]);expected=[old_target[2]-old_notes[-1][2]+127,max(0,old_target[0]-old_notes[-1][0]-old_notes[-1][3]),old_target[3],min(15,old_target[4]//8)];assert y[0].tolist()==expected
     assert native['observed_timing'][-len(old_notes):]==row['observed_timing'];assert native['note_target'][0]>native['note_context'][-1][0]
     counter['rows']+=1;counter['extended_rows']+=native['context_notes']>row['context_notes'];counter['original_context_notes']+=row['context_notes'];counter['new_context_notes']+=native['context_notes'];counter['at64']+=native['context_notes']==64
     for n in (16,24,32,48,64):
      if row['context_notes']>=n:before_groups[n].add(group)
      if native['context_notes']>=n:after_groups[n].add(group)
     dest.write(json.dumps(native,separators=(',',':'))+'\n')
  reports[split]=dict(counts=dict(counter),works_before={n:len(v) for n,v in before_groups.items()},works_after={n:len(v) for n,v in after_groups.items()},sha256=digest(out/(split+'.jsonl')));print(json.dumps(dict(split=split,**reports[split])),flush=True)
 assert digest(parent/'test.jsonl')==meta['files']['test.jsonl'];source.close()
 report=dict(dataset='native-history-personal-v51',parent_manifest_sha256=digest(parent/'manifest.json'),splits=reports,encoding='Direct note arrays plus observed timing, same event features and <=64model positions; no absolute POS token limit.',validation='Every supervised label identical to parent; original observed timing suffix identical; unique validated past edges only, no ambiguous phase/edge traversal, no event retuning, new overlap/gap checks, no crossing unknown source boundaries.',new_test_sealed=True,optimizer_updates=0,installed_in_desktop=False,scope='Data representation repair, not evidence of loop/music improvement. Existing capped target roster unchanged; cannot reconstruct unobserved valid source links or rest-reset boundaries. Real note source durations quantized relative to original parent origin, original suffix ticks preserved. No complete phrase annotation or new product feature.')
 (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');(ROOT/'training/reports/native-history-v51-data-audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
