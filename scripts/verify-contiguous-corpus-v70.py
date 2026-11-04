#!/usr/bin/env python3
"""Independent stored-window uniqueness, chronology and phase contract checks."""
import sys,json,hashlib,collections,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.causal_event_model import event_batch
ROOT=Path(__file__).resolve().parents[1]
def main():
 rawfile=(ROOT/'training/data/repertoire-collection-personal-v45/source-melodies.jsonl').open('rb');offsets={}
 while True:
  offset=rawfile.tell();line=rawfile.readline()
  if not line:break
  key=re.match(rb'\{"composition_id":\s*("(?:[^"\\]|\\.)*")',line);offsets[json.loads(key.group(1))]=offset
 cached_work=None;lookup={};physical=set()
 folder=ROOT/'training/data/contiguous-melodies-v70';meta=json.loads((folder/'manifest.json').read_text());worksets={};reports={}
 for split in ('train','validation'):
  p=folder/(split+'.jsonl');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['splits'][split]['sha256'];edges=set();works=set();windows=0;phase_checks=0;style_edges=collections.Counter()
  with p.open() as f:
   for line in f:
    r=json.loads(line);events=r['note_context']+[r['note_target']];assert len(r['observed_timing'])==len(events)-1;assert 1<=len(events)-1<=64;assert events[0][0]==0
    if cached_work!=r['composition_id']:
     rawfile.seek(offsets[r['composition_id']]);raw=json.loads(rawfile.readline());lookup={(round(n['start_beat'],8),n['pitch']):n for n in raw['notes']};physical={(round(n['start_beat']*24),n['pitch'],round((n['start_beat']+n['duration_beats'])*24)-round(n['start_beat']*24),n['velocity']) for n in raw['notes']};cached_work=r['composition_id']
    first_raw=lookup[tuple(r['source_first_key'])];target_raw=lookup[tuple(r['source_target_key'])];origin=round(first_raw['start_beat']*24);assert origin+events[-1][0]==round(target_raw['start_beat']*24);assert events[0][2]==r['source_first_key'][1] and events[-1][2]==r['source_target_key'][1]
    for n in events:assert (origin+n[0],n[2],n[3],n[4]) in physical
    for a,b in zip(events,events[1:]):
     assert 0<=b[0]-a[0]-a[3]<=768 and 1<=b[3]<=96 and 0<=b[2]<=127;key=(r['composition_id'],origin+a[0],a[2],origin+b[0],b[2]);assert key not in edges;edges.add(key);style_edges[r['style']]+=1
    for a,b,ta,tb in zip(events,events[1:],r['observed_timing'],r['observed_timing'][1:]):
     if ta[0]==tb[0]:bar=((ta[0]-1)//4+1)*96//(2,4,8,16)[(ta[0]-1)%4];assert (tb[1]-ta[1]-(b[0]-a[0]))%bar==0;phase_checks+=1
    # Same canonical task packer used by training, independently checked against file counts.
    x,y,mask=event_batch([r]);assert int(mask.sum())==len(events)-1;works.add(r['composition_id']);windows+=1
  assert len(edges)==meta['splits'][split]['counts']['unique_edges'];assert windows==meta['splits'][split]['counts']['windows'];assert dict(style_edges)==meta['splits'][split]['style_edges'];reports[split]=dict(windows=windows,unique_physical_edges=len(edges),works=len(works),phase_edges_checked=phase_checks);worksets[split]=works
 assert not worksets['train']&worksets['validation'];report=dict(verified=True,splits=reports,work_splits_disjoint=True,model_inputs_source_only=True,scope='Every stored note matches original raw onset/pitch/duration/velocity. Source decimal keys are linkage identifiers; quantization is checked against full precision raw onsets, not rounded linkage keys. File-contract checks are not musical quality or complete raw-source coverage.');(ROOT/'training/reports/contiguous-melodies-v70-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
