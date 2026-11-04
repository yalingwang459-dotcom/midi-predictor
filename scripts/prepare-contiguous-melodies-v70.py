#!/usr/bin/env python3
"""Disjoint source-edge windows from uniquely validated melody paths, no test."""
import sys,json,re,itertools,hashlib,collections,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.interval_note_model import unpack
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 parent=ROOT/'training/data/repertoire-cleared-personal-v45';meta=json.loads((parent/'manifest.json').read_text());src=ROOT/'training/data/repertoire-collection-personal-v45/source-melodies.jsonl';source=src.open('rb');offsets={}
 while True:
  offset=source.tell();line=source.readline()
  if not line:break
  match=re.match(rb'\{"composition_id":\s*("(?:[^"\\]|\\.)*")',line);offsets[json.loads(match.group(1))]=offset
 out=ROOT/'training/data/contiguous-melodies-v70';out.mkdir(exist_ok=False);reports={};split_ids={}
 for split in ('train','validation'):
  path=parent/(split+'.jsonl');assert sha(path)==meta['files'][split+'.jsonl'];counts=collections.Counter();style_edges=collections.Counter();style_windows=collections.Counter();works=set();edges_seen=set();phase_deltas=collections.Counter()
  def records():
   with path.open() as f:
    for line in f:yield json.loads(line)
  with (out/(split+'.jsonl')).open('w') as dest:
   for work,rr in itertools.groupby(records(),key=lambda r:r['composition_id']):
    rows=list(rr);first=rows[0];source.seek(offsets[work]);raw=json.loads(source.readline());lookups=collections.defaultdict(list)
    for n in raw['notes']:lookups[(round(n['start_beat'],8),n['pitch'])].append(n)
    lookup={k:v[0] for k,v in lookups.items() if len(v)==1};succ=collections.defaultdict(set);pred=collections.defaultdict(set);phases={}
    for row in rows:
     ns,target=unpack(row);keys=[(round(a,8),n[2]) for a,n in zip(row['source_context_onsets'],ns)];end=(round(row['source_target_start'],8),target[2])
     for k,phase in zip(keys,row['observed_timing']):
      if k not in phases:phases[k]=phase
      elif phases[k]!=phase:phases[k]=None
     for a,b in zip(keys,keys[1:]+[end]):succ[a].add(b);pred[b].add(a)
    nodes=set(succ)|set(pred);visited=set()
    def emit(events,timing,source_keys):
     if len(events)<2:return
     counts['segments']+=1
     for start in range(0,len(events)-1,64):
      end=min(start+64,len(events)-1);ns=events[start:end];target=events[end];shift=ns[0][0];ns=[(n[0]-shift,*n[1:]) for n in ns];target=(target[0]-shift,*target[1:]);length=end-start
      for a,b in zip(source_keys[start:end],source_keys[start+1:end+1]):
       edge=(work,a,b)
       if edge in edges_seen:raise ValueError('Duplicate source edge in nonoverlap windows')
       edges_seen.add(edge)
      row=dict(composition_id=work,style=first['style'],domain=first['domain'],song_id=first['song_id'],note_context=ns,note_target=target,observed_timing=timing[start:end],context_notes=length,source_first_key=source_keys[start],source_target_key=source_keys[end],task='CAUSAL_ALL_TRANSITIONS',source_role=raw.get('role'))
      dest.write(json.dumps(row,separators=(',',':'))+'\n');counts['windows']+=1;counts['unique_edges']+=length;style_edges[first['style']]+=length;style_windows[first['style']]+=1;works.add(work)
    for beginning in sorted(nodes):
     if beginning in visited:continue
     if len(pred[beginning])==1:
      prior=next(iter(pred[beginning]))
      if len(succ[prior])==1:continue
     node=beginning;chain=[]
     while node not in visited and node in lookup:
      visited.add(node);chain.append(node)
      if len(succ[node])!=1:break
      nxt=next(iter(succ[node]))
      if len(pred[nxt])!=1 or nxt[0]<=node[0]:break
      node=nxt
     events=[];timing=[];keys=[]
     for key in chain:
      n=lookup[key];a=round(n['start_beat']*24);b=round((n['start_beat']+n['duration_beats'])*24);event=(a,0,n['pitch'],b-a,n['velocity']);phase=phases.get(key);valid=1<=b-a<=96 and phase is not None
      if not valid or (events and not 0<=a-events[-1][0]-events[-1][3]<=768):emit(events,timing,keys);events=[];timing=[];keys=[];counts['invalid_or_boundary_events']+=1
      if valid:
       if events and phase[0]==timing[-1][0]:
        meter=phase[0];bar=((meter-1)//4+1)*96//(2,4,8,16)[(meter-1)%4];error=(phase[1]-timing[-1][1]-(a-events[-1][0]))%bar;phase_deltas[str(error if error<=bar//2 else error-bar)]+=1
        if error:
         emit(events,timing,keys);events=[];timing=[];keys=[];counts['observed_phase_discontinuity_boundaries']+=1
       events.append(event);timing.append(phase);keys.append(key)
     emit(events,timing,keys)
  assert counts['unique_edges']==len(edges_seen);split_ids[split]=works;reports[split]=dict(counts=counts,works=len(works),style_edges=style_edges,style_windows=style_windows,phase_step_errors_before_boundary_split=phase_deltas,sha256=sha(out/(split+'.jsonl')));print(json.dumps(dict(split=split,**reports[split])),flush=True)
 assert not split_ids['train']&split_ids['validation'];report=dict(dataset='contiguous-melodies-v70',parent_manifest_sha256=sha(parent/'manifest.json'),splits=reports,source_edges_unique_within_split=True,train_validation_works_disjoint=True,sealed_test_used=False,optimizer_updates=0,scope='Only uniquely linked validated source edges. Disjoint64edge windows, no duplicated supervised edges within one corpus pass. Windows may share the boundary note. Source timing globally quantized at24ticks/quarter; phase annotations retained; same-meter discontinuities split rather than relabeled. No annotated phrase boundary or musicality claim. Personal research.');(out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');(ROOT/'training/reports/contiguous-melodies-v70-data.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
