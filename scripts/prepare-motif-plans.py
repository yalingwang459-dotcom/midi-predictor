#!/usr/bin/env python3
"""Full validated source paths -> finite motif-span/exit supervision, not guards."""
import hashlib,itertools,json,re,sys
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.interval_note_model import unpack
from training.motif_plan import primitive,seed_length
ROOT=Path(__file__).resolve().parent.parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 parent=ROOT/'training/data/repertoire-cleared-personal-v45';meta=json.loads((parent/'manifest.json').read_text());source_path=ROOT/'training/data/repertoire-collection-personal-v45/source-melodies.jsonl';source=source_path.open('rb');offsets={}
 while True:
  pos=source.tell();line=source.readline()
  if not line:break
  match=re.match(rb'\{"composition_id":\s*("(?:[^"\\]|\\.)*")',line);offsets[json.loads(match.group(1))]=pos
 out=ROOT/'training/data/motif-plans-personal-v54';out.mkdir(exist_ok=False);reports={};vocab={p:set() for p in range(1,5)}
 for split in ('train','validation'):
  assert sha(parent/(split+'.jsonl'))==meta['files'][split+'.jsonl'];counts=Counter();lengths=defaultdict(Counter)
  def rows():
   with (parent/(split+'.jsonl')).open() as f:
    for line in f:yield json.loads(line)
  with (out/(split+'.jsonl')).open('w') as dest:
   for group,rr in itertools.groupby(rows(),key=lambda r:r['composition_id']):
    records=list(rr);first=records[0];source.seek(offsets[group]);raw=json.loads(source.readline());lookup={(round(n['start_beat'],8),n['pitch']):n for n in raw['notes']};succ=defaultdict(set);pred=defaultdict(set);phases={}
    for r in records:
     ns,t=unpack(r);keys=[(round(a,8),n[2]) for a,n in zip(r['source_context_onsets'],ns)];target=(round(r['source_target_start'],8),t[2])
     for k,phase in zip(keys,r['observed_timing']):
      if k not in phases:phases[k]=phase
      elif phases[k]!=phase:phases[k]=None
     for a,b in zip(keys,keys[1:]+[target]):succ[a].add(b);pred[b].add(a)
    nodes=set(succ)|set(pred);visited=set()
    for beginning in sorted(nodes):
     if beginning in visited:continue
     if len(pred[beginning])==1:
      earlier=next(iter(pred[beginning]))
      if len(succ[earlier])==1:continue
     chain=[];node=beginning
     while node not in visited and node in lookup:
      visited.add(node);chain.append(node)
      if len(succ[node])!=1:break
      nxt=next(iter(succ[node]))
      if len(pred[nxt])!=1 or nxt[0]<=node[0]:break
      node=nxt
     segment=[];timing=[]
     def emit(events,beats):
      if len(events)<3:return
      pitches=[n[2] for n in events];span={p:0 for p in range(1,5)}
      for j in range(1,len(events)):
       for p in range(1,5):
        span[p]=min(j,p) if j<=p or pitches[j-1]!=pitches[j-1-p] else span[p]+1
        total=span[p];start=j-total;seed=seed_length(p)
        if total<seed or start==0 or len(pitches[start:start+p])!=p or not primitive(pitches[start:start+p]):continue
        reference=pitches[start+total%p]
        if pitches[j]==reference:continue
        end=start+seed;prefix_start=max(0,end-64)
        if any(b is None for b in beats[prefix_start:end]):continue
        context=events[prefix_start:end];phase=beats[prefix_start:end];delta=pitches[j]-reference;jump=delta+127 if delta<0 else delta+126
        def rhythm(a,b):return [max(0,b[0]-a[0]-a[3]),b[3],min(15,b[4]//8)]
        record=dict(note_context=context,observed_timing=phase,context_notes=len(context),period=p,total_length=total,jump=jump,exit=rhythm(events[j-1],events[j]),inside=rhythm(events[end-1],events[end]) if end<j else None,immediate_target=events[end] if end<j else events[j],composition_id=group,song_id=first['song_id'],style=first['style'],domain=first['domain'],source_episode_start_tick=events[start][0],source_episode_end_tick=events[j][0])
        dest.write(json.dumps(record,separators=(',',':'))+'\n');counts[p]+=1;lengths[p][total]+=1
        if split=='train':vocab[p].add(total)
     for key in chain:
      n=lookup[key];a=round(n['start_beat']*24);b=round((n['start_beat']+n['duration_beats'])*24);event=(a,0,n['pitch'],b-a,n['velocity']);valid=1<=b-a<=96 and phases.get(key) is not None
      if not valid or (segment and (a<segment[-1][0]+segment[-1][3] or a-segment[-1][0]-segment[-1][3]>49)):
       emit(segment,timing);segment=[];timing=[]
      if valid:segment.append(event);timing.append(phases[key])
     emit(segment,timing)
  reports[split]=dict(episodes_by_period=dict(counts),length_counts={p:dict(v) for p,v in lengths.items()},sha256=sha(out/(split+'.jsonl')));print(json.dumps(dict(split=split,**reports[split])),flush=True)
 result=dict(dataset='motif-plans-personal-v54',splits=reports,length_vocabulary={p:sorted(v) for p,v in vocab.items()},scope='Source-only complete left/right-bounded pitch-periodic episodes, periods1..4, all interior targets from uniquely validated source paths. No generated-prefix labels, source note retuning, invented phrase-goodness, hand-chosen repetition limit or TESTaccess. Some source material outside validated paths remains unobserved. Personal research.',optimizer_updates=0)
 (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');(ROOT/'training/reports/motif-plan-v54-data.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
