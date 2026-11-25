"""Actual five-head label masks and remaining raw-source finite overlap audit."""
import json,gzip,sys,hashlib
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import prepare_line
from training.midi_observation import midi_note_history

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(notes):return tuple((b['pitch']-a['pitch'],str(Q(str(a['duration_beats']))),str(Q(str(b['start_beat']))-Q(str(a['start_beat'])))) for a,b in zip(notes,notes[1:]))
def raw_spans(events):
 # Avoid selecting the first/top chord member. All overlapping attacks excluded.
 attacks=sorted([(i,Q(e['onset_quarters']),Q(e['duration_quarters'])) for i,e in enumerate(events) if e.get('kind')=='note'],key=lambda x:x[1]);bad=set()
 for pos,(i,sa,da) in enumerate(attacks):
  for j,sb,db in attacks[pos+1:]:
   if sb>sa and sb>=sa+da:break
   if sa==sb or sa<sb+db and sb<sa+da:bad.update((i,j))
 spans=[];run=[]
 def flush():
  nonlocal run
  if len(run)>=16:spans.append(run)
  run=[]
 for i,e in enumerate(events):
  kind=e.get('kind')
  if kind in ('slur','articulation','bar'):continue
  if kind!='note' or i in bad or e.get('is_grace') or Q(e.get('grace_offset_quarters','0'))!=0 or type(e.get('pitch_midi')) is not int or Q(e.get('duration_quarters','0'))<=0:flush();continue
  n=dict(pitch=e['pitch_midi'],start_beat=float(Q(e['onset_quarters'])),duration_beats=float(Q(e['duration_quarters'])))
  if run and abs(run[-1]['start_beat']+run[-1]['duration_beats']-n['start_beat'])>1e-8:flush()
  run.append(n)
 flush();return spans

def main():
 rp=ROOT/'training/reports/studio-labels-v266.json';assert not rp.exists(),'Frozen evidence'
 cp=ROOT/'training/research-archives/studio-source-runtime-v265/candidate-segments.json.gz';rows=json.loads(gzip.decompress(cp.read_bytes()));vp=ROOT/'training/reports/studio-pitch-meter-v261-protocol.json';vocab=json.loads(vp.read_text())['vocab'];oldp=ROOT/'training/reports/studio-source-runtime-v265.json';old=json.loads(oldp.read_text());missing=Counter();total=0;label_rows=[];pool={}
 for line in rows:
  notes=line['notes'];source=line['source_rows'];targets=[]
  for i,(a,b) in enumerate(zip(notes,notes[1:])):
   delta=(source[i+1]['measure_index']-source[i]['measure_index'])*Q(line['meter'][0]*4,line['meter'][1])+Q(source[i+1]['onset'])-Q(source[i]['onset']);duration=Q(source[i+1]['duration']);wait=delta-Q(source[i]['duration']);assert wait==0
   targets.append(dict(pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=str(duration),onset_delta_quarters=str(delta),silence_quarters=str(wait)))
  prepared=prepare_line(dict(history=midi_note_history(notes,line['meter']),targets=targets),vocab);batch=prepared['batch']
  for i,t in enumerate(targets):
   assert int(batch['labels'][i,1])==0;assert int(batch['labels'][i,0])==t['pitch_interval']+127 and 0<=int(batch['labels'][i,0])<255
   for col,name,field in [(2,'durations','duration_quarters'),(3,'waits','silence_quarters'),(4,'deltas','onset_delta_quarters')]:
    mask=batch['onset_mask'][i] if col==4 else batch['label_mask'][i,col]
    if not bool(mask):missing[(name,t[field])]+=1;continue
    idx=int(batch['onset_labels'][i] if col==4 else batch['labels'][i,col]);assert Q(vocab[name][idx])==Q(t[field])
   total+=1
  label_rows.append(dict(source=line['source'],segment=line['segment'],targets=targets))
  t=key(notes)
  for j in range(len(t)-14):pool.setdefault(t[j:j+15],[]).append((line['source'],line['segment'],j))
 results=[];collisions=[]
 for item in old['unsupported_historical_rows']:
  path=ROOT/item['path'];value=json.loads(gzip.decompress(path.read_bytes()));record=value if isinstance(value,dict) else value[item['row']];events=record.get('raw_events')
  if events is None:events=record.get('candidate',{}).get('contract',{}).get('raw_events')
  assert isinstance(events,list),('unsupported schema persists',item)
  spans=raw_spans(events);windows=0
  for si,notes in enumerate(spans):
   t=key(notes)
   for j in range(len(t)-14):
    windows+=1
    for hit in pool.get(t[j:j+15],[]):collisions.append(dict(historical=item,span=si,offset=j,candidate=hit))
  results.append(dict(**item,sha256=sha(path),raw_events=len(events),conservative_spans=len(spans),windows_checked=windows))
 dest=ROOT/'training/research-archives/studio-labels-v266';dest.mkdir(exist_ok=True);lp=dest/'labels.json.gz';lp.write_bytes(gzip.compress(json.dumps(label_rows,separators=(',',':')).encode(),mtime=0))
 out=dict(candidate_sha256=sha(cp),vocab_protocol_sha256=sha(vp),vocab=vocab,targets_verified=total,missing_timing_labels=[dict(head=k[0],value=k[1],count=n) for k,n in sorted(missing.items())],labels_sha256=sha(lp),remaining_records_audited=results,remaining_record_windows=sum(x['windows_checked'] for x in results),collisions=collisions,unresolved_schema_records=0,models_loaded=False,optimizer_updates=0,training_admitted=False,installed=False,music_quality_verified=False,limits='Raw ordinary monophonic spans only; unsupported/polyphonic/grace/tie boundaries excluded, zero windows possible. Not full score traversal/alias/near-duplicate proof. Compared historical source content only, no heldout model evaluation, no targets admitted to TRAIN.')
 rp.write_text(json.dumps(out,indent=2)+'\n');print('targets',total,'missing',dict(missing),'remaining records',len(results),'windows',out['remaining_record_windows'],'matches',len(collisions))
if __name__=='__main__':main()
