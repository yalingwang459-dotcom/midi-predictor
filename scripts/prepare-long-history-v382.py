"""Restore real contiguous source histories, retaining original prefixes, labels and splits."""
import collections,gzip,hashlib,json
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports';A=ROOT/'training/research-archives/long-history-v382'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 A.mkdir(exist_ok=True);op=ROOT/'training/research-archives/repeat-trajectories-v371/rows.json.gz';np=ROOT/'training/research-archives/diverse-repeats-v377/rows.json.gz';sp=ROOT/'training/research-archives/solo-expansion-v339/positions.json.gz';ep=ROOT/'training/research-archives/studio-corpus-v274/events.json.gz';assert sha(op)==json.loads((R/'repeat-trajectories-v371-preparation.json').read_text())['sha256'];assert sha(np)==json.loads((R/'diverse-repeats-v377-preparation.json').read_text())['sha256'];assert sha(ep)==json.loads((R/'studio-corpus-v274.json').read_text())['events_sha256'];proto=dict(date='2026-11-28',optimizer_updates=0,implementation_sha256=sha(Path(__file__)),source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (op,np,sp,ep)},recipe='Same2478existingTRAINanchors/targets. Restoreallactualpastwithinoriginalsource line/notation segment, nevercrosssourceboundaries. Oldsource viaallcontiguous339targetpositionsplusfirstobservednote;voice viaactual274source/segment/targetindex. Requireoldinputequalslast16ofrestoredpast,targetimmediatelyafterpast. No inventions/newpieces/targetfiltering. Full source history is not a claim to traverse ties/rest boundaries or entire compositions.',installed=False);pp=R/'long-history-v382-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==proto
 else:pp.write_text(json.dumps(proto,indent=2)+'\n')
 original=json.loads(gzip.decompress(sp.read_bytes()));lines=collections.defaultdict(dict)
 for row in original:lines[row['group'],row['line']][row['target_index']]=row
 bodies={}
 for key,items in lines.items():
  assert sorted(items)==list(range(1,max(items)+1));body=[items[1]['input'][0]]+[items[j]['target'] for j in range(1,max(items)+1)]
  for j,row in items.items():assert row['input']==body[max(0,j-16):j]
  bodies[key]=body
 events={x['source']:x for x in json.loads(gzip.decompress(ep.read_bytes()))};voice={};out=[]
 for row in json.loads(gzip.decompress(op.read_bytes()))+json.loads(gzip.decompress(np.read_bytes())):
  if isinstance(row['source_position'],int):
   orig=original[row['source_position']];j=orig['target_index'];body=bodies[orig['group'],orig['line']]
  else:
   key=row['source'],row['segment'];j=row['target_index']
   if key not in voice:
    seg=events[key[0]]['segments'][key[1]];body=[];last=None
    for e in seg:
     if last is None:wait=Q(0)
     elif e['measure_index']==last['measure_index']:wait=Q(e['onset'])-Q(last['onset'])-Q(last['duration'])
     else:assert e['measure_index']==last['measure_index']+1;wait=Q(last['meter'][0]*4,last['meter'][1])-Q(last['onset'])-Q(last['duration'])+Q(e['onset'])
     assert wait>=0;body.append(dict(pitch=e['pitch'],velocity=80,duration_quarters=str(Q(e['duration'])),wait_quarters=str(wait)));last=e
    voice[key]=body
   body=voice[key]
  assert body[max(0,j-16):j]==row['input'] and body[j]==row['positive'][0];out.append(dict(row,input_full=body[:j]))
 path=A/'rows.json.gz';path.write_bytes(gzip.compress(json.dumps(out,separators=(',',':')).encode(),mtime=0));report=dict(complete=True,optimizer_updates=0,protocol_sha256=sha(pp),archive=path.name,sha256=sha(path),positions=len(out),with_more_than16_actual_notes=sum(len(x['input_full'])>16 for x in out),with_atleast64_actual_notes=sum(len(x['input_full'])>=64 for x in out),max_history=max(len(x['input_full']) for x in out),all_original_short_prefixes_and_targets_exact=True,installed=False);(R/'long-history-v382-preparation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
