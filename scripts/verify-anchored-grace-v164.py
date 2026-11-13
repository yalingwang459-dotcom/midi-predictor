#!/usr/bin/env python3
"""Source witnesses and future-removal replay for the research written codec."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.staff_notation_observer import read_staff_export
from training.anchored_grace_notation import encode_anchored_written_events as encode

def main():
 results=[]
 for opus in (40,50):
  path=ROOT/f'training/research-archives/principal-execution-v162/op{opus}/principal.tsv';streams,ids,_=read_staff_export(path)
  for stream,events in streams.items():
   try:out=encode(events)
   except ValueError as error:
    results.append(dict(opus=opus,stream=stream,codec_pass=False,error=str(error)));continue
   assert out['raw_events']==events
   music=out['trace'];prefixes=0
   for count in range(1,len(music)+1):
    assert encode(music[:count])['tokens']==out['tokens'][:count];prefixes+=1
   results.append(dict(opus=opus,stream=stream,codec_pass=True,tokens=len(music),grace_noteheads=sum(e['is_grace'] for e in music),written_notes=sum(e['kind']=='note' for e in music),tie_markers_preserved=sum(e['kind']=='tie' for e in events),physical_future_removal_prefixes=prefixes,main_end_quarters=out['main_end_quarters'],source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 report=dict(contexts=results,training_ready=False,optimizer_updates=0,models_queried=0,installed=False,scope='Lossless source written-event representation only; not next-attack targets. Tied noteheads not merged; source offsets audit-only. No new source admission.')
 p=ROOT/'training/reports/anchored-grace-v164.json';p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
