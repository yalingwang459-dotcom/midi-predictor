#!/usr/bin/env python3
"""Check TRAIN-only beat declarations; binary column semantics remain unverified."""
import collections,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.train import load_data
from training.cross_style_data import digest
from training.midi_data import read_midi

def main():
 m,_,data_hash=load_data('training/data/expanded-repertoire-personal-v16');works=[w for w in m['works'] if w['split']=='train' and w['domain']=='pop_song'];out=[]
 for w in works:
  midi=Path(w['source']);beat=midi.parent/'beat_midi.txt'
  if digest(midi)!=w['source_sha256']:raise ValueError('MIDI hash mismatch')
  values=[[float(v) for v in line.split()] for line in beat.read_text().splitlines() if line.strip()]
  if not values or any(len(v)!=3 for v in values) or any(b[0]<=a[0] for a,b in zip(values,values[1:])):raise ValueError('Malformed beat annotation')
  intervals=[b[0]-a[0] for a,b in zip(values,values[1:])];columns=[]
  for col in (1,2):
   ids=[i for i,r in enumerate(values) if r[col]==1];spacings=collections.Counter(b-a for a,b in zip(ids,ids[1:]));columns.append(dict(column=col+1,values=sorted({r[col] for r in values}),one_marker_count=len(ids),marker_spacing_in_rows=dict(spacings)))
  song=read_midi(midi);out.append(dict(song_id=w['song_id'],midi_sha256=w['source_sha256'],beat_sha256=digest(beat),rows=len(values),median_row_seconds=statistics.median(intervals),columns=columns,midi_meters=song['meters']))
 report=dict(data_hash=data_hash,readme_sha256=digest(Path(works[0]['source']).parents[2]/'README.md'),workbook_sha256=digest(Path(works[0]['source']).parents[1]/'index.xlsx'),works=out,summary=dict(train_works=len(out),all_binary_columns=all(set(c['values'])<={0.,1.} for w in out for c in w['columns']),one_quarter_header_works=sum(any(tuple(ts)==(1,4) for _,ts in w['midi_meters']) for w in out)),decision='No automatic meter/phase rewrite. README describes beat order but actual columns are binary hierarchical markers, with no unambiguous documented mapping to metric numerator/denominator or pickup. Repeated marker spacing establishes periodicity, not a verified time signature. Retain unchanged POP inputs in both matched arms; test only the source-backed folk repair.',source_modified=False,commercially_cleared=False)
 Path('training/reports/pop-beat-annotations-v30.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['summary'],indent=2))
if __name__=='__main__':main()
