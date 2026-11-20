#!/usr/bin/env python3
"""Descriptive motion statistics of admitted source lines, no model load."""
import gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
rows=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-repertoire-v205/candidates.json.gz').read_bytes()));out=[]
for line in rows:
 if line['split']!='train_candidate':continue
 pitches=[n['pitch'] for n in line['notes']];longest=run=last=windows=0
 for a,b in zip(pitches,pitches[1:]):
  value=b-a;sign=(value>0)-(value<0);run=run+1 if sign and sign==last else int(sign!=0);longest=max(longest,run);windows+=int(run>=12);last=sign
 out.append(dict(line=line['line'],notes=len(pitches),longest_direction_intervals=longest,source_direction12_window_endpoints=windows))
(ROOT/'training/reports/studio-repertoire-v206-motion-audit.json').write_text(json.dumps(dict(scope='Descriptive source statistics only. Correlation of exercise material and generated motion does not establish a sole cause or make all scales musically wrong.',new_train=out),indent=2)+'\n')
