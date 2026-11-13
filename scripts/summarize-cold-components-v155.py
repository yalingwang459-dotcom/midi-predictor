#!/usr/bin/env python3
import gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 report=json.loads((ROOT/'training/reports/cold-components-v155.json').read_text());path=ROOT/report['archive'];assert hashlib.sha256(path.read_bytes()).hexdigest()==report['archive_sha256'];items=json.loads(gzip.decompress(path.read_bytes()));out=[]
 for a in items:
  selected=[c for c in a['cases'] if c['onsets']['first_same24_window_start'] is not None];states=[c['trace'][c['onsets']['first_same24_window_start']+1] for c in selected];out.append(dict(seed=a['seed'],same24_cases=len(states),state_sampling='First repeat transition after entry into the same24 output window, not entry from preceding pitch.',core_repeat_modes=sum(s['core']['mode_interval']==0 for s in states),residual_repeat_modes=sum(s['residual']['mode_interval']==0 for s in states),combined_repeat_modes=sum(s['combined']['mode_interval']==0 for s in states),states=states))
 (ROOT/'training/reports/cold-components-v155-first-repeat.json').write_text(json.dumps(dict(summaries=out,scope='Observational components, not causal proof; no synthetic target assigned.'),indent=2)+'\n');print([(s['seed'],s['same24_cases'],s['core_repeat_modes'],s['residual_repeat_modes']) for s in out])
if __name__=='__main__':main()
