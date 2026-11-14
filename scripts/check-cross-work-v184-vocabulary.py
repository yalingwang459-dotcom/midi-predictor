#!/usr/bin/env python3
"""Audit existing head vocabularies without mapping unknown labels to known ones."""
import gzip, hashlib, json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    path=ROOT/'training/research-archives/cross-work-v184/candidates.json.gz'
    raw=gzip.decompress(path.read_bytes()); data=json.loads(raw)
    previous=json.loads((ROOT/'training/reports/attack-integration-v167.json').read_text())
    onset=json.loads((ROOT/'training/reports/onset-delta-v170.json').read_text())['onset_vocabulary']
    known=dict(duration=set(previous['durations']),silence=set(previous['waits']),onset=set(onset))
    result=[]
    for line in data:
        counters={k:Counter() for k in known}; unsupported=0
        for row in line['rows']:
            duration=row['target']['notated_total_tied_duration_quarters']
            if duration is not None: counters['duration'][duration]+=1
            timing=row['target_timing']
            if timing is None: unsupported+=1; continue
            counters['silence'][timing['intervening_notated_silence_quarters']]+=1
            counters['onset'][timing['next_attack_onset_delta_quarters']]+=1
        result.append(dict(line=line['line'],rows=len(line['rows']),unsupported_grace_timing=unsupported,
            unknown_categories={k:{v:n for v,n in c.items() if v not in known[k]} for k,c in counters.items()}))
    report=dict(candidate_sha256=hashlib.sha256(raw).hexdigest(),lines=result,optimizer_updates=0,
        unknown_label_fallback=False,scope='Coverage only. Expand vocabulary from allocated TRAIN works or explicitly mask unknown evaluation labels; never use heldout labels to define TRAIN vocabulary.')
    (ROOT/'training/reports/cross-work-v184-vocabulary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
