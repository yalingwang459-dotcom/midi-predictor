#!/usr/bin/env python3
"""Read-only compact view of all predeclared models and context lengths."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 path=ROOT/'training/reports/conditional-changes-v143.json';r=json.loads(path.read_text());v=json.loads((ROOT/'training/reports/conditional-changes-v143-verification.json').read_text());assert v['all_checks_passed'] and v['report_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
 coverage=json.loads((ROOT/'training/reports/conditional-change-work-coverage-v143.json').read_text());assert coverage['source_hashes']==r['protocol']['source_hashes'];out=[]
 for a in r['results']:
  if a['cohort'] not in ['old_validation','reused_source']:continue
  groups={}
  for name,head in [('duration_changed',2),('positive_wait',3),('direction_reverse',0)]:
   g=a['groups'][name];assert g['n']==coverage['results'][a['cohort']][name]['n']
   groups[name]=dict(n=g['n'],unknown_target_count=g['unknown_targets'][head],exact_source_label_matches=g['correct'][head],exact_match_fraction_including_unknown=g['correct'][head]/g['n'],mean_probability_of_source_label=g['target_probability_sum'][head]/g['n'],predicted_change_category_count=g[{'duration_changed':'predicted_duration_change','positive_wait':'predicted_positive_wait','direction_reverse':'predicted_reverse'}[name]])
  out.append(dict(arm=a['arm'],seed=a['seed'],cohort=a['cohort'],length=a['length'],groups=groups))
 final=dict(scope='All seeds/context lengths. Exact source agreement is not aesthetic accuracy. Reused-source timing includes UNKNOWN labels (explicit counts); do not call unsupported durations supported. Old-validation groups have no unknown timing labels. Change categories use original source history even when visible input is truncated; labels do not enter model input.',source_report_sha256=v['report_sha256'],results=out,decision='No optimizer update or model promotion. Real-context rare-transition failures precede self-fed rollout; visible history helps duration/turn recognition but does not recover validation pauses. Do not blame only generated-context drift or assume more uniform epochs fix it.',installed=False)
 (ROOT/'training/reports/conditional-changes-v143-summary.json').write_text(json.dumps(final,indent=2)+'\n')
 for a in out:
  if a['cohort']=='old_validation' and a['length'] in (1,64):print(a['arm'],a['seed'],a['length'],a['groups'])
if __name__=='__main__':main()
