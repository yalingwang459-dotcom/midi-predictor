#!/usr/bin/env python3
"""Materialize source collection after explicit cross-partition overlap quarantine."""
import json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.train import load_data
from training.cross_style_data import digest
ROOT=Path(__file__).resolve().parent.parent

def main():
 src=ROOT/'training/data/repertoire-collection-personal-v45';m,rows,dh=load_data(src);audit_path=ROOT/'training/reports/repertoire-collection-v45-audit.json';a=json.loads(audit_path.read_text());assert a['data_hash']==dh and a['quantized_overlap_violations']==0
 excluded=set(a['quarantined_new_work_groups']);out=ROOT/'training/data/repertoire-cleared-personal-v45';out.mkdir(exist_ok=False);works=[w for w in m['works'] if w['composition_id'] not in excluded]
 counts={}
 for split,rr in rows.items():
  kept=[r for r in rr if r['composition_id'] not in excluded];counts[split]=len(kept)
  (out/(split+'.jsonl')).write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in kept))
 report=dict(dataset='repertoire-cleared-personal-v45',files={s+'.jsonl':digest(out/(s+'.jsonl')) for s in rows},sample_counts=counts,collection_parent_sha256=dh,audit_sha256=digest(audit_path),excluded_groups=sorted(excluded),work_counts={s:dict(Counter(w['style'] for w in works if w['split']==s)) for s in rows},works=works,provenance=m['provenance'],limitations=m['limitations'],scope='All six shared32attack-window groups quarantined, with original source-only work splits unchanged for remaining groups. Whole-source hash/title and32attack exact transposition overlap checked, not exhaustive fuzzy deduplication or aesthetic certification. Old datasets unchanged. Full source melodies retained only in ignored parent collection. Personal noncommercial research only.',optimizer_updates=0,installed_in_desktop=False)
 (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');load_data(out)
 summary={k:v for k,v in report.items() if k not in ('works',)};summary['works']=len(works)
 (ROOT/'training/reports/repertoire-cleared-v45-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k in ('works','work_counts','sample_counts','excluded_groups')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
