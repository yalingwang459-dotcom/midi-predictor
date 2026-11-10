#!/usr/bin/env python3
"""Freeze explicit complete-source terminal targets before new model outputs."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.learned_score_end import terminal_example

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 source=ROOT/'training/source-candidates/kopprasch-op6/notation-events-quarantined.json';prior=json.loads((ROOT/'training/reports/horn-studies-v105-audit.json').read_text());assert sha(source)==prior['notation_archive_sha256'];studies=json.loads(source.read_text())['studies'];train=[];reserved=[];excluded=[]
 for number,item in studies.items():
  if not item['eligible']:continue
  try:example=terminal_example(item['concert_events'],item['canonical_work'],f'KoppraschG:Op6:{number}');train.append(dict(study=number,**example))
  except ValueError as e:excluded.append(dict(domain='train',study=number,reason=str(e)))
 fresh=ROOT/'training/evaluation-reserved/fresh-melodies-v112/notation-lines.json';manifest=json.loads((fresh.parent/'model-manifest.json').read_text());assert sha(fresh)==manifest['inputs'][str(fresh.relative_to(ROOT))]
 for key,item in json.loads(fresh.read_text())['lines'].items():
  try:example=terminal_example(item['resolved_events'],item['work'],key);reserved.append(dict(domain=item['domain'],**example))
  except ValueError as e:excluded.append(dict(domain='reserved',line=key,reason=str(e)))
 assert train and reserved and {x['row']['canonical_work'] for x in train}.isdisjoint(x['row']['canonical_work'] for x in reserved)
 out=dict(selection='Only previously verified complete whole horn studies or whole reserved named movement/melody, with explicit |. exactly at end of full music clock. Reject missing/double/repeat finalbars and grace endings. No cropped old staff excerpts admitted as terminal positives.',source_sha256=sha(source),reserved_notation_sha256=sha(fresh),train=train,reserved=reserved,excluded=excluded,optimizer_updates=0,installed=False)
 path=ROOT/'training/reports/terminal-supervision-v115-sources.json'
 if path.exists():assert json.loads(path.read_text())==out
 else:path.write_text(json.dumps(out,indent=2)+'\n')
 print('TRAIN TERMINALS',len(train),'RESERVED TERMINALS',len(reserved),'EXCLUDED',len(excluded))
if __name__=='__main__':main()
