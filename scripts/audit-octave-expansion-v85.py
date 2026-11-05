#!/usr/bin/env python3
"""Test a concrete notated voice relationship, no model training or source reduction."""
import hashlib,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.octave_expansion import expansion_witness
ROOT=Path(__file__).resolve().parents[1]
def main():
 path=ROOT/'training/source-candidates/giuliani-op38/named-voices-quarantined.json';data=json.loads(path.read_text());previous=json.loads((ROOT/'training/reports/variation-relations-v84-audit.json').read_text());assert hashlib.sha256(path.read_bytes()).hexdigest()==previous['inputs_sha256'][str(path.relative_to(ROOT))];roles=['theme']+[f'variation{i}' for i in range(1,7)];reports=[];selected=[]
 for role in roles:
  voices={v['source_voice']:v['events'] for v in data['voices'] if v['role']==role};lower=[e for e in voices['lowerVoice'] if e['kind']=='note' and not e['is_grace']];upper=voices['upperVoice'];witnesses=[];unmatched=[]
  for event in lower:
   w=expansion_witness(event,upper)
   if w is None:unmatched.append(event)
   else:witnesses.append(w)
  reports.append(dict(role=role,reference_voice='lowerVoice',observed_voice='upperVoice',reference_attacks=len(lower),verified_relations=len(witnesses),unmatched_reference_attacks=len(unmatched),relation_type_counts=dict(Counter(str((tuple(w['octave_offsets']),tuple(w['duration_fractions']))) for w in witnesses))))
  if role=='variation5':
   selected=witnesses
   assert len(witnesses)==len(lower)==124
   # Every principal upper attack must be accounted for exactly once, unchanged.
   accounted=[e for w in witnesses for e in w['observed']];principal=[e for e in upper if e['kind']=='note' and not e['is_grace']]
   assert accounted==principal and len(principal)==246
 report=dict(status='LOCAL_OCTAVE_SUBDIVISION_RELATION_VERIFIED_NOT_TRAINED',canonical_work=data['canonical_work'],source_edition_license=data['edition_license'],source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),hypothesis='Observed upperVoice exactly covers each lowerVoice attack span using only octave-equivalent pitches, without rests, overlaps, ties or grace notes.',source_scope='Within-score explicit-voice relationship; not a claim that variation V is an aligned copy of the theme.',all_roles=reports,variation5_witnesses=selected,training_admitted=False,optimizer_updates=0,limitations=['This is a post-hoc source analysis, not held-out model validation.','Octave relation does not identify melodic function, harmony, good composition or a universal next-note rule.','A single work cannot establish generalization; no inference pitch folding, repeat cap or fixed octave alternation is added.','Both original voices remain intact; no surrogate melody is fabricated.'])
 (ROOT/'training/reports/octave-expansion-v85-audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report['all_roles'],indent=2))
if __name__=='__main__':main()
