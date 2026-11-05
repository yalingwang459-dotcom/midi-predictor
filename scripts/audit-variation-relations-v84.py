#!/usr/bin/env python3
"""Find local source witnesses without fabricating aligned compositional targets."""
import json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.variation_relations import note_runs,longest_witness
ROOT=Path(__file__).resolve().parents[1]
def main():
 voice_file=ROOT/'training/source-candidates/giuliani-op38/named-voices-quarantined.json';form_file=ROOT/'training/reports/variation-form-v83-audit.json'
 data=json.loads(voice_file.read_text());form=json.loads(form_file.read_text());voices={v['role']:v for v in data['voices'] if v['source_voice']=='upperVoice'};forms={s['role']:s for s in form['sections']};pairs=[]
 for role in list(voices)[1:]:
  for index in range(2):
   theme=forms['theme']['sections'][index];variation=forms[role]['sections'][index]
   a=note_runs(voices['theme']['events'],theme['start_quarters'],theme['end_quarters']);b=note_runs(voices[role]['events'],variation['start_quarters'],variation['end_quarters'])
   pairs.append(dict(role=role,source_repeat_body=index+1,theme_boundary=theme,variation_boundary=variation,interval_and_exact_rhythm=longest_witness(a,b,True),interval_only=longest_witness(a,b,False),ignored_as_alignment=True))
 cross_voice=[]
 for role in list(voices)[1:]:
  for index in range(2):
   theme=forms['theme']['sections'][index];variation=forms[role]['sections'][index]
   a=note_runs(voices['theme']['events'],theme['start_quarters'],theme['end_quarters'])
   for candidate in data['voices']:
    if candidate['role']!=role or candidate['source_voice']=='upperVoice':continue
    b=note_runs(candidate['events'],variation['start_quarters'],variation['end_quarters'])
    cross_voice.append(dict(role=role,source_repeat_body=index+1,variation_voice=candidate['source_voice'],interval_and_exact_rhythm=longest_witness(a,b,True),interval_only=longest_witness(a,b,False),selected_as_melody=False))
 report=dict(status='LOCAL_RELATION_WITNESSES_ONLY_NOT_SUPERVISION',canonical_work=data['canonical_work'],edition_license=data['edition_license'],inputs_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (voice_file,form_file)},pairs=pairs,other_voice_comparisons=cross_voice,optimizer_updates=0,training_admitted=False,limitations=['Source upperVoice identity is not an independently verified melody annotation.','Longest exact local match does not explain a whole variation or establish intended motif identity.','Common scales and repeated pitches remain possible; no similarity threshold is a quality or originality verdict.','Interval-only matching explicitly ignores duration/rest differences; exact-rhythm matching preserves them.','Chords, grace attacks and ties break matching runs rather than being flattened, discarded across a connection or relabeled.','No time stretch, automatic theme alignment, harmonic-function target or model training.'])
 (ROOT/'training/reports/variation-relations-v84-audit.json').write_text(json.dumps(report,indent=2)+'\n')
 for p in pairs:print(p['role'],p['source_repeat_body'],p['interval_and_exact_rhythm']['matched_transitions'],p['interval_only']['matched_transitions'])
if __name__=='__main__':main()
