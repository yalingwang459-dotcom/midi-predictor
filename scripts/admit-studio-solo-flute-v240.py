"""Finite split/whole-span check before a fixed personal-research training trial."""
import json,gzip,hashlib
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tokens(l):return tuple((t['pitch_interval'],str(Q(t['duration_quarters'])),str(Q(t['onset_delta_quarters'])),str(Q(t['silence_quarters']))) for t in l['targets'])
def main():
 cp=ROOT/'training/research-archives/studio-solo-flute-v239/candidates.json.gz';rows=json.loads(gzip.decompress(cp.read_bytes()));vpath=ROOT/'training/reports/studio-solo-flute-v239-verification.json';v=json.loads(vpath.read_text());assert v['adjacent_source_targets_independently_verified']==913;protected=set(json.loads((ROOT/'training/reports/studio-midi-task-v196.json').read_text())['protected_groups']);groups={l['group'] for l in rows};assert groups.isdisjoint(protected)
 reserved=[]
 for name in ['studio-midi-v196','studio-repertoire-v205','studio-spans-v236','studio-loeillet-v225']:
  path=ROOT/'training/research-archives'/name/'candidates.json.gz';items=json.loads(gzip.decompress(path.read_bytes()));reserved.extend(l for l in items if l['split']!='train_candidate')
 collisions=[[a['line'],b['line']] for a in rows for b in reserved if tokens(a)==tokens(b)];assert not collisions
 decision=dict(date='2026-11-21',candidate_sha256=sha(cp),verification_sha256=sha(vpath),whole_work_groups=sorted(groups),research_training_admitted=True,reserved_exact_whole_span_duplicates=collisions,checked_reserved_lines=len(reserved),protected_groups_exact_identifier_disjoint=True,license_by_work={l['work']:l['source_edition_license'] for l in rows},scope='Personal research fixed pilot only. Existing BY-SA2.5/3source credits/headers remain; not CC0/PublicDomainor commercial model-weight clearance. WholeCPEwork includes excluded movements, never future heldouts. Historical source exposure possible, no new blind claim. Other untracked/alternate edition or short motif overlaps not exhaustively certified.',models_loaded=False,optimizer_updates=0,production_admitted=False,music_quality_verified=False);(ROOT/'training/reports/studio-solo-flute-v240-admission.json').write_text(json.dumps(decision,indent=2)+'\n');print('ADMITTED research-only',len(rows),'spans913targets;reserved duplicate matches',len(collisions))
if __name__=='__main__':main()
