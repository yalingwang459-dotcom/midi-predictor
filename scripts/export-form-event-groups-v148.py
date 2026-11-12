#!/usr/bin/env python3
"""Preserve all compiled attacks/chords; no melody selection or training labels."""
import gzip,hashlib,json,sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.pitched_event_groups import read_pitched_event_groups

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 p=ROOT/'training/reports/form-candidate-v148.json';source=json.loads(p.read_text());assert source['all8adapted_static_observer_midi_exact'] and not source['training_admitted'];out=[]
 for movement in source['movements']:
  path=ROOT/movement['midi_path'];assert sha(path.read_bytes())==movement['midi_sha256'];data=read_pitched_event_groups(path);assert len(data['notes'])==movement['midi_note_attacks'];groups=data['attack_groups'];chords=[g for g in groups if len(g['note_indices'])>1];data.update(movement=movement['movement'],title=movement['title'],source_midi_sha256=movement['midi_sha256'],source_midi_path=movement['midi_path'],current_monophonic_eligible=movement['monophonic_eligible']);out.append(data)
  print(movement['movement'],movement['title'],'notes',len(data['notes']),'onset groups',len(groups),'simultaneous',len(chords),'last onset multiplicity',len(groups[-1]['note_indices']),flush=True)
 raw=json.dumps(out,separators=(',',':')).encode();path=ROOT/'training/research-archives/form-candidate-v148/all-pitched-event-groups.json.gz';assert not path.exists();path.write_bytes(gzip.compress(raw,mtime=0))
 summary=dict(source_report_sha256=sha(p.read_bytes()),raw_path=str(path.relative_to(ROOT)),raw_sha256=sha(path.read_bytes()),raw_uncompressed_sha256=sha(raw),movements=[dict(movement=d['movement'],title=d['title'],notes=len(d['notes']),onset_groups=len(d['attack_groups']),simultaneous_groups=sum(len(g['note_indices'])>1 for g in d['attack_groups']),last_onset_members=len(d['attack_groups'][-1]['note_indices']),current_monophonic_eligible=d['current_monophonic_eligible'],played_duration_quarters=dict(Counter(str(Fraction(n['duration_tick'],d['ticks_per_quarter'])) for n in d['notes']))) for d in out],total_notes=sum(len(d['notes']) for d in out),strict_monophonic_accepted_notes=sum(len(d['notes']) for d in out if d['current_monophonic_eligible']),strict_monophonic_accepted_movements=[d['movement'] for d in out if d['current_monophonic_eligible']],scope='Lossless merged MIDI message stream and note fields, original tracks retained in immutable MIDI. Played durations are not written notation targets. Simultaneous-onset membership is not chord/root/phrase or melody-voice annotation. No top-note selection, note deletion, note-to-note dance/Double alignment, fabricated monophonic targets or model query. Candidate example of eligibility bias, not proof all current failures have one cause.',phrase_labels_created=0,single_note_training_targets_created=0,optimizer_updates=0,models_queried=0,training_admitted=False,installed=False)
 (ROOT/'training/reports/form-event-groups-v148.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
