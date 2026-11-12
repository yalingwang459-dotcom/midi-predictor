import hashlib,tempfile,unittest
from pathlib import Path
import mido
from training.pitched_event_groups import read_pitched_event_groups
class EventGroupTests(unittest.TestCase):
 def save(self,events):
  folder=tempfile.TemporaryDirectory();self.addCleanup(folder.cleanup);path=Path(folder.name)/'score.mid';m=mido.MidiFile(ticks_per_beat=480);t=mido.MidiTrack();t.extend(events);m.tracks.append(t);m.save(path);return path
 def test_chord_members_and_different_durations_all_retained(self):
  p=self.save([mido.Message('note_on',note=60,velocity=80),mido.Message('note_on',note=64,velocity=70),mido.Message('note_off',note=60,time=240),mido.Message('note_off',note=64,time=240)]);before=p.read_bytes();r=read_pitched_event_groups(p);self.assertEqual(len(r['notes']),2);self.assertEqual(r['attack_groups'],[dict(onset_tick=0,note_indices=[0,1])]);self.assertEqual([n['duration_tick'] for n in r['notes']],[240,480]);self.assertEqual(p.read_bytes(),before)
 def test_held_note_overlaps_next_attack_without_being_reattacked(self):
  p=self.save([mido.Message('note_on',note=60,velocity=80),mido.Message('note_on',note=67,velocity=80,time=240),mido.Message('note_off',note=67,time=240),mido.Message('note_off',note=60,time=480)]);r=read_pitched_event_groups(p);self.assertEqual([g['onset_tick'] for g in r['attack_groups']],[0,240]);self.assertEqual(r['notes'][0]['duration_tick'],960)
 def test_channels_and_velocity_are_not_collapsed(self):
  p=self.save([mido.Message('note_on',note=60,channel=0,velocity=80),mido.Message('note_on',note=60,channel=1,velocity=40),mido.Message('note_off',note=60,channel=0,time=480),mido.Message('note_on',note=60,channel=1,velocity=0)]);r=read_pitched_event_groups(p);self.assertEqual([(n['channel'],n['velocity']) for n in r['notes']],[(0,80),(1,40)])
 def test_same_pitch_overlap_and_missing_off_are_not_repaired(self):
  for events in [[mido.Message('note_on',note=60),mido.Message('note_on',note=60,time=100)],[mido.Message('note_on',note=60)],[mido.Message('note_off',note=60,time=100)]]:
   with self.assertRaises(ValueError):read_pitched_event_groups(self.save(events))
 def test_tempo_metadata_stays_at_exact_tick(self):
  p=self.save([mido.MetaMessage('set_tempo',tempo=750000,time=120),mido.Message('note_on',note=60,time=120),mido.Message('note_off',note=60,time=480)]);r=read_pitched_event_groups(p);self.assertEqual(r['meta_messages'][0]['tick'],120);self.assertEqual(r['notes'][0]['onset_tick'],240)
