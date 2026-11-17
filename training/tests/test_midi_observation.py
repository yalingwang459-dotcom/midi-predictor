import copy,unittest,torch
from fractions import Fraction as Q
from training.midi_observation import midi_note_history,history_window,runtime_window_notes
from training.persistent_attack_memory import completed_features
from training.research_note_backend import prepare_history
class MidiObservationTests(unittest.TestCase):
 def notes(self):return [dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate([60,62,64,65,67])]
 def test_exact_legacy_studio_observation(self):
  notes=self.notes();before=copy.deepcopy(notes);bar=Q(4);legacy=[]
  for n in notes:
   onset=Q(str(n['start_beat']));d=Q(str(n['duration_beats']));legacy.append(dict(pitch=n['pitch'],role='note_attack',onset_quarters=str(onset),meter=[4,4],bar_position_quarters=str(onset%bar),known_duration_quarters=str(d),visible_local_duration_quarters=str(d),visible_outgoing_tie=False))
  self.assertEqual(midi_note_history(notes,[4,4]),legacy);self.assertEqual(notes,before)
 def test_server_uses_same_contract_as_training_helper(self):
  notes=self.notes();v=dict(project=dict(version=1,tempo=80,numerator=4,denominator=4,tracks=[dict(id='a',role='melody',instrument='piano',notes=notes)]),selected_track_id='a')
  self.assertEqual(prepare_history(v)[3],midi_note_history(notes,[4,4]))
 def test_future_edits_do_not_change_short_visible_context(self):
  notes=self.notes();a=history_window(midi_note_history(notes,[4,4]),2,3);notes[3]['pitch']=80;notes[4]['duration_beats']=2
  self.assertEqual(a,history_window(midi_note_history(notes,[4,4]),2,3))
 def test_crop_recomputes_unknown_first_interval(self):
  h=midi_note_history(self.notes(),[4,4]);short=history_window(h,4,3);seq=completed_features(short)
  self.assertEqual([e['pitch'] for e in short],[64,65,67]);self.assertEqual(float(seq['timing'][0,1]),0);self.assertEqual(float(seq['timing'][1,1]),1)
  short[0]['meter'][0]=3;self.assertEqual(h[2]['meter'],[4,4])
 def test_full_midi_duration_and_phase_without_score_symbol_invention(self):
  h=midi_note_history([dict(pitch=60,start_beat=.5,duration_beats=2.5)], [3,4]);self.assertEqual(h[0]['bar_position_quarters'],'1/2');self.assertEqual(h[0]['visible_local_duration_quarters'],'5/2');self.assertFalse(h[0]['visible_outgoing_tie']);self.assertEqual(h[0]['role'],'note_attack')
 def test_runtime_window_rebases_whole_bars_without_future(self):
  notes=self.notes()
  for n in notes:n['start_beat']+=40.5
  window,origin=runtime_window_notes(notes,2,3,[4,4]);self.assertEqual(origin,'40');self.assertEqual([n['start_beat'] for n in window],[.5,1.,1.5]);self.assertEqual([n['duration_beats'] for n in window],[.5]*3)
  notes[4]['start_beat']=float('nan');self.assertEqual(runtime_window_notes(notes,2,3,[4,4]),(window,origin))
 def test_invalid_runtime_window_does_not_guess_context(self):
  with self.assertRaises(ValueError):runtime_window_notes(self.notes(),100,3,[4,4])
  with self.assertRaises(ValueError):runtime_window_notes(self.notes(),2,0,[4,4])
 def test_chords_invalid_or_unordered_notes_not_repaired(self):
  notes=self.notes();notes[1]['start_beat']=0
  with self.assertRaises(ValueError):midi_note_history(notes,[4,4])
  for field,value in [('pitch',128),('duration_beats',0),('start_beat',float('nan'))]:
   n=self.notes();n[0][field]=value
   with self.assertRaises(ValueError):midi_note_history(n,[4,4])
if __name__=='__main__':unittest.main()
