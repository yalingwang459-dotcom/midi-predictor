import unittest
from training.single_note_training import samples
from training.tokenizer import decode_event
class Samples(unittest.TestCase):
 def notes(self):return [dict(pitch=60+i,start_beat=i,duration_beats=.5,velocity=80) for i in range(22)]
 def test_exact_one_target_no_future(self):
  rows=list(samples(self.notes(),'work'))
  self.assertEqual(len(rows),21)
  for i,row in enumerate(rows):
   self.assertEqual(len(row['tokens'])-row['target_start'],6)
   self.assertEqual(decode_event(row['tokens'][row['target_start']:-1])[2],61+i)
   self.assertLessEqual(row['context_notes'],16)
 def test_chord_not_arbitrary_melody(self):
  notes=self.notes()[:2];notes[1]['start_beat']=0
  self.assertEqual(list(samples(notes,'work')),[])
 def test_full_chord_component_cannot_become_arbitrary_top_note(self):
  notes=[dict(pitch=p,start_beat=t,duration_beats=d,velocity=80) for p,t,d in [(60,0,.5),(60,1,.5),(64,1,.5),(67,1,.5),(65,2,.5),(67,3,.5)]]
  rows=list(samples(notes,'work'))
  self.assertEqual(len(rows),1);self.assertEqual(rows[0]['previous_pitch'],65);self.assertEqual(rows[0]['target_pitch'],67)
 def test_declared_navigation_boundary_never_crossed(self):
  notes=self.notes()[:5];rows=list(samples(notes,'work',boundaries=[2]))
  self.assertEqual(len(rows),3)
  self.assertFalse(any(r['source_context_start']<2<=r['source_target_start'] for r in rows))
 def test_long_rest_breaks_context(self):
  notes=self.notes()[:2];notes[1]['start_beat']=8
  self.assertEqual(list(samples(notes,'work')),[])
 def test_note_spanning_unsafe_boundary_removed(self):
  notes=self.notes()[:3];notes[1]['duration_beats']=.9
  self.assertEqual(list(samples(notes,'work',boundaries=[1.5])),[])
 def test_tuplet_rounding_does_not_create_overlaps(self):
  from training.interval_note_model import unpack
  notes=[dict(pitch=60+i,start_beat=i*.2,duration_beats=.2,velocity=80) for i in range(12)]
  for row in samples(notes,'tuplet'):
   previous,target=unpack(row);events=previous+[target]
   self.assertTrue(all(a[0]+a[3]<=b[0] for a,b in zip(events,events[1:])))
