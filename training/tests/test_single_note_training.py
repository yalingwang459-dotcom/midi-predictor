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
