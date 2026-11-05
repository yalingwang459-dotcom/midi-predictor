import unittest
from pathlib import Path
import numpy as np
from training.listening_audio import render_notes
SF2=Path(__file__).resolve().parents[2]/'public/soundfonts/GeneralUser-GS.sf2'
class ListeningProgramTest(unittest.TestCase):
 def test_piano_default_unchanged_and_flute_differs(self):
  notes=[(0,0,69,12,62),(12,0,71,12,62)];default=render_notes(notes,SF2,60);piano=render_notes(notes,SF2,60,program=0);flute=render_notes(notes,SF2,60,program=73);self.assertTrue(np.array_equal(default,piano));self.assertEqual(piano.shape,flute.shape);self.assertFalse(np.array_equal(piano,flute));self.assertTrue(np.isfinite(flute).all());self.assertGreater(float((flute*flute).mean()),1e-9)
 def test_invalid_program_rejected(self):
  with self.assertRaises(ValueError):render_notes([(0,0,69,12,62)],SF2,60,program=128)
if __name__=='__main__':unittest.main()
