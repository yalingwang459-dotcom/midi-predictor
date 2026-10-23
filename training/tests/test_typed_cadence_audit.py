import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('cadence_audit',Path(__file__).resolve().parents[2]/'scripts/audit-typed-cadence-corpus.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class CadencePositionTests(unittest.TestCase):
    def test_fractional_whole_note_onset_becomes_quarters(self):
        self.assertIsNone(m.position_error({'mc_onset':'3/8','quarterbeats':'11/2'},{'quarterbeats':'4','duration_qb':'3'}))
    def test_mismatch_rejected(self):
        self.assertEqual(m.position_error({'mc_onset':'1/4','quarterbeats':'4'},{'quarterbeats':'4','duration_qb':'3'}),'absolute offset mismatch')
    def test_unknown_offset_not_accepted(self):
        self.assertEqual(m.position_error({'mc_onset':'0','quarterbeats':'nan'},{'quarterbeats':'4','duration_qb':'3'}),'unknown timeline')
    def test_beyond_measure_rejected(self):
        self.assertEqual(m.position_error({'mc_onset':'1','quarterbeats':'8'},{'quarterbeats':'4','duration_qb':'3'}),'outside measure')
