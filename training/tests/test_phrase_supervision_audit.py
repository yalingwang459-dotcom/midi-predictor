import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('phrase_audit',Path(__file__).resolve().parents[2]/'scripts/audit-phrase-supervision.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class PhraseSupervisionAuditTests(unittest.TestCase):
    def test_repeat_barlines_not_phrase_labels(self):
        self.assertEqual(m.candidates('m1 ||: C: I\nm2 V :||')['double_bar_candidates'],[])
    def test_pivot_use_flagged_not_accepted(self):
        result=m.candidates('m2 I || f: III b2 V')
        self.assertTrue(result['double_bar_candidates'][0]['pivot_key_follows'])
        self.assertEqual(result['explicit_cadence_fields'],[])
    def test_untyped_end_not_called_authentic_cadence(self):
        result=m.candidates('m10 I ||')
        self.assertFalse(result['double_bar_candidates'][0]['pivot_key_follows'])
        self.assertEqual(result['explicit_cadence_fields'],[])
    def test_verse_is_not_phrase_and_chord_cad64_not_cadence_type(self):
        result=m.candidates('Form: Verse 1\nm1 Cad64 b3 V\nForm: Phrase 2\nCadence: PAC m4')
        self.assertEqual(len(result['explicit_phrase_forms']),1)
        self.assertEqual(len(result['explicit_cadence_fields']),1)
        self.assertIn('requires',result['explicit_cadence_fields'][0]['status'])
