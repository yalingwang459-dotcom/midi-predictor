import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('phrase_verify',Path(__file__).resolve().parents[2]/'scripts/verify-phrase-candidates.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class PhraseCandidateTests(unittest.TestCase):
    def test_heading_maps_to_next_copied_measure_range(self):
        result=m.explicit_starts('Form: Phrase 2\nNote: commentary\nm15-24 = m5-14')
        self.assertEqual(result[0]['measure'],15)
    def test_section_does_not_become_phrase(self):
        self.assertEqual(m.explicit_starts('Form: Verse 1\nm3 I ||'),[])
    def test_new_section_cancels_unanchored_phrase(self):
        self.assertEqual(m.explicit_starts('Form: Phrase 1\nForm: Interlude\nm3 I'),[])
    def test_variant_measure_not_silently_used(self):
        with self.assertRaises(ValueError):
            m.explicit_starts('Form: Phrase 4\nm32var1 e: Fr6\nm34 V')
