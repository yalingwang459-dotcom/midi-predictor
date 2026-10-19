import unittest
from training.aria_backend import region_notes
from training.desktop_service import prepare_request
from training.tests.test_desktop_service import request

class AriaRegionTests(unittest.TestCase):
    def test_region_uses_only_generated_onsets_and_clips_at_requested_end(self):
        source=[dict(pitch=60,start_beat=3,duration_beats=1,velocity=80),dict(pitch=67,start_beat=4,duration_beats=1,velocity=80),dict(pitch=64,start_beat=7.5,duration_beats=2,velocity=80),dict(pitch=72,start_beat=8,duration_beats=1,velocity=80)]
        result=region_notes(source,4,8)
        self.assertEqual([n['pitch'] for n in result],[67,64])
        self.assertEqual(result[1]['duration_beats'],.5)
        self.assertEqual(source[2]['duration_beats'],2)
    def test_empty_and_same_pitch_overlaps_are_rejected(self):
        with self.assertRaises(ValueError): region_notes([],4,8)
        notes=[dict(pitch=60,start_beat=t,duration_beats=1,velocity=80) for t in [4,4.5]]
        with self.assertRaises(ValueError): region_notes(notes,4,8)
    def test_piano_backend_excludes_other_context_explicitly(self):
        result=prepare_request(request(),solo=True)
        self.assertEqual(result['track_ids'],['lead'])
