import copy,unittest
from training.source_voice_contract import source_voice_contract

def note(at,pitch=60,duration='1',**changes):
 event=dict(kind='note',onset_quarters=str(at),grace_offset_quarters='0',is_grace=False,pitch_midi=pitch,duration_quarters=duration,meter=[4,4]);event.update(changes);return event
class SourceVoiceContractTests(unittest.TestCase):
 def test_unique_repeat_is_not_relabelled_as_bad(self):
  r=source_voice_contract([note(0),note(1)]);self.assertEqual(r['links'][0]['pitch_target'],60);self.assertEqual(r['links'][0]['status'],'unique_source_voice_link');self.assertEqual(r['links'][0]['gap_target'],'0')
 def test_next_chord_preserved_without_highest_note_label(self):
  source=[note(0),note(1,60),note(1,72)];before=copy.deepcopy(source);r=source_voice_contract(source);self.assertEqual(r['groups'][1]['pitches'],[60,72]);self.assertIsNone(r['links'][0]['pitch_target']);self.assertEqual(r['links'][0]['status'],'ambiguous_next_multi_pitch');self.assertEqual(r['raw_events'],before);self.assertEqual(source,before)
 def test_current_chord_does_not_create_scalar_anchor_or_skip(self):
  r=source_voice_contract([note(0,48),note(0,72),note(1),note(2,62)]);self.assertEqual([l['status'] for l in r['links']],['unsupported_current_multi_pitch','unique_source_voice_link','no_further_observed_source_group']);self.assertEqual(r['links'][0]['next_group'],1)
 def test_tie_and_continuation_regions_are_not_new_attacks(self):
  tie=note(0);tie['kind']='tie';r=source_voice_contract([note(0),tie,note(1),note(2,62),note(3,64)]);self.assertEqual(r['links'][0]['status'],'unsupported_tie_region');self.assertEqual(r['links'][1]['status'],'unsupported_tie_region');self.assertEqual(r['links'][2]['status'],'unique_source_voice_link')
 def test_exact_rational_gap_without_quantization(self):
  r=source_voice_contract([note(0,duration='1/3'),note('1/2',62)]);self.assertEqual(r['links'][0]['gap_target'],'1/6')
 def test_overlap_not_cropped_or_repaired(self):
  r=source_voice_contract([note(0,duration='2'),note(1,62)]);self.assertEqual(r['links'][0]['status'],'unsupported_overlap');self.assertIsNone(r['links'][0]['pitch_target'])
 def test_final_group_is_not_a_phrase_end_label(self):
  r=source_voice_contract([note(0)]);self.assertEqual(r['links'][0]['status'],'no_further_observed_source_group');self.assertIsNone(r['links'][0]['pitch_target']);self.assertNotIn('END',r['links'][0])
 def test_microtone_and_grace_are_not_rounded_into_supported(self):
  for event,status in [(note(1,None),'unsupported_non_midi_pitch'),(note(1,62,is_grace=True,grace_offset_quarters='-1/4'),'unsupported_grace_timing')]:
   r=source_voice_contract([note(0),event]);self.assertEqual(r['links'][0]['status'],status)
 def test_meter_change_not_hidden(self):
  r=source_voice_contract([note(0),note(1,62,meter=[3,4])]);self.assertEqual(r['links'][0]['status'],'unsupported_meter_transition')
 def test_rest_and_nonmusic_mark_remain_in_raw_source(self):
  rest=note(1,None,duration='1/2');rest['kind']='rest';bar=note('3/2',None);bar['kind']='bar';source=[note(0),rest,bar,note('3/2',62)];r=source_voice_contract(source);self.assertEqual(r['raw_events'],source);self.assertEqual(r['links'][0]['gap_target'],'1/2')

 def test_orphan_tie_and_out_of_midi_pitch_are_not_hidden(self):
  tie=note('1/2');tie['kind']='tie';r=source_voice_contract([note(0),tie,note(1,62)]);self.assertEqual(r['links'][0]['status'],'unsupported_unmatched_tie_marker');self.assertTrue(r['unmatched_tie_moments'])
  r=source_voice_contract([note(0),note(1,128)]);self.assertEqual(r['links'][0]['status'],'unsupported_non_midi_pitch')
 def test_nonpositive_notation_duration_is_invalid(self):
  with self.assertRaises(ValueError):source_voice_contract([note(0,duration='0'),note(1)])

 def test_grace_between_tie_and_continuation_does_not_hide_tie(self):
  tie=note(0);tie['kind']='tie';r=source_voice_contract([note(0),tie,note(1,62,is_grace=True,grace_offset_quarters='-1/4'),note(1),note(2,64),note(3,65)])
  self.assertTrue(r['groups'][2]['possibly_tied_continuation']);self.assertEqual(r['links'][2]['status'],'unsupported_tie_region')
 def test_midi_zero_is_a_valid_pitch_not_a_missing_label(self):
  r=source_voice_contract([note(0,0),note(1,0)]);self.assertEqual(r['links'][0]['status'],'unique_source_voice_link');self.assertEqual(r['links'][0]['pitch_target'],0);self.assertIsNotNone(r['links'][0]['pitch_target'])
