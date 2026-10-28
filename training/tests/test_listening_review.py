import unittest
from training.listening_review import preference_pairs

class ListeningReviewTests(unittest.TestCase):
 def payload(self,ratings):return dict(schema='midi-listening-v40',cases=[dict(id='case-1',ratings=ratings)])
 def test_unknown_is_not_rejected(self):
  r=preference_pairs(self.payload(dict(A='natural',B='unnatural',C='unsure')),['case-1'])
  self.assertEqual(r['pairs'],[dict(case='case-1',preferred='A',rejected='B')])
 def test_no_forced_labels_for_all_natural_bad_or_unsure(self):
  for label in ('natural','unnatural','unsure'):
   self.assertEqual(preference_pairs(self.payload(dict.fromkeys('ABC',label)),['case-1'])['pairs'],[])
 def test_can_prefer_any_letter_without_origin_assumption(self):
  r=preference_pairs(self.payload(dict(A='unnatural',B='natural',C='natural')),['case-1'])
  self.assertEqual([(p['preferred'],p['rejected']) for p in r['pairs']],[('B','A'),('C','A')])
 def test_missing_duplicate_wrong_schema_rejected(self):
  p=self.payload(dict.fromkeys('ABC','unsure'))
  for bad,ids in ((dict(p,schema='other'),['case-1']),(p,['case-2']),(dict(p,cases=p['cases']*2),['case-1'])):
   with self.assertRaises(ValueError):preference_pairs(bad,ids)
 def test_missing_or_invalid_label_rejected(self):
  for ratings in (dict(A='natural'),dict(A='good',B='unsure',C='unsure')):
   with self.assertRaises(ValueError):preference_pairs(self.payload(ratings),['case-1'])

class PitchOnlyReviewTests(unittest.TestCase):
 def test_two_candidate_schema_keeps_unknown_and_old_schema_strict(self):
  payload=dict(schema='midi-listening-v43',cases=[dict(id='v43-1',ratings=dict(A='natural',B='unnatural'))])
  result=preference_pairs(payload,['v43-1'],schema='midi-listening-v43',letters='AB')
  self.assertEqual(result['pairs'],[dict(case='v43-1',preferred='A',rejected='B')])
  with self.assertRaises(ValueError):preference_pairs(payload,['v43-1'])
  payload['cases'][0]['ratings']['C']='unsure'
  with self.assertRaises(ValueError):preference_pairs(payload,['v43-1'],schema='midi-listening-v43',letters='AB')
 def test_malformed_ids_and_top_level_rejected(self):
  for payload in ([],dict(schema='midi-listening-v40',cases=[dict(id=[],ratings={})])):
   with self.assertRaises(ValueError):preference_pairs(payload,['case-1'])

class CohortFreezeTests(unittest.TestCase):
 def test_incomplete_labels_can_be_refined_before_lock(self):
  import tempfile,json
  from pathlib import Path
  from training.listening_review import store_feedback_cohorts
  with tempfile.TemporaryDirectory() as folder:
   first={'fit':{'status':'unsure'},'gate':{'status':'unsure'}}
   second={'fit':{'status':'complete'},'gate':{'status':'complete'}}
   self.assertFalse(store_feedback_cohorts(folder,first,False))
   self.assertFalse(store_feedback_cohorts(folder,second,False))
   self.assertEqual(json.loads((Path(folder)/'fit-labels.json').read_text()),second['fit'])
 def test_locked_labels_cannot_be_silently_changed(self):
  import tempfile,json
  from pathlib import Path
  from training.listening_review import store_feedback_cohorts
  with tempfile.TemporaryDirectory() as folder:
   original={'fit':{'A':'natural'},'gate':{'A':'unnatural'}}
   self.assertTrue(store_feedback_cohorts(folder,original,True))
   self.assertTrue(store_feedback_cohorts(folder,original,True))
   with self.assertRaises(ValueError):store_feedback_cohorts(folder,{'fit':{'A':'unnatural'},'gate':original['gate']},True)
   self.assertEqual(json.loads((Path(folder)/'fit-labels.json').read_text()),original['fit'])
