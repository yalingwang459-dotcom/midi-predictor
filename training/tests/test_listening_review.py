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
