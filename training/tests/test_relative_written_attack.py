import unittest,torch
from training.relative_written_attack import representation_features,MatchedWrittenAttackModel,masked_heads

def t(p):return dict(role='note',pitch=p,written_duration_quarters='1')
class RelativeWritten(unittest.TestCase):
 def test_transposition_invariant_inputs(self):
  self.assertEqual(representation_features([t(60),t(64),t(62)],'relative'),representation_features([t(65),t(69),t(67)],'relative'))
  self.assertNotEqual(representation_features([t(60)],'absolute'),representation_features([t(65)],'absolute'))
 def test_anchor_is_observed_not_future(self):
  prefix=[t(60),t(62)];self.assertEqual(representation_features(prefix,'relative')[-1][0],127)
  self.assertEqual(representation_features(prefix,'relative',True),representation_features([t(62)],'relative'))
 def test_rest_distinct_from_octave_or_repeat(self):
  rest=dict(role='rest',pitch=None,written_duration_quarters='1/2');x=representation_features([t(60),rest,t(60)],'relative');self.assertEqual(x[1][0],255);self.assertEqual(x[2][0],127)
 def test_only_physical_bounds_masked(self):
  torch.manual_seed(1);m=MatchedWrittenAttackModel(3,3);x=torch.tensor([representation_features([t(0)],'relative')]);z=masked_heads(m,x,torch.tensor([1]),torch.tensor([0]),'relative')[0]
  self.assertTrue((z[0,:127]==-1e9).all());self.assertTrue((z[0,127:]!=-1e9).all())
if __name__=='__main__':unittest.main()
