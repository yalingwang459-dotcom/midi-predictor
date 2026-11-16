import copy,unittest,torch
from training.expanded_training_data import admit_sources,shared_vocab,tensorize,expand_state
from training.causal_attack_examples import next_attack_examples
from training.tests.test_causal_tie_attacks import n
from training.observed_attack_progress import ObservedProgressModel
class ExpandedTrainingTests(unittest.TestCase):
 def line(self):return dict(line='w:lead',group='train',split='train_candidate',**next_attack_examples([dict(n(i,60+i*2),bar_position_quarters=str(i%4),bar_number=i//4+1) for i in range(3)],'w'))
 def test_reserved_groups_and_bad_successors_rejected(self):
  line=self.line()
  with self.assertRaises(ValueError):admit_sources([line],{'train'})
  line['rows'][0]['target']['pitch']=99
  with self.assertRaises(ValueError):admit_sources([line],set())
 def test_training_only_vocab_prefix_and_no_mutation(self):
  old=dict(durations=['1/2'],waits=['0']);before=copy.deepcopy(old);v,d=shared_vocab(old,['1/2'],[self.line()]);self.assertEqual(old,before);self.assertEqual(v['durations'],['1/2','1']);self.assertEqual(d,['1/2','1']);self.assertEqual(v['waits'],['0'])
 def test_tensorization_has_all_source_queries(self):
  line=self.line();v,d=shared_vocab(dict(durations=['1/2'],waits=['0']),['1/2'],[line]);x=tensorize(admit_sources([line],set()),v,d)[0];self.assertEqual(len(x['seq']['pitch']),2);self.assertEqual(x['batch']['labels'].shape,(2,4))
 def test_only_timing_heads_expand_and_old_logits_exact(self):
  a=ObservedProgressModel(2,2,2,False);b=ObservedProgressModel(3,4,5,False);b.load_state_dict(expand_state(a.state_dict(),b));state=a.state_dict();other=b.state_dict()
  for k,x in state.items():self.assertTrue(torch.equal(x,other[k] if x.shape==other[k].shape else other[k][:len(x)]))
  for k in ['heads.2.weight','heads.2.bias','heads.3.weight','heads.4.bias']:self.assertEqual(float(other[k][len(state[k]):].abs().sum()),0)
  with self.assertRaises(ValueError):expand_state(a.state_dict(),ObservedProgressModel(1,2,2,False))
if __name__=='__main__':unittest.main()
