import unittest,random
from training.source_overlap import SuffixIndex,melody_tokens,audit_match,join_source_windows
class SourceOverlapTest(unittest.TestCase):
 def test_uniform_transposition_and_first_duration_preserved(self):
  notes=[(0,0,60,24,80),(24,0,62,12,80),(42,0,65,24,80)];query=[(a,b,p+5,d,40) for a,b,p,d,v in notes];docs=[dict(work='example',style='test',source_start_key=[0,60],notes=notes)];index=SuffixIndex();index.add_document(0,melody_tokens(notes));r=audit_match(index,docs,query,'exact');self.assertEqual(r['matched_notes'],3);self.assertEqual(r['uniform_pitch_shift'],5);self.assertEqual(r['maximum_duration_difference_ticks'],0)
  changed=[(0,0,65,12,40),query[1],query[2]];self.assertLess(index.longest(melody_tokens(changed))['matched_notes'],3)
 def test_no_match_can_cross_source_document_boundary(self):
  index=SuffixIndex();index.add_document('a',[2]);index.add_document('b',[4]);r=index.longest([2,4]);self.assertEqual(r['matched_transitions'],1)
 def test_repetitive_and_clone_states_agree_with_brute_force(self):
  rng=random.Random(78)
  for _ in range(50):
   docs=[[rng.randrange(4) for _ in range(rng.randrange(1,20))] for _ in range(4)];query=[rng.randrange(4) for _ in range(20)];index=SuffixIndex()
   for i,d in enumerate(docs):index.add_document(i,d)
   expected=0
   for d in docs:
    for a in range(len(d)):
     for b in range(len(query)):
      n=0
      while a+n<len(d) and b+n<len(query) and d[a+n]==query[b+n]:n+=1
      expected=max(expected,n)
   r=index.longest(query);self.assertEqual(r['matched_transitions'],expected)
   if expected:
    self.assertEqual(docs[r['document_id']][r['source_start_edge']:r['source_start_edge']+expected],query[r['query_start_edge']:r['query_start_edge']+expected])
 def test_source_windows_join_only_at_matching_boundary(self):
  a=dict(composition_id='x',style='classical',source_first_key=[0,60],source_target_key=[2,64],note_context=[(0,0,60,24,80),(24,0,62,24,80)],note_target=(48,0,64,24,80));b=dict(composition_id='x',style='classical',source_first_key=[2,64],source_target_key=[4,67],note_context=[(0,0,64,24,80),(24,0,65,24,80)],note_target=(48,0,67,24,80));docs=join_source_windows([b,a]);self.assertEqual(len(docs),1);self.assertEqual([n[0] for n in docs[0]['notes']],[0,24,48,72,96]);self.assertEqual([n[2] for n in docs[0]['notes']],[60,62,64,65,67])
  b['note_context'][0]=(0,0,64,12,80)
  with self.assertRaises(ValueError):join_source_windows([a,b])
 def test_no_transition_does_not_claim_a_match(self):
  index=SuffixIndex();index.add_document(0,[1,2]);self.assertEqual(index.longest([])['matched_notes'],0);self.assertEqual(index.longest([7])['matched_notes'],0)
if __name__=='__main__':unittest.main()
