import unittest
import torch
from training.phrase_distance_data import paired_spans,distance_label
from training.phrase_distance_model import PhraseDistanceModel
from training.temporal_note_model import features

class PhraseDistanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def bars(self,next_value='2'):
        return [dict(mc='1',quarterbeats='0',duration_qb='4',next=next_value,repeats=''),
                dict(mc='2',quarterbeats='4',duration_qb='4',next='3',repeats='')]
    def marker(self,mc,onset,at,marker):
        return dict(mc=str(mc),mc_onset=str(onset),quarterbeats=str(at),phraseend=marker)
    def test_paired_and_shared_boundary_distances(self):
        labels=[self.marker(1,0,0,'{'),self.marker(2,0,4,'}{'),self.marker(2,1,8,'}')]
        spans,_=paired_spans(labels,self.bars())
        self.assertEqual(spans,[(0.,4.),(4.,8.)])
        self.assertEqual(distance_label(spans,4),0)
        self.assertEqual(distance_label(spans,5),2)
        self.assertEqual(distance_label(spans,7),1)
        self.assertEqual(distance_label(spans,10),-100)
    def test_nested_open_not_fabricated_as_complete_phrase(self):
        labels=[self.marker(1,0,0,'{'),self.marker(1,.5,2,'{'),self.marker(2,0,4,'}')]
        spans,issues=paired_spans(labels,self.bars())
        self.assertEqual(spans,[]);self.assertEqual(issues['nested_open_quarantined'],1)
    def test_navigation_branch_cannot_be_crossed(self):
        labels=[self.marker(1,0,0,'{'),self.marker(2,1,8,'}')]
        spans,issues=paired_spans(labels,self.bars('1, 2'))
        self.assertEqual(spans,[]);self.assertEqual(issues['navigation_crossing_quarantined'],1)
    def test_unknown_time_breaks_pairing(self):
        labels=[self.marker(1,0,0,'{'),self.marker(2,0,'','}'),self.marker(3,0,8,'}')]
        spans,_=paired_spans(labels,self.bars());self.assertEqual(spans,[])
    def test_conflicting_marker_resets_pairing(self):
        labels=[self.marker(1,0,0,'{'),self.marker(2,0,4,'}'),self.marker(2,0,4,'{')]
        spans,_=paired_spans(labels,self.bars());self.assertEqual(spans,[])
    def test_future_distance_is_not_model_input(self):
        x=torch.tensor([features([(0,0,60,12,80),(12,0,64,12,80)],[[14,0],[14,12]])])
        self.assertNotEqual(distance_label([(0,4)],2),distance_label([(0,12)],2))
        model=PhraseDistanceModel().eval()
        with torch.inference_mode():a=model(x);b,aux=model(x,return_labels=True)
        self.assertTrue(all(p.equal(q) for p,q in zip(a,b)));self.assertEqual(aux[0].shape[-1],4)
    def test_mixed_unknown_and_known_times_quarantine_whole_marker_measure(self):
        labels=[self.marker(1,0,0,'{'),self.marker(1,.25,'','}'),self.marker(1,.5,2,'}')]
        spans,_=paired_spans(labels,self.bars());self.assertEqual(spans,[])
