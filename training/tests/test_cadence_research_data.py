import unittest
import torch
from training.cadence_research_data import extract,target_labels
from training.cadence_note_model import CadenceNoteModel
from training.temporal_note_model import dataset

class CadenceResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def fixture(self):
        bars=[dict(mc='1',quarterbeats='0',duration_qb='4',timesig='4/4',repeats='',next='2')]
        notes=[dict(mc='1',staff='1',voice='1',quarterbeats=str(i),duration_qb='1',mc_onset=str(i/4),mn_onset=str(i/4),midi=str(p),tied='',gracenote='') for i,p in enumerate((60,62,64,65))]
        return notes,bars
    def test_blank_annotations_remain_unknown(self):
        self.assertEqual(target_labels([dict(mc='1',mc_onset='0',cadence='',phraseend='')],'1',0),[-100,-100])
    def test_exact_annotation_only_and_conflict_unknown(self):
        labels=[dict(mc='1',mc_onset='1/4',cadence='PAC',phraseend='}')]
        self.assertEqual(target_labels(labels,'1',.25),[0,1])
        self.assertEqual(target_labels(labels,'1',.5),[-100,-100])
        labels.append(dict(mc='1',mc_onset='1/4',cadence='HC',phraseend='}'))
        self.assertEqual(target_labels(labels,'1',.25),[-100,1])
    def test_polyphonic_component_is_wholly_dropped(self):
        notes,bars=self.fixture();other=dict(notes[1]);other['midi']='70';notes.append(other)
        rows,_=extract(notes,bars,[],'work')
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['previous_pitch'],64)
    def test_tie_does_not_leave_arbitrary_chord_member(self):
        notes,bars=self.fixture();notes[1]['tied']='1'
        rows,_=extract(notes,bars,[],'work');self.assertEqual(rows,[])
    def test_annotation_output_not_input(self):
        notes,bars=self.fixture();a,_=extract(notes,bars,[],'work')
        labels=[dict(mc='1',mc_onset='1/4',cadence='HC',phraseend='}')]
        b,_=extract(notes,bars,labels,'work');x,*_=dataset(a,64);xx,*_=dataset(b,64)
        self.assertTrue(x.equal(xx));self.assertNotEqual(a[0]['cadence_targets'],b[0]['cadence_targets'])
        model=CadenceNoteModel().eval()
        with torch.inference_mode():first=model(x);second,aux=model(x,return_labels=True)
        self.assertTrue(all(p.equal(q) for p,q in zip(first,second)));self.assertEqual([z.shape[-1] for z in aux],[5,3])
