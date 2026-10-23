import unittest
import torch
from training.single_note_training import samples
from training.temporal_note_model import dataset
from training.lookahead_note_model import future_labels,LookaheadNoteModel

class LookaheadNoteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def rows(self,pitches=(60,62,64,65,67),boundaries=()):
        notes=[dict(pitch=p,start_beat=i,duration_beats=.5,velocity=80) for i,p in enumerate(pitches)]
        rows=list(samples(notes,'w',context_notes=64,trim_context=True,boundaries=boundaries))
        for r in rows:r['observed_timing']=[[14,round(t*24)%96] for t in r['source_context_onsets']]
        return rows
    def test_true_second_to_fourth_pitches(self):
        labels=future_labels(self.rows())
        self.assertEqual(labels[0].tolist(),[131,132,134])
        self.assertEqual(labels[-1].tolist(),[-100]*3)
    def test_never_cross_reset_or_missing_performed_note(self):
        rows=self.rows(boundaries=[3]);labels=future_labels(rows)
        self.assertEqual(labels[1].tolist(),[-100]*3)
        rows=self.rows();rows.pop(1)
        self.assertEqual(future_labels(rows)[0].tolist(),[-100]*3)
    def test_future_change_only_changes_output_supervision(self):
        a=self.rows();b=self.rows((60,62,70,65,67))
        xa,*_=dataset(a,64);xb,*_=dataset(b,64)
        self.assertTrue(xa[0].equal(xb[0]))
        self.assertNotEqual(future_labels(a)[0].tolist(),future_labels(b)[0].tolist())
    def test_auxiliary_option_does_not_change_next_note(self):
        model=LookaheadNoteModel().eval();x,*_=dataset(self.rows(),64)
        with torch.inference_mode():a=model(x);b,future=model(x,return_future=True)
        self.assertTrue(all(p.equal(q) for p,q in zip(a,b)))
        self.assertEqual([tuple(t.shape) for t in future],[(4,255)]*3)
