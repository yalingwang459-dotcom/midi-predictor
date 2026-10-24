import copy,unittest
import torch
from training.single_note_training import samples
from training.tokenizer import tid
from training.teacher_next_pitch import context_events,predict_pitch
from training.pitch_distillation import absolute_pitch_logits,teacher_kl

class PitchDistillationTests(unittest.TestCase):
    def row(self,n=4,spacing=.5,duration=.5):
        notes=[dict(pitch=60+i,start_beat=i*spacing,duration_beats=duration,velocity=80) for i in range(n)]
        r=list(samples(notes,'work',context_notes=64,trim_context=True))[-1]
        r['observed_timing']=[[14,round(t*24)%96] for t in r['source_context_onsets']]
        return r
    def test_teacher_inputs_ignore_actual_target_pitch_and_time(self):
        a=self.row();b=copy.deepcopy(a)
        b['tokens'][b['target_start']+2]=tid('PITCH_90');b['tokens'][b['target_start']]=tid('POS_70')
        b['source_target_start']=100;b['target_pitch']=90
        self.assertEqual(context_events(a),context_events(b))
        b['tokens']=b['tokens'][:b['target_start']]+[tid('EOS')]
        self.assertEqual(context_events(a),context_events(b)) # teacher does not even parse future target tokens
    def test_observed_meter_and_phase_are_preserved(self):
        r=self.row()
        for t in r['observed_timing']:
            t[0]=23 # 6/8, n-1=5; denom index2
            t[1]=(t[1]+24)%72
        events,_,_=context_events(r)
        self.assertEqual(events[0],['time_signature',0,0,0,5,2])
        self.assertEqual(events[3][1:3],[1,0])
    def test_unmasked_context_padding_not_allowed(self):
        with self.assertRaisesRegex(ValueError,'exact context lengths'):
            predict_pitch(None,[self.row(3),self.row(4)])
    def test_coarse_teacher_grid_does_not_clip_observed_overlap(self):
        r=self.row(4,1/24,1/24)
        with self.assertRaisesRegex(ValueError,'quantization overlaps'):context_events(r)
    def test_interval_logits_map_to_absolute_pitches_and_keep_gradient(self):
        student=torch.zeros((2,255),requires_grad=True);last=torch.tensor([60,79])
        absolute=absolute_pitch_logits(student,last)
        absolute[:,64].sum().backward()
        self.assertEqual(student.grad[0,131],1);self.assertEqual(student.grad[1,112],1)
    def test_equal_distributions_zero_kl_and_teacher_detached(self):
        student=torch.linspace(-1,1,255)[None,:].requires_grad_();last=torch.tensor([60])
        teacher=absolute_pitch_logits(student.detach(),last).clone().requires_grad_()
        loss=teacher_kl(student,last,teacher,2.);self.assertLess(abs(float(loss.detach())),1e-5)
        loss.backward();self.assertIsNone(teacher.grad)
        with self.assertRaises(ValueError):teacher_kl(student,last,teacher,0.)
