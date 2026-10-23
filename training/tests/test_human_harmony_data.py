import copy
import unittest
from music21 import stream, meter, note, chord
from training.human_harmony_data import extract, label_at
from training.interval_note_model import dataset

class HumanHarmonyDataTests(unittest.TestCase):
    def score(self):
        s=stream.Score();p=stream.Part();p.partName='Voice'
        m=stream.Measure(number=1);m.append(meter.TimeSignature('4/4'))
        for pitch in (60,64,67,65):m.append(note.Note(pitch,quarterLength=1))
        p.append(m);s.append(p);return s
    def labels(self):
        return [dict(measure=1,quarter_offset=0,key='C major',figure='I')]
    def test_analysis_target_never_enters_input(self):
        a,_=extract(self.score(),self.labels(),'work')
        changed=self.labels();changed[0]['figure']='V7';changed[0]['key']='G major'
        b,_=extract(self.score(),changed,'work')
        self.assertEqual(a[0]['tokens'],b[0]['tokens'])
        self.assertNotEqual(a[0]['auxiliary_target'],b[0]['auxiliary_target'])
        x,*_=dataset(a);xx,*_=dataset(b);self.assertTrue(x.equal(xx))
    def test_target_change_does_not_change_preceding_input(self):
        s=self.score();a,_=extract(s,self.labels(),'work')
        s.parts[0].measure(1).notes[-1].pitch.midi=70
        b,_=extract(s,self.labels(),'work')
        x,*_=dataset(a);xx,*_=dataset(b);self.assertTrue(x[-1].equal(xx[-1]))
        self.assertNotEqual(a[-1]['target_pitch'],b[-1]['target_pitch'])
    def test_unknown_harmony_not_backfilled_from_future(self):
        self.assertIsNone(label_at([dict(quarter_offset=2)],1,4))
        rows,_=extract(self.score(),[],'work')
        self.assertTrue(all(r['auxiliary_target'] is None for r in rows))
    def test_chord_is_not_silently_reduced_to_top_voice(self):
        s=self.score();m=s.parts[0].measure(1);m.remove(m.notes[1]);m.insert(1,chord.Chord([64,67],quarterLength=1))
        rows,_=extract(s,self.labels(),'work')
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['previous_pitch'],67)
        self.assertEqual(rows[0]['target_pitch'],65)
    def test_nonvocal_staff_rejected(self):
        s=self.score();s.parts[0].partName='Piano'
        with self.assertRaises(ValueError):extract(s,self.labels(),'work')
    def test_non_four_four_not_silently_relabelled(self):
        s=self.score();s.parts[0].measure(1).timeSignature=meter.TimeSignature('3/4')
        rows,_=extract(s,self.labels(),'work');self.assertEqual(rows,[])
    def test_compound_meter_keeps_quarter_note_units(self):
        s=stream.Score();p=stream.Part();p.partName='Voice'
        m=stream.Measure(number=1);m.append(meter.TimeSignature('6/8'))
        for pitch in (60,62,64):m.append(note.Note(pitch,quarterLength=1))
        p.append(m);s.append(p)
        rows,_=extract(s,self.labels(),'work',all_meters=True)
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['source_meter'],[6,8])
        from training.interval_note_model import unpack
        from training.tokenizer import TOKENS
        prior,target=unpack(rows[0])
        self.assertEqual(prior[0][3],24)
        self.assertEqual(target[0],24)
        self.assertEqual(TOKENS[rows[0]['tokens'][4]],'METER_6_8')
    def test_meter_change_breaks_observed_context(self):
        s=self.score();m=stream.Measure(number=2);m.append(meter.TimeSignature('3/4'))
        for pitch in (62,65,69):m.append(note.Note(pitch,quarterLength=1))
        s.parts[0].append(m)
        rows,_=extract(s,self.labels(),'work',all_meters=True)
        later=[r for r in rows if r['source_measure']==2]
        self.assertEqual(len(later),2)
        self.assertTrue(all(r['source_context_start']>=4 for r in later))
    def test_pickup_phase_uses_actual_padding_not_target_onset(self):
        s=stream.Score();p=stream.Part();p.partName='Voice'
        pickup=stream.Measure(number=0);pickup.append(meter.TimeSignature('4/4'))
        pickup.append(note.Note(60,quarterLength=1));pickup.paddingLeft=3
        p.append(pickup)
        bar=stream.Measure(number=1)
        for pitch in (62,64,65,67):bar.append(note.Note(pitch,quarterLength=1))
        p.append(bar);s.append(p)
        rows,_=extract(s,self.labels(),'work',all_meters=True,context_notes=64)
        self.assertEqual(rows[0]['observed_timing'][0],[14,72])
