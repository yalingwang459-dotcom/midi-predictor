import copy
import unittest
from training.harmony import plan_harmony,parse_chord,pitch_bias
from training.multitrack_backend import prepare_accompaniment
from training.tests.test_desktop_service import request

class HarmonyTests(unittest.TestCase):
    def test_whole_phrase_preserved_and_transposition(self):
        notes=[]
        for bar,triad in enumerate(((60,64,67),(65,69,72),(67,71,74),(60,64,67))):
            notes.extend(dict(pitch=p,start_beat=bar*4,duration_beats=4,velocity=80) for p in triad)
        before=copy.deepcopy(notes)
        result=plan_harmony(notes,0,16)
        self.assertEqual(result['chords'],['C','F','G','C'])
        shifted=plan_harmony([{**n,'pitch':n['pitch']+2} for n in notes],0,16)
        self.assertEqual(shifted['chords'],['D','G','A','D'])
        self.assertEqual(notes,before)
        self.assertFalse(result['calibrated_probability'])
    def test_user_override_is_used_and_guidance_is_soft(self):
        notes=[dict(pitch=60,start_beat=0,duration_beats=4,velocity=80)]
        plan=plan_harmony(notes,0,4,['Fm'])
        self.assertTrue(plan['user_override']);self.assertEqual(plan['chords'],['Fm'])
        self.assertGreater(pitch_bias(plan,0,'bass',41),pitch_bias(plan,0,'bass',42))
        self.assertEqual(pitch_bias(plan,0,'drums',42),0)
        self.assertTrue(all(abs(pitch_bias(plan,0,'guitar',p))<2 for p in range(128)))
        with self.assertRaises(ValueError):plan_harmony(notes,0,4,['C','G'])
        with self.assertRaises(ValueError):plan_harmony(notes,0,4,['C7'])
        self.assertEqual(parse_chord('Bbm'),(10,'m'))
    def test_region_hold_empty_bar_and_ambiguity(self):
        plan=plan_harmony([dict(pitch=60,start_beat=3,duration_beats=2,velocity=80)],4,12)
        self.assertEqual(plan['bars'][0]['bar'],2)
        self.assertTrue(plan['bars'][1]['empty'])
        self.assertTrue(plan['key_ambiguous'])
        self.assertEqual(len(plan['key_alternatives']),3)
    def test_analysis_does_not_run_either_generative_model(self):
        from training.desktop_service import StudioEngines
        class Never:
            info={}
            def generate(self,value):raise AssertionError('analysis must not sample notes')
        engines=StudioEngines(Never(),Never())
        value=request();value.update(task='analyze_harmony',bars=1)
        result=engines.generate(value)
        self.assertEqual(result['kind'],'harmony');self.assertEqual(len(result['harmony']['chords']),1)
    def test_request_override_and_ab_switch(self):
        value=request();value.update(bars=1,chords=['Dm'],harmony_guidance=False)
        before=copy.deepcopy(value);p=prepare_accompaniment(value)
        self.assertEqual(p['harmony']['chords'],['Dm']);self.assertFalse(p['guided']);self.assertEqual(value,before)
        value['harmony_guidance']='yes'
        with self.assertRaises(ValueError):prepare_accompaniment(value)

if __name__=='__main__':unittest.main()
