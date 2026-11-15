"""Real ONNX/decode tests; no mock inference or fabricated fallback notes."""
import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from .audio_melody import AudioMelody,melody_notes,MODEL_SHA,frame_time


def write_fixture(path,rate=44100):
    chunks=[]
    for pitch in (60,64,67,67,62):
        t=np.arange(int(rate*.5))/rate;f=440*2**((pitch-69)/12)
        env=np.minimum(t/.015,1)*np.minimum((.5-t)/.06,1)
        wave=sum(np.sin(2*np.pi*f*k*t)/k for k in range(1,5))*.15*env
        chunks.extend((wave,np.zeros(int(rate*.13))))
    sf.write(str(path),np.concatenate(chunks),rate)

class AudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.engine=AudioMelody()
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.path=self.root/'旋律.wav';write_fixture(self.path)
    def tearDown(self):self.tmp.cleanup()
    def generate(self,**kwargs):return self.engine.generate(dict(audio_path=str(self.path),**kwargs))
    def test_real_melody_and_repeated_attacks_not_merged_or_invented(self):
        before=hashlib.sha256(self.path.read_bytes()).hexdigest();r=self.generate(tempo=120)
        self.assertEqual([n['pitch'] for n in r['notes']],[60,64,67,67,62]);self.assertEqual(r['model']['sha256'],MODEL_SHA)
        for i,n in enumerate(r['notes']):self.assertAlmostEqual(n['start_beat']/2,i*.63,delta=.055);self.assertAlmostEqual(n['duration_beats']/2,.5,delta=.09)
        self.assertEqual(before,hashlib.sha256(self.path.read_bytes()).hexdigest())
    def test_mp3_stereo_and_48000_resampling(self):
        wav=self.root/'source.wav';write_fixture(wav,48000);x,rate=sf.read(wav);mp3=self.root/'输入.mp3'
        sf.write(mp3,np.column_stack((x,x)),rate,format='MP3')
        r=self.engine.generate(dict(audio_path=str(mp3)))
        self.assertEqual([n['pitch'] for n in r['notes']],[60,64,67,67,62])
    def test_clip_offset_and_no_whole_song_loading(self):
        r=self.generate(clip_start_seconds=1.26,clip_duration_seconds=1.26)
        self.assertEqual([n['pitch'] for n in r['notes']],[67,67]);self.assertAlmostEqual(r['clip_duration_seconds'],1.26,places=3)
    def test_silence_is_error_not_random_notes(self):
        sf.write(self.path,np.zeros(44100),44100)
        with self.assertRaisesRegex(ValueError,'静音'):self.generate()
    def test_invalid_input_and_project_bounds(self):
        for args in (dict(tempo=float('nan')),dict(clip_duration_seconds=121),dict(clip_start_seconds=-1),dict(clip_start_seconds=999),dict(denominator=True),dict(numerator=3.5),dict(clip_duration_seconds=True)):
            with self.subTest(args=args),self.assertRaises(ValueError):self.generate(**args)
        sf.write(self.path,np.zeros(44100*40),44100)
        with self.assertRaisesRegex(ValueError,'64小节'):self.generate(tempo=300,numerator=1,denominator=16,clip_duration_seconds=30)
    def test_corrupt_audio_and_missing_file(self):
        self.path.write_bytes(b'not audio')
        with self.assertRaisesRegex(ValueError,'解码'):self.generate()
        self.path.unlink()
        with self.assertRaisesRegex(ValueError,'不存在'):self.generate()
    def test_continuity_rules_and_same_pitch_reattack(self):
        a=np.zeros((80,88),np.float32);o=a.copy();a[:,39]=.9
        self.assertEqual(len(melody_notes(a,o,1,80)),1)
        a[29:32,39]=.3;o[32,39]=.9
        self.assertEqual(len(melody_notes(a,o,1,80)),2)
        a[:]=0;self.assertEqual(melody_notes(a,o,1,80),[])
    def test_concurrency_error(self):
        self.engine.lock.acquire()
        try:
            with self.assertRaisesRegex(ValueError,'正在进行'):self.generate()
        finally:self.engine.lock.release()
if __name__=='__main__':unittest.main()
