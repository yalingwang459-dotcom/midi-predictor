"""Local Basic Pitch ONNX transcription + explicit monophonic candidate selection.

Never changes prediction weights or the source file. A full mix is NOT stem
separation: salience/continuity may select accompaniment and needs human review.
Windowing/timing adapted from Spotify Basic Pitch (Apache-2.0, bundled NOTICE).
"""
import hashlib, math, threading, time
from pathlib import Path

MODEL = Path(__file__).parent/'weights/audio-melody/basic-pitch-0.4.0.onnx'
MODEL_SHA = '2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec'
SR, HOP, WINDOW, OVERLAP = 22050, 256, 43844, 30

def number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(name+'无效')
    return float(value)

def frame_time(frame):
    # Official Basic Pitch frame alignment, including model-window correction.
    return frame*HOP/SR - math.floor(frame/172)*(HOP/SR*(172-WINDOW/HOP)+.0018)

def melody_notes(frames, onsets, seconds, tempo):
    import numpy as np
    # Viterbi path over 88 pitches + silence. These are transcription rules,
    # not composition rules and never used by next-note prediction.
    frames=np.clip(frames,0,1); n=len(frames)
    if not n: return []
    active=frames.max(axis=1)
    emissions=np.concatenate((np.log(np.maximum(frames,.00001)),np.log(np.maximum(1-active,.00001))[:,None]),axis=1)
    # Require salience .25 to enter a note; continuity avoids frame flicker.
    emissions[:,:88][frames<.25]=-16
    distance=np.abs(np.arange(88)[:,None]-np.arange(88)[None,:])
    cost=np.minimum(.9+.05*distance,2.4);np.fill_diagonal(cost,0)
    transition=np.full((89,89),.6);transition[:88,:88]=cost;transition[88,88]=0
    score=emissions[0];back=np.zeros((n,89),np.int16)
    for i in range(1,n):
        choices=score[:,None]-transition
        back[i]=choices.argmax(axis=0);score=choices[back[i],np.arange(89)]+emissions[i]
    path=np.empty(n,np.int16);path[-1]=score.argmax()
    for i in range(n-1,0,-1):path[i-1]=back[i,path[i]]
    notes=[];begin=0
    for end in range(1,n+1):
        pitch=int(path[begin])
        # Same-pitch new attack must be split, not silently merged.
        retrigger=(end<n and pitch<88 and path[end]==pitch and end-begin>=8 and onsets[end,pitch]>.5 and frames[end,pitch]>frames[max(begin,end-3),pitch]+.15 and onsets[end,pitch]>onsets[end-1,pitch] and (end+1==n or onsets[end,pitch]>=onsets[end+1,pitch]))
        if end<n and path[end]==pitch and not retrigger:continue
        start=max(0,frame_time(begin));stop=min(seconds,frame_time(end))
        if pitch<88 and stop-start>=.08 and float(frames[begin:end,pitch].mean())>=.3:
            notes.append(dict(pitch=pitch+21,start_beat=start*tempo/60,duration_beats=(stop-start)*tempo/60,velocity=80))
        begin=end
    return notes

class AudioMelody:
    def __init__(self):self.lock=threading.Lock();self.session=None
    def generate(self,value):
        if not self.lock.acquire(blocking=False):raise ValueError('音频转写正在进行，请稍后重试')
        try:return self._generate(value)
        finally:self.lock.release()
    def _generate(self,value):
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
        started=time.perf_counter()
        tempo=number(value.get('tempo',80),'BPM',20,300)
        numerator=number(value.get('numerator',4),'拍号',1,16)
        denominator=value.get('denominator',4)
        if numerator!=int(numerator) or isinstance(denominator,bool) or denominator not in (2,4,8,16):raise ValueError('拍号无效')
        start=number(value.get('clip_start_seconds',0),'起始秒数',0,86400)
        duration=number(value.get('clip_duration_seconds',30),'片段时长',.1,120)
        raw=value.get('audio_path')
        if not isinstance(raw,str) or not raw or len(raw)>4096:raise ValueError('请选择本机音频文件')
        path=Path(raw)
        if not path.is_absolute() or path.suffix.lower() not in ('.wav','.mp3','.flac','.aiff','.aif'):raise ValueError('支持本机 WAV、MP3、FLAC、AIFF 文件')
        if not path.is_file() or path.stat().st_size>1024**3:raise ValueError('音频不存在或超过1GB，请先裁剪')
        try:
            with sf.SoundFile(str(path)) as source:
                rate=source.samplerate
                if not 8000<=rate<=192000 or not 1<=source.channels<=2:raise ValueError('仅支持8–192kHz单声道或立体声音频')
                offset=int(start*rate)
                if offset>=len(source):raise ValueError('起始位置超出音频长度')
                source.seek(offset);audio=source.read(min(int(duration*rate),len(source)-offset),dtype='float32',always_2d=True).mean(axis=1)
        except (sf.LibsndfileError,RuntimeError) as e:raise ValueError('无法解码音频，请转存 WAV 后重试') from e
        seconds=len(audio)/rate
        if seconds*tempo/60>64*numerator*4/denominator:raise ValueError('片段超出64小节，请缩短时长或调整工程BPM')
        if not len(audio) or not np.isfinite(audio).all() or float(np.max(np.abs(audio)))<1e-5:raise ValueError('音频为空或静音，没有生成音符')
        if rate!=SR:
            divisor=math.gcd(rate,SR);audio=resample_poly(audio,SR//divisor,rate//divisor).astype(np.float32)
        if self.session is None:
            import onnxruntime as ort
            if hashlib.sha256(MODEL.read_bytes()).hexdigest()!=MODEL_SHA:raise ValueError('转写模型校验失败，请重新安装完整更新包')
            options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
            self.session=ort.InferenceSession(str(MODEL),sess_options=options,providers=['CPUExecutionProvider'])
        original=len(audio);audio=np.pad(audio,(OVERLAP*HOP//2,0));hop=WINDOW-OVERLAP*HOP
        outputs=[[],[]]
        for offset in range(0,len(audio),hop):
            window=audio[offset:offset+WINDOW];window=np.pad(window,(0,WINDOW-len(window)))
            predictions=self.session.run(['StatefulPartitionedCall:1','StatefulPartitionedCall:2'],{'serving_default_input_2:0':window[None,:,None].astype(np.float32)})
            for target,result in zip(outputs,predictions):target.append(result[0,15:-15])
        count=int(original*86/SR)
        frames,onsets=[np.concatenate(o)[:count] for o in outputs]
        notes=melody_notes(frames,onsets,seconds,tempo)
        if not notes:raise ValueError('未找到可靠旋律，请选择清晰的独奏或哼唱片段；未生成替代音符')
        if len(notes)>10000:raise ValueError('音符过多，请缩短片段')
        return dict(kind='audio_melody',notes=notes,tempo=tempo,numerator=int(numerator),denominator=denominator,clip_start_seconds=start,clip_duration_seconds=seconds,request_ms=(time.perf_counter()-started)*1000,model=dict(name='Basic Pitch 0.4.0 ONNX',sha256=MODEL_SHA,license='Apache-2.0'),warning='单声部候选草稿；按音高显著性和连续性选线，不是主旋律分离；混音可能含伴奏。按工程BPM换算时间，未自动识别速度；力度固定80。')
