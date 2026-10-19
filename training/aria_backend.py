"""Experimental official Aria MLX adapter. Requires macOS Apple Silicon + real weights.
The model continues piano only; it does NOT condition on the other instruments.
"""
import hashlib
import threading
import time
from pathlib import Path


ARIA_REPOSITORY = 'loubb/aria-medium-base'
ARIA_FILENAME = 'model-gen.safetensors'
ARIA_REVISION = '5a1ef36c5007ee10fbe57d61d96725a7244bd2b2'
ARIA_SHA256 = '5e6b07ee2680f0044deea30da613d89b12e3e30d012d1812b388d6b8d8306c90'
ARIA_BYTES = 2634170640


class AriaMLXSamplingModel:
    """Bridge the pinned sampler to its model's required cache slice bounds.

    Upstream prefill/decode pass offset but omit max_kv_pos. The inner
    Transformer nevertheless slices with max_kv_pos + 1, so None crashes.
    Keep original weights/attention; supply the last actual cache position.
    """
    def __init__(self, model):
        self.model = model

    def eval(self):
        return self.model.eval()

    def setup_cache(self, **kwargs):
        return self.model.setup_cache(**kwargs)

    def __call__(self, idxs, input_pos, offset, max_kv_pos=None, pad_idxs=None):
        if input_pos.ndim != 1 or input_pos.size == 0:
            raise ValueError('Aria缓存位置为空或维度错误')
        last = int(input_pos[-1].item())
        bound = last if max_kv_pos is None else int(max_kv_pos.item() if hasattr(max_kv_pos, 'item') else max_kv_pos)
        if last < 0 or bound < last:
            raise ValueError('Aria缓存边界早于当前音符位置')
        offset = int(offset.item() if hasattr(offset, 'item') else offset)
        return self.model(idxs=idxs, input_pos=input_pos, offset=offset,
                          max_kv_pos=bound, pad_idxs=pad_idxs)


def hash_file(path):
    checksum=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024),b''):
            checksum.update(block)
    return checksum.hexdigest()


def download_checkpoint(cache):
    """Resolve official revision, require its SHA256 metadata, verify actual bytes."""
    import re
    from huggingface_hub import hf_hub_download, hf_hub_url, get_hf_file_metadata
    repository=ARIA_REPOSITORY
    filename=ARIA_FILENAME
    revision=ARIA_REVISION
    if not re.fullmatch('[0-9a-f]{40}',revision or ''):
        raise ValueError('未获得不可变模型版本，停止下载')
    meta=get_hf_file_metadata(hf_hub_url(repository,filename,revision=revision))
    if not isinstance(meta.size,int) or not 0<meta.size<=8*1024**3:
        raise ValueError('官方权重大小未知或超出8GB限制，停止下载')
    expected=(meta.etag or '').strip('"')
    if not re.fullmatch('[0-9a-f]{64}',expected):
        raise ValueError('权重源未提供可验证的SHA256，停止下载')
    if expected != ARIA_SHA256 or meta.size != ARIA_BYTES:
        raise ValueError('官方文件元数据与已核实版本不符，停止下载')
    print(f'准备获取官方 Aria 钢琴权重，大小 {meta.size} 字节；缓存可复用，不会训练。',flush=True)
    path=hf_hub_download(repository,filename,revision=revision,cache_dir=str(cache))
    if hash_file(path)!=expected:
        raise ValueError('音乐权重校验失败，停止加载')
    return path,revision


def region_notes(events, start, end):
    """Crop generated notes to the explicitly requested region, not original notes."""
    notes=[]
    for note in events:
        if note['start_beat'] < start-1e-6 or note['start_beat']>=end-1e-6:
            continue
        n=dict(note)
        n['duration_beats']=min(n['duration_beats'],end-n['start_beat'])
        if n['duration_beats']>0:
            notes.append(n)
    notes.sort(key=lambda n:(n['start_beat'],n['pitch']))
    if not notes or len(notes)>128:
        raise ValueError('Aria没有在请求区间产生可用续写，或音符超过128个；原曲未改动')
    ends={}
    for n in notes:
        if ends.get(n['pitch'],-1)>n['start_beat']+1e-6:
            raise ValueError('Aria产生了同音高重叠，请重新生成；没有自动删改音符')
        ends[n['pitch']]=n['start_beat']+n['duration_beats']
    return notes


class AriaEngine:
    def __init__(self,path,revision=None):
        import platform
        if platform.system()!='Darwin' or platform.machine()!='arm64':
            raise ValueError('此 Aria 后端需要 Apple Silicon Mac；未回退到随机或聊天模型')
        checksum=hash_file(path)
        if checksum != ARIA_SHA256:
            raise ValueError('权重不是已核实的 Aria model-gen.safetensors；没有加载或保留随机参数')
        from aria.run import _load_inference_model_mlx
        from ariautils.tokenizer import AbsTokenizer
        # Strict loading: missing parameters must fail rather than keep initialized values.
        self.model=_load_inference_model_mlx(str(path),'medium',strict=True)
        self.tokenizer=AbsTokenizer()
        self.info={'ready':True,'model':'aria-medium-gen','sha256':checksum, 'repository':ARIA_REPOSITORY, 'filename':ARIA_FILENAME,
                   'revision':revision,'trained_steps':None,'device':'mlx','capabilities':['solo_piano_continuation'],
                   'music_quality_verified':False}
        self.lock=threading.Lock()

    def generate(self,value):
        from .desktop_service import prepare_request
        # Validate the whole request first; preserve all tracks in the application.
        prepared=prepare_request(value,solo=True)
        selected=next(t for t in value['project']['tracks'] if t['id']==value['selected_track_id'])
        if selected['instrument']!='piano':
            raise ValueError('Aria本版仅支持钢琴声部续写，请选择钢琴轨；不伪装成多乐器编曲')
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('音乐模型忙，请等待当前生成完成')
        try:
            return self._generate(value,selected,prepared)
        finally:
            self.lock.release()

    def _generate(self,value,selected,prepared):
        import tempfile
        import mido
        import mlx.core as mx
        from ariautils.midi import MidiDict
        from aria.inference import get_inference_prompt
        from aria.inference.sample_mlx import sample_batch
        started=time.perf_counter()
        tempo=value['project']['tempo']
        # Normalize the first observed onset ourselves; tokenizer configuration
        # may trim leading silence. Match detokenized prompt to measure that shift.
        source=[n for n in selected['notes'] if n['start_beat']<prepared['start'] and n['start_beat']+n['duration_beats']>prepared['context_start']]
        origin=max(0,min(n['start_beat'] for n in source))
        midi=mido.MidiFile(ticks_per_beat=960)
        track=mido.MidiTrack([mido.MetaMessage('set_tempo',tempo=mido.bpm2tempo(tempo)),mido.Message('program_change',program=0)])
        midi.tracks.append(track)
        changes=[]
        for n in source:
            a=max(0,round((n['start_beat']-origin)*960))
            b=round((min(prepared['start'],n['start_beat']+n['duration_beats'])-origin)*960)
            if b>a:
                changes.extend([(a,1,mido.Message('note_on',note=n['pitch'],velocity=n['velocity'])),(b,0,mido.Message('note_off',note=n['pitch']))])
        last=0
        for tick,_,event in sorted(changes,key=lambda x:(x[0],x[1])):
            track.append(event.copy(time=tick-last));last=tick
        with tempfile.TemporaryDirectory(prefix='studio-aria-') as directory:
            prompt_path=Path(directory)/'condition.mid';midi.save(prompt_path)
            prompt=get_inference_prompt(MidiDict.from_midi(str(prompt_path)),self.tokenizer,
                                        prompt_len_ms=(prepared['start']-origin)*60/tempo*1000)
            if len(prompt)>7000:
                raise ValueError('钢琴上下文过长，拒绝静默截断')
            mx.random.seed(prepared['seed'])
            tokens=sample_batch(model=AriaMLXSamplingModel(self.model),tokenizer=self.tokenizer,prompt=prompt,num_variations=1,
                                max_new_tokens=512,temp=.95,force_end=False,min_p=.035)[0]
            if tokens[:len(prompt)]!=prompt:
                raise ValueError('模型改变了条件前缀，结果未使用')
            # Inspect only newly emitted notes using a multiset of the decoded prompt.
            from collections import Counter
            def decode(seq,name):
                path=Path(directory)/name
                self.tokenizer.detokenize(seq).to_midi().save(str(path))
                # mido iteration converts the generated tempo map to absolute seconds.
                file=mido.MidiFile(path); now=0; active={}; notes=[]
                for msg in file:
                    now+=msg.time
                    if msg.type=='note_on' and msg.velocity>0:
                        key=(msg.channel,msg.note)
                        if key in active: raise ValueError('Aria MIDI同音重叠，无法无损转换')
                        active[key]=(now,msg.velocity)
                    elif msg.type=='note_off' or (msg.type=='note_on' and msg.velocity==0):
                        key=(msg.channel,msg.note)
                        if key in active:
                            a,velocity=active.pop(key)
                            if now>a: notes.append(dict(pitch=msg.note,start_beat=a*tempo/60,duration_beats=(now-a)*tempo/60,velocity=velocity))
                if active: raise ValueError('Aria生成了不完整音符')
                return sorted(notes,key=lambda n:(n['start_beat'],n['pitch']))
            before=decode(prompt,'prompt-decoded.mid')
            after=decode(tokens,'generated.mid')
            if not before: raise ValueError('钢琴条件无法编码')
            shift=origin-before[0]['start_beat']
            key=lambda n:(n['pitch'],round(n['start_beat'],5),round(n['duration_beats'],5),n['velocity'])
            observed=Counter(key(n) for n in before); new=[]
            for note in after:
                ident=key(note)
                if observed[ident]: observed[ident]-=1
                else: new.append({**note,'start_beat':note['start_beat']+shift})
            if any(observed.values()): raise ValueError('条件 MIDI 解码不一致，结果未使用')
            notes=region_notes(new,prepared['start'],prepared['end'])
        return {'track_id':selected['id'],'notes':notes,'start_beat':prepared['start'],'end_beat':prepared['end'],
                'context_track_ids':[selected['id']],'model':self.info,
                'timing':{'total_ms':(time.perf_counter()-started)*1000},
                'region_crop':'new notes cropped to requested bar; original score untouched',
                'music_quality_verified':False}
