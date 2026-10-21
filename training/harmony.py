"""Inspectable triad planning over the entire requested melody, not a style model.
Scores are heuristic evidence, never calibrated chord probabilities. No notes are
created here. Melody remains untouched; decoding can softly prefer this plan.
"""
import math
import re
from itertools import permutations

NAMES=('C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B')
QUALITIES={'':(0,4,7),'m':(0,3,7),'dim':(0,3,6)}
MAJOR=(0,2,4,5,7,9,11)
MINOR=(0,2,3,5,7,8,10)
CHORDS=[(root,quality) for root in range(12) for quality in QUALITIES]


def chord_name(chord):return NAMES[chord[0]]+chord[1]
def tones(chord):return {(chord[0]+i)%12 for i in QUALITIES[chord[1]]}
def parse_chord(name):
    match=re.fullmatch(r'([A-G])([#b]?)(m|dim)?',name.strip())
    if not match:raise ValueError('和弦仅支持 C、F#m、Bb、Bdim 等三和弦名称')
    root={'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}[match[1]]
    return ((root+{'':0,'#':1,'b':-1}[match[2]])%12,match[3] or '')


def _weights(notes,start,end):
    weights=[0.0]*12
    for n in notes:
        a=max(start,n['start_beat']);b=min(end,n['start_beat']+n['duration_beats'])
        if b<=a:continue
        # Duration plus a metrical attack bonus; crossing notes retain duration.
        accent=0.0
        if start<=n['start_beat']<end:
            beat=n['start_beat']%4
            accent=.8 if abs(beat)<.08 else .4 if abs(beat-2)<.08 else .1
        weights[n['pitch']%12]+=b-a+accent
    return weights


def _transition(a,b):
    if a==b:return .14
    ta=sorted(tones(a));tb=sorted(tones(b))
    distance=min(sum(min(abs(x-y),12-abs(x-y)) for x,y in zip(ta,p)) for p in permutations(tb))/3
    # Small voice-leading cost and a mild dominant-to-tonic preference.
    return -.08*distance+(.18 if (a[0]-b[0])%12==7 and a[1]=='' else 0)


def plan_harmony(notes,start,end,overrides=None):
    count=round((end-start)/4)
    if count not in (1,2,4):raise ValueError('和声分析支持1、2或4小节')
    if overrides is not None:
        if not isinstance(overrides,list) or len(overrides)!=count or any(not isinstance(x,str) for x in overrides):
            raise ValueError('指定和弦须与编配小节数一致，每小节一个')
        chosen=[parse_chord(x) for x in overrides]
    else:chosen=None
    whole=_weights(notes,start,end)
    if not sum(whole):raise ValueError('所选区域没有旋律，无法分析和声')
    key_candidates=[]
    for root in range(12):
        for mode,intervals in [('major',MAJOR),('minor',MINOR)]:
            scale={(root+i)%12 for i in intervals}
            score=sum(w*(1 if pc in scale else -1.3) for pc,w in enumerate(whole))
            score+=whole[root]*.12+whole[(root+7)%12]*.06
            key_candidates.append((score,root,mode,scale))
    key_candidates.sort(key=lambda x:x[0],reverse=True)
    best,root,mode,scale=key_candidates[0]
    bars=[];local=[]
    for bar in range(count):
        weights=_weights(notes,start+bar*4,start+(bar+1)*4);total=sum(weights)
        scores=[]
        for chord in CHORDS:
            pcs=tones(chord)
            support=sum(weights[x] for x in pcs)/max(total,1e-9)
            diatonic=len(pcs&scale)/3
            scores.append(2.8*support+.32*diatonic+(.10 if chord[0]==root else 0))
        local.append(scores)
        ranked=sorted(range(len(CHORDS)),key=lambda i:scores[i],reverse=True)[:3]
        bars.append(dict(bar=int(start/4)+bar+1,start_beat=start+bar*4,
            evidence=[dict(pitch_class=NAMES[i],weight=round(w,3)) for i,w in enumerate(weights) if w],
            candidates=[dict(chord=chord_name(CHORDS[i]),score=round(scores[i],3)) for i in ranked],
            empty=total==0))
    # Dynamic programming considers all bars, instead of greedily fitting each attack.
    path_scores=local[0][:];paths=[[i] for i in range(len(CHORDS))]
    for bar in range(1,count):
        next_scores=[];next_paths=[]
        for j,chord in enumerate(CHORDS):
            i=max(range(len(CHORDS)),key=lambda i:path_scores[i]+_transition(CHORDS[i],chord))
            next_scores.append(path_scores[i]+_transition(CHORDS[i],chord)+local[bar][j])
            next_paths.append(paths[i]+[j])
        path_scores,paths=next_scores,next_paths
    automatic=[CHORDS[i] for i in paths[max(range(len(CHORDS)),key=lambda i:path_scores[i])]]
    selected=chosen if chosen is not None else automatic
    for item,chord in zip(bars,selected):
        item['chord']=chord_name(chord);item['pitch_classes']=sorted(tones(chord));item['root']=chord[0]
    return dict(method='duration/metrical melody support + key fit + sequence voice leading; heuristic, not trained chord recognition',
        key=NAMES[root]+('大调' if mode=='major' else '小调'),
        key_ambiguous=best-key_candidates[1][0]<max(1,sum(whole))*.12,
        key_alternatives=[NAMES[k]+('大调' if m=='major' else '小调') for _,k,m,_ in key_candidates[:3]],
        chords=[item['chord'] for item in bars],automatic_chords=[chord_name(c) for c in automatic],
        user_override=chosen is not None,bars=bars,calibrated_probability=False,
        limitation='每小节一个三和弦；不识别转调、七和弦、借用和弦或风格。候选分数不是概率，须试听。')


def pitch_bias(plan,onset,instrument,pitch):
    """Logit preference only: preserve passing tones and learned alternatives."""
    if instrument=='drums':return 0.0
    bar=min(len(plan['bars'])-1,max(0,int((onset-plan['bars'][0]['start_beat'])//4)))
    chord=plan['bars'][bar];pc=pitch%12;beat=onset%4
    strong=abs(beat-round(beat))<.06 and round(beat)%2==0
    if instrument=='bass':
        return (1.2 if pc==chord['root'] else .4 if pc in chord['pitch_classes'] else -.6) if strong else (.25 if pc in chord['pitch_classes'] else 0)
    return (.75 if pc in chord['pitch_classes'] else -.3) if strong else (.15 if pc in chord['pitch_classes'] else 0)
