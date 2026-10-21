"""Prepare one-click accompaniment for the user's selected melody, never a demo.
A-inspired instrument/mix/voice limits; no imported A notes or preset progression.
"""
import math

INSTRUMENTS=['epiano','bass','drums','guitar','pad']
MIX={'epiano':(.52,-.14),'bass':(.60,0),'drums':(.48,0),'guitar':(.32,.24),'pad':(.23,-.28)}
POLYPHONY={'epiano':5,'bass':1,'drums':5,'guitar':3,'pad':3}
RANGES={'epiano':(48,88),'bass':(28,55),'drums':(35,81),'guitar':(48,88),'pad':(55,88)}


def prepare_melody_arrangement(value):
    from .desktop_service import validate_project_request
    project,selected=validate_project_request(value)
    if project['numerator']!=4 or project['denominator']!=4:raise ValueError('自动配器目前支持4/4拍；原旋律保留')
    if selected['instrument']=='drums':raise ValueError('请选择有音符的旋律轨，不能以鼓轨作为旋律')
    if len(project['tracks'])+5>16:raise ValueError('自动配器需要5条新轨，原工程最多保留11轨')
    notes=selected['notes']
    if len(notes)>256:raise ValueError('旋律超过256个音符，请先缩短所选轨道')
    start=math.floor(min(n['start_beat'] for n in notes)/4)*4
    end=math.ceil((max(n['start_beat']+n['duration_beats'] for n in notes)-1e-8)/4)*4
    if not 0<end-start<=64 or end>256:raise ValueError('自动配器支持最长16小节的旋律，且不能超过工程第64小节')
    seed=value.get('seed',47)
    if type(seed) is not int or not 0<=seed<=2147483644:raise ValueError('生成种子无效')
    return dict(project=project,selected=selected,source=notes,instruments=INSTRUMENTS[:],start=start,end=end,seed=seed,
                guided=False,harmony=None,rich=True)
