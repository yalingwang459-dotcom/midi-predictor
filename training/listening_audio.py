"""Offline SF2 listening artifacts; does not alter a predictor or play audio devices."""
import ctypes as C
import ctypes.util
import numpy as np

RATE=22050

def render_notes(notes,soundfont,bpm=100,program=0):
    """Render quantized24-ticks/quarter monophonic MIDI events to mono float PCM."""
    if not notes or bpm<=0:raise ValueError('Empty score or invalid tempo')
    if not isinstance(program,int) or not 0<=program<=127:raise ValueError('Invalid GM program')
    lib=C.CDLL(ctypes.util.find_library('fluidsynth') or 'libfluidsynth.so.3')
    def bind(name,result,args):
        fn=getattr(lib,name);fn.restype=result;fn.argtypes=args;return fn
    ptr=C.c_void_p;integer=C.c_int
    settings=bind('new_fluid_settings',ptr,[])()
    setnum=bind('fluid_settings_setnum',integer,[ptr,C.c_char_p,C.c_double])
    setint=bind('fluid_settings_setint',integer,[ptr,C.c_char_p,integer])
    setnum(settings,b'synth.sample-rate',RATE);setnum(settings,b'synth.gain',.4)
    setint(settings,b'synth.reverb.active',0);setint(settings,b'synth.chorus.active',0)
    synth=bind('new_fluid_synth',ptr,[ptr])(settings)
    try:
        sfid=bind('fluid_synth_sfload',integer,[ptr,C.c_char_p,integer])(synth,str(soundfont).encode(),1)
        if sfid<0:raise ValueError('Cannot load SF2')
        bind('fluid_synth_program_select',integer,[ptr,integer,integer,integer,integer])(synth,0,sfid,0,program)
        on=bind('fluid_synth_noteon',integer,[ptr,integer,integer,integer]);off=bind('fluid_synth_noteoff',integer,[ptr,integer,integer])
        write=bind('fluid_synth_write_float',integer,[ptr,integer,ptr,integer,integer,ptr,integer,integer])
        origin=notes[0][0];seconds_per_tick=60/bpm/24;events=[]
        for pos,track,pitch,duration,velocity in notes:
            if pos<origin or not 0<=pitch<=127 or duration<=0 or not 1<=velocity<=127:raise ValueError('Invalid event')
            events.extend([(round((pos-origin)*seconds_per_tick*RATE),1,pitch,velocity),(round((pos+duration-origin)*seconds_per_tick*RATE),0,pitch,0)])
        events.sort();frames=events[-1][0]+round(.8*RATE);pcm=np.zeros(frames,dtype=np.float32);at=0
        def segment(end):
            nonlocal at
            while at<end:
                count=min(2048,end-at);left=np.zeros(count,np.float32);right=np.zeros(count,np.float32)
                result=write(synth,count,left.ctypes.data,0,1,right.ctypes.data,0,1)
                if result!=0:raise ValueError('SF2 rendering failed')
                pcm[at:at+count]=(left+right)*.5;at+=count
        for when,kind,pitch,velocity in events:
            segment(when)
            if kind:on(synth,0,pitch,velocity)
            else:off(synth,0,pitch)
        segment(frames)
        return pcm
    finally:
        bind('delete_fluid_synth',None,[ptr])(synth)
        bind('delete_fluid_settings',None,[ptr])(settings)
