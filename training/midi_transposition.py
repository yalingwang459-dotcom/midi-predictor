"""TRAIN-only whole-history transposition; relative targets and timing unchanged."""
import torch

SHIFTS=(-12,-7,-5,0,5,7,12)

def valid_shifts(prepared,target_pitch):
 if type(target_pitch) is not int or not 0<=target_pitch<=127:raise ValueError('Invalid target MIDI pitch')
 pitches=prepared['sequence']['pitch']
 if pitches.numel()==0 or (pitches<0).any() or (pitches>127).any():raise ValueError('Invalid observed MIDI pitches')
 low=min(int(pitches.min()),target_pitch);high=max(int(pitches.max()),target_pitch)
 return tuple(s for s in SHIFTS if low+s>=0 and high+s<=127)

def transpose_prepared(prepared,shift):
 if type(shift) is not int:raise ValueError('Integer transposition required')
 sequence=prepared['sequence'];pitches=sequence['pitch']+shift
 if (pitches<0).any() or (pitches>127).any():raise ValueError('Transposition outside MIDI range')
 return dict(sequence={**sequence,'pitch':pitches},visible=prepared['visible'])
