"""Explicit monophonic rectangle contract, not repair of a sampled onset."""
from fractions import Fraction as Q
from .typed_attack_clock import decode_candidate


def decode_gap_candidate(classes,event,vocab):
 if event.get('role')!='note_attack' or event.get('visible_outgoing_tie',False):
  raise ValueError('Gap clock requires ordinary current attack without pending tie')
 duration=Q(event['visible_local_duration_quarters'])
 if duration<=0:raise ValueError('Gap clock requires positive observed current duration')
 current=dict(pitch=event['pitch'],is_grace=False,pending_tie=False,
              onset_quarters=event['onset_quarters'],written_duration_quarters=str(duration))
 return decode_candidate(classes[:4],current,vocab['durations'],vocab['waits'])
