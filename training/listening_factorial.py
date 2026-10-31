"""Diagnostic pitch/rhythm crossing, explicitly not model-generated improvement."""
def cross_notes(pitch_notes,rhythm_notes,velocity=76):
 if len(pitch_notes)!=len(rhythm_notes) or not pitch_notes:raise ValueError('Need matching nonempty sequences')
 return [(r[0],r[1],p[2],r[3],velocity) for p,r in zip(pitch_notes,rhythm_notes)]
