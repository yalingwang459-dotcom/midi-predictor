"""Count newly extended repetitions including supplied prefix, without changing notes."""
def visible_repetition(prefix,generated):
 notes=prefix+generated;boundary=len(prefix);run=0;previous=None;max_new=0
 for i,pitch in enumerate(notes):
  run=run+1 if pitch==previous else 1;previous=pitch
  if i>=boundary:max_new=max(max_new,run)
 alternating8=False
 for end in range(max(boundary,7),len(notes)):
  window=notes[end-7:end+1]
  if window[0]!=window[1] and all(window[j]==window[j%2] for j in range(8)):alternating8=True
 return dict(prefix_notes=len(prefix),generated_notes=len(generated),longest_same_run_touching_generated=max_new,same8_touching_generated=max_new>=8,same24_touching_generated=max_new>=24,alternating8_touching_generated=alternating8)

def verify_boundaries():
 assert visible_repetition([60]*6,[60]*2)['longest_same_run_touching_generated']==8
 assert visible_repetition([60]*24,[62])['longest_same_run_touching_generated']==1
 assert visible_repetition([60]*24,[60])['longest_same_run_touching_generated']==25
 assert visible_repetition([60,62]*3,[60,62])['alternating8_touching_generated']
 assert not visible_repetition([60]*7,[60])['alternating8_touching_generated']
