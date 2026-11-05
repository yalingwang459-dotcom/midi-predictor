"""Exact notation events exported by LilyPond, separate from MIDI performance time."""
import json
from fractions import Fraction

def engraver_source(output_path,include_silence=False):
 path=json.dumps(str(output_path))
 source=r'''
#(define audit-port (open-output-file AUDIT_PATH))
#(define audit-next 0)
#(define (audit-write ctx stream kind event)
   (let* ((now (ly:context-current-moment ctx))
          (mp (ly:context-property ctx 'measurePosition (ly:make-moment 0)))
          (bar (ly:context-property ctx 'currentBarNumber 0))
          (tf (ly:context-property ctx 'timeSignatureFraction '(4 . 4)))
          (dur (ly:event-property event 'duration #f))
          (pitch (ly:event-property event 'pitch #f))
          (extra (cond ((eq? kind 'bar) (ly:event-property event 'bar-type ""))
                       ((eq? kind 'articulation) (ly:event-property event 'articulation-type ""))
                       ((eq? kind 'slur) (ly:event-property event 'span-direction 0))
                       (else ""))))
     (format audit-port "~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\n"
             stream kind (* 4 (ly:moment-main now)) (* 4 (ly:moment-grace now))
             bar (* 4 (ly:moment-main mp)) (* 4 (ly:moment-grace mp))
             (if (ly:pitch? pitch) (+ 60 (ly:pitch-semitones pitch)) -1)
             (if (ly:duration? dur) (* 4 (ly:moment-main (ly:duration-length dur))) 0)
             (car tf) (cdr tf) extra)
     (force-output audit-port)))
#(define Audit_engraver
   (lambda (ctx)
     (let ((stream audit-next))
       (set! audit-next (+ audit-next 1))
       (make-engraver
         (listeners
           ((note-event engraver event) (audit-write ctx stream 'note event))
           ((rest-event engraver event) (audit-write ctx stream 'rest event))
           ((tie-event engraver event) (audit-write ctx stream 'tie event))
           ((bar-event engraver event) (audit-write ctx stream 'bar event))
           ((articulation-event engraver event) (audit-write ctx stream 'articulation event))
           ((slur-event engraver event) (audit-write ctx stream 'slur event)))))))
\layout { \context { \Voice \consists #Audit_engraver } }
'''.replace('AUDIT_PATH',path)
 if include_silence:
  source=source.replace("((rest-event engraver event) (audit-write ctx stream 'rest event))","((rest-event engraver event) (audit-write ctx stream 'rest event))\n           ((skip-event engraver event) (audit-write ctx stream 'skip event))\n           ((multi-measure-rest-event engraver event) (audit-write ctx stream 'multirest event))")
 return source

def parse_export(text):
 streams={}
 for line_number,line in enumerate(text.splitlines(),1):
  fields=line.split('\t')
  if len(fields)!=12:raise ValueError(f'Bad exporter fields at line{line_number}')
  stream,kind,main,grace,bar,phase,gphase,pitch,duration,num,den,extra=fields
  if kind not in ('note','rest','skip','multirest','tie','bar','articulation','slur'):raise ValueError('Unknown notation event')
  main=Fraction(main);grace=Fraction(grace);duration=Fraction(duration);phase=Fraction(phase);gphase=Fraction(gphase);p=Fraction(pitch)
  if kind in ('note','rest','skip','multirest') and duration<=0:raise ValueError('Nonpositive notated duration')
  e=dict(kind=kind,onset_quarters=str(main),grace_offset_quarters=str(grace),is_grace=grace!=0,bar_number=int(bar),bar_position_quarters=str(phase),bar_grace_position_quarters=str(gphase),pitch_midi=int(p) if kind=='note' and p.denominator==1 else None,pitch_semitone_value=str(p) if kind=='note' else None,duration_quarters=str(duration),meter=[int(num),int(den)],mark=extra)
  streams.setdefault(int(stream),[]).append(e)
 return streams

def source_sections(events):
 bars=[e for e in events if e['kind']=='bar' and ':' in e['mark']]
 boundaries=[Fraction(e['onset_quarters']) for e in bars]
 if not boundaries or boundaries!=sorted(set(boundaries)) or boundaries[0]<=0:raise ValueError('Ambiguous source repeat boundaries')
 sections=[];start=Fraction(0)
 for i,(end,boundary) in enumerate(zip(boundaries,bars),1):
  selected=[e for e in events if start<=Fraction(e['onset_quarters'])<end and e['kind']!='bar'];main=[e for e in selected if e['kind'] in ('note','rest','skip','multirest') and not e['is_grace']]
  if any(Fraction(e['onset_quarters'])+Fraction(e['duration_quarters'])>end for e in main):raise ValueError('Main event crosses source section boundary')
  sections.append(dict(section_index=i,start_quarters=str(start),end_quarters=str(end),duration_quarters=str(end-start),boundary_mark=boundary['mark'],main_notes=sum(e['kind']=='note' for e in main),main_rests=sum(e['kind']=='rest' for e in main),grace_notes=sum(e['kind']=='note' and e['is_grace'] for e in selected),events=selected,meaning='Source-marked repeated section, not an independently annotated formal phrase or cadence.'));start=end
 if any(e['kind'] in ('note','rest','skip','multirest') and Fraction(e['onset_quarters'])>=start for e in events):raise ValueError('Uncovered source events after closing repeat')
 return sections
