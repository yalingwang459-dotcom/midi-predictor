\version "2.24.3"

#(define audit-port (open-output-file "/workspace/midi-predictor/training/research-archives/source-voice-contract-v149/movement4.tsv"))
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
     (format audit-port "~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\n"
             stream kind (* 4 (ly:moment-main now)) (* 4 (ly:moment-grace now))
             bar (* 4 (ly:moment-main mp)) (* 4 (ly:moment-grace mp))
             (if (ly:pitch? pitch) (+ 60 (ly:pitch-semitones pitch)) -1)
             (if (ly:duration? dur) (* 4 (ly:moment-main (ly:duration-length dur))) 0)
             (car tf) (cdr tf) extra (ly:context-id ctx))
     (force-output audit-port)))
#(define Audit_engraver
   (lambda (ctx)
     (let ((stream audit-next))
       (set! audit-next (+ audit-next 1))
       (make-engraver
         (listeners
           ((note-event engraver event) (audit-write ctx stream 'note event))
           ((rest-event engraver event) (audit-write ctx stream 'rest event))
           ((skip-event engraver event) (audit-write ctx stream 'skip event))
           ((multi-measure-rest-event engraver event) (audit-write ctx stream 'multirest event))
           ((tie-event engraver event) (audit-write ctx stream 'tie event))
           ((bar-event engraver event) (audit-write ctx stream 'bar event))
           ((articulation-event engraver event) (audit-write ctx stream 'articulation event))
           ((slur-event engraver event) (audit-write ctx stream 'slur event)))))))
\layout { \context { \Voice \consists #Audit_engraver } }

instr="violin"
instrument="Violin"
\include "header.ly"
\include "4-violin.ly"
