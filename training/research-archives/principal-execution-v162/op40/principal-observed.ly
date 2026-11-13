\version "2.24.3"

#(define audit-port (open-output-file "/workspace/midi-predictor/training/research-archives/principal-execution-v162/op40/principal.tsv"))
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
     (format audit-port "~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\t~a\n"
             stream kind (* 4 (ly:moment-main now)) (* 4 (ly:moment-grace now))
             bar (* 4 (ly:moment-main mp)) (* 4 (ly:moment-grace mp))
             (if (ly:pitch? pitch) (+ 60 (ly:pitch-semitones pitch)) -1)
             (if (ly:duration? dur) (* 4 (ly:moment-main (ly:duration-length dur))) 0)
             (car tf) (cdr tf) extra (ly:context-id ctx) (ly:context-id (ly:context-find ctx 'Staff)))
     (force-output audit-port)))
#(define Audit_engraver
   (lambda (ctx)
     (let ((stream audit-next) (pending '()))
       (set! audit-next (+ audit-next 1))
       (make-engraver
         (listeners
           ((note-event engraver event) (set! pending (cons (cons 'note event) pending)))
           ((rest-event engraver event) (set! pending (cons (cons 'rest event) pending)))
           ((skip-event engraver event) (set! pending (cons (cons 'skip event) pending)))
           ((multi-measure-rest-event engraver event) (set! pending (cons (cons 'multirest event) pending)))
           ((tie-event engraver event) (set! pending (cons (cons 'tie event) pending)))
           ((bar-event engraver event) (set! pending (cons (cons 'bar event) pending)))
           ((articulation-event engraver event) (set! pending (cons (cons 'articulation event) pending)))
           ((slur-event engraver event) (set! pending (cons (cons 'slur event) pending))))
         ((stop-translation-timestep engraver)
          (for-each (lambda (item) (audit-write ctx stream (car item) (cdr item))) (reverse pending))
          (set! pending '()))))))
\layout { \context { \Voice \consists #Audit_engraver } }

\include "violinoprincipale.ly"
\score { \new Staff = "five" { \violinoprincipale } \layout {} \midi {} }
