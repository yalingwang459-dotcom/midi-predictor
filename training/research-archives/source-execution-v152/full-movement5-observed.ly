\version "2.24.3"

#(define audit-port (open-output-file "/workspace/midi-predictor/training/research-archives/source-execution-v152/full-movement5.tsv"))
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


#(define (source-slice music start end)
 (let* ((length (ly:moment-main (ly:music-length music)))
        (name (ly:music-property music 'name))
        (element (ly:music-property music 'element))
        (elements (ly:music-property music 'elements)))
  (cond
   ((or (<= end 0) (>= start length)) (make-music 'SequentialMusic 'elements '()))
   ((and (<= start 0) (>= end length)) (ly:music-deep-copy music))
   ((eq? name 'SequentialMusic)
    (let ((clock 0) (result '()))
     (for-each (lambda (child)
       (let* ((n (ly:moment-main (ly:music-length child)))
              (piece (if (= n 0)
                        (if (and (<= start clock) (< clock end)) (ly:music-deep-copy child) #f)
                        (source-slice child (- start clock) (- end clock)))))
        (if piece (set! result (cons piece result)))
        (set! clock (+ clock n)))) elements)
     (let ((copy (ly:music-deep-copy music)))
      (ly:music-set-property! copy 'elements (reverse result)) copy)))
   ((eq? name 'SimultaneousMusic)
    (let ((copy (ly:music-deep-copy music)))
     (ly:music-set-property! copy 'elements
      (map (lambda (child) (source-slice child start end)) elements)) copy))
   ((ly:music? element)
    (let ((copy (ly:music-deep-copy music)))
     (ly:music-set-property! copy 'element (source-slice element start end)) copy))
   (else (ly:error "Unsupported source boundary inside duration-bearing music: ~a" name)))))

\include "5.ly"
vViolinGlobal =   {
  \clef "treble"
  \key d\major
  \time 3/4
  \repeat "volta" 2 {
    s2.*7 |
  }
  \alternative {
    { s2. }
    { s2. }
  }
  \repeat "volta" 2 {
    s2.*24
  }
}
\score { \new Staff << \new Voice = "A" { \applyMusic #(lambda (m) (source-slice m 0 6)) \vA \applyMusic #(lambda (m) (source-slice m 0 21/4)) \vA \applyMusic #(lambda (m) (source-slice m 6 99/4)) \vA \applyMusic #(lambda (m) (source-slice m 27/4 99/4)) \vA } \new Voice = "B" { \applyMusic #(lambda (m) (source-slice m 0 6)) \vB \applyMusic #(lambda (m) (source-slice m 0 21/4)) \vB \applyMusic #(lambda (m) (source-slice m 6 99/4)) \vB \applyMusic #(lambda (m) (source-slice m 27/4 99/4)) \vB } \unfoldRepeats \vViolinGlobal >> \layout {} \midi { \tempo 4 = 55 } }
