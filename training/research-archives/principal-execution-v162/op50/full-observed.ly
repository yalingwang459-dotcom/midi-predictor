\version "2.25.12"

#(define audit-port (open-output-file "/workspace/midi-predictor/training/research-archives/principal-execution-v162/op50/full.tsv"))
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


\include "flauto.ly"
\include "oboi.ly"
\include "fagotti.ly"
\include "cornif.ly"
\include "violinoprincipale.ly"
\include "violinoone.ly"
\include "violinotwo.ly"
\include "viola.ly"
\include "violoncello.ly"

\header {
  title = "Romanze - Opus 50"
  subtitle = "fur die Violine mit Begleitung des Orchesters"
  composer = "Ludwig van Beethoven"
  mutopiatitle = "Romanze"
  mutopiacomposer = "BeethovenLv"
  mutopiainstrument = "Violin, Orchestra"
  mutopiaopus = "Op. 50"
  date = "1802"
  source = "Breitkopf and Hartel (1862-1865)"
  style = "Classical"
  copyright = "Public Domain"
  maintainer = "Stelios Samelis"
  lastupdated = "2007/January/21"
  version = "2.10.3"
 footer = "Mutopia-2007/01/23-911"
 tagline = \markup { \override #'(box-padding . 1.0) \override #'(baseline-skip . 2.7) \box \center-column { \small \line { Sheet music from \with-url "http://www.MutopiaProject.org" \line { \teeny www. \hspace #-1.0 MutopiaProject \hspace #-1.0 \teeny .org \hspace #0.5 } • \hspace #0.5 \italic Free to download, with the \italic freedom to distribute, modify and perform. } \line { \small \line { Typeset using \with-url "http://www.LilyPond.org" \line { \teeny www. \hspace #-1.0 LilyPond \hspace #-1.0 \teeny .org } by \maintainer \hspace #-1.0 . \hspace #0.5 Reference: \footer } } \line { \teeny \line { This sheet music has been placed in the public domain by the typesetter, for details see: \hspace #-0.5 \with-url "http://creativecommons.org/licenses/publicdomain" http://creativecommons.org/licenses/publicdomain } } } }
}


\score {

 \new StaffGroup {
 <<

 \context Staff = "one" {
 \flauto
 }

 \context Staff = "two" {
 \oboi
 }

 \context Staff = "three" {
 \fagotti
 }

 \context Staff = "four" {
 \transposition f'
 \cornif
 }

 \context Staff = "five" {
 \violinoprincipale
 }

 \context Staff = "six" {
 \violinoone
 }

 \context Staff = "seven" {
 \violinotwo
 }

 \context Staff = "eight" {
 \viola
 }

 \context Staff = "nine" {
 \violoncello
 }

 >>
 }

 \layout {
 \context { \Staff
    \override VerticalAxisGroup.minimum-Y-extent = #'(-6.5 . 6.5)
    }
 }

 \midi { }

}

 \paper {
 obsolete-after-title-space = 2\cm  markup-system-spacing.basic-distance = #(/ obsolete-after-title-space staff-space)
 bottom-margin = 1\cm
 left-margin = 1.5\cm
 paper-width = 22\cm
 }
