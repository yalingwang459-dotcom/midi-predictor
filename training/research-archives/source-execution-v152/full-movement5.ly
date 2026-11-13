\version "2.24.3"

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
