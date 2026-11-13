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

\include "6.ly"
viViolinGlobal =   {
  \clef "treble"
  \key d\major
  \time 9/8
  \repeat "volta" 2 {
    s1*7 s8*7 |
  }
  \alternative {
    { s8*9 }
    { s8*9 | }
  }
  \repeat "volta" 2 {
    s1*23 s8*23 |
  }
  \alternative {
    { s8*9 }
    { s8*9 \bar "|." }
  }
}
\score { \new Staff << \new Voice = "A" { \applyMusic #(lambda (m) (source-slice m 0 9)) \viA \applyMusic #(lambda (m) (source-slice m 0 63/8)) \viA \applyMusic #(lambda (m) (source-slice m 9 297/8)) \viA \applyMusic #(lambda (m) (source-slice m 81/8 36)) \viA \applyMusic #(lambda (m) (source-slice m 297/8 153/4)) \viA } \unfoldRepeats \viViolinGlobal >> \layout {} \midi { \tempo 4 = 140 } }
