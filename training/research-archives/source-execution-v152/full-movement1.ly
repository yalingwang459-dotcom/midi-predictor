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

\include "1.ly"
iViolinGlobal =   {
  \clef "treble"
  \key d\major
  \time 4/4
  \partial 16
  \repeat "volta" 2 {
    s16 | s1*11 |
  }
  \alternative {
    { s1 }
    { s1 }
  }

  \repeat "volta" 2 {
    s1*11
  }
  \alternative {
    { s1 }
    { s16*15 \bar "|." }
  }
}
\score { \new Staff << \new Voice = "A" { \applyMusic #(lambda (m) (source-slice m 0 193/16)) \iA \applyMusic #(lambda (m) (source-slice m 0 177/16)) \iA \applyMusic #(lambda (m) (source-slice m 193/16 401/16)) \iA \applyMusic #(lambda (m) (source-slice m 209/16 385/16)) \iA \applyMusic #(lambda (m) (source-slice m 401/16 26)) \iA } \new Voice = "B" { \applyMusic #(lambda (m) (source-slice m 0 193/16)) \iB \applyMusic #(lambda (m) (source-slice m 0 177/16)) \iB \applyMusic #(lambda (m) (source-slice m 193/16 401/16)) \iB \applyMusic #(lambda (m) (source-slice m 209/16 385/16)) \iB \applyMusic #(lambda (m) (source-slice m 401/16 26)) \iB } \unfoldRepeats \iViolinGlobal >> \layout {} \midi { \tempo 4 = 32 } }
