"""Conservative LilyPond AST slicing; never split a duration-bearing leaf."""
from fractions import Fraction

def scheme_slicer():
 return r'''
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
'''

def sliced_voice_expression(variable,spans):
 if not variable.isalpha():raise ValueError('Literal variable required')
 parts=[]
 for s in spans:
  a=Fraction(s['source_start'])/4;b=Fraction(s['source_end'])/4
  if a<0 or b<=a:raise ValueError('Invalid source interval')
  parts.append('\\applyMusic #(lambda (m) (source-slice m '+str(a)+' '+str(b)+')) \\'+variable)
 return '{ '+' '.join(parts)+' }'
