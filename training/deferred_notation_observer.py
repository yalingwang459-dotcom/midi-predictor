"""Read notation metadata after same-time context propagation, never future notes."""
from .notation_events import engraver_source

def deferred_observer_source(path):
    source=engraver_source(path,include_silence=True)
    source=source.replace('~a\\n"','~a\\t~a\\n"').replace('(car tf) (cdr tf) extra)', '(car tf) (cdr tf) extra (ly:context-id ctx))')
    prefix=source[:source.index('#(define Audit_engraver')]
    listeners='\n'.join(f"           (({event}-event engraver event) (set! pending (cons (cons '{kind} event) pending)))" for event,kind in [('note','note'),('rest','rest'),('skip','skip'),('multi-measure-rest','multirest'),('tie','tie'),('bar','bar'),('articulation','articulation'),('slur','slur')])
    return prefix+'''#(define Audit_engraver
   (lambda (ctx)
     (let ((stream audit-next) (pending '()))
       (set! audit-next (+ audit-next 1))
       (make-engraver
         (listeners
'''+listeners+''')
         ((stop-translation-timestep engraver)
          (for-each (lambda (item) (audit-write ctx stream (car item) (cdr item))) (reverse pending))
          (set! pending '()))))))
\\layout { \\context { \\Voice \\consists #Audit_engraver } }
'''
