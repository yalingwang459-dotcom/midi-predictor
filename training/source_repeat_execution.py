"""Limited source-preserving compiler repeat wrapper; no performance-order guessing."""
import re
from .source_repeat_markers import code_mask

def unfold_scores(text):
    masked=code_mask(text);positions=[m.end() for m in re.finditer(r'\\score\s*\{',masked)]
    if not positions:raise ValueError('No original score blocks')
    for pos in positions:
        tail=masked[pos:].lstrip()
        if not (tail.startswith('\\new ') or tail.startswith('<<')):raise ValueError('Unsupported score prefix')
    for pos in reversed(positions):text=text[:pos]+' \\unfoldRepeats '+text[pos:]
    return text,len(positions)
