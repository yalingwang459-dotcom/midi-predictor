"""Source-preserving unfolding for a reviewed named staff variable only."""
import re
from .source_repeat_markers import code_mask

def unfold_named_score(text,staff_name):
    if re.fullmatch(r'[A-Za-z][A-Za-z]*',staff_name) is None:raise ValueError('Invalid named staff')
    mask=code_mask(text);scores=list(re.finditer(r'\\score\s*\{',mask))
    if len(scores)!=1:raise ValueError('Expected exactly one reviewed score')
    pos=scores[0].end();tail=mask[pos:];match=re.match(r'\s*\\'+re.escape(staff_name)+r'(?![A-Za-z])',tail)
    if not match:raise ValueError('Score does not start with reviewed named staff')
    return text[:pos]+' \\unfoldRepeats '+text[pos:]
