"""Narrow source include adapter for one pinned score, never note transformation."""
import re

def resolve_violin_includes(text,instrument='violin'):
    if instrument!='violin':raise ValueError('Only the reviewed violin edition is supported')
    pattern=re.compile(r'(?m)^([IVX]+)\s*=\s*"([1-8])-"\s*\+\s*\\instr\s*\+\s*"\.ly"[ \t]*$')
    matches=list(pattern.finditer(text));expected=list(zip(['I','II','III','IV','V','VI','VII','VIII'],map(str,range(1,9))))
    if [(m.group(1),m.group(2)) for m in matches]!=expected:raise ValueError('Ambiguous or incomplete include declarations')
    changes=[]
    for m in reversed(matches):
        replacement=f'{m.group(1)} = "{m.group(2)}-violin.ly"';changes.append(dict(line=text.count('\n',0,m.start())+1,original=m.group(),replacement=replacement));text=text[:m.start()]+replacement+text[m.end():]
    return text,list(reversed(changes))
