"""Conservative insert-only execution of one two-section barline-repeat form."""
import hashlib,re
from .source_repeat_markers import code_mask,closing_brace

def execute_two_section_bars(text,variable):
    masked=code_mask(text);declarations=list(re.finditer(r'(?m)^'+re.escape(variable)+r'\s*=\s*',masked))
    if len(declarations)!=1:raise ValueError('Variable declaration not unique')
    outer=masked.find('{',declarations[0].end());outer_end=closing_brace(masked,outer)
    relatives=list(re.finditer(r'\\relative\s+[^{}\s]+\s*\{',masked[declarations[0].end():outer_end+1]))
    if len(relatives)!=1:raise ValueError('Exactly one relative music expression required')
    opening=declarations[0].end()+relatives[0].end()-1;closing=closing_brace(masked,opening);body=text[opening+1:closing];mask=masked[opening+1:closing]
    if re.search(r'\\(?:repeat|alternative|fine|daCapo|dalSegno)\b',mask):raise ValueError('Existing repeats/returns need separate execution model')
    if re.search(r'\bDa\s+Capo\b|\bDal\s+Segno\b|\bD\s*\.\s*C\s*\.',body,re.I):raise ValueError('Textual return unresolved')
    bars=[]
    for match in re.finditer(r'\\bar\b',mask):
        parsed=re.match(r'\\bar\s*"([^"]+)"',body[match.start():])
        if not parsed:raise ValueError('Literal bar glyph required')
        bars.append((match.start(),match.start()+parsed.end(),parsed.group(1)))
    if len(bars)!=2 or bars[0][2] not in (':|:',':..:') or bars[1][2] not in (':|',':|.'):raise ValueError('Not the supported two repeated sections')
    if code_mask(body[bars[1][1]:]).strip():raise ValueError('Music after closing repeat')
    sections=[body[:bars[0][1]],body[bars[0][1]:bars[1][1]]];tail=body[bars[1][1]:]
    transformed=' \\repeat volta 2 { '+sections[0]+' } \\repeat volta 2 { '+sections[1]+' } '+tail
    # Both complete source segments, including their original markers, stay byte-identical.
    recovered=transformed[len(' \\repeat volta 2 { '):];first=sections[0];assert recovered.startswith(first)
    result=text[:opening+1]+transformed+text[closing:]
    evidence=dict(variable=variable,body_start=opening+1,body_end=closing,source_body_sha256=hashlib.sha256(body.encode()).hexdigest(),section_sha256=[hashlib.sha256(s.encode()).hexdigest() for s in sections],bar_glyphs=[b[2] for b in bars],execution=['section1','section1','section2','section2'],repeat_count_per_section=2,notes_rewritten=False)
    return result,evidence
