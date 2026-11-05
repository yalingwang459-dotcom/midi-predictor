"""Instrument explicit volta bodies in a named source variable, without parsing notes."""
import re

def code_mask(text):
 """Keep offsets/braces; blank strings and both LilyPond comment forms."""
 chars=list(text);i=0;depth=0;quoted=False
 while i<len(text):
  if depth:
   if text.startswith('%{',i):chars[i:i+2]='  ';depth+=1;i+=2
   elif text.startswith('%}',i):chars[i:i+2]='  ';depth-=1;i+=2
   else:
    if text[i]!='\n':chars[i]=' '
    i+=1
  elif quoted:
   if text[i]=='\\' and i+1<len(text):chars[i:i+2]='  ';i+=2
   else:
    if text[i]=='"':quoted=False
    if text[i]!='\n':chars[i]=' '
    i+=1
  elif text.startswith('%{',i):chars[i:i+2]='  ';depth=1;i+=2
  elif text[i]=='%':
   end=text.find('\n',i);end=len(text) if end<0 else end
   chars[i:end]=' '*(end-i);i=end
  elif text[i]=='"':chars[i]=' ';quoted=True;i+=1
  else:i+=1
 if depth or quoted:raise ValueError('Unterminated comment/string')
 return ''.join(chars)

def closing_brace(mask,start):
 if mask[start]!='{':raise ValueError('Expected music block')
 depth=0
 for i in range(start,len(mask)):
  depth+=(mask[i]=='{')-(mask[i]=='}')
  if depth==0:return i
 raise ValueError('Unbalanced source block')

def instrument_repeats(text,variable='upperVoice'):
 mask=code_mask(text);decl=list(re.finditer(r'(?m)^'+re.escape(variable)+r'\s*=\s*',mask))
 if len(decl)!=1:raise ValueError('Ambiguous variable declaration')
 start=mask.find('{',decl[0].end());end=closing_brace(mask,start)
 matches=list(re.finditer(r'\\repeat\s+volta\s+(\d+)\s*\{',mask[start:end+1]));edits=[];sections=[];last_end=-1
 for index,match in enumerate(matches):
  opening=start+match.end()-1;closing=closing_brace(mask,opening)
  if opening<last_end:raise ValueError('Nested volta needs a separate form model')
  if int(match.group(1))!=2:raise ValueError('Unexpected repeat count')
  last_end=closing
  sections.append(dict(section=index+1,repeat_count=2,source_start_line=text.count('\n',0,opening)+1,source_end_line=text.count('\n',0,closing)+1))
  for pos,edge in [(opening+1,'start'),(closing,'end')]:
   edits.append((pos,'\n\\applyContext #(lambda (ctx) (form-write ctx '+str(index+1)+' "'+edge+'"))\n'))
 if not sections:raise ValueError('No explicit volta source sections')
 for pos,insert in sorted(edits,reverse=True):text=text[:pos]+insert+text[pos:]
 return text,sections
