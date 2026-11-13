"""Exact traversal of a restricted skip-only Global; no note rewriting/admission."""
import re
from fractions import Fraction
from .source_repeat_markers import code_mask,closing_brace

def global_repeat_plan(text,variable):
 mask=code_mask(text);found=list(re.finditer(r'(?m)^'+re.escape(variable)+r'\s*=\s*\{',mask))
 if len(found)!=1:raise ValueError('Unique literal Global required')
 start=found[0].end()-1;end=closing_brace(mask,start);body=text[start+1:end]
 # Retain string values for bar/volta syntax while discarding comments.
 body=re.sub(r'%[^\n]*','',body)
 body=re.sub(r'\\(?:clef|bar)\s*"[^"]*"','',body)
 body=re.sub(r'\\key\s+[a-g][a-z]*\s*\\(?:major|minor)','',body)
 body=re.sub(r'\\time\s+\d+\s*/\s*\d+','',body)
 body=re.sub(r'\\set\s+Timing\.baseMoment\s*=\s*#\(ly:make-moment\s+\d+/\d+\)','',body)
 body=re.sub(r'\\partial\s+\d+\.*','',body)
 token=re.compile(r'\s+|\\repeat\s+(?:"volta"|volta)\s+2|\\alternative\b|s\d+\.*(?:\s*\*\s*\d+(?:/\d+)?)?|[{}|]')
 tokens=[];pos=0
 while pos<len(body):
  m=token.match(body,pos)
  if not m:raise ValueError('Unsupported Global syntax: '+body[pos:pos+45])
  t=m.group();pos=m.end()
  if t.strip() and t!='|':tokens.append(t)
 index=0
 def sequence(nested=False):
  nonlocal index
  nodes=[]
  while index<len(tokens) and tokens[index]!='}':
   t=tokens[index];index+=1
   if t.startswith('s'):
    m=re.fullmatch(r's(\d+)(\.*)(?:\s*\*\s*(\d+(?:/\d+)?))?',t);den,dots,mult=m.groups();nodes.append(('span',Fraction(4,int(den))*(2-Fraction(1,2**len(dots)))*Fraction(mult or 1)))
   elif t.startswith('\\repeat'):
    if index>=len(tokens) or tokens[index]!='{':raise ValueError('Repeat body required')
    index+=1;part=sequence(True);alts=[]
    if index<len(tokens) and tokens[index]=='\\alternative':
     index+=1
     if tokens[index]!='{':raise ValueError('Alternative body required')
     index+=1
     while index<len(tokens) and tokens[index]=='{':index+=1;alts.append(sequence(True))
     if index>=len(tokens) or tokens[index]!='}' or len(alts)!=2:raise ValueError('Exactly two alternatives required')
     index+=1
    nodes.append(('repeat',part,alts))
   else:raise ValueError('Unexpected syntax')
  if nested:
   if index>=len(tokens):raise ValueError('Unclosed block')
   index+=1
  return nodes
 tree=sequence();cursor=Fraction(0)
 def locate(nodes):
  nonlocal cursor
  out=[]
  for n in nodes:
   if n[0]=='span':a=cursor;cursor+=n[1];out.append(('span',a,cursor))
   else:out.append(('repeat',locate(n[1]),[locate(a) for a in n[2]]))
  return out
 located=locate(tree);performed=[]
 def walk(nodes):
  for n in nodes:
   if n[0]=='span':performed.append((n[1],n[2]))
   else:
    for iteration in range(2):
     walk(n[1])
     if n[2]:walk(n[2][iteration])
 walk(located);out=[];clock=Fraction(0)
 for a,b in performed:
  out.append(dict(source_start=str(a),source_end=str(b),performed_start=str(clock),performed_end=str(clock+b-a)));clock+=b-a
 return dict(source_length=str(cursor),performed_length=str(clock),spans=out,scope='Restricted Global traversal only; Voice boundary compatibility and played note verification required',training_ready=False)
