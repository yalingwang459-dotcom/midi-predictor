import unittest,torch
from training.motif_plan import detect,suggest,next_phase,primitive,length_nll
class FixedPlan:
 def __init__(self,period,length,exit_pitch):self.length_values={p:[1 if p==1 else 2*p-1,length] if length>(1 if p==1 else 2*p-1) else [length] for p in range(1,5)};self.length=length;self.exit=exit_pitch;self.calls=0
 def __call__(self,x,p):
  self.calls+=1;heads=[torch.full((1,n),-20.) for n in (769,769,16)]
  for z,k in zip(heads,(0,24,10)):z[0,k]=20.
  lengths=[]
  for i in range(1,5):
   z=torch.full((1,len(self.length_values[i])),-20.);z[0,-1]=20.;lengths.append(z)
  return dict(hidden=torch.zeros(1,160),location=torch.tensor([float(self.length)]),scale=torch.ones(1),inside=heads,exit=heads)
 def exit_logits(self,h,lengths,refs):
  z=torch.full((len(lengths),128),-20.);z[:,self.exit]=20.;return z.scatter(1,refs[:,None],-1e9)
class MotifPlanTests(unittest.TestCase):
 def test_no_fixed_repeat_cap_and_identical_queries_do_not_advance(self):
  m=FixedPlan(1,40,62);notes=[(0,0,60,24,80)];timing=[[14,0]];state=None
  for _ in range(39):
   n,state=suggest(m,notes,timing,state);same,state2=suggest(m,notes,timing,state);self.assertEqual(n,same);self.assertEqual(n[2],60);self.assertEqual(state,state2);timing.append(next_phase(notes[-1],timing[-1],0));notes.append(n)
  n,state=suggest(m,notes,timing,state);self.assertEqual(n[2],62);self.assertEqual(m.calls,1)
 def test_alternation_has_learned_span_not_three_note_limit(self):
  m=FixedPlan(2,10,65);notes=[(i*24,0,p,24,80) for i,p in enumerate((60,62,60))];timing=[[14,i*24%96] for i in range(3)];state=None
  for _ in range(7):
   n,state=suggest(m,notes,timing,state);self.assertEqual(n[2],62 if len(notes)%2 else 60);timing.append(next_phase(notes[-1],timing[-1],0));notes.append(n)
  n,_=suggest(m,notes,timing,state);self.assertEqual(n[2],65)
 def test_edit_invalidates_pending_plan(self):
  m=FixedPlan(1,4,62);notes=[(0,0,60,24,80)];timing=[[14,0]];_,state=suggest(m,notes,timing);notes.append((24,0,64,24,80));timing.append([14,24]);suggest(m,notes,timing,state);self.assertEqual(m.calls,2)
 def test_fundamental_period_selection(self):
  notes=[(i,0,p,1,80) for i,p in enumerate((60,62,64,60,62))];self.assertEqual(detect(notes)[0],3);self.assertFalse(primitive([60,62,60,62]))

class DurationLikelihoodTests(unittest.TestCase):
 def test_unbounded_tail_and_gradients(self):
  loc=torch.tensor([1.3,40.],requires_grad=True);scale=torch.tensor([.5,.5],requires_grad=True);loss=length_nll(loc,scale,torch.tensor([1,40]),torch.tensor([1,1]));self.assertTrue(torch.isfinite(loss).all());loss.sum().backward();self.assertTrue(torch.isfinite(loc.grad).all())
  tail=length_nll(torch.tensor([1.3]),torch.tensor([.5]),torch.tensor([1000]),torch.tensor([1]));self.assertTrue(torch.isfinite(tail).all())

class PosteriorDurationTests(unittest.TestCase):
 def test_matches_learned_probability_without_fixed_cap(self):
  import math
  from training.motif_plan import duration_quantile
  counts=[duration_quantile(1.3,.5,1,1,(i+.5)/10000) for i in range(10000)]
  observed=sum(v==1 for v in counts)/len(counts);expected=1/(1+math.exp(-(.5-.3)/.5));self.assertAlmostEqual(observed,expected,places=3)
  self.assertEqual(duration_quantile(40.,.0001,1,1,.5),40)
 def test_old_unusual_run_uses_stable_conditional_tail(self):
  from training.motif_plan import duration_quantile
  self.assertGreaterEqual(duration_quantile(1.3,.5,1,1000,.5),1000)

class ReplaySafetyTests(unittest.TestCase):
 def test_dropped_cache_does_not_redraw_survival_duration(self):
  m=FixedPlan(1,12,62);m.duration_strategy='posterior';m.duration_seed=0;notes=[(0,0,60,24,80)];timing=[[14,0]];state=None
  for _ in range(15):
   n,state=suggest(m,notes,timing,state);again,_=suggest(m,notes,timing,None);self.assertEqual(n,again);gap=n[0]-notes[-1][0]-notes[-1][3];timing.append(next_phase(notes[-1],timing[-1],gap));notes.append(n)
