import unittest,copy,torch
from training.batched_midi_queries import prepare_history,query_histories
from training.capacity_studio_model import CapacityStudioModel
from training.midi_observation import midi_note_history

class BatchedMidiTests(unittest.TestCase):
 def test_outputs_and_gradients_equal_independent_runtime_histories(self):
  torch.manual_seed(201)
  for hidden in (48,128):
   model=CapacityStudioModel(4,3,5,hidden);other=copy.deepcopy(model);histories=[]
   for n in (1,8,3,16):
    histories.append(midi_note_history([dict(pitch=60+i%5,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(n)],[4,4]))
   actual=query_histories(model,[prepare_history(h) for h in histories]);singles=[other.cache_init(h)[1] for h in histories];expected=[torch.cat([z[k] for z in singles]) for k in range(5)]
   for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
   sum(z.square().sum() for z in actual).backward();sum(z.square().sum() for z in expected).backward()
   for a,b in zip(model.parameters(),other.parameters()):
    if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=2e-5,rtol=1e-4)
 def test_empty_rejected(self):
  with self.assertRaises(ValueError):query_histories(CapacityStudioModel(2,2,2,48),[])
if __name__=='__main__':unittest.main()
