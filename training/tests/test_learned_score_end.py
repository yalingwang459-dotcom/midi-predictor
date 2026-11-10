import unittest,copy,torch
from training.learned_score_end import terminal_example,LearnedEndModel,rollout
from training.register_written_attack import RegisterWrittenModel,rollout as original
class EndTests(unittest.TestCase):
 def events(self,mark='|.'):
  return [dict(kind='note',pitch_midi=60,onset_quarters='0',duration_quarters='1',grace_offset_quarters='0',is_grace=False,meter=[4,4],bar_position_quarters='0'),dict(kind='rest',pitch_midi=None,onset_quarters='1',duration_quarters='1',grace_offset_quarters='0',is_grace=False,meter=[4,4],bar_position_quarters='1'),dict(kind='bar',mark=mark,onset_quarters='2')]
 def test_terminal_target_never_contains_future_rest_or_bar(self):
  events=self.events();before=copy.deepcopy(events);x=terminal_example(events,'w','l');self.assertEqual(len(x['row']['observed']),1);self.assertEqual(x['terminal_silence'][0]['role'],'rest');self.assertEqual(events,before)
 def test_ambiguous_or_wrong_bar_rejected(self):
  for events in [self.events('||'),self.events()[:-1]]:
   with self.assertRaises(ValueError):terminal_example(events,'w','l')
  events=self.events();events[-1]['onset_quarters']='3'
  with self.assertRaises(ValueError):terminal_example(events,'w','l')
 def test_disabled_exact_and_learned_stop_without_a_note(self):
  torch.manual_seed(2);m=LearnedEndModel(2,2);core=RegisterWrittenModel(2,2);core.load_state_dict(m.core_state())
  with torch.no_grad():
   for head in [m.heads[2],m.heads[3],core.heads[2],core.heads[3]]:head.bias[1]=100
  e=terminal_example(self.events(),'w','l');a=rollout(m,e['row'],e['timing'],e['state'],['UNKNOWN','1'],['UNKNOWN','0'],False,32);b=original(core,e['row'],e['timing'],e['state'],['UNKNOWN','1'],['UNKNOWN','0'],True,32);self.assertEqual(a['events'],b['events']);self.assertEqual(a['stopped'],b['stopped'])
  with torch.no_grad():m.end.bias.copy_(torch.tensor([-4.,4.]))
  c=rollout(m,e['row'],e['timing'],e['state'],['UNKNOWN','1'],['UNKNOWN','0'],True,32);self.assertEqual(c['events'],[]);self.assertEqual(c['stopped'],'learned_end')
