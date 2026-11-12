import unittest
from training.explicit_include_adapter import resolve_violin_includes
class IncludeAdapterTests(unittest.TestCase):
 def source(self):return '\n'.join(f'{r} = "{i}-" + \\instr + ".ly"' for i,r in enumerate(['I','II','III','IV','V','VI','VII','VIII'],1))+'\nnotes = { c4 d8 r8 <e g>2 }\n'
 def test_all_eight_includes_resolve_without_touching_music(self):
  source=self.source();out,changes=resolve_violin_includes(source);self.assertEqual(len(changes),8);self.assertEqual(out.split('notes =')[1],source.split('notes =')[1]);self.assertIn('VIII = "8-violin.ly"',out)
 def test_exact_reversible_nonmusic_changes(self):
  source=self.source();out,changes=resolve_violin_includes(source)
  for c in changes:out=out.replace(c['replacement'],c['original'],1)
  self.assertEqual(out,source)
 def test_missing_or_duplicate_declaration_is_rejected(self):
  for source in [self.source().replace('VIII =','VII ='),self.source().split('VIII =')[0]]:
   with self.assertRaises(ValueError):resolve_violin_includes(source)
 def test_other_instrument_and_already_adapted_source_rejected(self):
  with self.assertRaises(ValueError):resolve_violin_includes(self.source(),'../../viola')
  out,_=resolve_violin_includes(self.source())
  with self.assertRaises(ValueError):resolve_violin_includes(out)
