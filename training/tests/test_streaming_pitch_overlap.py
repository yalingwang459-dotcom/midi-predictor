import io,json,unittest
import ijson
from training.streaming_pitch_overlap import scan_events
class StreamingTests(unittest.TestCase):
 def patterns(self,p,n=8):return {n:{tuple(x-p[0] for x in p[:n+1]):[dict(line='test')]}}
 def scan(self,obj,patterns):return scan_events(ijson.basic_parse(io.BytesIO(json.dumps(obj).encode()),multiple_values=True),patterns)
 def test_transposition_and_documented_pitch_fields(self):
  p=list(range(60,69));patterns=self.patterns(p)
  self.assertEqual(self.scan({'notes':[{'pitch_midi':x+5} for x in p]},patterns)['window_match_counts']['8'],1)
  self.assertEqual(self.scan({'pitches':p},patterns)['window_match_counts']['8'],1)
 def test_rest_break_and_target_boundary(self):
  p=list(range(60,69));patterns=self.patterns(p)
  self.assertEqual(self.scan({'observed':[{'pitch':x} for x in p[:-1]],'target':{'pitch':p[-1]}},patterns)['window_match_counts']['8'],1)
  self.assertEqual(self.scan({'notes':[{'pitch':x} for x in p[:4]]+[{'pitch':None}]+[{'pitch':x} for x in p[4:]]},patterns)['window_match_counts']['8'],0)
 def test_jsonl_boundaries_and_name_search(self):
  p=list(range(60,69));blob='\n'.join(json.dumps({'pitches':p,'work':'Loeillet'}) for _ in range(2));r=scan_events(ijson.basic_parse(io.BytesIO(blob.encode()),multiple_values=True),self.patterns(p));self.assertEqual(r['window_match_counts']['8'],2);self.assertEqual(len(r['named_hits']),2)
if __name__=='__main__':unittest.main()
