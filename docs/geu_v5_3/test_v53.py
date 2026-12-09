import csv,json,unittest
from pathlib import Path
import numpy as np
from r_v53 import final_field,size_scale,LONG_LENGTH
ROOT=Path(__file__).resolve().parent
class V53(unittest.TestCase):
 def test_long_field_and_scaling(self):
  self.assertEqual(LONG_LENGTH,(.30,.36,.42,.48,.54,.60)); self.assertAlmostEqual(size_scale(1.0982622801092154),1.0)
  self.assertGreater(size_scale(3.777),size_scale(1.098)); self.assertLessEqual(size_scale(10),1.25)
  s=final_field(1.0982622801092154); self.assertEqual(s.kernel,'matern32'); self.assertTrue(np.allclose(np.diag(s.covariance)[:3],.22**2)); self.assertTrue(np.allclose(np.diag(s.covariance)[3:],.0001**2))
 def test_real_inventory_and_split(self):
  with (ROOT/'real_error_statistics.csv').open(encoding='utf8') as f: self.assertEqual(len(list(csv.DictReader(f))),10)
  split=json.loads((ROOT/'real_dataset_split_manifest.json').read_text()); self.assertEqual(split['independent_test'],[])
 def test_ratio_and_validation(self):
  with (ROOT/'source_ratio_analysis.csv').open(encoding='utf8') as f: rows=list(csv.DictReader(f))
  self.assertTrue(.15<sum(float(r['PR_mean']) for r in rows)/len(rows)<.25)
  with (ROOT/'v53_bounded_validation.csv').open(encoding='utf8') as f: rows=list(csv.DictReader(f))
  self.assertEqual(len(rows),12); self.assertTrue(all(r['solver_status']=='PASS' for r in rows)); self.assertTrue(all(int(r['observations'])==7200 for r in rows))
 def test_production_is_blocked(self):
  x=json.loads((ROOT/'production_readiness.json').read_text()); self.assertFalse(x['production_authorized']); self.assertFalse(x['full_generation_started'])
if __name__=='__main__': unittest.main()
