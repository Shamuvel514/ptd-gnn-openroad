import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
spec = importlib.util.spec_from_file_location("collector", Path(__file__).resolve().parents[1]/"experiments/collect_table3.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.logs = Path(self.tmp.name)
        self.write("6_report.json", {"finish__timing__setup__ws": 0, "finish__timing__setup__tns": 0,
           "finish__timing__setup__violating_paths": 0, "finish__design__instance__area__stdcell": 1200.5})
        self.write("5_2_route.json", {"detailedroute__route__wirelength": 4000, "detailedroute__route__drc_errors": 0})
        self.write("5_1_grt.json", {})
        (self.logs/"5_1_grt.log").write_text("Total 123 32 23.0% 1 / 0 / 8\n[INFO GRT-0018] Total wirelength: 5111 um\nTotal 123 28 20.0% 0 / 0 / 0\n[INFO GRT-0018] Total wirelength: 5050 um\n")
    def tearDown(self):
        self.tmp.cleanup()
    def write(self, name, data):
        (self.logs/name).write_text(json.dumps(data))
    def test_real_zero_and_log_fallback(self):
        self.assertEqual(c.columns(c.collect(self.logs)), ["0.000","0.000","0","1200.5","4000.0","5050.0","0","0"])
    def test_missing_drc_refused(self):
        self.write("5_2_route.json", {"detailedroute__route__wirelength": 4000})
        with self.assertRaisesRegex(ValueError, "Missing drc"):
            c.collect(self.logs)
    def test_endpoint_proxy_requires_explicit_flag(self):
        self.write("6_report.json", {"finish__timing__setup__ws": 1, "finish__timing__setup__tns": 0,
           "finish__timing__drv__setup_violation_count": 0, "finish__design__instance__area__stdcell": 1200.5})
        with self.assertRaisesRegex(ValueError, "Missing nvp"):
            c.collect(self.logs)
        self.assertEqual(c.collect(self.logs, True)["nvp_definition"], "violating setup endpoints (proxy)")
    def test_latex_exact_row(self):
        old = "before\n" + c.ROW + r" & -- & -- & -- & -- & -- & -- & -- & -- \\" + "\nend\n"
        new = c.replace_row(old, c.columns(c.collect(self.logs)))
        self.assertIn("1200.5 & 4000.0",new)
        self.assertIn("before\n",new)
        self.assertTrue(new.endswith("\nend\n"))

if __name__ == "__main__":
    unittest.main()
