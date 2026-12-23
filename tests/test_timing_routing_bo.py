from pathlib import Path
import importlib.util
import json
import random
import tempfile
import unittest
import numpy as np

path=Path(__file__).resolve().parents[1]/"experiments/run_timing_routing_bo.py"
spec=importlib.util.spec_from_file_location("bo",path)
bo=importlib.util.module_from_spec(spec);spec.loader.exec_module(bo)

class TestBO(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.p=Path(self.tmp.name)
        self.f={"finish__timing__setup__ws":2.5,"finish__timing__setup__tns":0,"finish__timing__hold__tns":0,
                "finish__timing__drv__setup_violation_count":0,"finish__timing__drv__hold_violation_count":0,
                "finish__design__instance__area__stdcell":100}
        self.g={"globalroute__global_route__wirelength":700}
        self.d={"detailedroute__route__wirelength":500,"detailedroute__route__drc_errors":0}
        self.write()
    def tearDown(self):self.tmp.cleanup()
    def write(self):
        for name,data in [("6_report.json",self.f),("5_1_grt.json",self.g),("5_2_route.json",self.d)]:
            (self.p/name).write_text(json.dumps(data))
        (self.p/"5_1_grt.log").write_text("Total congestion: 0.00\n[INFO GRT-0130] CUGR congestion report:\n")
    def test_measured_zero_and_distinct_metrics(self):
        m=bo.read_metrics(self.p)
        self.assertEqual(m["tns_ns"],0)
        self.assertEqual(m["drc"],0)
        self.assertEqual(m["worst_setup_slack_ns"],2.5)
        self.assertEqual(m["wns_ns"],0)
        self.assertIsNone(m["nvp"])
        self.assertIsNone(m["grt_overflow"])
        self.assertEqual(m["cugr_total_congestion"],0)
    def test_missing_metric_refuses_to_impute(self):
        del self.d["detailedroute__route__drc_errors"]
        self.write()
        with self.assertRaisesRegex(ValueError,"drc_errors"):bo.read_metrics(self.p)
    def test_timing_regression_is_infeasible(self):
        b=bo.read_metrics(self.p)
        m=dict(b,worst_setup_slack_ns=2.49,routed_wl_um=400)
        self.assertFalse(bo.feasible(m,b,b,1.1,0.05))
        self.assertGreater(bo.route_cost(m,b,b,10,1.1,.05),bo.route_cost(b,b,b,10,1.1,.05))
    def test_route_budget_preserves_timing_gains(self):
        b=bo.read_metrics(self.p);t=dict(b,worst_setup_slack_ns=2.8)
        m=dict(t,worst_setup_slack_ns=2.77,routed_wl_um=450)
        self.assertTrue(bo.feasible(m,b,t,1.1,.05))
        self.assertLess(bo.route_cost(m,b,t,10,1.1,.05),bo.route_cost(t,b,t,10,1.1,.05))
        self.assertFalse(bo.feasible(dict(m,drc=1),b,t,1.1,.05))
        self.assertFalse(bo.feasible(dict(m,hold_violation_count=1),b,t,1.1,.05))
    def test_gp_excludes_observed_points(self):
        gp=bo.GaussianProcessBO()
        candidates=np.array([[0.],[.25],[.5],[.75],[1.]])
        gp.observe(candidates[0],1.0);gp.observe(candidates[2],0.2)
        i=bo.select_next(gp,candidates,{0,2},random.Random(42))
        self.assertIn(i,{1,3,4})
    def test_report(self):
        m=bo.read_metrics(self.p)
        r={"trial":0,"phase":"baseline","variant":"fixture","status":"ok","parameters":{},"metrics":m}
        f=type("Flow",(),{"out":self.p,"rows":[r]})()
        bo.report(f,r,r,r,10,"fixture","fixture")
        self.assertTrue((self.p/"table3_bo_comparison.tex").is_file())
        self.assertEqual(json.loads((self.p/"improvements.json").read_text())["routed_wirelength_reduction_pct"],0.0)

if __name__=="__main__":unittest.main()
