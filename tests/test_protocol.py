import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import evaluate_xai as ev
import main
from energy_report import integrate_energy_joules, load_telemetry
from protocol import explain_now, match_anchor, resolve_layer, summarize


class Protocol(unittest.TestCase):
    def test_no_global_fallback(self):
        candidates = np.array([[5,5,10,10,.6],[50,50,10,10,.95]]).T
        self.assertEqual(match_anchor(candidates, [0,0,10,10])[0], 0)
        self.assertIsNone(match_anchor(candidates, [20,20,30,30]))

    def test_clipped_match(self):
        pred = np.array([[5,5,40,40,.9]]).T
        self.assertIsNone(match_anchor(pred, [0,0,10,10]))
        self.assertEqual(match_anchor(pred, [0,0,10,10], (0,0,10,10))[1], 1.)

    def test_scales(self):
        self.assertEqual(resolve_layer(64,64,21), ("P4",21,False))
        self.assertEqual(resolve_layer(64,64,"auto"), ("P4",18,True))
        self.assertEqual(resolve_layer(80,64,21), ("P5",21,True))
        self.assertEqual(resolve_layer(63,64,18), ("P3",18,False))

    def test_no_switch_under_perturbation(self):
        def net(x):
            pred = torch.zeros(len(x),5,2)
            pred[:,4,0] = .1
            pred[:,4,1] = .99
            return pred
        scorer = ev.PersonScorer(net, "cpu", 0, 0, 2)
        np.testing.assert_allclose(scorer(np.zeros((3,32,32,3),np.uint8)), [.1]*3)

    def test_failures_have_no_score(self):
        row = dict(method="cam", status="empty_map")
        self.assertEqual(summarize([row])[0]["ins_minus_del"], "")
        valid = dict(row, status="ok", deletion_auc=.1, insertion_auc=.7,
                     heat_in_box=.4, box_area_frac=.2)
        s = summarize([row,valid])[0]
        self.assertEqual(s["coverage"],.5)
        self.assertAlmostEqual(s["ins_minus_del"],.6)

    def test_fresh_only(self):
        self.assertEqual([i for i in range(12) if explain_now(i,2,5,0)], [0,6,10])
        self.assertFalse(explain_now(8,2,5,None))
        self.assertTrue(explain_now(8,2,5,8))

    def test_partial_interval(self):
        self.assertAlmostEqual(integrate_energy_joules([1,1.25],[.5,1],2,12),10)
        self.assertAlmostEqual(integrate_energy_joules([.2],[1],2,12),2.4)
        with self.assertRaises(ValueError):
            integrate_energy_joules([1,.5],[0,1],2,12)

    def test_real_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"log.csv"
            with path.open("w",newline="") as out:
                wr = csv.DictWriter(out, main.TelemetryLogger.FIELDS)
                wr.writeheader()
                wr.writerow(dict(cpu_percent_system=.5, frames_processed=20, elapsed_s=.8))
            self.assertEqual(load_telemetry(path,None,None)[:3], ([.8],[.005],20))

    def test_evaluator(self):
        # Tiny differentiable YOLO-shaped test double. Only P4 has a matching box.
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.ModuleList(torch.nn.Identity() for _ in range(22))

            def forward(self,x):
                for layer in self.model:
                    x = layer(x)
                pred = torch.zeros(len(x),5,84)
                pred[:,:4,64] = torch.tensor([32,32,32,32])
                pred[:,4,64] = x.mean(dim=(1,2,3))
                return pred

        class Detector:
            def __init__(self,*args):
                self.model = Net()

        frame = np.full((64,64,3), 190, np.uint8)
        picked = [(0, frame, [16,16,48,48]), (1, frame, [0,0,8,8])]
        with tempfile.TemporaryDirectory() as folder, patch.object(main,"YOLO",Detector), \
             patch.object(ev,"YOLO",Detector), patch.object(ev,"collect_breach_frames",return_value=picked), \
             patch("sys.argv",["eval","--video","test","--zone","0,0;1,0;0,1","--imgsz","64",
                               "--outdir",folder,"--steps","2","--random-seeds","1"]):
            ev.main()
            with (Path(folder)/"xai_eval_per_frame.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),12)
            self.assertEqual({r["anchor"] for r in rows[:6]}, {"64"})
            self.assertEqual(rows[2]["status"],"disconnected")
            self.assertEqual(rows[2]["deletion_auc"],"")
            self.assertEqual(rows[3]["status"],"ok")
            self.assertTrue(all(r["status"]=="no_match" for r in rows[6:]))
            self.assertEqual(json.loads((Path(folder)/"evaluation.run.json").read_text())["selected_frames"],[0,1])
