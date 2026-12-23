"""Isolated synthetic fixtures and formula tests."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import netCDF4
import numpy as np
import torch

from data_pipeline import RAW, blocks, date_split, labels_from_agg, prepare, smooth_time
from report import MODELS, format_rows, report, smooth_display
from training import Config, batches, predicted_positive, scores, train_all


class FormulaTests(unittest.TestCase):
    def test_pseudo_label_boundary(self):
        agg = np.array([.5,.5,.4999,.5,np.nan])
        np.testing.assert_array_equal(labels_from_agg(agg,[True,True,True,False,True],
                                                      np.array([20,21,20,21,21])),
                                      [-1,1,0,-1,-1])

    def test_date_and_gap_isolation(self):
        start = int(np.datetime64("2021-06-01","D").astype(int))
        days = list(range(start,start+30))
        split = date_split(days+days)
        self.assertEqual(split,date_split(reversed(days)))
        self.assertEqual([list(split.values()).count(k) for k in ("train","val","test")],[24,3,3])
        stamps = np.array([86340,86400,86460,86580,86640])
        self.assertEqual([list(x) for x in blocks(stamps)],[[0],[1,2],[3,4]])
        np.testing.assert_array_equal(smooth_time(np.ones((4,2))),np.ones((4,2)))

    def test_confusion_scores_and_threshold(self):
        result = scores(3,2,7,1)
        self.assertEqual([result[k] for k in ("acc","pod","far","csi")],[10/13,3/4,2/5,3/6])
        self.assertIsNone(scores(0,0,3,0)["far"])
        self.assertIsNone(scores(0,0,3,0)["csi"])
        self.assertEqual(predicted_positive(torch.tensor([-.1,0.,.1])).tolist(),[False,False,True])

    def test_batches_preserve_last_window(self):
        spans = list(batches(17,8,torch.Generator().manual_seed(42)))
        self.assertEqual([len(x) for x in spans],[8,7,2])
        self.assertEqual(torch.cat(spans).sort().values.tolist(),list(range(17)))

    def test_plot_and_table_value_rules(self):
        smoothed = smooth_display([.7,.7,np.nan,1.])
        np.testing.assert_allclose(smoothed,[.7,.7,np.nan,1.])
        metrics = dict(csi=.50001,pod=.69514,far=.12,parameters=3,latency_ms=1)
        values = {name: metrics.copy() for name in MODELS}
        values["ShuffleNet"]["csi"] = None
        values["ResNet"]["csi"] = .50004
        rows = format_rows(values)
        self.assertEqual(rows[0],("CSI",["0.5000","0.5000","NA"],{0,1}))


def make_netcdf(path,day,off_grid=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    with netCDF4.Dataset(str(path),"w",format="NETCDF3_CLASSIC") as ds:
        ds.history = "IMProToo synthetic test fixture"
        ds.createDimension("time",15)
        ds.createDimension("range",25)
        time = ds.createVariable("time","i4",("time",))
        time.units = "seconds since 1970-01-01 00:00:00"
        time[:] = day*86400+np.arange(15)*60
        ds.createVariable("range","i2",("range",))[:] = np.arange(1,26)
        height = ds.createVariable("height","f4",("time","range"))
        height.units = "m"
        height[:] = 150*np.arange(1,26)
        if off_grid:
            height[0] = 35*np.arange(1,26)
        units = ("dBZ","m s^-1","m s^-1","m s^-1","dB/(m s^-1)","dB/(m s^-1)")
        for name,unit,neg,pos in zip(RAW,units,(25,3,1,5,1,-1),(-10,8,7,8,30,-30)):
            v = ds.createVariable(name,"f4",("time","range"),fill_value=-9999)
            v.units = unit
            v[:,:21] = neg
            v[:,21:] = pos


class EndToEndTests(unittest.TestCase):
    def test_synthetic_netcdf_to_checkpoints_and_reports(self):
        with TemporaryDirectory(prefix="mrr2-smoke-") as tmp:
            root,run = Path(tmp)/"fixture",Path(tmp)/"smoke"
            june = int(np.datetime64("2021-06-01","D").astype(int))
            for station in ("ICN","SWN"):
                for i in range(10):
                    make_netcdf(root/station/"2021"/f"060{i+1}.nc",june+i,
                                off_grid=(station=="SWN" and i==0))
            data = prepare(root,run)
            with (run/"file_manifest.csv").open(encoding="utf-8-sig",newline="") as stream:
                self.assertEqual(sum(int(r["rejected_non_150m"]) for r in csv.DictReader(stream)),1)
            for split in ("train","val","test"):
                x,y = data[split]
                self.assertEqual(x.shape,(len(y),8,11,5))
                self.assertTrue(np.isfinite(x).all())
                self.assertEqual(set(y),{0.,1.})
            days = {}
            for split in data:
                with (run/f"samples_{split}.csv").open(encoding="utf-8-sig",newline="") as stream:
                    for row in csv.DictReader(stream):
                        day = row["center_utc"][:10]
                        self.assertEqual(days.setdefault(day,split),split)
            self.assertEqual(len(days),10)
            np.testing.assert_array_equal(data["train"][0],prepare(root,run)["train"][0])
            cfg = Config(epochs=2,batch_size=512,device=os.environ.get("MRR2_SMOKE_DEVICE","cpu"),
                         warmup_passes=1,timed_passes=2)
            small = {}
            for split,(x,y) in data.items():
                idx = np.concatenate([np.flatnonzero(y==c)[:18] for c in (0,1)])
                small[split] = (x[idx],y[idx])
            train_all(small,run,cfg)
            report(run)
            for name in MODELS:
                self.assertTrue((run/name/"best.pth").is_file())
                metrics = json.loads((run/name/"test.json").read_text())
                self.assertEqual(sum(metrics[k] for k in ("tp","fp","tn","fn")),len(small["test"][1]))
            for file in ("Figure3.pdf","Figure3.png","Figure3_ResNet.pdf","Figure3_ShuffleNet.pdf",
                         "Table2.csv","Table2.tex","Table2.pdf","Table2.png","Table2_raw.csv"):
                self.assertGreater((run/file).stat().st_size,0)
            # Completed checkpoints can be re-opened without re-evaluating test data.
            prior = [(run/name/"test.json").stat().st_mtime_ns for name in MODELS]
            train_all(small,run,cfg)
            self.assertEqual(prior,[(run/name/"test.json").stat().st_mtime_ns for name in MODELS])
