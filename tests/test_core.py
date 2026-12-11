import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from merit.causal import causal_replay
from merit.evaluation import MODELS, make_model
from merit.inputs import cv_filter_history
from merit.kagc import convert
from merit.losses import forecast_loss
from merit.raw import bounded_reference, build_frame
from merit.replay import inject_adsb_noise
from merit.statistics import compare, kf_cv_forecast, kf_ts_forecast
from merit.training import ObservationReplay, bernoulli_ages
from merit.windows import RECIPE
from scripts.reproduce_tables import recompute

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class Models(unittest.TestCase):
    def test_all_predictors_forward_gradient_and_mode(self):
        for row in MODELS:
            with self.subTest(row=row):
                torch.manual_seed(0)
                model = make_model(row, np.zeros(6), np.ones(6))
                x = torch.randn(2, 60, 6)
                model.train()
                prediction, auxiliary = model(x, x)
                self.assertEqual(prediction.shape, (2, 30, 6))
                self.assertEqual(prediction.dtype, x.dtype)
                loss = (model.training_loss(x, torch.zeros_like(prediction)) if row == "trajairnet"
                        else forecast_loss(prediction, torch.zeros_like(prediction)) + auxiliary)
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                self.assertTrue(any(p.grad is not None for p in model.parameters() if p.requires_grad))
                model.eval()
                with torch.no_grad():
                    self.assertTrue(torch.equal(model(x)[0], model(x)[0]))

    def test_checkpoint_hashes_and_reload(self):
        index = json.loads((ROOT / "checkpoints/index.json").read_text())
        self.assertEqual(len(index), 175)
        seen = set()
        for entry in index:
            p = ROOT / "checkpoints" / entry["file"]
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), entry["sha256"])
            self.assertLess(p.stat().st_size, 100_000_000)
            settings = entry["settings"]
            kind = (entry["row"], bool(settings.get("filter_cv")), bool(settings.get("report_age")))
            if kind in seen:
                continue
            seen.add(kind)
            model = make_model(entry["row"], entry["mean"], entry["scale"],
                               filter_cv=settings.get("filter_cv"), report_age=settings.get("report_age", False), config=settings.get("config"))
            model.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
            x = torch.zeros(2, 60, 7 if settings.get("report_age") else 6)
            self.assertTrue(torch.isfinite(model.eval()(x)[0]).all())

    def test_filter_and_age_lstm_shapes(self):
        for age, filt in ((True, None), (False, [8, 15])):
            model = make_model("direct", np.zeros(6), np.ones(6), report_age=age, filter_cv=filt)
            self.assertEqual(model(torch.zeros(2, 60, 7 if age else 6))[0].shape, (2, 30, 6))

    def test_parameter_counts(self):
        expected = {"direct": 845993, "trajairnet": 17541226, "seq2seq": 300582, "wtftp": 436924, "itransformer": 409374, "dlinear": 21960, "patchtst_r": 423454}
        for row, count in expected.items():
            model = make_model(row, np.zeros(6), np.ones(6))
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)


class Replay(unittest.TestCase):
    def setUp(self):
        self.scaler = SimpleNamespace(mean_=np.zeros(6), scale_=np.ones(6))
        self.x = torch.zeros(2, 60, 6)
        self.x[:, :, 0] = torch.arange(60)
        self.x[:, :, 2] = 1

    def test_held_report_keeps_position_error(self):
        ages = torch.arange(60, dtype=torch.float32)[None]
        ages[:, 1:] -= 1
        result, actual_age = inject_adsb_noise(self.x, 1, self.scaler, torch.tensor([5.]), torch.tensor([2.]),
                                              staleness=ages, return_age=True,
                                              generator=torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(result[:, 1:, :2], result[:, 1:2, :2].expand(-1, 59, -1)))
        self.assertTrue(torch.equal(actual_age, ages.expand(2, -1)))

    def test_left_boundary_and_zero_scale(self):
        result, age = inject_adsb_noise(self.x, 0, self.scaler, torch.zeros(1), torch.zeros(1),
                                        staleness=torch.full((1, 60), 100.), return_age=True)
        self.assertTrue(torch.equal(result[:, :, :2], torch.zeros(2, 60, 2)))
        self.assertTrue(torch.all(age == 100))

    def test_clean_batch_and_heuristic(self):
        noise = ObservationReplay("merit", report_age=True)
        x = noise(self.x, self.scaler, 0, 42)
        self.assertTrue(torch.equal(x[:, :, :6], self.x))
        self.assertTrue(torch.all(x[:, :, 6] == 0))
        np.testing.assert_array_equal(bernoulli_ages(0, n=2), np.zeros((2, 60)))
        np.testing.assert_array_equal(bernoulli_ages(1, n=2), np.tile(np.arange(60), (2, 1)))

    def test_replay_reproducibility_and_gradient(self):
        x = self.x.requires_grad_()
        noise = ObservationReplay("merit")
        a, b = noise(x, self.scaler, 50, 3), noise(x, self.scaler, 50, 3)
        self.assertTrue(torch.equal(a, b))
        a.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


class DataAndStatistics(unittest.TestCase):
    def test_kagc_conversion_and_timestamp_filter(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "source.csv", Path(folder) / "converted.csv"
            rows = pd.DataFrame({"ID": ["123", "123"], "Time": ["12:00:00.123", "12:00:01.234"],
                                 "Date": ["2022-01-01", "2022-01-01"], "Altitude": [2000, 2000],
                                 "Lat": [40.351405, 40.352405], "Lon": [-79.924081, -79.924081]})
            rows.to_csv(source, index=False)
            self.assertEqual(convert(source, target), 2)
            result = pd.read_csv(target)
            self.assertEqual(result.Date.iloc[0], "01/01/2022")
            self.assertEqual(result.Time.iloc[0], "12:00:00.123")
            self.assertAlmostEqual(result.Range.iloc[0], 0)
            self.assertGreater(result.Range.iloc[1], .1)
            rows["Time"] = ["12:00:00", "12:00:01"]
            rows.to_csv(source, index=False)
            self.assertTrue(str(convert(source, target)).startswith("skipped"))

    def test_causal_ties_and_future_independence(self):
        t = np.array([0., 1., 1., 3.])
        p = np.array([[0., 0.], [1., 1.], [2., 2.], [9., 9.]])
        r = causal_replay(t, p, [0, 1, 2])
        np.testing.assert_array_equal(r["position_m"], [[0, 0], [2, 2], [2, 2]])
        self.assertTrue(r["same_timestamp_position_conflict"][1])
        p[-1] += 10000
        np.testing.assert_array_equal(r["position_m"], causal_replay(t, p, [0, 1, 2])["position_m"])
        with self.assertRaises(ValueError):
            causal_replay([1, 0], np.zeros((2, 2)), [0])

    def test_bounded_reference(self):
        r = bounded_reference([0., 1., 10.], np.array([[0., 0.], [1., 1.], [10., 10.]]), [-1., .5, 5., 10., 11.], 5)
        np.testing.assert_array_equal(r["valid"], [False, True, False, True, False])

    def test_raw_frame_windows(self):
        t = pd.date_range("2021-01-19", periods=120, freq="s")
        f = pd.DataFrame({"ID": ["123"] * len(t), "Date": t.strftime("%m/%d/%Y"),
                          "Time": t.strftime("%H:%M:%S.%f"), "Range": np.linspace(1, 2, len(t)),
                          "Bearing": np.zeros(len(t)), "Altitude": np.full(len(t), 2000)})
        arrays, counts = build_frame(f, RECIPE)
        self.assertEqual(counts["accepted_windows"], 2)
        self.assertEqual(arrays["history_xy_m"].shape, (2, 60, 2))

    def test_filter_is_causal_and_matches_forecast_state(self):
        x = torch.randn(3, 60, 2, dtype=torch.float64)
        filtered = cv_filter_history(x, 8, 15)
        changed = x.clone()
        changed[:, 30:] += 1000
        torch.testing.assert_close(filtered[:, :30], cv_filter_history(changed, 8, 15)[:, :30], rtol=0, atol=0)
        forecast = kf_cv_forecast(x.numpy(), 8, 15)
        velocity = forecast[:, 1] - forecast[:, 0]
        np.testing.assert_allclose(forecast[:, 0] - velocity, filtered[:, -1].numpy(), rtol=1e-10, atol=1e-10)

    def test_report_time_kf_matches_per_second_kf_for_fresh_reports(self):
        history = np.random.default_rng(0).normal(size=(3, 60, 2))
        age = np.zeros(history.shape[:2])
        np.testing.assert_allclose(kf_ts_forecast(history, age, 8, 15), kf_cv_forecast(history, 8, 15),
                                   rtol=0, atol=1e-9)

    def test_bootstrap_is_deterministic(self):
        days = np.repeat(["d1", "d2", "d3"], 3)
        b = np.arange(1., 28.).reshape(9, 3)
        a = b * .8
        result = compare(a, b, days, np.ones(9, bool), draws=50)
        np.testing.assert_allclose(result["ci95"], [-.2, -.2])

    def test_derived_statistic_hashes(self):
        manifest = json.loads((ROOT / "merit/data_manifest.json").read_text())
        for filename, spec in manifest["derived"].items():
            p = ROOT / "merit" / filename
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), spec["sha256"])
            with np.load(p) as z:
                for key, array in spec["arrays"].items():
                    self.assertEqual(hashlib.sha256(z[key].tobytes()).hexdigest(), array["sha256"])
        provenance = json.loads((ROOT / "results/provenance.json").read_text())
        cases = ROOT / "results/figure_cases.npz"
        self.assertEqual(hashlib.sha256(cases.read_bytes()).hexdigest(), provenance["figure_cases_sha256"])
        with np.load(cases) as z:
            self.assertEqual(set(z.files), {"history_m", "reference_m", "imm_m", "iso_m", "merit_m", "mean_age_s", "turn_deg",
                                            "imm_ade_m", "iso_ade_m", "merit_ade_m", "changed_position_age_s"})
            ages = z["changed_position_age_s"]
            self.assertEqual(ages.shape, (3, 60))
            self.assertTrue(np.isfinite(ages).all() and (ages >= 0).all())
            np.testing.assert_array_equal(ages.mean(1), z["mean_age_s"])
            np.testing.assert_array_equal(z["history_m"][:, -1], np.zeros((3, 2)))
            for group in ("imm", "iso", "merit"):
                ade = np.linalg.norm(z[group + "_m"] - z["reference_m"], axis=-1).mean(1)
                np.testing.assert_allclose(ade, z[group + "_ade_m"], rtol=0, atol=1e-12)

    def test_imm_reduces_to_kalman_filter(self):
        rng = np.random.default_rng(0)
        history = np.cumsum(rng.normal(50, 5, (20, 60, 2)), axis=1)
        age = rng.uniform(0, .5, (20, 60))
        from merit import statistics
        imm = statistics.imm_forecast(history, age, 2, 2, 0, 15, turn_prior=0)
        np.testing.assert_allclose(imm, statistics.kf_ts_forecast(history, age, 2, 15), atol=1e-6)

    def test_realignment_recovers_constant_velocity(self):
        from merit import statistics
        t, source = np.arange(60.), np.arange(-1.3, 60, 1.7)
        tau = source[np.searchsorted(source, t, side="right") - 1]
        velocity = np.array([50., -20.])
        out = statistics.realign_history((tau[:, None] * velocity)[None], (t - tau)[None])
        np.testing.assert_allclose(out[0], t[:, None] * velocity, atol=1e-6)

    def test_all_printed_cells(self):
        expected = json.loads((ROOT / "results/paper_tables.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(len(cells) for rows in expected.values() for cells in rows.values()), 504)
        expected["IV"]["KF-CV (report times) q=32 r=60"] = ["200.5", "474.4", "--", "184.0", "446.4", "--"]
        expected["V"]["KF-CV (report times) q=0.125 r=15"] = ["178.6", "317.5", "716", "--"]
        expected["IV"]["IMM"] = ["141.6", "361.1", "--", "137.1", "358.3", "--"]
        expected["V"]["IMM"] = ["172.1", "308.8", "663", "--"]
        expected["VI"].update({
            "Isotropic + realignment": ["122.2", "96.3", "202.3", "657"],
            "MERIT + realignment": ["120.1", "94.4", "218.5", "654"],
        })
        expected["CI"].update({
            "realignment, isotropic, KBTP strict": ["-10.4", "-13.5", "-8.0"],
            "realignment, isotropic vs MERIT, KBTP strict": ["+1.4", "-0.7", "+3.0"],
            "realignment, MERIT vs isotropic, KBTP strict": ["-1.8", "-3.0", "-0.6"],
            "realignment, isotropic, KAGC": ["-20.2", "-37.1", "+9.0"],
            "realignment, isotropic vs MERIT, KAGC": ["-4.1", "-23.5", "+28.9"],
            "realignment, MERIT vs isotropic, KAGC": ["+8.0", "+2.0", "+19.6"],
            "IMM KBTP strict": ["-14.8", "-20.2", "-9.6"],
            "IMM, isotropic, KBTP strict": ["-3.6", "-8.9", "+2.4"],
            "IMM KAGC": ["+22.6", "+0.6", "+45.4"],
            "report-time KF KBTP strict": ["-39.9", "-43.4", "-36.4"],
            "report-time KF KAGC": ["+18.1", "+0.6", "+36.8"],
            "P95 report-time KF": ["-2.8", "-24.9", "+27.5"],
        })
        expected["Text"].update({
            "KBTP strict moving, MERIT vs isotropic": ["139.6", "122.9", "-11.9", "-14.5", "-9.5"],
            "KBTP strict, MERIT vs matched isotropic": ["131.2", "120.6", "-8.1", "-10.7", "-5.8"],
            "KBTP strict, matched isotropic vs IMM": ["141.6", "131.2", "-7.4", "-12.1", "-2.1"],
            "KBTP strict moving, turn >= 45 deg, MERIT vs IMM": ["227.5", "163.6", "-28.1", "-35.5", "-19.7"],
            "KBTP strict moving, turn < 15 deg, MERIT vs IMM": ["88.9", "93.6", "+5.3", "-9.3", "+21.3"],
            "KBTP strict median and P95, MERIT": ["90.4", "326"],
            "KBTP strict median and P95, IMM": ["84.2", "435"],
            "KAGC, MERIT vs matched isotropic": ["257.4", "210.9", "-18.1", "-26.5", "-6.8"],
            "KAGC slow, MERIT vs isotropic": ["45.0", "66.8", "+48.3", "+10.1", "+95.7"],
            "KAGC moving, MERIT vs isotropic": ["472.3", "362.0", "-23.4", "-30.1", "-18.7"],
            "KAGC moving, MERIT vs matched isotropic": ["483.5", "362.0", "-25.1", "-31.5", "-19.9"],
            "KAGC moving, MERIT vs near-zero + ages": ["382.8", "362.0", "-5.4", "-7.1", "-3.0"],
            "KAGC moving, MERIT vs matched isotropic + ages": ["359.2", "362.0", "+0.8", "-2.6", "+2.7"],
            "KAGC moving, MERIT vs IMM": ["326.9", "362.0", "+10.7", "-10.8", "+30.6"],
            "KAGC moving, age input vs MERIT": ["362.0", "310.2", "-14.3", "-19.1", "-6.7"],
            "KAGC moving, P95": ["1251", "911", "-27.2", "-35.5", "-15.3"],
            "KAGC moving, direct": ["-23.4", "-30.1", "-18.7"],
            "KAGC moving, projection": ["-17.7", "-23.8", "-12.9"],
            "KAGC moving, gate_analytic": ["-20.5", "-26.3", "-14.2"],
            "KAGC moving, seq2seq": ["-29.8", "-34.1", "-24.6"],
            "KAGC moving, wtftp": ["-8.7", "-11.1", "-6.5"],
            "KAGC moving, transformer": ["-10.6", "-15.8", "-4.2"],
            "KAGC moving, itransformer": ["-12.8", "-18.4", "-9.1"],
            "KAGC moving, patchtst": ["-39.9", "-46.6", "-35.1"],
            "KAGC moving, dlinear": ["-6.6", "-9.9", "-2.6"],
            "KAGC moving, trajairnet": ["+11.7", "+9.5", "+16.4"],
            "relative to MERIT, Isotropic": ["136.5", "+13.2", "+10.2", "+16.7", "253.6", "+20.3", "+6.8", "+33.3", "472.3", "+30.5", "+23.0", "+43.1"],
            "relative to MERIT, Near-zero": ["162.7", "+34.9", "+27.5", "+42.7", "360.9", "+71.2", "+47.3", "+98.1", "694.1", "+91.7", "+74.4", "+116.9"],
            "relative to MERIT, Matched isotropic": ["131.2", "+8.8", "+6.1", "+11.9", "257.4", "+22.1", "+7.3", "+36.0", "483.5", "+33.6", "+24.8", "+46.0"],
            "relative to MERIT, Measured": ["125.3", "+3.9", "+1.6", "+6.5", "273.8", "+29.9", "+14.1", "+44.3", "513.7", "+41.9", "+32.6", "+55.1"],
            "relative to MERIT, Near-zero + ages": ["119.3", "-1.0", "-2.1", "+0.2", "217.1", "+2.9", "-1.6", "+6.4", "382.8", "+5.7", "+3.1", "+7.7"],
            "relative to MERIT, Matched isotropic + ages": ["126.2", "+4.6", "+3.0", "+6.3", "198.0", "-6.1", "-12.8", "-1.1", "359.2", "-0.8", "-2.6", "+2.7"],
            "relative to MERIT, Measured + ages (MERIT)": ["120.6", "0.0", "0.0", "0.0", "210.9", "0.0", "0.0", "0.0", "362.0", "0.0", "0.0", "0.0"],
            "relative to MERIT, Raw-data training": ["134.3", "+11.3", "+8.7", "+14.0", "214.2", "+1.6", "-6.9", "+15.2", "379.2", "+4.8", "-3.7", "+19.5"],
            "relative to MERIT, Near-zero + Bernoulli repeats": ["119.6", "-0.8", "-2.9", "+1.2", "260.6", "+23.6", "+10.7", "+34.8", "466.5", "+28.9", "+20.1", "+39.6"],
            "relative to MERIT, Isotropic + Kalman front end": ["134.0", "+11.1", "+7.9", "+15.1", "245.4", "+16.4", "+3.1", "+28.5", "458.3", "+26.6", "+19.5", "+36.9"],
            "relative to MERIT, MERIT + Kalman front end": ["119.7", "-0.8", "-1.7", "+0.1", "222.2", "+5.3", "+2.1", "+9.1", "386.0", "+6.6", "+3.7", "+10.6"],
            "relative to MERIT, Matched isotropic + ages + age input": ["123.8", "+2.7", "+0.3", "+4.9", "226.9", "+7.6", "-14.8", "+40.8", "309.1", "-14.6", "-19.9", "-5.9"],
            "relative to MERIT, MERIT + age input": ["118.5", "-1.8", "-3.2", "-0.5", "231.5", "+9.8", "-15.2", "+47.2", "310.2", "-14.3", "-19.1", "-6.7"],
            "relative to MERIT, Isotropic + realignment": ["122.2", "+1.4", "-0.7", "+3.0", "202.3", "-4.1", "-23.5", "+28.9", "370.2", "+2.3", "-20.7", "+43.7"],
            "relative to MERIT, MERIT + realignment": ["120.1", "-0.4", "-2.5", "+1.2", "218.5", "+3.6", "-15.2", "+36.5", "379.1", "+4.7", "-17.7", "+45.8"],
            "KAGC moving ADE, direct": ["472.3", "362.0"],
            "KAGC moving ADE, projection": ["457.9", "376.8"],
            "KAGC moving ADE, gate_analytic": ["466.0", "370.7"],
            "KAGC moving ADE, seq2seq": ["492.4", "345.8"],
            "KAGC moving ADE, wtftp": ["405.3", "369.9"],
            "KAGC moving ADE, transformer": ["440.8", "394.1"],
            "KAGC moving ADE, itransformer": ["447.6", "390.4"],
            "KAGC moving ADE, patchtst": ["938.7", "564.3"],
            "KAGC moving ADE, dlinear": ["639.1", "596.9"],
            "KAGC moving ADE, trajairnet": ["1430.5", "1598.4"],
            "KBTP strict moving, turn 15 to 45 deg, MERIT vs IMM": ["151.1", "130.8", "-13.4", "-23.8", "-4.2"],
            "MERIT LSTM vs CV, KBTP": ["-47.2", "-51.2", "-42.6", "-55.0", "-56.1", "-53.6"],
            "MERIT LSTM vs KF-CV, KBTP": ["-39.9", "-43.4", "-36.4", "-47.1", "-48.5", "-45.3"],
            "MERIT LSTM vs IMM, KBTP": ["-14.8", "-20.2", "-9.6", "-29.1", "-31.0", "-26.3"],
            "MERIT LSTM vs CV, KAGC": ["-60.1", "-67.5", "-52.6", "-65.7", "-71.6", "-60.6"],
            "MERIT LSTM vs KF-CV, KAGC": ["+18.1", "+0.6", "+36.8", "+6.5", "-10.3", "+21.5"],
            "MERIT LSTM vs IMM, KAGC": ["+22.6", "+0.6", "+45.4", "+10.7", "-10.8", "+30.6"],
            "windows": ["246", "258", "31"],
        })
        self.assertEqual(recompute(), expected)
        self.assertEqual(recompute(bootstrap=True), expected)


if __name__ == "__main__":
    unittest.main()
