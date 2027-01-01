"""Inspection API v2 with the mock (synthetic) model. No benchmark image is used."""
import base64
import io
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from lightshift.methods import toy
from lightshift.service.api import Settings, create_app
from lightshift.service.models import ToyInspectionModel

TOKEN = "test-token"
PRODUCT = toy.SYNTHETIC_PRODUCT


def b64(image):
    out = io.BytesIO()
    image.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ToyInspectionModel()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.client = self.make_client()

    def make_client(self, token=TOKEN):
        app = create_app(Settings(store_dir=Path(self.tmp.name), api_token=token, log_level="WARNING"), model=self.model)
        return TestClient(app)

    def cal_images(self, lighting="brightness-2", n=20, offset=0):
        r = self.client.get("/demo/calibration-set", params={"lighting": lighting, "n": n, "offset": offset})
        self.assertEqual(r.status_code, 200)
        return r.json()["images"]

    def calibrate(self, images, client=None, token=TOKEN, **kw):
        body = {"product": PRODUCT, "lighting": "brightness-2", "images": images, "confirmed_normal": True,
                "operator": "tester", **kw}
        return (client or self.client).post("/calibrate", json=body, headers={"X-API-Token": token} if token else {})

    def sample(self, lighting="brightness-2", defect=False, index=0):
        return self.client.get("/demo/sample", params={"lighting": lighting, "defect": defect, "index": index}).json()["image"]

    def predict(self, image, client=None, lighting="brightness-2", **kw):
        return (client or self.client).post("/predict", json={"image": image, "product": PRODUCT,
                                                              "lighting": lighting, **kw})

    def test_health_is_degraded_without_calibration(self):
        h = self.client.get("/health").json()
        self.assertEqual(h["status"], "degraded")
        self.assertTrue(h["bank_loaded"])
        self.assertTrue(h["model"]["mock"])
        self.assertTrue(any("no active calibration" in w for w in h["warnings"]))

    def test_predict_without_calibration_returns_vanilla_only(self):
        r = self.predict(self.sample())
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIsNone(body["adapted"])
        self.assertIn("POST /calibrate", body["adapted_unavailable_reason"])
        self.assertTrue(body["baseline"]["heatmap"].startswith("data:image/png;base64,"))
        self.assertTrue(0 < body["baseline"]["p_value"] <= 1)
        self.assertIn("Indicative", body["heatmap_note"])

    def test_calibration_access_rules(self):
        images = self.cal_images()
        self.assertEqual(self.calibrate(images, token=None).status_code, 403)
        self.assertEqual(self.calibrate(images, token="wrong").status_code, 403)
        disabled = self.make_client(token=None)
        self.assertEqual(self.calibrate(images, client=disabled).status_code, 403)
        self.assertEqual(self.calibrate(images, confirmed_normal=False).status_code, 422)
        self.assertEqual(self.calibrate(images, operator=" ").status_code, 422)
        self.assertEqual(self.calibrate(images, alpha=0.01).status_code, 422)     # would raise the threshold
        self.assertEqual(self.calibrate(images, alpha=0.10).status_code, 201)

    def test_too_few_images_are_refused_with_the_minimum(self):
        r = self.calibrate(self.cal_images(n=8), b2_variant="b2b")
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["detail"]["minimum_calibration_images"], 9)
        r = self.calibrate(self.cal_images(n=9), b2_variant="b2a")
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["detail"]["minimum_images"], 10)
        self.assertEqual(self.calibrate(self.cal_images(n=9), b2_variant="b2b").status_code, 201)

    def test_duplicates_and_reused_bank_images_are_refused(self):
        images = self.cal_images(n=12)
        self.assertEqual(self.calibrate(images[:11] + images[:1]).status_code, 422)
        bank_image = b64(toy.synthetic_set(1, seed=7001, prefix="bank")[0][1])
        self.assertEqual(self.calibrate(images[:11] + [bank_image]).status_code, 409)

    def test_calibrate_then_predict(self):
        r = self.calibrate(self.cal_images())
        self.assertEqual(r.status_code, 201, r.text)
        cal = r.json()
        self.assertEqual((cal["n_correction"], cal["n_calibration"], cal["k"]), (10, 10, 10))
        self.assertTrue(cal["active"])
        record = self.client.get(f"/calibrations/{cal['calibration_id']}").json()
        self.assertEqual(len(set(record["correction_image_sha256"]) & set(record["calibration_image_sha256"])), 0)
        self.assertEqual(record["bank_version"], self.model.bank_version)
        for defect in (False, True):
            body = self.predict(self.sample(defect=defect, index=3)).json()
            ls = body["adapted"]
            self.assertEqual(ls["calibration_id"], cal["calibration_id"])
            self.assertEqual(ls["decision"] == "defect", ls["p_value"] <= 0.10 + 1e-12)
            self.assertEqual(ls["decision"] == "defect", ls["score"] > ls["threshold"])
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        self.assertEqual(len(self.client.get("/history").json()["predictions"]), 2)

    def test_calibrations_are_never_overwritten_and_can_be_reactivated(self):
        first = self.calibrate(self.cal_images()).json()["calibration_id"]
        second = self.calibrate(self.cal_images(offset=20), b2_variant="b2c").json()["calibration_id"]
        self.assertNotEqual(first, second)
        listed = self.client.get("/calibrations").json()["calibrations"]
        self.assertEqual({c["calibration_id"] for c in listed}, {first, second})
        self.assertEqual([c["calibration_id"] for c in listed if c["active"]], [second])
        r = self.client.post(f"/calibrations/{first}/activate", json={"operator": "tester"},
                             headers={"X-API-Token": TOKEN})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.predict(self.sample()).json()["adapted"]["calibration_id"], first)
        self.assertEqual(self.client.post(f"/calibrations/{first}/activate", json={"operator": "x"}).status_code, 403)

    def test_a_second_worker_sees_the_same_active_calibration(self):
        for variant in ("b2a", "b2c", "b2b"):
            cal_id = self.calibrate(self.cal_images(n=12), b2_variant=variant).json()["calibration_id"]
            other = self.make_client()
            image = self.sample(index=5)
            a = self.predict(image).json()["adapted"]
            b = self.predict(image, client=other).json()["adapted"]
            self.assertEqual(a["calibration_id"], cal_id)
            self.assertEqual(b["calibration_id"], cal_id)
            self.assertAlmostEqual(a["score"], b["score"], places=6)

    def test_metrics_drift_and_validation(self):
        self.calibrate(self.cal_images())
        self.predict(self.sample())
        m = self.client.get("/metrics").json()
        self.assertTrue(any(k.startswith("POST /predict") for k in m["requests"]))
        self.assertIn("p95_ms", m["latency"]["POST /predict"])
        drift = next(iter(m["score_drift"].values()))
        self.assertEqual(drift["status"], "insufficient data")
        d = self.client.get("/drift", params={"product": PRODUCT, "lighting": "brightness-2"}).json()
        self.assertEqual(len(d["feature_drift"]["per_channel"]), self.model.source_stats.dim)
        self.assertEqual(len(d["recent_scores"]), 1)
        self.assertEqual(self.predict(self.sample(), lighting="bad name!").status_code, 422)
        r = self.client.post("/predict", json={"image": self.sample(), "product": "bottle", "lighting": "x"})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(self.predict("!!").status_code, 422)

    def test_mock_results_are_never_labelled_as_patchcore(self):
        body = self.predict(self.sample()).json()
        self.assertTrue(body["mock_model"])
        self.assertIn("MOCK MODEL", body["model_notice"])
        self.assertNotIn("PatchCore", body["baseline"]["method"])
        self.assertTrue(self.client.get("/health").json()["model"]["mock"])
        self.calibrate(self.cal_images())
        body = self.predict(self.sample()).json()
        self.assertNotIn("PatchCore", body["adapted"]["method"])
        self.assertTrue(self.client.get("/history").json()["predictions"][0]["mock_model"])

    def test_a_toy_model_cannot_be_declared_real(self):
        from lightshift.service.models import DetectorModel
        det = self.model.detector
        for product in (PRODUCT, "bottle"):
            with self.assertRaises(ValueError):
                DetectorModel("fake", product, det, "v", [], is_mock=False)
        with self.assertRaises(TypeError):
            DetectorModel("fake", "bottle", det, "v", [], is_mock=None)

    def test_demo_allocation_is_labelled_and_explicit_allocation_is_recorded(self):
        r = self.calibrate(self.cal_images()).json()
        self.assertTrue(r["allocation_rule"].startswith("DEMONSTRATION"))
        self.assertIn("not a scientific setting", r["allocation_rule"])
        self.assertEqual((r["n_correction"], r["n_calibration"]), (10, 10))
        r = self.calibrate(self.cal_images(offset=40), n_correction=5).json()
        self.assertEqual((r["n_correction"], r["n_calibration"], r["allocation_rule"]),
                         (5, 15, "explicit n_correction in the request"))
        r = self.calibrate(self.cal_images(offset=80), b2_variant="b2c").json()
        self.assertEqual((r["b2c_shrinkage"], r["b2c_shrinkage_status"]), (0.1, "demo"))

    def test_a_non_mock_model_never_uses_demonstration_settings(self):
        class Unmocked:                         # test double: the toy model as if it were not a mock
            is_mock = False

            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

        def client(**settings):
            app = create_app(Settings(store_dir=Path(self.tmp.name) / str(len(settings)), api_token=TOKEN,
                                      log_level="WARNING", **settings), model=Unmocked(self.model))
            return TestClient(app)

        c = client()
        r = self.calibrate(self.cal_images(), client=c)
        self.assertEqual(r.status_code, 422)
        self.assertIn("no frozen QR3/P3 allocation", r.text)
        self.assertEqual(self.calibrate(self.cal_images(), client=c, b2_variant="b2c", n_correction=10).status_code, 422)
        r = self.calibrate(self.cal_images(), client=c, n_correction=10)
        self.assertEqual((r.status_code, r.json()["allocation_rule"]), (201, "explicit n_correction in the request"))
        c = client(b2c_shrinkage=0.37)          # changing lambda alone does not unlock B2c
        self.assertEqual(self.calibrate(self.cal_images(), client=c, b2_variant="b2c", n_correction=10).status_code, 422)
        c = client(frozen_allocation={20: 8}, frozen_allocation_decision="TEST-ALLOC-1")
        r = self.calibrate(self.cal_images(offset=40), client=c).json()
        self.assertEqual((r["n_correction"], r["allocation_rule"]), (8, "frozen study allocation (TEST-ALLOC-1)"))
        self.assertEqual(self.calibrate(self.cal_images(n=25), client=c).status_code, 422)   # n not in the allocation
        c = client(frozen_allocation={20: 8}, frozen_allocation_decision="TEST-ALLOC-1", b2c_shrinkage_status="frozen",
                   b2c_shrinkage_decision="TEST-LAMBDA-1")
        r = self.calibrate(self.cal_images(offset=80), client=c, b2_variant="b2c")
        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.json()["b2c_shrinkage_status"], "frozen")

    def test_settings_refuse_unapproved_scientific_values(self):
        import tomllib
        from lightshift.paths import ROOT_DIR
        from lightshift.service.api import PROTOCOL_ALPHA
        protocol = tomllib.loads((ROOT_DIR / "configs" / "protocol_v2.2.toml").read_text(encoding="utf-8"))
        self.assertEqual(PROTOCOL_ALPHA, protocol["calibration"]["alpha"])
        base = dict(store_dir=Path(self.tmp.name))
        bad = [dict(alpha=0.05), dict(allowed_alphas=(0.10, 0.05)), dict(allowed_alphas=(0.05,)),
               dict(b2c_shrinkage_status="frozen"),                            # frozen without a decision reference
               dict(b2c_shrinkage_status="frozen", b2c_shrinkage_decision="  "),
               dict(b2c_shrinkage_status="approved"), dict(b2c_shrinkage_decision="X"),
               dict(frozen_allocation={20: 10}),                               # frozen without a decision reference
               dict(frozen_allocation_decision="X"),
               dict(frozen_allocation={20: 12}, frozen_allocation_decision="X"),     # n_cal 8 < 9
               dict(frozen_allocation={20: 0}, frozen_allocation_decision="X"),
               dict(frozen_allocation={"20": 10}, frozen_allocation_decision="X"),
               dict(frozen_allocation={20: True}, frozen_allocation_decision="X")]
        for kw in bad:
            with self.assertRaises(ValueError, msg=str(kw)):
                Settings(**base, **kw)
        Settings(**base, frozen_allocation={20: 11}, frozen_allocation_decision="X")   # n_cal 9: allowed

    def test_calibration_from_another_bank_version_is_refused(self):
        cal_id = self.calibrate(self.cal_images()).json()["calibration_id"]
        record_path = Path(self.tmp.name) / "calibrations" / f"{cal_id}.json"
        import json
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["bank_version"] = "another-bank"
        record_path.write_text(json.dumps(record), encoding="utf-8")
        fresh = self.make_client()      # new worker: reads the record from disk
        self.assertEqual(self.predict(self.sample(), client=fresh).status_code, 409)

    def test_create_without_activation_keeps_the_active_calibration(self):
        first = self.calibrate(self.cal_images()).json()["calibration_id"]
        second = self.calibrate(self.cal_images(offset=20), activate=False).json()
        self.assertFalse(second["active"])
        self.assertEqual(self.predict(self.sample()).json()["adapted"]["calibration_id"], first)
        events = self.client.app.state.store.events()
        self.assertEqual([e["event"] for e in events], ["created", "activated", "created"])

    def test_concurrent_calibrations_and_predictions(self):
        from concurrent.futures import ThreadPoolExecutor
        sets = [self.cal_images(offset=20 * k) for k in range(4)]
        with ThreadPoolExecutor(4) as pool:
            ids = list(pool.map(lambda imgs: self.calibrate(imgs).json()["calibration_id"], sets))
        self.assertEqual(len(set(ids)), 4)
        active = self.client.app.state.store.active(PRODUCT, "brightness-2")
        self.assertIn(active, ids)
        image = self.sample()
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: self.predict(image).json()["adapted"]["score"], range(8)))
        self.assertEqual(len(set(round(r, 9) for r in results)), 1)
        self.assertEqual(len(self.client.get("/calibrations").json()["calibrations"]), 4)

    def test_requests_are_logged_as_structured_events(self):
        app = create_app(Settings(store_dir=Path(self.tmp.name), api_token=TOKEN, log_level="INFO"), model=self.model)
        with self.assertLogs("lightshift.service", "INFO") as logs:
            TestClient(app).get("/health")
        event = logs.records[-1].fields
        self.assertEqual((event["event"], event["route"], event["status"]), ("request", "/health", 200))
        create_app(Settings(store_dir=Path(self.tmp.name), log_level="WARNING"), model=self.model)

    def test_conditions_frontend_and_synthetic_evaluation(self):
        c = self.client.get("/conditions").json()
        self.assertEqual(len(c["lighting_labels"]), 16)
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("LightShift", page.text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        ev = self.client.get("/evaluation/synthetic", params={"lighting": "gamma-2"}).json()
        self.assertEqual(len(ev["rows"]), 5)
        self.assertIn("SYNTHETIC DATA", ev["banner"])
        self.assertEqual(self.client.get("/demo/sample", params={"lighting": "free-label"}).status_code, 422)


class ParallelStartTests(unittest.TestCase):
    """Parallel first requests share one model: the coreset draw uses the process-wide random state."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = Settings(store_dir=Path(folder.name), api_token=TOKEN, log_level="WARNING")

    def count_slow_calls(self, result):
        calls = []

        def slow(*args, **kwargs):
            calls.append(1)
            time.sleep(0.3)
            return result
        return calls, slow

    def get_in_parallel(self, client, path, n=8):
        with ThreadPoolExecutor(n) as pool:
            return [r.status_code for r in pool.map(lambda _: client.get(path), range(n))]

    def test_the_model_is_loaded_once(self):
        calls, slow = self.count_slow_calls(ToyInspectionModel())
        with mock.patch("lightshift.service.api.load_model", slow):
            codes = self.get_in_parallel(TestClient(create_app(self.settings)), "/demo/sample")
        self.assertEqual((set(codes), len(calls)), ({200}, 1))

    def test_the_evaluation_runs_once(self):
        calls, slow = self.count_slow_calls([])
        with mock.patch("lightshift.study.runner.run_cells", slow):
            codes = self.get_in_parallel(TestClient(create_app(self.settings, ToyInspectionModel())), "/evaluation/synthetic")
        self.assertEqual((set(codes), len(calls)), ({200}, 1))


class StoreRetryTests(unittest.TestCase):
    """Windows: os.replace onto a file that another worker or thread holds open raises PermissionError."""

    def setUp(self):
        from lightshift.service import store as st
        self.st = st
        self.tmp = tempfile.TemporaryDirectory()
        self.store = st.CalibrationStore(self.tmp.name)
        self.cal_id = self.store.create({"product": PRODUCT, "lighting": "gamma-2"}, {"x": [1.0]})

    def tearDown(self):
        self.tmp.cleanup()

    def test_activation_retries_a_transient_permission_error(self):
        from unittest import mock
        real, calls = self.st.os.replace, []

        def flaky(src, dst):
            calls.append(dst)
            if len(calls) <= 2:
                raise PermissionError(5, "Access is denied")
            return real(src, dst)

        with mock.patch.object(self.st.os, "replace", flaky), mock.patch.object(self.st, "RETRY_DELAY_S", 0):
            self.store.activate(self.cal_id, "tester")
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.store.active(PRODUCT, "gamma-2"), self.cal_id)

    def test_a_permanent_permission_error_is_not_hidden(self):
        from unittest import mock
        with mock.patch.object(self.st.os, "replace", side_effect=PermissionError(5, "Access is denied")) as rep, \
                mock.patch.object(self.st, "RETRY_DELAY_S", 0):
            with self.assertRaises(PermissionError):
                self.store.activate(self.cal_id, "tester")
        self.assertEqual(rep.call_count, self.st.RETRY_ATTEMPTS)
        self.assertIsNone(self.store.active(PRODUCT, "gamma-2"))
        self.assertNotIn("activated", [e["event"] for e in self.store.events()])


if __name__ == "__main__":
    unittest.main()
