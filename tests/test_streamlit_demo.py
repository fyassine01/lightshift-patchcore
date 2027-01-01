"""Streamlit demo (docs/STREAMLIT_DEMO.md): synthetic images only.

Three groups: files and separation (always run), the real WRN50 chain (needs the cached weights, never
downloads them), and the page itself (needs streamlit, which lives in its own environment).
"""
import ast
import csv
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.streamlit_demo import core, lighting
from app.streamlit_demo.make_synthetic import grid, part, write
from lightshift import conformal, shifts
from lightshift import patchcore as pc
from lightshift.methods import alignment as b2
from lightshift.metrics import channel_drift
from lightshift.splits import LeakageError

DEMO = Path(core.__file__).parent
HAS_WEIGHTS = pc.weights_path().exists()
HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None


def png(image, fmt="PNG", **options):
    out = io.BytesIO()
    image.save(out, format=fmt, **options)
    return out.getvalue()


def items(seeds, defect=None, prefix="img"):
    return [core.make_item(f"{prefix}_{s}.png", png(part(s, defect))) for s in seeds]


class FilesTest(unittest.TestCase):
    def test_renamed_or_recompressed_png_is_the_same_image(self):
        image = part(1)
        a = core.make_item("a.png", png(image, compress_level=1))
        b = core.make_item("b.png", png(image, compress_level=9))
        self.assertNotEqual(a.data, b.data)
        self.assertEqual(a.image_id, b.image_id)
        self.assertEqual(core.unique([a, b]), ([a], [b]))
        self.assertEqual(core.shared([b], [a.image_id]), [b])

    def test_unusable_files_are_refused(self):
        good = png(part(1))
        deep = Image.fromarray(np.zeros((8, 8), dtype=np.uint16))
        for data in (b"", b"not an image", good[:len(good) // 2], png(part(1), "BMP"), png(deep)):
            with self.subTest(data=data[:8]), self.assertRaises(core.ImageError):
                core.make_item("x.png", data)

    def test_other_modes_and_exif_orientation(self):
        for mode in ("L", "RGBA", "P"):
            self.assertEqual(core.decode(png(part(1).convert(mode))).mode, "RGB")
        exif = Image.Exif()
        exif[0x0112] = 6
        self.assertEqual(core.decode(png(part(1).resize((40, 20)), "JPEG", exif=exif)).size, (20, 40))

    def test_configuration_is_the_validated_one(self):
        c = pc.PatchCoreConfig()
        self.assertEqual((c.layers, c.coreset_percentage, c.seed, c.num_nn, c.resize, c.imagesize),
                         (("layer2", "layer3"), 0.01, 0, 1, 256, 224))
        self.assertEqual((core.protocol_alpha(), core.protocol_version()), (0.10, "2.2"))

    def test_no_toy_mock_b1_or_scientific_metric_import(self):
        allowed = {"conformal", "patchcore", "threshold", "check_frozen", "load_protocol", "PatchCoreConfig",
                   "weights_path", "LeakageError", "alignment", "shifts", "channel_drift", "pilot_tensor", "shifted_canonical"}
        for name in ("core.py", "main.py", "lighting.py"):
            for node in ast.walk(ast.parse((DEMO / name).read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("lightshift"):
                    self.assertLessEqual({a.name for a in node.names}, allowed, name)
                elif isinstance(node, ast.Import):
                    self.assertFalse([a.name for a in node.names if a.name.startswith("lightshift")], name)

    def test_view_is_the_model_crop_and_overlay_scale_is_fixed(self):
        config = pc.PatchCoreConfig()
        image = part(1).resize((400, 300))
        view = core.model_view(image, config)
        tail = pc.image_transform(config).transforms[2:]
        x = view
        for step in tail:
            x = step(x)
        np.testing.assert_array_equal(x.numpy(), pc.image_transform(config)(image).numpy())
        self.assertAlmostEqual(core.visible_share((400, 300), config), 0.765625 * 0.75)
        zero = core.overlay(view, np.zeros((224, 224)), 5.0)
        np.testing.assert_array_equal(np.asarray(zero), np.asarray(view.convert("L").convert("RGB")))
        top = np.asarray(core.overlay(view, np.full((224, 224), 10.0), 5.0))
        np.testing.assert_array_equal(top, np.asarray(core.overlay(view, np.full((224, 224), 99.0), 5.0)))

    def test_split_is_disjoint_complete_and_independent_of_upload_order(self):
        group = items(range(5000, 5012))
        a, b = lighting.split(group, 3)
        c, d = lighting.split(group[::-1], 3)
        self.assertEqual(([i.image_id for i in a], [i.image_id for i in b]),
                         ([i.image_id for i in c], [i.image_id for i in d]))
        self.assertEqual((len(a), len(b)), (3, 9))
        self.assertEqual({i.image_id for i in a + b}, {i.image_id for i in group})
        for n in range(10, 60):
            k = lighting.default_correction(n, 0.10)
            self.assertTrue(k >= 1 and n - k >= 9)
            if n >= 30:                                            # one outlier can no longer set the threshold
                self.assertLess(conformal.conformal_rank(n - k, 0.10), n - k)
            self.assertEqual(k >= lighting.ADVISED_CORRECTION, n >= 14)
        self.assertEqual(lighting.default_correction(30, 0.10), 10)

    def test_bounded_b2_caps_the_factor_only(self):
        rng = np.random.default_rng(0)
        source = b2.estimate_statistics([rng.normal(1, [1, 1, 1], (500, 3))])
        target = rng.normal(3, [1, 0.8, 1e-3], (500, 3)).astype(np.float32)      # channel 2 is almost dead
        plain = b2.make_alignment("b2a").fit(source, [target], ["a"])
        fixed = lighting.BoundedAlignment().fit(source, [target], ["a"])
        a, b = plain.transform(target), fixed.transform(target)
        np.testing.assert_array_equal(a[:, :2], b[:, :2])                       # below the bound: exactly B2a
        np.testing.assert_allclose(b.mean(0), source.mean, atol=1e-4)           # mean still fully corrected
        self.assertGreater(plain._scale[2], 500)
        self.assertEqual(fixed._scale[2], lighting.MAX_RESCALE)
        self.assertEqual(fixed.record()["variant"], "b2a_bornee")

    def test_families_are_those_of_the_protocol(self):
        self.assertEqual(set(lighting.FAMILIES), set(shifts.LIGHTING_FAMILIES))

    def test_bank_refuses_empty_repeated_and_oversized(self):
        one = items([1])[0]
        with self.assertRaises(ValueError):
            core.build_bank([])
        with self.assertRaises(core.SeparationError):
            core.build_bank([one, one])
        with self.assertRaises(ValueError):
            core.build_bank([one] * (core.MAX_BANK_IMAGES + 1))

    def test_synthetic_writer(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(write(folder, 2, 3, 4, 5),
                             {"1_reference": 2, "2_calibration": 3, "3_test": 8, "4_normales_cibles": 5})
            self.assertEqual(len(list(Path(folder, "3_test").glob("defaut_*.png"))), 4)
            write(Path(folder, "g"), 1, 1, 2, 1, piece="grille")
            self.assertEqual(len(list(Path(folder, "g", "3_test").glob("defaut_c*.png"))), 2)


@unittest.skipUnless(HAS_WEIGHTS, "WRN50 weights not cached")
class RealChainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = items(range(1000, 1012), prefix="ref")
        cls.normals = items(range(2000, 2012), prefix="cal")
        cls.bank = core.build_bank(cls.reference)
        cls.calibration, cls.seconds = core.calibrate(cls.bank, cls.normals, core.protocol_alpha())

    def test_real_wrn50_and_bank(self):
        model = self.bank.model
        self.assertIsInstance(model, pc.PatchCore)
        self.assertEqual(model.extractor.backbone.layer2[0].conv2.out_channels, 256)   # wide ResNet-50, not ResNet-18
        self.assertEqual(model.extractor.backbone.conv1.weight.shape, (64, 3, 7, 7))
        state = pc.torch.load(pc.verify_weights(), weights_only=True)
        self.assertTrue(pc.torch.equal(model.extractor.backbone.state_dict()["layer3.0.conv1.weight"],
                                       state["layer3.0.conv1.weight"]))
        r = self.bank.report
        self.assertEqual((r.images, r.patches, r.bank_size, r.grid), (12, 12 * 784, 94, (28, 28)))

    def test_same_bank_as_a_direct_fit(self):
        config = pc.PatchCoreConfig()
        pc.fix_seeds(config.seed)
        model = pc.PatchCore(config)
        tf = pc.image_transform(config)
        x = [tf(i.image()) for i in self.reference]
        model.fit(pc.torch.stack(x[k:k + 2]) for k in range(0, 12, 2))
        self.assertTrue(pc.torch.equal(model.bank, self.bank.model.bank))
        probe = items([3000])[0]
        result = core.analyse(self.bank, self.calibration, probe)
        scores, patch, maps = model.predict(tf(probe.image()).unsqueeze(0))
        self.assertEqual(result.score, float(scores[0]))
        np.testing.assert_array_equal(result.heatmap, maps[0])
        np.testing.assert_array_equal(result.patch_scores, patch[0])

    def test_threshold_is_the_project_conformal_threshold(self):
        c = self.calibration
        self.assertEqual(c.threshold, conformal.conformal_threshold(c.scores, 0.10))
        self.assertEqual((c.n, c.k), (12, 12))

    def test_refusals(self):
        with self.assertRaises(conformal.InsufficientCalibrationError):
            core.calibrate(self.bank, self.normals[:8], 0.10)
        with self.assertRaises(LeakageError):
            core.calibrate(self.bank, self.normals[:9] + self.reference[:1], 0.10)
        with self.assertRaises(LeakageError):
            core.calibrate(self.bank, self.normals[:9] + self.normals[:1], 0.10)
        for used in (self.reference[0], self.normals[0]):
            with self.assertRaises(core.SeparationError):
                core.analyse(self.bank, self.calibration, used)

    def test_strict_decision_scores_and_heatmap_position(self):
        for kind in ("rayure", "tache"):
            clean, bad = items([4000])[0], items([4000], kind)[0]
            a, b = (core.analyse(self.bank, self.calibration, i) for i in (clean, bad))
            self.assertGreater(b.score, a.score)
            for r in (a, b):
                self.assertEqual(r.decision == core.ANOMALY, r.score > r.threshold)
                self.assertEqual((r.patch_scores.shape, r.heatmap.shape), ((28, 28), (224, 224)))
                self.assertAlmostEqual(r.score, float(r.patch_scores.max()))
            # The map peaks where the defect was drawn (same seed: the defect is the only difference).
            views = [np.asarray(core.model_view(i.image(), self.bank.model.config), dtype=float) for i in (clean, bad)]
            ys, xs = np.nonzero(abs(views[0] - views[1]).sum(-1) > 60)
            y, x = np.unravel_index(b.heatmap.argmax(), b.heatmap.shape)
            self.assertLess(np.hypot(ys - y, xs - x).min(), 16)

    def test_exports(self):
        results = [core.analyse(self.bank, self.calibration, i) for i in items([4000], "rayure", prefix="=pièce")]
        table = list(csv.DictReader(io.StringIO(core.to_csv(results).decode("utf-8-sig"))))
        self.assertEqual(float(table[0]["score"]), results[0].score)
        self.assertTrue(table[0]["image"].startswith("'="))
        data = json.loads(core.to_json(results, self.bank, self.calibration))
        self.assertEqual(data["resultats"][0]["score"], results[0].score)
        self.assertEqual(data["avertissement"], core.NOTICE)
        self.assertFalse({"auroc", "f1", "precision", "rappel"} & {k.lower() for k in data["resume"]})


@unittest.skipUnless(HAS_WEIGHTS, "WRN50 weights not cached")
class LightingTest(unittest.TestCase):
    """Step 5 on synthetic images: the building blocks are checked against direct calls of the project code."""

    @classmethod
    def setUpClass(cls):
        cls.bank = core.build_bank(items(range(1000, 1010), prefix="ref"))
        cls.calibration, _ = core.calibrate(cls.bank, items(range(2000, 2009), prefix="cal"), 0.10)
        cls.target = items(range(5000, 5011), prefix="target")
        cls.tests = items([3000], prefix="ok") + items([4000], "rayure", prefix="bad")
        cls.result = lighting.compare(cls.bank, cls.calibration, cls.target, cls.tests, family="temperature",
                                      n_correction=2, alpha=0.10, bounded=False)

    def test_source_statistics_cover_all_patches_before_the_coreset(self):
        tf = pc.image_transform(self.bank.model.config)
        first = [core.make_item(f"{s}", png(part(s))) for s in range(1000, 1010)]
        blocks = [self.bank.model.embed(pc.torch.stack([tf(i.image()) for i in first[k:k + 2]]))[0].numpy()
                  for k in range(0, 10, 2)]
        expected = b2.estimate_statistics(blocks)
        self.assertEqual(self.bank.source_stats.n_patches, 7840)
        np.testing.assert_allclose(self.bank.source_stats.mean, expected.mean, rtol=1e-12)
        np.testing.assert_allclose(self.bank.source_stats.std, expected.std, rtol=1e-9)
        self.assertIsNone(self.bank.model.recorded)

    def test_level_0_is_the_plain_predict_path(self):
        for t in self.result.levels[0].tests:
            direct = core.analyse(self.bank, self.calibration, t.item)
            self.assertEqual(t.scores[lighting.VANILLA], direct.score)
            self.assertEqual(t.decisions[lighting.VANILLA], direct.decision)
            np.testing.assert_array_equal(t.maps[lighting.VANILLA], direct.heatmap)

    def test_lightshift_equals_a_direct_b2_b3_computation(self):
        level, model, source = self.result.levels[3], self.bank.model, self.bank.source_stats
        embed = lambda i: model.embed(lighting.pilot_tensor(i.image(), "temperature", 3).unsqueeze(0))[0].numpy()  # noqa: E731
        correction, rest = lighting.split(self.target, 2)
        t = np.concatenate([embed(i) for i in correction]).astype(np.float64)
        live = t.std(0) > 1e-6                  # a constant channel is shifted, not rescaled
        scale = np.where(live, source.std / np.where(live, t.std(0), 1), 1)
        score = lambda i: float(pc.squared_l2_nearest(  # noqa: E731
            ((embed(i) - t.mean(0)) * scale + source.mean).astype(np.float32), model.bank)[0].max())
        threshold = conformal.conformal_threshold([score(i) for i in rest], 0.10)
        self.assertAlmostEqual(level.thresholds[lighting.LIGHTSHIFT], threshold, places=3)
        for s in level.tests:
            self.assertAlmostEqual(s.scores[lighting.LIGHTSHIFT], score(s.item), places=3)
        self.assertAlmostEqual(level.drift_before, channel_drift(np.concatenate([embed(i) for i in rest]).mean(0),
                                                                 source.mean, source.std), places=4)

    def test_groups_thresholds_and_decisions(self):
        r = self.result
        self.assertEqual((len(r.correction_ids), len(r.calibration_ids)), (2, 9))
        self.assertFalse(set(r.correction_ids) & set(r.calibration_ids))
        for level in r.levels.values():
            self.assertEqual(level.thresholds[lighting.VANILLA], self.calibration.threshold)
            self.assertEqual(level.thresholds[lighting.B3_ONLY],
                             conformal.conformal_threshold(level.normal_scores, 0.10))
            self.assertEqual(level.alarm["status"], "insufficient data")          # 11 < 20 images
            for t in level.tests:
                self.assertEqual(t.scores[lighting.B3_ONLY], t.scores[lighting.VANILLA])
                for m in lighting.METHODS:
                    self.assertEqual(t.decisions[m] == core.ANOMALY, t.scores[m] > level.thresholds[m])
        self.assertLess(r.levels[3].drift_after, r.levels[3].drift_before)

    def test_refusals(self):
        def run(target=None, tests=None, k=2, family="gamma"):
            lighting.compare(self.bank, self.calibration, target or self.target, tests or self.tests,
                             family=family, n_correction=k, alpha=0.10)
        with self.assertRaises(conformal.InsufficientCalibrationError):
            run(k=3)                                                                # 8 left for B3
        with self.assertRaises(ValueError):
            run(k=0)
        for bad in ({"target": self.target[1:] + items([1000])}, {"target": self.target[1:] + items([2000])},
                    {"target": self.target[1:] + self.tests[:1]}, {"target": self.target + self.target[:1]},
                    {"tests": items([2000])}):
            with self.assertRaises(core.SeparationError):
                run(**bad)
        grey = core.make_item("grey.png", png(part(1).convert("L")))
        with self.assertRaisesRegex(ValueError, "niveaux de gris"):
            run(tests=[grey], family="temperature")

    def test_exports(self):
        table = list(csv.DictReader(io.StringIO(lighting.to_csv(self.result).decode("utf-8-sig"))))
        self.assertEqual(len(table), 4 * 2 * 3)
        data = json.loads(lighting.to_json(self.result, self.bank))
        self.assertEqual((data["b2"]["images"], data["b3"]["images"], data["b3_seul"]["images"]), (2, 9, 11))
        self.assertEqual([d["niveau"] for d in data["derive"]], [0, 1, 2, 3])
        self.assertEqual((data["b2"]["variante"], data["b2"]["facteur_maximal"]), ("b2a", None))
        facts = data["b3"]["seuils"]["3"]
        self.assertEqual((facts["rang"], facts["images"], facts["seuil_est_le_maximum"]), (9, 9, True))
        level = self.result.levels[3]
        self.assertEqual(facts["seuil"], level.thresholds[lighting.LIGHTSHIFT])
        source = {i.image_id: i.name for i in self.target}
        self.assertEqual(facts["image"], source[level.b3.image_ids[-1]])


@unittest.skipUnless(HAS_WEIGHTS, "WRN50 weights not cached")
class GridTest(unittest.TestCase):
    """The failure seen on grids, reproduced on synthetic ones: B2a on one image, without then with the bound."""

    def test_bound_repairs_the_threshold(self):
        def group(seeds, defect=None):
            return [core.make_item(f"{s}.png", png(grid(s, defect))) for s in seeds]
        bank = core.build_bank(group(range(1000, 1020)))
        calibration, _ = core.calibrate(bank, group(range(2000, 2009)), 0.10)
        target, tests = group(range(5000, 5010)), group([7000, 7002], "casse") + group([7001, 7003], "colle")
        out = {}
        for bounded in (False, True):
            level = lighting.run_level(bank, calibration, target, tests, 1, 0.10, "brightness", 3, bounded=bounded)
            out[bounded] = level
        self.assertGreater(out[False].factor_max, 10)
        self.assertEqual(out[False].factor_max, out[True].factor_max)
        self.assertGreater(out[False].thresholds[lighting.LIGHTSHIFT], 2 * out[True].thresholds[lighting.LIGHTSHIFT])
        detected = {b: sum(t.decisions[lighting.LIGHTSHIFT] == core.ANOMALY for t in r.tests) for b, r in out.items()}
        self.assertEqual(detected[True], 4)
        self.assertLess(detected[False], 4)
        for m in (lighting.VANILLA, lighting.B3_ONLY):                          # the other methods do not move
            self.assertEqual(out[False].thresholds[m], out[True].thresholds[m])


class ResultsTabTest(unittest.TestCase):
    """The results tab shows the archived figures, recall next to the false alarms."""

    def test_tables_follow_the_archived_files(self):
        from app.streamlit_demo import results
        data = results.load()
        shown = {r["methode"]: r for r in results.table(data["shifts"])}
        self.assertEqual(set(shown), set(results.METHODS))
        b3 = next(r for r in data["shifts"] if r["methode"] == "B3")
        self.assertAlmostEqual(shown["B3"]["fausses_alarmes"], 100 * b3["fpr"])
        self.assertAlmostEqual(shown["B3"]["defauts_trouves"], 100 * b3["recall"])
        self.assertEqual(len(results.curves(data["families"], "shade", results.DEFAULT)), 3 * 3 * 2)

    def test_written_conclusions_match_the_files(self):
        from app.streamlit_demo import results
        rows = {r["methode"]: r for r in results.load()["shifts"]}
        text = " ".join(results.CONCLUSIONS)
        for value in (rows["PatchCore"]["fpr"], rows["PatchCore"]["recall"], rows["B3"]["recall"]):
            self.assertIn(f"{100 * value:.0f} %", text)
        lows = [r["recall_moins_B3_bas"] for m, r in rows.items() if m.endswith("+ B3") or m.endswith("+B3")]
        self.assertTrue(all(low <= 0 for low in lows))             # no variant is clearly above B3 alone


@unittest.skipUnless(HAS_STREAMLIT and HAS_WEIGHTS, "needs streamlit and the WRN50 weights")
class PageTest(unittest.TestCase):
    def test_full_path_through_the_page(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(DEMO / "main.py"), default_timeout=120).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.warning[0].value, core.NOTICE)

        def button(label):
            return next(b for b in at.button if b.label == label)

        def files(role, group):
            next(u for u in at.file_uploader if u.key == f"up_{role}").set_value(
                [(i.name, i.data, "image/png") for i in group]).run()

        def confirm(role):
            next(c for c in at.checkbox if c.key.startswith(f"ok_{role}_")).check().run()

        for label in ("Construire la mémoire PatchCore", "Calibrer le seuil", "Analyser les images"):
            self.assertTrue(button(label).disabled)
        button("Charger le modèle").click().run()
        reference, normals = items(range(1000, 1006)), items(range(2000, 2009))
        files("bank", reference)
        self.assertTrue(button("Construire la mémoire PatchCore").disabled)       # not confirmed yet
        confirm("bank")
        button("Construire la mémoire PatchCore").click().run()
        self.assertFalse(at.exception)
        files("cal", normals[:8])
        confirm("cal")
        self.assertTrue(button("Calibrer le seuil").disabled)                      # 8 < 9
        files("cal", normals[:8] + reference[:1])
        confirm("cal")
        self.assertTrue(button("Calibrer le seuil").disabled)                      # shared with the bank
        files("cal", normals)
        confirm("cal")
        button("Calibrer le seuil").click().run()
        files("test", items([3000]) + items([4000], "rayure", prefix="def") + reference[:1])
        button("Analyser les images").click().run()
        self.assertFalse(at.exception)
        results = at.session_state["results"]
        self.assertEqual(len(results), 2)                                          # the bank image is excluded
        self.assertTrue(any("exclues du test" in e.value for e in at.error))
        self.assertEqual(at.dataframe[0].value["score"].tolist(), [r.score for r in results.values()])

        self.assertTrue(button("Comparer les méthodes").disabled)
        files("target", items(range(5000, 5009)) + reference[:1])
        confirm("target")
        self.assertTrue(button("Comparer les méthodes").disabled)                  # shared with the bank
        files("target", items(range(5000, 5010)))
        confirm("target")
        self.assertEqual(at.selectbox[0].value, "brightness")                       # never changes by itself
        self.assertTrue(any("B2 n'a que 1 image" in w.value for w in at.warning))
        next(s for s in at.selectbox).select("gamma").run()
        button("Comparer les méthodes").click().run()
        self.assertFalse(at.exception)
        comparison = at.session_state["comparison"]
        self.assertEqual((comparison.family, comparison.n_correction, len(comparison.levels)), ("gamma", 1, 4))
        self.assertTrue(comparison.bounded)
        self.assertTrue(any("score le plus élevé" in i.value or "anormalement haut" in i.value
                            for i in [*at.info, *at.warning]))
        at.select_slider[0].set_value(3).run()
        self.assertFalse(at.exception)
        shown = at.dataframe[1].value
        self.assertEqual(shown["score"].tolist(), [r["score"] for r in lighting.rows(comparison, 3)])


if __name__ == "__main__":
    unittest.main()
