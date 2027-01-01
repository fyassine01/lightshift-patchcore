"""Ablation A1 (layer2, layer3, both): same split, same number of bank vectors, measured memory. Synthetic only."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import layer_bank_memory, next_study
from lightshift import patchcore as pc
from lightshift import shifts
from lightshift.methods import alignment as b2
from lightshift.methods import invariant_bank as b1
from lightshift.methods import pipeline as pl
from lightshift.methods import toy
from lightshift.study import design, runner, schemas, tables

SETTINGS = (("layer2",), ("layer3",), ("layer2", "layer3"))


def run(cells, seeds=(0,), **kw):
    return runner.run_cells(cells, seeds=list(seeds), draws=1, alpha=0.10, **kw)


def cell(layers, family="gamma", level=3, method="vanilla", n_corr=0, n_cal=0):
    return design.Cell("a1-layers", method, family, level, n_corr, n_cal, coreset_percentage=0.10, layers=layers)


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = design.load_study()

    def test_plan_reports_the_planned_counts(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(next_study.main(["--plan"]), 0)
        self.assertEqual(json.loads(out.getvalue())["a1-layers"], {"cells": 48, "run": 48, "not_run": 0})

    def test_only_the_layers_change(self):
        cells = design.layer_ablation_cells(self.study)
        conditions = {("reference", 0)} | {(f, lvl) for f in shifts.LIGHTING_FAMILIES for lvl in shifts.LEVELS}
        self.assertEqual({(c.layers, c.family, c.level) for c in cells}, {(s, *c) for s in SETTINGS for c in conditions})
        self.assertEqual({(c.method, c.coreset_percentage, c.n_correction, c.n_calibration) for c in cells},
                         {("vanilla", 0.10, 0, 0)})
        self.assertEqual(design.REFERENCE_LAYERS, ("layer2", "layer3"))

    def test_check_study_refusals(self):
        for key, value in (("settings", [["layer2"], ["layer3"]]), ("settings", [["layer2"], ["layer2"], ["layer3"]]),
                           ("settings", [["layer2"], ["layer3"], ["layer3", "layer2"]]), ("coreset_percentage", 0.25),
                           ("coreset_percentage", 0.0), ("parameters_status", "frozen")):
            bad = copy.deepcopy(self.study)
            bad["ablation_layers"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                design.check_study(bad)


class ToyLayeredBackboneTests(unittest.TestCase):
    def test_shapes_follow_the_real_aggregation(self):
        image = toy.synthetic_set(1, seed=1)[0][1]
        for layers, grid in ((SETTINGS[0], (8, 8)), (SETTINGS[1], (4, 4)), (SETTINGS[2], (8, 8))):
            backbone = toy.ToyLayeredBackbone(layers)
            features, got = backbone(image)
            self.assertEqual((got, features.shape, features.dtype), (grid, (grid[0] * grid[1], 32), np.float32))
            self.assertEqual(backbone.patches_per_image, len(features))
            self.assertEqual(backbone.config.layers, layers)

    def test_the_settings_share_the_same_network(self):
        image = toy.synthetic_set(1, seed=1)[0][1]
        maps = [toy.ToyLayeredBackbone(s).feature_maps(image) for s in SETTINGS]
        for m in maps[1:]:
            for layer in ("layer2", "layer3"):
                np.testing.assert_array_equal(m[layer], maps[0][layer])
        self.assertEqual((maps[0]["layer2"].shape, maps[0]["layer3"].shape), ((16, 8, 8), (32, 4, 4)))
        outputs = [toy.ToyLayeredBackbone(s)(image)[0] for s in SETTINGS]
        self.assertFalse(np.array_equal(outputs[0], outputs[2]))
        self.assertEqual(len({toy.ToyLayeredBackbone(s).version for s in SETTINGS}), 3)

    def test_bad_layers_are_refused(self):
        for bad in ((), ("layer1",), ("layer3", "layer2"), ("layer2", "layer2")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                toy.ToyLayeredBackbone(bad)


class RecordTests(unittest.TestCase):
    """Checked on records written to disk and read back."""

    @classmethod
    def setUpClass(cls):
        cells = [c for c in design.layer_ablation_cells(design.load_study()) if c.level in (0, 3)]
        cls.raw = []
        with tempfile.TemporaryDirectory() as tmp:
            path = schemas.write_jsonl(Path(tmp) / "r.jsonl", run(cells, seeds=(0, 1), raw=cls.raw))
            cls.records = schemas.read_jsonl(path)

    def by_layers(self, key):
        out = {}
        for r in self.records:
            out.setdefault(tuple(r["layers"]), set()).add(r["metrics"][key])
        return out

    def test_same_number_of_vectors_and_measured_memory(self):
        self.assertEqual(self.by_layers("bank_rows"), {s: {76} for s in SETTINGS})
        self.assertEqual(self.by_layers("bank_dim"), {s: {32} for s in SETTINGS})
        for r in self.records:
            m = r["metrics"]
            self.assertEqual(m["bank_bytes"], m["bank_rows"] * m["bank_dim"] * 4)           # float32

    def test_memory_differences_are_recorded(self):
        """Same bank, but layer3 alone chooses it among four times fewer patches and scores fewer per image."""
        self.assertEqual(self.by_layers("bank_source_patches"), {SETTINGS[0]: {768}, SETTINGS[1]: {192}, SETTINGS[2]: {768}})
        self.assertEqual(self.by_layers("bank_pool_bytes"),
                         {SETTINGS[0]: {98304}, SETTINGS[1]: {24576}, SETTINGS[2]: {98304}})
        self.assertEqual(self.by_layers("query_patches"), {SETTINGS[0]: {64}, SETTINGS[1]: {16}, SETTINGS[2]: {64}})
        self.assertEqual(self.by_layers("bank_reference_patches"), {s: {768} for s in SETTINGS})

    def test_the_three_settings_use_the_split_of_the_other_studies(self):
        for seed in (0, 1):
            hashes = {r["split_sha256"] for r in self.records if r["seed"] == seed}
            self.assertEqual(hashes, {runner.split_sha256(runner.make_world(seed))})
        self.assertEqual(len({r["split_sha256"] for r in self.records}), 2)
        world = runner.make_world(0)
        changed = runner.World(**{**world.__dict__, "test_normal": world.test_normal[::-1]})
        self.assertNotEqual(runner.split_sha256(changed), runner.split_sha256(world))

    def test_tables_separate_the_settings(self):
        rows = tables.summarize(self.records)
        self.assertEqual(len(rows), 3 * 6)                                  # seeds averaged, settings not
        self.assertEqual({r["layers"] for r in rows}, {"layer2", "layer3", "layer2+layer3"})
        self.assertTrue(tables.markdown(rows).startswith(f"> {tables.BANNER}"))

    def test_schema_refuses_incomplete_or_wrong_records(self):
        good = self.records[0]
        schemas.validate(copy.deepcopy(good))
        for key in ("layers", "split_sha256", "coreset_percentage"):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                schemas.validate({k: v for k, v in good.items() if k != key})
        for change in ({"bank_rows": 75}, {"bank_reference_patches": 192}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                schemas.validate(good | {"metrics": good["metrics"] | change})
        with self.assertRaises(ValueError):
            schemas.validate(good | {"metrics": {k: v for k, v in good["metrics"].items() if k != "bank_dim"}})


class RunnerTests(unittest.TestCase):
    def test_settings_do_not_share_a_cached_bank(self):
        cells = [cell(s) for s in SETTINGS] + [design.Cell("a2-coreset", "vanilla", "gamma", 3, 0, 0, coreset_percentage=0.10)]
        alone = [run([c])[0] for c in cells]
        self.assertEqual(run(cells), alone)
        self.assertEqual(run(cells[::-1])[::-1], alone)
        world, cache = runner.make_world(0), runner._Cache()
        banks = [cache.detector(world, pl.MethodSpec(), "gamma", 0.1, 0.1, 0.1, layers=s).bank.tobytes()
                 for s in (*SETTINGS, None)]
        self.assertEqual((len(cache.fitted), len(set(banks))), (4, 4))

    def test_the_older_groups_never_use_the_layered_backbone(self):
        old = [design.Cell("qr3", "vanilla", "gamma", 3, 0, 0),
               design.Cell("a2-coreset", "vanilla", "gamma", 3, 0, 0, coreset_percentage=0.10)]
        with mock.patch.object(toy, "ToyLayeredBackbone", side_effect=AssertionError("layered backbone used")):
            records = run(old)
        for r in records:
            self.assertFalse({"layers", "split_sha256"} & set(r))
            self.assertFalse(set(schemas.LAYER_KEYS) & set(r["metrics"]))

    def test_b2_source_statistics_come_from_the_same_layers(self):
        world = runner.make_world(0)
        for layers in SETTINGS:
            det = runner._Cache().detector(world, pl.MethodSpec(b2="b2a", b3=True), "gamma", 0.1, 0.1, 0.1, layers=layers)
            backbone = toy.ToyLayeredBackbone(layers)
            expected = b2.estimate_statistics([backbone(im)[0] for _, im, _ in world.source], [i for i, _, _ in world.source])
            np.testing.assert_array_equal(det.source_stats.mean, expected.mean)
            np.testing.assert_array_equal(det.source_stats.std, expected.std)

    def test_a_common_budget_larger_than_the_layer3_pool_is_refused(self):
        with self.assertRaises(ValueError):
            run([design.Cell("a1-layers", "vanilla", "gamma", 3, 0, 0, coreset_percentage=0.25, layers=("layer3",))])


class ExplicitBudgetTests(unittest.TestCase):
    def test_budget_replaces_the_percentage_only_when_given(self):
        data = toy.synthetic_set(4, seed=0)
        images, ids = [im for _, im, _ in data], [i for i, _, _ in data]
        default = b1.build_banks(images, ids, toy.ToyBackbone(), percentage=0.1, seed=0, test_family="gamma")
        same = b1.build_banks(images, ids, toy.ToyBackbone(), percentage=0.5, seed=0, test_family="gamma", budget=25)
        for name in ("vanilla", "b1"):
            self.assertEqual((len(default[name][0]), default[name][1].budget), (25, 25))
            np.testing.assert_array_equal(default[name][0], same[name][0])


class RealClassTests(unittest.TestCase):
    """The real WRN50 PatchCore with random weights, on images made in memory."""

    @classmethod
    def setUpClass(cls):
        cls.network = pc.load_backbone(pretrained=False)
        cls.result = layer_bank_memory.measure(n_images=3, network=cls.network)

    def test_dimensions_and_bytes_of_the_three_settings(self):
        rows = {tuple(r["layers"]): r for r in self.result["settings"]}
        self.assertEqual({k: r["patches_per_image"] for k, r in rows.items()}, dict(zip(SETTINGS, (784, 196, 784))))
        self.assertEqual({k: r["raw_channels"] for k, r in rows.items()}, dict(zip(SETTINGS, (512, 1024, 1536))))
        for r in rows.values():
            self.assertEqual((r["bank_vectors"], r["vector_dim"], r["dtype"]), (int(3 * 784 * 0.01), 1024, "float32"))
            self.assertEqual(r["bank_bytes"], r["bank_vectors"] * 1024 * 4)
        self.assertEqual(rows[("layer2",)]["candidate_bytes"], 4 * rows[("layer3",)]["candidate_bytes"])

    def test_single_layer_patchcore_predicts(self):
        import torch
        model = pc.PatchCore(pc.PatchCoreConfig(layers=("layer3",), coreset_percentage=0.05), backbone=self.network)
        batch = torch.zeros(2, 3, 224, 224)
        batch[1] += 0.5
        model.fit([batch])
        scores, patches, maps = model.predict(batch)
        self.assertEqual((scores.shape, patches.shape, maps[0].shape), ((2,), (2, 14, 14), (224, 224)))


class CliTests(unittest.TestCase):
    def test_real_datasets_stay_refused(self):
        for dataset in schemas.REAL_DATASETS:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(next_study.main(["--dataset", dataset, "--qr", "a1-layers"]), 2)

    def test_cli_writes_one_draw_per_seed_and_bannered_tables(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(next_study.main(["--qr", "a1-layers", "--families", "shade", "--draws", "3", "--out", tmp,
                                              "--tracker", "none"]), 0)
            records = schemas.read_jsonl(Path(tmp) / "records_a1-layers.jsonl")
            self.assertEqual((len(records), {r["draw"] for r in records}), (9, {0}))
            for name in ("summary_a1-layers.md", "summary_a1-layers.csv"):
                self.assertIn("SYNTHETIC DATA", (Path(tmp) / name).read_text(encoding="utf-8").splitlines()[0])

    def test_memory_script_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "m.json"
            out.write_text("keep", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(layer_bank_memory.main(["--out", str(out)]), 2)
            self.assertEqual(out.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
