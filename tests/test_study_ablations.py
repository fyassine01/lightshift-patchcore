"""Ablations A2 (coreset size) and A4 (single-family B1 banks): allocation, cache, skipped cells. Synthetic only."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from experiments import next_study
from lightshift import shifts
from lightshift.methods import invariant_bank as b1
from lightshift.methods import pipeline as pl
from lightshift.methods import toy
from lightshift.study import design, runner, schemas, tables

FAMILIES = shifts.LIGHTING_FAMILIES
SIZES = (0.01, 0.10, 0.25)
# A record exactly as written on 30 December 2026, before the ablation fields existed.
OLD_RECORD = {"schema_version": 1, "qr": "qr3", "dataset": "synthetic", "method": "B1", "family": "gamma", "level": 1,
              "seed": 0, "draw": 0, "n_correction": 0, "n_calibration": 0, "status": "RUN", "reason": "",
              "metrics": {"auroc": 1.0, "fpr": 0.0, "recall": 1.0, "threshold": 1.0, "balanced_accuracy": 1.0},
              "evidence": schemas.SYNTHETIC_EVIDENCE}


def run(cells, **kw):
    return runner.run_cells(cells, seeds=[0], draws=1, alpha=0.10, **kw)


def family_cell(bank, family, level=1, percentage=0.10):
    return design.Cell("a4-b1-family", "B1", family, level, 0, 0, coreset_percentage=percentage, b1_families=(bank,))


def size_cell(method, percentage, family="gamma", level=3):
    return design.Cell("a2-coreset", method, family, level, 0, 0, coreset_percentage=percentage)


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = design.load_study()

    def test_plan_reports_the_planned_counts(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(next_study.main(["--plan"]), 0)
        plan = json.loads(out.getvalue())
        self.assertEqual(plan["a2-coreset"], {"cells": 96, "run": 96, "not_run": 0})
        self.assertEqual(plan["a4-b1-family"], {"cells": 80, "run": 65, "not_run": 15})

    def test_coreset_cells_cross_every_factor_once(self):
        cells = design.coreset_ablation_cells(self.study)
        seen = {(c.coreset_percentage, c.method, c.family, c.level) for c in cells}
        conditions = {("reference", 0)} | {(f, lvl) for f in FAMILIES for lvl in shifts.LEVELS}
        self.assertEqual(seen, {(p, m, *c) for p in SIZES for m in ("vanilla", "B1") for c in conditions})
        self.assertEqual(len(seen), len(cells))

    def test_skipped_cells_are_exactly_the_contained_families(self):
        cells = design.b1_family_cells(self.study)
        self.assertEqual(len({(c.b1_families, c.family, c.level) for c in cells}), 80)
        for c in cells:
            contained = c.family in c.b1_families
            self.assertEqual(c.status, design.NOT_RUN if contained else design.RUN)
            self.assertEqual("protocol P13" in c.reason and repr(c.family) in c.reason, contained)
        self.assertEqual(sum(c.family == "reference" for c in cells), 5)

    def test_check_study_refuses_bad_sizes_and_frozen_claims(self):
        for section, key, value in (("ablation_coreset", "percentages", [0.1, 0.1]),
                                    ("ablation_coreset", "percentages", []),
                                    ("ablation_coreset", "percentages", [1.0]),
                                    ("ablation_b1_family", "coreset_percentage", 10),
                                    ("ablation_coreset", "parameters_status", "frozen"),
                                    ("ablation_b1_family", "parameters_status", "frozen")):
            bad = copy.deepcopy(self.study)
            bad[section][key] = value
            with self.subTest(section=section, key=key, value=value), self.assertRaises(ValueError):
                design.check_study(bad)


class AllocationTests(unittest.TestCase):
    """Equal budgets, checked on records written to disk and read back."""

    @classmethod
    def setUpClass(cls):
        study = design.load_study()
        cells = [c for c in design.coreset_ablation_cells(study) if c.level in (0, 3)]
        cells += [c for c in design.b1_family_cells(study) if c.level in (0, 3)]
        with tempfile.TemporaryDirectory() as tmp:
            path = schemas.write_jsonl(Path(tmp) / "r.jsonl", run(cells))
            cls.records = schemas.read_jsonl(path)
        cls.a2 = [r for r in cls.records if r["qr"] == "a2-coreset"]
        cls.a4 = [r for r in cls.records if r["qr"] == "a4-b1-family"]

    def test_vanilla_and_b1_have_the_same_budget_at_every_size(self):
        pairs = {}
        for r in self.a2:
            m = r["metrics"]
            self.assertEqual(m["bank_rows"], int(m["bank_source_patches"] * r["coreset_percentage"]))
            pairs.setdefault((r["coreset_percentage"], r["family"], r["level"]), {})[r["method"]] = m
        self.assertEqual(len(pairs), 3 * 6)
        for key, pair in pairs.items():
            self.assertEqual(set(pair), {"vanilla", "B1"}, key)
            for field in ("bank_rows", "bank_bytes", "bank_source_patches"):
                self.assertEqual(pair["vanilla"][field], pair["B1"][field], (key, field))
            self.assertGreater(pair["B1"]["bank_pool_patches"], pair["vanilla"]["bank_pool_patches"])
        self.assertEqual({r["coreset_percentage"]: r["metrics"]["bank_rows"] for r in self.a2},
                         {0.01: 7, 0.10: 76, 0.25: 192})

    def test_single_family_banks_have_the_vanilla_budget_and_one_family(self):
        ran = [r for r in self.a4 if r["status"] == "RUN"]
        vanilla = {r["metrics"]["bank_bytes"] for r in self.a2
                   if r["method"] == "vanilla" and r["coreset_percentage"] == 0.10}
        self.assertEqual({r["metrics"]["bank_rows"] for r in ran}, {76})
        self.assertEqual({r["metrics"]["bank_bytes"] for r in ran}, vanilla)
        self.assertEqual({r["metrics"]["bank_pool_patches"] for r in ran}, {768 * 4})      # source + 3 levels
        self.assertEqual({tuple(r["b1_families"]) for r in ran}, {(f,) for f in FAMILIES})

    def test_records_name_the_families_really_in_the_bank(self):
        for r in self.a2:
            expected = [] if r["method"] == "vanilla" else [f for f in FAMILIES if f != r["family"]]
            self.assertEqual(r["b1_families"], expected)
        for r in self.records:
            if r["status"] == "RUN":
                self.assertNotIn(r["family"], r["b1_families"])

    def test_skipped_cells_are_recorded_with_their_reason(self):
        skipped = [r for r in self.a4 if r["status"] == "NOT RUN"]
        self.assertEqual(len(skipped), 5)                     # level 3 of each family
        for r in skipped:
            self.assertEqual((r["b1_families"], r["metrics"]), ([r["family"]], {}))
            self.assertIn("protocol P13", r["reason"])

    def test_size_010_reproduces_the_default_study(self):
        """Same settings by another route: the 10 % A2 cells equal the QR3 cells of the unchanged path."""
        old = run([design.Cell("qr3", m, f, lvl, 0, 0) for m in ("vanilla", "B1")
                   for f, lvl in (("reference", 0), ("gamma", 3))])
        for r in old:
            self.assertFalse(set(r) & set(schemas.OPTIONAL))
            new = next(x for x in self.a2 if x["coreset_percentage"] == 0.10
                       and all(x[k] == r[k] for k in ("method", "family", "level")))
            self.assertEqual({k: new["metrics"][k] for k in r["metrics"]}, r["metrics"])

    def test_tables_separate_the_factors_and_carry_the_banner(self):
        rows = tables.summarize(self.records)
        self.assertEqual(len(rows), len(self.records))
        self.assertTrue(tables.markdown(rows).startswith(f"> {tables.BANNER}"))
        notes = {(r["qr"], r["note"]) for r in rows if r["method"] == "B1" and r["family"] == "reference"}
        self.assertEqual(notes, {("a2-coreset", tables.REFERENCE_B1_NOTE),
                                 ("a4-b1-family", tables.REFERENCE_PARTIAL_B1_NOTE)})
        self.assertEqual(list(tables.summarize([OLD_RECORD])[0])[:6],
                         ["qr", "method", "family", "level", "n_correction", "n_calibration"])
        self.assertFalse(set(tables.summarize([OLD_RECORD])[0]) & set(schemas.OPTIONAL))


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.world = runner.make_world(0)
        self.cache = runner._Cache()

    def get(self, spec=pl.MethodSpec(b1=True), family="gamma", alpha=0.10, percentage=0.10, shrinkage=0.1,
            params=None, b1_families=None):
        return self.cache.detector(self.world, spec, family, alpha, percentage, shrinkage, params, b1_families)

    def test_cells_that_differ_only_by_size_do_not_share_a_bank(self):
        for spec in (pl.MethodSpec(), pl.MethodSpec(b1=True)):
            self.assertEqual([len(self.get(spec, percentage=p).bank) for p in SIZES], [7, 76, 192])
        self.assertEqual(len(self.cache.fitted), 6)

    def test_cells_that_differ_only_by_bank_families_do_not_share_a_bank(self):
        banks = {f: self.get(b1_families=(f,)) for f in FAMILIES if f != "gamma"}
        banks["default"] = self.get()
        self.assertEqual(len(self.cache.fitted), 5)
        for name, det in banks.items():
            expected = tuple(f for f in FAMILIES if f != "gamma") if name == "default" else (name,)
            self.assertEqual(det.bank_record.families, expected)
        self.assertEqual(len({d.bank.tobytes() for d in banks.values()}), 5)

    def test_every_fitting_parameter_is_in_the_key(self):
        t1 = pl.MethodSpec(correction="t1")
        for changes in ({"alpha": 0.2}, {"shrinkage": 0.2}, {"percentage": 0.25}, {"family": "shade"}):
            self.get(), self.get(**changes)
        self.assertEqual(len(self.cache.fitted), 5)
        for budget in ("vanilla", "percentage"):
            self.assertEqual(self.get(t1, params={"t1_budget": budget}).t1_budget, budget)
        self.assertEqual(len(self.cache.fitted), 7)

    def test_equal_cells_reuse_the_fit_and_get_independent_copies(self):
        first = self.get(b1_families=("shade", "contrast"))
        first.bank[:] = 0
        with mock.patch.object(pl.Detector, "fit_source", side_effect=AssertionError("refitted")):
            second = self.get(b1_families=("contrast", "shade"))      # same set, other order
        self.assertGreater(abs(second.bank).sum(), 0)
        self.assertEqual(len(self.cache.fitted), 1)

    def test_shared_run_equals_isolated_runs(self):
        """Each cell gives the same record alone, and among cells that could have polluted its cache."""
        cells = ([size_cell(m, p) for p in SIZES for m in ("vanilla", "B1")]
                 + [family_cell(b, "gamma", 3) for b in ("brightness", "shade")])
        alone = [run([c])[0] for c in cells]
        self.assertEqual(run(cells), alone)
        self.assertEqual(run(cells[::-1])[::-1], alone)


class SkippedCellTests(unittest.TestCase):
    def test_forcing_a_contained_family_raises(self):
        for family in FAMILIES:
            with self.subTest(family=family), self.assertRaises(shifts.ShiftLeakError):
                run([family_cell(family, family)])
        forced = [replace(c, status=design.RUN, reason="") for c in design.b1_family_cells(design.load_study())
                  if c.status == design.NOT_RUN]
        self.assertEqual(len(forced), 15)
        for cell in forced:
            with self.assertRaises(shifts.ShiftLeakError):
                b1.augmentation_plan(cell.family, bank_families=cell.b1_families)

    def test_the_bank_is_checked_again_when_it_is_scored(self):
        """Even if a wrong bank were handed over, it is not scored on a family it contains."""
        world = runner.make_world(0)
        det = runner._Cache().detector(world, pl.MethodSpec(b1=True), "gamma", 0.10, 0.10, 0.1, None, ("shade",))
        with self.assertRaises(shifts.ShiftLeakError):
            runner._evaluate(det, world, "shade", 1, 0, 0, 0)

    def test_a_skipped_cell_builds_no_bank(self):
        cell = next(c for c in design.b1_family_cells(design.load_study()) if c.status == design.NOT_RUN)
        with mock.patch.object(pl.Detector, "fit_source", side_effect=AssertionError("a bank was built")):
            self.assertEqual(run([cell])[0]["status"], "NOT RUN")


class BankFamiliesTests(unittest.TestCase):
    def test_explicit_lists(self):
        for family in FAMILIES:
            others = [f for f in FAMILIES if f != family]
            self.assertEqual(b1.augmentation_plan(family, bank_families=others[::-1]), b1.augmentation_plan(family))
        self.assertEqual(b1.augmentation_plan(None, bank_families=["gamma"]), [("gamma", lvl, None) for lvl in (1, 2, 3)])

    def test_bad_lists_are_refused(self):
        for bad in ((), ("blur",), ("gamma", "gamma"), "gamma"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                b1.augmentation_plan("shade", bank_families=bad)
        with self.assertRaises(ValueError):                   # greyscale drops temperature: nothing is left
            b1.augmentation_plan("gamma", greyscale=True, bank_families=("temperature",))
        with self.assertRaises(ValueError):                   # bank families without B1
            pl.Detector(toy.ToyBackbone(), pl.MethodSpec(), alpha=0.1, percentage=0.1, seed=0, b1_families=("gamma",))


class SchemaTests(unittest.TestCase):
    def good(self, **kw):
        rec = copy.deepcopy(OLD_RECORD) | {"qr": "a4-b1-family", "coreset_percentage": 0.10, "b1_families": ["shade"]}
        rec["metrics"] |= {"bank_rows": 76, "bank_bytes": 4864, "bank_source_patches": 768, "bank_pool_patches": 3072}
        return rec | kw

    def test_records_written_before_the_change_still_validate(self):
        self.assertEqual(schemas.validate(copy.deepcopy(OLD_RECORD)), OLD_RECORD)

    def test_ablation_records_are_checked(self):
        schemas.validate(self.good())
        wrong_budget = self.good()
        wrong_budget["metrics"] = wrong_budget["metrics"] | {"bank_rows": 77}
        for bad in (self.good(b1_families=["gamma"]), self.good(b1_families=[]), self.good(b1_families=["blur"]),
                    self.good(method="vanilla"), self.good(coreset_percentage=1.0), self.good(coreset_percentage=1),
                    wrong_budget, {k: v for k, v in self.good().items() if k != "b1_families"},
                    {k: v for k, v in self.good().items() if k != "coreset_percentage"}):
            with self.assertRaises(ValueError):
                schemas.validate(bad)


class CliTests(unittest.TestCase):
    def test_real_datasets_stay_refused(self):
        for qr in design.ABLATION_QRS:
            for dataset in schemas.REAL_DATASETS:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(next_study.main(["--dataset", dataset, "--qr", qr]), 2)

    def test_cli_writes_one_draw_per_seed_and_bannered_tables(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(next_study.main(["--qr", "a4-b1-family", "--families", "gamma", "--draws", "3",
                                              "--out", tmp, "--tracker", "none"]), 0)
            records = schemas.read_jsonl(Path(tmp) / "records_a4-b1-family.jsonl")
            self.assertEqual((len(records), sum(r["status"] == "NOT RUN" for r in records)), (15, 3))
            self.assertEqual({r["draw"] for r in records}, {0})
            self.assertIn("SYNTHETIC DATA", (Path(tmp) / "summary_a4-b1-family.md").read_text(encoding="utf-8"))
            self.assertIn("SYNTHETIC DATA", (Path(tmp) / "summary_a4-b1-family.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
