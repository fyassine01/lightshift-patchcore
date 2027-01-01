"""Milestone 3 pilot helpers: features, groups, access guard, resources, artifacts, pre-flight.

Synthetic data and temporary directories only: no benchmark file is opened.
"""
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image
from torchvision.models.resnet import BasicBlock, ResNet

from lightshift import patchcore as pc
from lightshift.metrics import channel_drift
from lightshift.paths import ROOT_DIR
from lightshift.pilot import access, artifacts, features, preflight, resources
from lightshift.pilot import groups as pg
from lightshift.pilot import transforms as pt
from lightshift.runlog import config_hash

GATE_CONFIG_SHA256 = "b1db57840bd96a14286062cd910892935a256f58b8912c9bf91db476b9208a7e"


def tiny_backbone():
    torch.manual_seed(0)
    return ResNet(BasicBlock, [1, 1, 1, 1]).eval()


def batch(n=2, seed=0):
    rng = np.random.default_rng(seed)
    images = [Image.fromarray(rng.integers(0, 256, (240, 300, 3), dtype=np.uint8)) for _ in range(n)]
    return torch.stack([pt.pilot_tensor(i, "reference", 0) for i in images])


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = pc.PatchCore(pc.PatchCoreConfig(), backbone=tiny_backbone())
        cls.x = batch(3)
        cls.f, cls.grid, cls.raw = features.embed_with_raw(cls.model, cls.x)

    def test_embedding_is_the_patchcore_embedding(self):
        f, grid = self.model.embed(self.x)
        self.assertEqual(tuple(grid), tuple(self.grid))
        self.assertTrue(torch.equal(f, self.f))

    def test_raw_maps_are_the_extractor_outputs(self):
        maps = self.model.extractor(self.x)
        for layer in features.RAW_LAYERS:
            self.assertTrue(torch.equal(maps[layer], self.raw[layer]))
        with self.assertRaises(ValueError):
            features.check_raw_shapes(self.raw)                # tiny backbone: not the WRN50 shapes

    def test_channel_statistics_equal_the_direct_computation(self):
        sums = features.image_channel_sums(self.f, self.grid, self.raw)
        self.assertEqual(len(sums), 3)
        for layer in features.RAW_LAYERS:
            x = self.raw[layer].to(torch.float64)
            per_position = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1]).numpy()
            agg = features.aggregate(sums, layer)
            np.testing.assert_allclose(agg["mean"], per_position.mean(0), rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(agg["std"], per_position.std(0), rtol=1e-8, atol=1e-10)
            self.assertEqual((agg["n_positions"], agg["n_images"]), (len(per_position), 3))
            sub = features.aggregate(sums[1:], layer)        # any subset of images (the pool of one seed)
            np.testing.assert_allclose(sub["mean"], x[1:].mean(dim=(0, 2, 3)).numpy(), rtol=1e-10, atol=1e-12)
        emb = self.f.to(torch.float64).numpy()
        agg = features.aggregate(sums, features.EMBEDDING)
        np.testing.assert_allclose(agg["mean"], emb.mean(0), rtol=1e-10, atol=1e-12)
        self.assertEqual(agg["n_positions"], len(emb))
        with self.assertRaises(ValueError):
            features.aggregate([], "layer2")

    def test_sufficient_statistics_reconstruct_position_mean_and_std(self):
        """B: per image, layer and channel: sum, sum of squares, position count -> exact pooled moments."""
        rng = np.random.default_rng(4)
        maps = [torch.tensor(rng.normal(3, 2, (1, 5, h, w))) for h, w in ((7, 7), (4, 9), (6, 3), (2, 2))]
        stats = []
        for x in maps:                                         # different spatial sizes per image
            emb = torch.zeros(x.shape[2] * x.shape[3], 2)
            stats += features.image_channel_sums(emb, (x.shape[2], x.shape[3]), {"layer2": x})
        sums = np.stack([s["layer2"][0] for s in stats])
        squares = np.stack([s["layer2"][1] for s in stats])
        counts = np.array([s["layer2"][2] for s in stats])
        self.assertEqual(counts.tolist(), [49, 36, 18, 4])
        positions = np.concatenate([x[0].reshape(5, -1).T.numpy() for x in maps])
        mean, std = features.reconstruct(sums, squares, counts)
        np.testing.assert_allclose(mean, positions.mean(0), rtol=1e-12)
        np.testing.assert_allclose(std, positions.std(0), rtol=1e-10)    # population std (D6)
        w = np.array([[2, 0, 1, 3], [1, 1, 1, 1]])                       # image multiplicities (D4)
        mean_b, std_b = features.reconstruct(sums, squares, counts, w)
        for b in range(2):
            dup = np.concatenate([x[0].reshape(5, -1).T.numpy() for x, k in zip(maps, w[b]) for _ in range(k)])
            np.testing.assert_allclose(mean_b[b], dup.mean(0), rtol=1e-12)
            np.testing.assert_allclose(std_b[b], dup.std(0), rtol=1e-10)
        agg = features.aggregate(stats, "layer2")
        np.testing.assert_array_equal(agg["mean"], mean)
        self.assertEqual(agg["n_positions"], 107)
        with self.assertRaises(ValueError):
            features.reconstruct(sums, squares, counts, np.zeros(4))

    def test_drift_matches_metrics_channel_drift_and_counts_dropped_channels(self):
        rng = np.random.default_rng(0)
        mu_s, mu_t = rng.normal(size=16), rng.normal(size=16)
        sd = rng.uniform(0.5, 2, 16)
        sd[:3] = 0.0
        self.assertEqual(features.drift(mu_t, mu_s, sd), channel_drift(mu_t, mu_s, sd, eps=1e-6))
        self.assertEqual(features.dropped_channels(sd), 3)

    def test_sufficient_statistics_reproduce_every_drift_value(self):
        rng = np.random.default_rng(1)
        conds = [("reference", 0), ("gamma", 1), ("blur", 3)]
        width = {"layer2": 4, "layer3": 6, "embedding": 5}

        def agg(c):
            return {"mean": rng.normal(size=c), "std": rng.uniform(0.1, 1, c), "n_positions": 7, "n_images": 2}

        per_seed = {s: {"source": {k: agg(c) for k, c in width.items()},
                        "target": {cond: {k: agg(c) for k, c in width.items()} for cond in conds}} for s in (3, 1)}
        stats = features.drift_sufficient_statistics(per_seed, conds)
        self.assertEqual(stats["seeds"].tolist(), [1, 3])
        self.assertEqual(stats["layer3/mu_t"].shape, (2, 3, 6))
        rows = features.drift_table(stats)
        self.assertEqual(len(rows), 2 * 3 * 3)
        for r in rows:
            src = per_seed[r["seed"]]["source"][r["layer"]]
            tgt = per_seed[r["seed"]]["target"][(r["family"], r["level"])][r["layer"]]
            self.assertEqual(r["drift"], channel_drift(tgt["mean"], src["mean"], src["std"], eps=1e-6))


class WRN50Tests(unittest.TestCase):
    def test_raw_shapes_of_the_wide_resnet_with_random_weights(self):
        torch.manual_seed(0)
        model = pc.PatchCore(pc.PatchCoreConfig(), backbone=pc.load_backbone(pretrained=False))
        f, grid, raw = features.embed_with_raw(model, batch(1))
        features.check_raw_shapes(raw)
        self.assertEqual(tuple(grid), (28, 28))
        self.assertEqual(tuple(f.shape), (28 * 28, 1024))

    def test_gate_configuration_is_unchanged(self):
        self.assertEqual(config_hash(pc.PatchCoreConfig(seed=0).to_dict()), GATE_CONFIG_SHA256)


class GroupTests(unittest.TestCase):
    train = [f"train/{i:03d}.png" for i in range(150)]
    test = [f"test/{i:03d}.png" for i in range(30)]

    def test_sizes_disjointness_and_determinism(self):
        g = pg.build_groups(self.train, self.test, seed=2)
        self.assertEqual({k: len(v) for k, v in g.items()},
                         {"bank": 50, "source_calibration": 20, "target_pool": 80, "test": 30})
        self.assertEqual(set().union(g["bank"], g["source_calibration"], g["target_pool"]), set(self.train))
        self.assertEqual(g, pg.build_groups(self.train, self.test, seed=2))
        self.assertNotEqual(g["target_pool"], pg.build_groups(self.train, self.test, seed=3)["target_pool"])
        self.assertEqual(g["test"], sorted(self.test))       # test = the official test set, every seed

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            pg.build_groups(self.train[:100], self.test, 0)      # nothing left for the bank
        with self.assertRaises(ValueError):
            pg.build_groups(self.train, self.test + self.train[:1], 0)
        with self.assertRaises(ValueError):
            pg.build_groups(self.train, self.test, 0, sizes={"source_calibration": 5})

    def test_manifest_rows(self):
        g = pg.build_groups(self.train, self.test, 0, sizes={"source_calibration": 5, "target_pool": 10})
        labels = {i: int(n % 3 == 0) for n, i in enumerate(sorted(self.test))}
        rows = pg.manifest_rows("obj", 0, g, labels)
        self.assertEqual(len(rows), 180)
        self.assertTrue(all(r["scene_id"] == r["image_id"] for r in rows))
        self.assertEqual(sum(r["label"] for r in rows), sum(labels.values()))
        self.assertTrue(all(r["label"] == 0 for r in rows if r["group"] != "test"))

    def test_read_split_csv(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "split.csv"
            rows = [("a", "train", "normal", "a/n1.png", ""), ("a", "train", "normal", "a/n2.png", ""),
                    ("a", "test", "normal", "a/t1.png", ""), ("a", "test", "anomaly", "a/t2.png", "a/m2.png"),
                    ("b", "train", "normal", "b/n1.png", "")]
            write = lambda extra=(): self._csv(path, rows + list(extra))  # noqa: E731
            write()
            s = pg.read_visa_split(path, "a")
            self.assertEqual((s["train"], s["test"]), (["a/n1.png", "a/n2.png"], ["a/t1.png", "a/t2.png"]))
            self.assertEqual((s["labels"], s["masks"]), ({"a/t1.png": 0, "a/t2.png": 1}, {"a/t2.png": "a/m2.png"}))
            for bad in [("a", "train", "anomaly", "a/x.png", "a/mx.png"), ("a", "test", "anomaly", "a/y.png", ""),
                        ("a", "val", "normal", "a/z.png", ""), ("a", "test", "broken", "a/w.png", "")]:
                write([bad])
                with self.assertRaises(ValueError, msg=bad):
                    pg.read_visa_split(path, "a")
            write()
            with self.assertRaises(ValueError):
                pg.read_visa_split(path, "missing")

    @staticmethod
    def _csv(path, rows):
        with path.open("w", newline="", encoding="utf-8") as stream:
            w = csv.writer(stream)
            w.writerow(["object", "split", "label", "image", "mask"])
            w.writerows(rows)


def fake_record(step="6a"):
    """A SYNTHETIC test fixture in a temporary directory; never a genuine authorization."""
    return {"schema_version": 1, "dataset": "visa",
            "plan": {"revision": 7, "commit": access.PLAN_COMMIT},
            "authorized_step": step,
            "supervisor_confirmation": {"reference": "SYNTHETIC TEST FIXTURE", "sha256": "ab" * 32},
            "osf_registration": {"reference": "SYNTHETIC", "version": "1", "timestamp": "2027-01-02T10:00:00+01:00"},
            "user_authorization": {"step": step, "statement": "SYNTHETIC TEST FIXTURE", "date": "2027-01-03"}}


def directory_link(link: Path, target: Path) -> str:
    """A symlink, or on Windows without the symlink privilege a directory junction (also a link)."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return "symlink"
    except OSError:
        if os.name != "nt":
            raise
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
        return "junction"


def remove_link(link: Path) -> None:
    """Remove only the link itself, never what it points to."""
    if link.is_symlink():
        link.unlink()
    elif os.path.lexists(link) and getattr(link, "is_junction", lambda: False)():
        os.rmdir(link)


class AccessTests(unittest.TestCase):
    """Authorization records: LIGHTSHIFT_M3_AUTH_DIR, absolute, outside the repository, fail closed.

    Every record here is a SYNTHETIC fixture in a temporary directory outside the repository."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name).resolve()
        self.path = self.dir / "step_6a.json"
        self.env(self.dir)

    def env(self, value):
        patcher = mock.patch.dict(os.environ, {access.AUTH_DIR_ENV: str(value)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, record):
        self.path.write_text(record if isinstance(record, str) else json.dumps(record), encoding="utf-8")
        return self.path

    def refused(self, record, step="6a", msg=None):
        self.write(record)
        with self.assertRaises(access.RealDataAccessError, msg=msg):
            access.require_real_data_access(step)

    def test_fail_closed_without_the_variable(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(access.AUTH_DIR_ENV, None)
            for step in access.STAGE6_STEPS:
                with self.assertRaises(access.RealDataAccessError):
                    access.require_real_data_access(step)
            with self.assertRaises(access.RealDataAccessError):
                access.authorization_dir()
        self.env("   ")
        with self.assertRaises(access.RealDataAccessError):
            access.require_real_data_access("6a")

    def test_valid_external_directory_and_record(self):
        self.write(fake_record())
        before = sorted(p.name for p in self.dir.iterdir())
        self.assertEqual(access.authorization_dir(), self.dir)
        self.assertEqual(access.require_real_data_access("6a")["authorized_step"], "6a")
        with self.assertRaises(access.RealDataAccessError):
            access.require_real_data_access("6b")                    # no record for 6b: nothing created
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), before)
        with self.assertRaises(ValueError):
            access.require_real_data_access("7")
        with self.assertRaises(access.RealDataAccessError):
            access.require_real_data_access("6a", dataset="mvtec_ad")

    def test_missing_relative_or_non_directory_paths(self):
        self.env(self.dir / "absent")
        with self.assertRaises(access.RealDataAccessError):
            access.require_real_data_access("6a")
        self.assertFalse((self.dir / "absent").exists())                # never created
        self.env("relative/authorization")
        with self.assertRaises(access.RealDataAccessError):
            access.require_real_data_access("6a")
        self.write(fake_record())
        self.env(self.path)                                             # a file, not a directory
        with self.assertRaises(access.RealDataAccessError):
            access.require_real_data_access("6a")

    def test_paths_inside_the_repository_are_refused(self):
        # The refusal must not create anything. The original check (outputs/milestone3 absent) depended on
        # the machine: Stage 4 legitimately writes git-ignored outputs under outputs/milestone3/stage4.
        # This version is machine-independent and at least as strict: every probed path keeps its existence
        # state, nothing under outputs/milestone3 appears or disappears, and the authorization folder is absent.
        insides = (ROOT_DIR, ROOT_DIR / "configs", ROOT_DIR / "outputs" / "milestone3" / "authorization",
                   ROOT_DIR / "configs" / ".." / "docs")
        m3 = ROOT_DIR / "outputs" / "milestone3"
        inventory = lambda: sorted(str(p.relative_to(m3)) for p in m3.rglob("*")) if m3.exists() else None  # noqa: E731
        existed = {p: p.exists() for p in insides}
        before = inventory()
        for inside in insides:
            self.env(inside)
            with self.assertRaises(access.RealDataAccessError, msg=str(inside)):
                access.require_real_data_access("6a")
        self.assertEqual({p: p.exists() for p in insides}, existed)
        self.assertEqual(inventory(), before)
        self.assertFalse((m3 / "authorization").exists())

    def test_access_module_never_writes_files(self):
        source = Path(access.__file__).read_text(encoding="utf-8")
        for call in ("mkdir", "makedirs", "write_text", "write_bytes", "open(", "touch(", "replace(", "rename("):
            self.assertNotIn(call, source, call)

    def test_link_resolving_inside_the_repository_is_refused(self):
        link = self.dir / "auth_link"
        kind = directory_link(link, ROOT_DIR / "configs")
        self.addCleanup(remove_link, link)
        self.assertEqual(link.resolve(), (ROOT_DIR / "configs").resolve(), kind)
        self.env(link)
        with self.assertRaises(access.RealDataAccessError, msg=kind):
            access.require_real_data_access("6a")
        outer = self.dir / "outer"
        outer.mkdir()
        nested = outer / "via"
        directory_link(nested, ROOT_DIR)
        self.addCleanup(remove_link, nested)
        self.env(nested / "configs")                                    # link in a parent component
        with self.assertRaises(access.RealDataAccessError, msg=kind):
            access.require_real_data_access("6a")

    def test_record_file_symlink_is_refused(self):
        target = self.dir / "elsewhere.json"
        target.write_text(json.dumps(fake_record()), encoding="utf-8")
        try:
            os.symlink(target, self.path)
        except OSError:
            self.skipTest("file symlinks need a privilege on this Windows account; runs on the Linux CI")
        self.addCleanup(self.path.unlink)
        with self.assertRaises(access.RealDataAccessError):
            access.require_real_data_access("6a")

    def test_missing_or_extra_keys(self):
        self.refused({}, msg="empty")
        for key in fake_record():
            r = fake_record()
            r.pop(key)
            self.refused(r, msg=key)
        self.refused({**fake_record(), "note": "x"}, msg="extra key")
        for key in ("plan", "supervisor_confirmation", "osf_registration", "user_authorization"):
            r = fake_record()
            r[key] = {**r[key], "extra": "x"}
            self.refused(r, msg=f"{key} extra")
            r = fake_record()
            r[key].pop(next(iter(r[key])))
            self.refused(r, msg=f"{key} missing")

    def test_invalid_values(self):
        def changed(path, value):
            r = fake_record()
            node = r
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = value
            return r

        cases = {
            "schema 2": (("schema_version",), 2), "schema bool": (("schema_version",), True),
            "schema text": (("schema_version",), "1"), "dataset": (("dataset",), "mvtec_ad"),
            "plan revision": (("plan", "revision"), 6), "plan commit": (("plan", "commit"), "0" * 40),
            "short commit": (("plan", "commit"), access.PLAN_COMMIT[:7]),
            "step": (("authorized_step",), "6a,6b"), "list step": (("authorized_step",), ["6a"]),
            "sha short": (("supervisor_confirmation", "sha256"), "ab" * 31),
            "sha upper": (("supervisor_confirmation", "sha256"), "AB" * 32),
            "empty reference": (("supervisor_confirmation", "reference"), "  "),
            "osf version": (("osf_registration", "version"), ""),
            "no time zone": (("osf_registration", "timestamp"), "2027-01-02T10:00:00"),
            "bad timestamp": (("osf_registration", "timestamp"), "yesterday"),
            "user step": (("user_authorization", "step"), "6b"),
            "no statement": (("user_authorization", "statement"), ""),
            "bad date": (("user_authorization", "date"), "03/01/2027"),
        }
        for name, (path, value) in cases.items():
            self.refused(changed(path, value), msg=name)

    def test_strict_json(self):
        text = json.dumps(fake_record())
        self.refused(text[:-1], msg="truncated")
        self.refused(text.replace('"dataset": "visa"', '"dataset": "visa", "dataset": "visa"'), msg="duplicate")
        self.refused(text.replace('"schema_version": 1', '"schema_version": NaN'), msg="NaN")
        self.refused("[]", msg="not an object")
        self.path.write_bytes(b"\xef\xbb\xbf" + text.encode())
        with self.assertRaises(access.RealDataAccessError):
            access.require_real_data_access("6a")

    def test_visa_adapter_checks_before_opening_anything(self):
        from lightshift.pilot.runner import VisADataset
        with self.assertRaises(access.RealDataAccessError):
            VisADataset(self.dir, "6a")                                 # no record yet
        self.write(fake_record())
        with self.assertRaises(access.RealDataAccessError):
            VisADataset(self.dir, "6b")
        self.assertEqual(VisADataset(self.dir, "6a").root, self.dir)
        with mock.patch.dict(os.environ):
            os.environ.pop(access.AUTH_DIR_ENV, None)
            with self.assertRaises(access.RealDataAccessError):
                VisADataset(self.dir, "6a")

    def test_only_visa_and_synthetic_datasets(self):
        self.assertEqual(access.require_pilot_dataset("VisA"), "visa")
        self.assertEqual(access.require_pilot_dataset("synthetic"), "synthetic")
        for name in ("mvtec_ad", "MVTec", "m2ad", "mvtec_ad_2"):
            with self.assertRaises(access.RealDataAccessError, msg=name):
                access.require_pilot_dataset(name)
        with self.assertRaises(ValueError):
            access.require_pilot_dataset("other")


class ResourceTests(unittest.TestCase):
    def test_memory_gate_boundary(self):
        self.assertEqual(resources.memory_gate(100, 125)["status"], "PASS")
        self.assertEqual(resources.memory_gate(100, 124)["status"], resources.BLOCKED)
        self.assertEqual(resources.BLOCKED, "BLOCKED — resource constraints")

    def test_disk_gate_boundary(self):
        gib = 1024 ** 3
        self.assertEqual(resources.disk_gate(2 * gib, 7 * gib)["status"], "PASS")
        self.assertEqual(resources.disk_gate(2 * gib, 7 * gib - 1)["status"], resources.BLOCKED)

    def test_combined_gate(self):
        with tempfile.TemporaryDirectory() as d:
            ok = resources.resource_gate(10, 10, d, commit_available=13, free_bytes=6 * 1024 ** 3)
            self.assertEqual(ok["status"], "PASS")
            self.assertEqual(resources.resource_gate(10, 10, d, commit_available=12, free_bytes=6 * 1024 ** 3)["status"],
                             resources.BLOCKED)
            self.assertEqual(resources.resource_gate(10, 10, d, commit_available=13, free_bytes=1)["status"],
                             resources.BLOCKED)
            self.assertGreater(resources.disk_free(Path(d) / "not" / "yet"), 0)

    def test_dimension_gate(self):
        self.assertEqual(resources.STAGE4_WORKLOAD, (1000, 1000))
        self.assertEqual(resources.dimension_gate(1_000_000)["status"], "PASS")
        self.assertEqual(resources.dimension_gate(1_000_001)["status"], resources.BLOCKED)
        with tempfile.TemporaryDirectory() as d:
            gate = resources.resource_gate(10, 10, d, commit_available=13, free_bytes=6 * 1024 ** 3,
                                           max_image_pixels=1600 * 1100)
            self.assertEqual((gate["status"], gate["dimensions"]["status"]), (resources.BLOCKED, resources.BLOCKED))
            self.assertNotIn("dimensions", resources.resource_gate(10, 10, d, commit_available=13,
                                                                   free_bytes=6 * 1024 ** 3))

    def test_measurements(self):
        peaks = resources.process_peaks()
        self.assertGreater(peaks["peak_working_set"], 0)
        status = resources.commit_status()
        if status is not None:
            self.assertGreater(status["commit_available"], 0)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.git, self.ext = self.root / "git", self.root / "ext"

    def tearDown(self):
        self.tmp.cleanup()

    def test_user_paths_are_refused(self):
        for text in ("C:\\Users\\alice\\data", "c:/users/alice/x", "D:\\Users\\bob", str(Path.home() / "x")):
            with self.assertRaises(artifacts.StorageRuleError, msg=text):
                artifacts.check_no_user_path(text)
        for text in ("%USERPROFILE%/Downloads/x", "C:\\Users\\Public\\x", "outputs/milestone3/a.npz"):
            artifacts.check_no_user_path(text)
        with self.assertRaises(artifacts.StorageRuleError):
            artifacts.write_git_json(self.git / "a.json", {"path": str(Path.home() / "secret")}, self.git)
        self.assertFalse((self.git / "a.json").exists())

    def test_relative_locations(self):
        inside = self.root / "sub" / "f.npz"
        self.assertEqual(artifacts.relative_location(inside, root=self.root), "sub/f.npz")
        self.assertEqual(artifacts.relative_location(Path.home() / "a" / "b.npz", root=self.root),
                         "%USERPROFILE%/a/b.npz")

    def test_git_targets_and_size(self):
        with self.assertRaises(artifacts.StorageRuleError):
            artifacts.check_git_target(self.ext / "x.json", self.git)
        frozen = ROOT_DIR / "results" / "reproduction" / "x.json"
        with self.assertRaises(artifacts.StorageRuleError):
            artifacts.check_git_target(frozen, ROOT_DIR / "results")
        self.assertFalse(frozen.exists())
        big = self.root / "big.bin"
        big.write_bytes(b"0" * 101)
        self.assertEqual(artifacts.check_git_size(big, limit=101), 101)
        with self.assertRaises(artifacts.StorageRuleError):
            artifacts.check_git_size(big, limit=100)
        self.assertEqual(artifacts.GIT_DIR, ROOT_DIR / "results" / "milestone3")
        self.assertEqual(artifacts.EXTERNAL_DIR, ROOT_DIR / "outputs" / "milestone3")

    def test_oversized_git_artifact_stops_for_review_and_is_not_written(self):
        self.assertEqual(artifacts.GIT_FILE_LIMIT_BYTES, 10 * 1024 * 1024)
        big = {"x": "y" * (artifacts.GIT_FILE_LIMIT_BYTES + 1)}
        with self.assertRaises(artifacts.ReviewerApprovalRequired):
            artifacts.write_git_json(self.git / "o" / "big.json", big, self.git)
        rows = [{"object": "o", "seed": 0, "group": "test", "image_id": "i" * 1000, "label": 0, "family": "f",
                 "level": 0, "score": 0.0}] * 11000
        with self.assertRaises(artifacts.ReviewerApprovalRequired):
            artifacts.write_score_table(self.git / "o" / "scores.csv", rows, self.git)
        self.assertEqual(sorted(p.name for p in (self.git / "o").iterdir()), [])   # no file, no .part
        self.assertTrue(issubclass(artifacts.ReviewerApprovalRequired, artifacts.StorageRuleError))

    def test_score_table_round_trip_is_exact(self):
        values = [0.1 + 0.2, 1e-17, float(np.float32(0.3)), 123456.789012345678, np.float64(2) ** 0.5]
        rows = [{"object": "o", "seed": 1, "group": "test", "image_id": f"i{n}", "label": n % 2,
                 "family": "gamma", "level": 2, "score": v} for n, v in enumerate(values)]
        path = artifacts.write_score_table(self.git / "o" / "scores.csv", rows, self.git)
        back = artifacts.read_score_table(path)
        self.assertEqual([r["score"] for r in back], [float(v) for v in values])
        self.assertEqual(path.read_bytes().count(b"\r"), 0)

    def test_drift_statistics_round_trip(self):
        stats = {"seeds": np.array([0, 1]), "conditions": np.array(["reference:0", "gamma:1"]),
                 "eps": np.array(1e-6), "layer2/mu_s": np.random.default_rng(0).normal(size=(2, 4))}
        path = artifacts.write_drift_statistics(self.git / "o" / "drift_statistics.npz", stats, self.git)
        back = artifacts.read_drift_statistics(path)
        self.assertEqual(set(back), set(stats))
        for k in stats:
            np.testing.assert_array_equal(back[k], stats[k])
        with self.assertRaises(artifacts.StorageRuleError):
            artifacts.write_drift_statistics(self.git / "bad.npz", {"x": np.array([{}], dtype=object)}, self.git)

    def test_external_files_and_manifest(self):
        with self.assertRaises(artifacts.StorageRuleError):
            artifacts.write_external_npz(self.git / "x.npz", self.ext, a=np.zeros(3))
        a = artifacts.write_external_npz(self.ext / "o" / "a.npz", self.ext, a=np.arange(5))
        b = artifacts.write_external_npz(self.ext / "o" / "b.npz", self.ext, b=np.ones(2))
        manifest = artifacts.ExternalManifest()
        entry = manifest.add(a, "role a")
        manifest.add(b, "role b")
        self.assertEqual(entry["sha256"], artifacts.sha256_file(a))
        self.assertNotIn(":", entry["location"].replace("%USERPROFILE%", "")[:3])
        path = manifest.write(self.git / "o" / "external_manifest.json", self.git)
        artifacts.check_no_user_path(path.read_text(encoding="utf-8"))
        self.assertEqual(artifacts.verify_external_manifest(path, root=self.root), [])
        np.savez(a, a=np.arange(6))
        b.unlink()
        problems = {Path(p["location"]).name: p["problem"] for p in artifacts.verify_external_manifest(path, self.root)}
        self.assertEqual(problems, {"a.npz": "sha256 differs", "b.npz": "missing"})


class PreflightTests(unittest.TestCase):
    def test_visual_sample_positions(self):
        ids = [f"id{i}" for i in range(1, 101)]
        self.assertEqual(preflight.visual_sample(ids), [f"id{i}" for i in range(1, 101, 10)])
        self.assertEqual(preflight.visual_sample(ids[:25]), ["id1", "id11", "id21"])

    def test_contrast_ratio(self):
        img = np.full((224, 224, 3), 100, np.uint8)
        img[100:120, 100:120] = 200
        mask = np.zeros((224, 224), bool)
        mask[100:120, 100:120] = True
        before = Image.fromarray(img)
        self.assertEqual(preflight.contrast_ratio(before, before, mask), 1.0)
        after = Image.fromarray((img.astype(float) * 0.5).astype(np.uint8))
        self.assertAlmostEqual(preflight.contrast_ratio(before, after, mask), 0.5)
        self.assertIsNone(preflight.contrast_ratio(before, after, np.zeros_like(mask)))
        self.assertIsNone(preflight.contrast_ratio(Image.fromarray(np.full_like(img, 9)), after, mask))

    def test_contrast_ring_is_an_8_pixel_exterior_band_on_the_224_grid(self):
        self.assertEqual(preflight.RING_PX, 8)
        mask = np.zeros((224, 224), bool)
        mask[100:120, 100:120] = True
        ring = preflight.contrast_ring(mask)
        self.assertFalse((ring & mask).any())
        self.assertTrue(ring[92, 110] and not ring[91, 110])          # 8 px above the top edge, not 9
        self.assertTrue(ring[110, 127] and not ring[110, 128])        # 8 px right of the right edge
        self.assertTrue(ring[95, 95] and not ring[94, 94])            # corner: 7.07 in, 8.49 out (Euclidean)
        img = Image.fromarray(np.full((224, 224, 3), 50, np.uint8))
        with self.assertRaises(ValueError):
            preflight.contrast_ratio(img, img, np.zeros((256, 256), bool))
        small = Image.fromarray(np.full((100, 100, 3), 50, np.uint8))
        with self.assertRaises(ValueError):
            preflight.contrast_ratio(small, small, np.zeros((100, 100), bool))

    def test_contact_sheet_record(self):
        rng = np.random.default_rng(0)
        rows = []
        for i in range(2):
            original = Image.fromarray(rng.integers(0, 256, (240, 300, 3), dtype=np.uint8))
            mask = np.zeros((224, 224), bool)
            mask[90:130, 90:130] = True
            rows.append((f"img{i}", original, mask))
        with tempfile.TemporaryDirectory() as d:
            record = preflight.render_contact_sheet(rows, Path(d) / "sheet.png", tile=64)
            with Image.open(Path(d) / "sheet.png") as sheet:
                self.assertEqual(sheet.size[0], 64 * (1 + len(preflight.VISUAL_FAMILIES)))
            saved = json.loads((Path(d) / "sheet.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, json.loads(json.dumps(record)))
        self.assertEqual(len(record["tiles"]), 2 * (1 + len(preflight.VISUAL_FAMILIES)))
        for tile in record["tiles"]:
            if tile["family"] == "perspective":
                self.assertEqual((tile["contrast_ratio"], tile["mask_outline"]), (None, False))
            elif tile["family"] != "reference":
                self.assertIsInstance(tile["contrast_ratio"], float)
        self.assertIn("CC BY 4.0", record["attribution"]["licence"])
        self.assertIn("not made by this code", record["judgement"])

    def test_judgement_form_and_flags(self):
        with tempfile.TemporaryDirectory() as d:
            path = preflight.judgement_template(Path(d) / "j.csv", "obj", [f"i{n}" for n in range(10)])
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 10 * len(preflight.VISUAL_FAMILIES))
        with self.assertRaises(ValueError):
            preflight.flag_levels(rows)                             # empty form: refused
        for n, r in enumerate(rows):
            r["visible"] = "no" if (r["family"] == "gamma" and int(r["image_id"][1:]) < 5) or \
                (r["family"] == "blur" and int(r["image_id"][1:]) < 4) else "yes"
        flags = preflight.flag_levels(rows)
        self.assertEqual(flags[("obj", "gamma")], {"invisible": 5, "judged": 10, "flagged": True})
        self.assertFalse(flags[("obj", "blur")]["flagged"])


if __name__ == "__main__":
    unittest.main()
