"""B028 T119 tests (offline, stdlib unittest): run with `env/py -m unittest test_b028_pipeline -v`."""
import csv, io, json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b028  # noqa: E402
import b028_common as B  # noqa: E402
import acquire  # noqa: E402
import hydrate_gsv_strict as H  # noqa: E402
import source_coop as SC  # noqa: E402
import tasks  # noqa: E402

CONTRACT = json.load(open(HERE / "release_contract.json"))


class GpuCap(unittest.TestCase):
    SQ = "\n".join(["b028-full-train_x|RUNNING|gres/gpu:1"] * 3 + ["b028-other-y|PENDING|gres/gpu:2",
                    "other-job|RUNNING|", "b028-full-cpu|RUNNING|N/A", "notb028|RUNNING|gres/gpu:4"])

    def test_counts_only_b028_gpu_jobs(self):
        self.assertEqual(b028.squeue_gpus(self.SQ), 5)

    def test_counts_per_job_gpus_from_squeue(self):
        raw = "b028-mf-c3-s42  RUNNING  gres/gpu:1  N/A\nb028-x  PENDING  N/A  gres/gpu:2\nb028-cpu  RUNNING  N/A  N/A\n"
        with mock.patch("subprocess.check_output", return_value=raw):
            self.assertEqual(b028.squeue_gpus(), 3)

    def test_excludes_own_serial_chain(self):
        self.assertEqual(b028.squeue_gpus(self.SQ, exclude_prefix="b028-full-"), 2)

    def test_refuses_over_cap(self):
        with self.assertRaises(SystemExit):
            b028.gpu_admission(12, self.SQ)  # 5 held + 12 > 16
        self.assertEqual(b028.gpu_admission(11, self.SQ), 5)
        self.assertEqual(B.GPU_CAP, 16)

    def test_gpu_stages_chained_and_throttled(self):
        st = b028.topo(b028.dag("full", CONTRACT))
        gpu = [s for s in st if s.get("gpus")]
        self.assertGreaterEqual(len(gpu), 2)
        for prev, s in zip(gpu, gpu[1:]):
            self.assertIn(prev["id"], s["deps"])
        for s in gpu:
            self.assertTrue(s["array"].endswith(f"%{B.GPU_CAP}"))


class Concurrency(unittest.TestCase):
    def test_max_concurrent(self):
        self.assertEqual(b028.max_concurrent("0-3%16"), 4)
        self.assertEqual(b028.max_concurrent("0-39%16"), 16)
        self.assertEqual(b028.max_concurrent("0-9"), 10)
        self.assertEqual(b028.max_concurrent(None), 1)


class Plan(unittest.TestCase):
    def test_phases_and_views(self):
        ids = {s["id"]: s for s in b028.topo(b028.dag("full", CONTRACT))}
        for e in ("cpu_A", "gpu_A", "collect_A", "eval_combos_A", "eval_fewshot_A", "eval_t136_A", "independent_A",
                  "cpu_B", "gpu_B", "collect_B", "eval_combos_B", "independent_B"):
            self.assertIn(e, ids)
        # phase B starts only after the PRELIMINARY tables passed their independent check
        self.assertIn("independent_A", ids["cpu_B"]["deps"])
        self.assertIn("independent_A", ids["gpu_B"]["deps"])
        self.assertEqual(ids["eval_combos_A"]["view"], "prelim_s42")
        self.assertEqual(ids["eval_combos_B"]["view"], "final")
        ph = tasks.phases("full", CONTRACT)
        self.assertEqual(ph["A"], dict(seeds=[42], shots=[42]))
        self.assertEqual(ph["B"], dict(seeds=[43, 44], shots=[43, 44]))
        self.assertEqual(tasks.views("full", CONTRACT)["final"], dict(seeds=[42, 43, 44], shots=[42, 43, 44]))

    def test_tasks_cover_every_expected_seed_fit_once(self):
        fits = []
        for ph in ("A", "B"):
            for t in tasks.cpu_tasks("full", CONTRACT, ph) + tasks.gpu_tasks("full", CONTRACT, ph):
                if t["kind"] == "main":
                    fits += [(10, a, t["fold"], t["seed"]) for a in t["arms"] + t["t136_arms"]]
                elif t["kind"] == "sens":
                    fits += [(t["block"], a, f, t["seed"]) for a in t["arms"] for f in t["folds"]]
                elif t["kind"] == "lora":
                    fits.append((10, t["arm"], t["fold"], t["seed"]))
        self.assertEqual(len(fits), len(set(fits)))
        self.assertEqual(len(fits), CONTRACT["expected"]["seed_fits"])
        fs = [(t["k"], t["shot"], a, f) for ph in ("A", "B") for t in tasks.cpu_tasks("full", CONTRACT, ph) +
              tasks.gpu_tasks("full", CONTRACT, ph) if t["kind"] == "fewshot" for a in t["arms"] for f in t["folds"]]
        self.assertEqual(len(fs), len(set(fs)))
        self.assertEqual(len(fs), CONTRACT["fewshot"]["expected_run_files"])

    def test_array_sizes_match_task_lists(self):
        for mode in ("full", "smoke"):
            ids = {s["id"]: s for s in b028.dag(mode, CONTRACT)}
            for ph in ("A", "B"):
                for kind, fn in (("cpu", tasks.cpu_tasks), ("gpu", tasks.gpu_tasks)):
                    n = tasks.n_elements(len(fn(mode, CONTRACT, ph)), tasks.chunk(mode, kind == "gpu"))
                    self.assertTrue(ids[f"{kind}_{ph}"]["array"].startswith(f"0-{n - 1}"), (mode, kind, ph))

    def test_task_placeholder_rendered(self):
        st = {s["id"]: s for s in b028.dag("smoke", CONTRACT)}["eval_combos_A"]
        with tempfile.TemporaryDirectory() as t:
            txt = b028.sbatch_script(Path(t), dict(st, array="0-3", args=["task", "cpu", "A", "{TASK}"]),
                                     dict(container="/c.sif", featurize_venv="/v",
                                     slurm=dict(partition="serc", gpu_partition="serc")),
                                     dict(attempt="a", mode="smoke", config_path_in_snapshot="/x.json"))
        self.assertIn("$SLURM_ARRAY_TASK_ID", txt)
        self.assertNotIn("{TASK}", txt)
        self.assertIn("--time=", txt)
        self.assertIn("export B028_VIEW=prelim_s42", txt)


class Receipts(unittest.TestCase):
    def test_unresolved_receipt_blocks_resubmission(self):
        with tempfile.TemporaryDirectory() as t:
            att = Path(t)
            (att / "receipts").mkdir(); (att / "slurm").mkdir()
            json.dump(dict(state="SUBMITTING", stage="folds"), open(att / "receipts" / "folds.json", "w"))
            st = dict(id="folds", env="container", args=["folds"], deps=[], cpus=1, mem="1G", time="00:10:00")
            with self.assertRaises(SystemExit) as e:
                b028.submit(att, st, {}, {}, {}, dry=False)
            self.assertIn("RECEIPT_UNRESOLVED", str(e.exception))

    def test_submitted_receipt_is_reused_not_resubmitted(self):
        with tempfile.TemporaryDirectory() as t:
            att = Path(t)
            (att / "receipts").mkdir()
            json.dump(dict(state="SUBMITTED", stage="folds", job_id="123"), open(att / "receipts" / "folds.json", "w"))
            jobs = {}
            with mock.patch("subprocess.run") as run:
                self.assertEqual(b028.submit(att, dict(id="folds", deps=[]), {}, {}, jobs, dry=False), "123")
                run.assert_not_called()


class Inputs(unittest.TestCase):
    def _lock(self, root, content):
        p = Path(root) / "src.txt"
        p.write_text(content)
        return dict(inputs=dict(x=dict(dest="x/file.txt", kind="file", routes=[["local", str(p)]],
                                       sha256=B.sha256_file(p), bytes=p.stat().st_size)))

    def test_stage_verifies_and_detects_drift(self):
        with tempfile.TemporaryDirectory() as t:
            lock = self._lock(t, "hello")
            rep = acquire.stage(lock, f"{t}/in", set(), {"local"})
            self.assertEqual(rep["x"]["status"], "VERIFIED")
            Path(f"{t}/in/x/file.txt").chmod(0o644)
            Path(f"{t}/in/x/file.txt").write_text("changed")
            self.assertEqual(acquire.stage(lock, f"{t}/in", set(), set())["x"]["status"], "HASH_DRIFT")

    def test_missing_input_is_reported_not_substituted(self):
        with tempfile.TemporaryDirectory() as t:
            lock = self._lock(t, "hello")
            os.remove(f"{t}/src.txt")
            self.assertEqual(acquire.stage(lock, f"{t}/in", set(), {"local"})["x"]["status"], "UNAVAILABLE")

    def test_public_only_routes_do_not_use_private_copies(self):
        with tempfile.TemporaryDirectory() as t:
            lock = self._lock(t, "hello")
            self.assertEqual(acquire.stage(lock, f"{t}/in", set(), {"source_coop", "doi"})["x"]["status"], "UNAVAILABLE")

    def test_copy_is_create_only(self):
        with tempfile.TemporaryDirectory() as t:
            Path(f"{t}/a").write_text("1"); Path(f"{t}/b").write_text("2")
            with self.assertRaises(FileExistsError):
                acquire.copy_in(f"{t}/a", f"{t}/b", "file")


class SourceCoop(unittest.TestCase):
    def test_sha_mismatch_leaves_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            with mock.patch.object(SC, "_open", return_value=io.BytesIO(b"abc")):
                with self.assertRaises(ValueError):
                    SC.get("k", f"{t}/f", sha256="0" * 64)
            self.assertEqual(os.listdir(t), [])

    def test_existing_destination_refused(self):
        with tempfile.TemporaryDirectory() as t:
            Path(f"{t}/f").write_text("x")
            with self.assertRaises(FileExistsError):
                SC.get("k", f"{t}/f")


class DirtyState(unittest.TestCase):
    def test_dirty_tree_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            g = lambda *a: subprocess.run(["git", *a], cwd=t, check=True, capture_output=True)  # noqa: E731
            g("init", "-q"); g("config", "user.email", "t@t"); g("config", "user.name", "t")
            Path(f"{t}/reproduction").mkdir(); Path(f"{t}/reproduction/a.py").write_text("1")
            g("add", "."); g("commit", "-qm", "x")
            with mock.patch.object(B, "REPO", Path(t)):
                self.assertTrue(B.git_state(allow_unpushed=True)["commit"])
                Path(f"{t}/reproduction/a.py").write_text("2")
                with self.assertRaises(SystemExit):
                    B.git_state(allow_unpushed=True)
                g("checkout", "--", "reproduction/a.py")
                Path(f"{t}/reproduction/new.py").write_text("untracked")
                with self.assertRaises(SystemExit):
                    B.git_state(allow_unpushed=True)

    def test_unpushed_commit_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            g = lambda *a: subprocess.run(["git", *a], cwd=t, check=True, capture_output=True)  # noqa: E731
            g("init", "-q"); g("config", "user.email", "t@t"); g("config", "user.name", "t")
            Path(f"{t}/f").write_text("1"); g("add", "."); g("commit", "-qm", "x")
            with mock.patch.object(B, "REPO", Path(t)):
                with self.assertRaises(SystemExit):
                    B.git_state(allow_unpushed=False)


class Combos(unittest.TestCase):
    def test_simplex(self):
        import combos
        g2 = combos.simplex(2, 0.05)
        self.assertEqual(len(g2), 21)
        self.assertTrue((abs(g2.sum(1) - 1) < 1e-12).all())
        self.assertEqual(list(g2[:, 0]), sorted(g2[:, 0]))  # ascending image weight = the B029 scalar grid order
        self.assertEqual(len(combos.simplex(3, 0.05)), 231)
        self.assertEqual(len(combos.simplex(9, 0.1)), 43758)


class Hydrator(unittest.TestCase):
    class R:
        def __init__(self, code, js=None, ctype="application/json", content=b""):
            self.status_code, self._js, self.headers, self.content = code, js, {"content-type": ctype}, content

        def json(self):
            return self._js

    def _session(self, meta_status, http=200):
        s = mock.Mock()

        def get(url, params, timeout):
            assert "key" in params
            if url == H.META:
                return self.R(http, {"status": meta_status})
            return self.R(200, ctype="image/jpeg", content=b"jpg")
        s.get.side_effect = get
        return s

    def _files(self, t):
        with open(f"{t}/v.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["pixel_id", "tree_id", "image_filename"]); w.writerow(["p", "p_0", "img.jpg"])
        with open(f"{t}/m.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["tree_id", "gsv_pano_id", "heading"]); w.writerow(["p_0", "PANO", "90"])

    def test_key_never_from_argv_and_required(self):
        with self.assertRaises(H.Stop):
            H.api_key({})
        self.assertEqual(H.api_key({"GSV_API_KEY": " k "}), "k")

    def test_classification(self):
        self.assertEqual(H.classify(200, "OK"), "OK")
        self.assertEqual(H.classify(200, "ZERO_RESULTS"), "MISSING")
        self.assertEqual(H.classify(200, "REQUEST_DENIED"), "AUTH")
        self.assertEqual(H.classify(403), "AUTH")
        self.assertEqual(H.classify(429), "QUOTA")
        self.assertEqual(H.classify(503), "TRANSIENT")

    def test_original_pano_only_and_ledger(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, {"GSV_API_KEY": "k"}):
            self._files(t)
            s = self._session("OK")
            self.assertEqual(H.main([f"{t}/v.csv", f"{t}/m.csv", f"{t}/o"], session=s), 0)
            for c in s.get.call_args_list:  # never a location/nearest-pano query
                self.assertNotIn("location", c.kwargs["params"])
                self.assertEqual(c.kwargs["params"]["pano"], "PANO")
            self.assertEqual(open(f"{t}/o/images/img.jpg", "rb").read(), b"jpg")

    def test_missing_pano_reported_exit2(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, {"GSV_API_KEY": "k"}):
            self._files(t)
            self.assertEqual(H.main([f"{t}/v.csv", f"{t}/m.csv", f"{t}/o"], session=self._session("ZERO_RESULTS")), 2)
            self.assertIn("MISSING", open(f"{t}/o/ledger.csv").read())

    def test_auth_error_stops(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, {"GSV_API_KEY": "k"}):
            self._files(t)
            self.assertEqual(H.main([f"{t}/v.csv", f"{t}/m.csv", f"{t}/o"], session=self._session("REQUEST_DENIED")), 3)


if __name__ == "__main__":
    unittest.main()
