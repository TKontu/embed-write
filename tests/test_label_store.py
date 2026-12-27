"""DS-01 candidate label store tests. Synthetic LLM-built data only."""

import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import types
import unittest

from analysis.distill_scheduler import DistillConfig, run_distillation_cycle
from analysis.label_precedence import resolve_labels
from analysis.label_store import CandidateLabelStore, ingest_demo_corrections


class CandidateLabelStoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "labels.jsonl")
        self.store = CandidateLabelStore(self.path)

    def tearDown(self):
        self._tmp.cleanup()

    def _raw(self):
        if not os.path.exists(self.path):
            return None
        with open(self.path, "rb") as fh:
            return fh.read()

    def test_round_trip(self):
        self.store.append("n1", "claim", "slow-v1", 10)
        self.assertEqual(
            list(self.store.iter_candidates()),
            [{"node_id": "n1", "label": "claim", "source": "slow_layer",
              "model_version": "slow-v1", "timestamp": 10}],
        )

    def test_order_preserved_and_duplicates_kept(self):
        self.store.append("n1", "claim", "v1", 1)
        self.store.append("n2", "évidence", "v1", 2.5)
        self.store.append("n1", "claim", "v1", 1)
        out = list(self.store.iter_candidates())
        self.assertEqual([r["node_id"] for r in out], ["n1", "n2", "n1"])
        self.assertEqual(out[0], out[2])
        self.assertEqual(out[1]["label"], "évidence")

    def test_invalid_inputs_leave_file_unchanged(self):
        bad = [
            ("", "l", "v", 1), (None, "l", "v", 1), (1, "l", "v", 1),
            ("n", "", "v", 1), ("n", None, "v", 1), ("n", 3, "v", 1),
            ("n", "l", "", 1), ("n", "l", None, 1), ("n", "l", 2, 1),
            ("n", "l", "v", True), ("n", "l", "v", "1"), ("n", "l", "v", None),
            ("n", "l", "v", float("nan")), ("n", "l", "v", float("inf")),
        ]
        for args in bad:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    self.store.append(*args)
                self.assertIsNone(self._raw())
        self.store.append("n", "l", "v", 1)
        before = self._raw()
        for args in bad:
            with self.subTest(after=args):
                with self.assertRaises(ValueError):
                    self.store.append(*args)
                self.assertEqual(self._raw(), before)

    def test_missing_file_yields_nothing(self):
        self.assertEqual(list(self.store.iter_candidates()), [])

    def test_malformed_line_names_line_number(self):
        self.store.append("n1", "l", "v", 1)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write('{"node_id": "n2", "lab')
        it = self.store.iter_candidates()
        self.assertEqual(next(it)["node_id"], "n1")
        with self.assertRaisesRegex(ValueError, "line 2"):
            next(it)

    def test_non_object_line_rejected(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("[1, 2]\n")
        with self.assertRaisesRegex(ValueError, "line 1"):
            list(self.store.iter_candidates())

    def test_iter_candidates_is_generator(self):
        self.assertIsInstance(self.store.iter_candidates(), types.GeneratorType)

    def test_resolve_labels_accepts_records_and_expert_wins(self):
        self.store.append("n1", "slow", "v1", 5)
        self.store.append("n2", "slow2", "v1", 5)
        expert = {"node_id": "n1", "label": "expert", "source": "expert", "timestamp": 1}

        def chained():
            yield from self.store.iter_candidates()
            yield expert

        winners = resolve_labels(chained())
        self.assertIs(winners["n1"], expert)
        self.assertEqual(winners["n2"]["label"], "slow2")

    def test_append_expert_round_trip_and_permissions(self):
        nested = os.path.join(self._tmp.name, "nested", "expert-labels.jsonl")
        store = CandidateLabelStore(nested)
        store.append_expert("doc-a#block-0", "finding", 100)
        store.append_expert("doc-a#block-1", "évidence", 101.5)
        self.assertEqual(
            list(store.iter_candidates()),
            [
                {"node_id": "doc-a#block-0", "label": "finding", "source": "expert", "timestamp": 100},
                {"node_id": "doc-a#block-1", "label": "évidence", "source": "expert", "timestamp": 101.5},
            ],
        )
        mode = stat.S_IMODE(os.stat(nested).st_mode)
        self.assertEqual(mode, 0o600)

    def test_append_expert_invalid_inputs_leave_file_unchanged(self):
        bad = [
            ("", "finding", 1),
            (None, "finding", 1),
            (123, "finding", 1),
            ("n1", "", 1),
            ("n1", None, 1),
            ("n1", 42, 1),
            ("n1", "finding", True),
            ("n1", "finding", False),
            ("n1", "finding", "1"),
            ("n1", "finding", None),
            ("n1", "finding", float("nan")),
            ("n1", "finding", float("inf")),
            ("n1", "finding", float("-inf")),
        ]
        for args in bad:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    self.store.append_expert(*args)
                self.assertIsNone(self._raw())

        self.store.append_expert("n1", "finding", 1)
        before = self._raw()
        for args in bad:
            with self.subTest(after=args):
                with self.assertRaises(ValueError):
                    self.store.append_expert(*args)
                self.assertEqual(self._raw(), before)

    def test_append_expert_refuses_symlink_fail_closed(self):
        target = os.path.join(self._tmp.name, "secret.txt")
        with open(target, "w", encoding="utf-8") as fh:
            fh.write("SECRET_LABEL_TARGET\n")
        link_path = os.path.join(self._tmp.name, "link.jsonl")
        os.symlink(target, link_path)
        store = CandidateLabelStore(link_path)
        with self.assertRaises((ValueError, OSError)) as ctx:
            store.append_expert("n1", "finding", 1)
        self.assertNotIn("SECRET_LABEL_TARGET", str(ctx.exception))
        with open(target, "r", encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "SECRET_LABEL_TARGET\n")

    def test_append_creates_parents_and_enforces_0600_permissions(self):
        nested = os.path.join(self._tmp.name, "deep", "nested", "slow-labels.jsonl")
        store = CandidateLabelStore(nested)
        store.append("doc-a#block-0", "claim", "slow-v1", 10)
        mode = stat.S_IMODE(os.stat(nested).st_mode)
        self.assertEqual(mode, 0o600)
        # Existing 0o644 file is also tightened to 0o600 on append.
        os.chmod(nested, 0o644)
        store.append("doc-a#block-1", "evidence", "slow-v1", 11)
        self.assertEqual(stat.S_IMODE(os.stat(nested).st_mode), 0o600)
        self.assertEqual(len(list(store.iter_candidates())), 2)

    def test_append_refuses_symlink_fail_closed(self):
        target = os.path.join(self._tmp.name, "secret-slow.txt")
        with open(target, "w", encoding="utf-8") as fh:
            fh.write("SECRET_SLOW_TARGET\n")
        link_path = os.path.join(self._tmp.name, "slow-link.jsonl")
        os.symlink(target, link_path)
        store = CandidateLabelStore(link_path)
        with self.assertRaises(ValueError) as ctx:
            store.append("n1", "claim", "slow-v1", 1)
        self.assertNotIn("SECRET_SLOW_TARGET", str(ctx.exception))
        with open(target, "r", encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "SECRET_SLOW_TARGET\n")

    def test_iter_candidates_refuses_symlink_and_paused_generator_does_not_deadlock(self):
        target = os.path.join(self._tmp.name, "secret-read.txt")
        with open(target, "w", encoding="utf-8") as fh:
            fh.write('{"node_id": "n1"}\n')
        link_path = os.path.join(self._tmp.name, "read-link.jsonl")
        os.symlink(target, link_path)
        with self.assertRaises(ValueError):
            list(CandidateLabelStore(link_path).iter_candidates())

        self.store.append("n1", "claim", "v1", 1)
        self.store.append("n2", "claim", "v1", 2)
        gen = self.store.iter_candidates()
        first = next(gen)
        self.assertEqual(first["node_id"], "n1")
        # Writer must not deadlock while an iterator is paused in the same process.
        self.store.append_expert("n3", "finding", 3)
        rest = list(gen)
        self.assertGreaterEqual(len(rest), 1)
        self.assertEqual(len(list(self.store.iter_candidates())), 3)

    def test_concurrent_multithreaded_append_and_append_expert_large_payloads(self):
        num_threads = 8
        writes_per_thread = 15
        payload_pad = "x" * 9000  # > 8 KiB per JSONL line
        barrier = threading.Barrier(num_threads)
        errors = []

        def worker(tid):
            try:
                barrier.wait(timeout=10)
                for idx in range(writes_per_thread):
                    node_id = f"t{tid}-i{idx}-{payload_pad}"
                    if (tid + idx) % 2 == 0:
                        self.store.append(node_id, "claim", f"slow-v{tid}", tid * 1000 + idx)
                    else:
                        self.store.append_expert(node_id, "finding", tid * 1000 + idx)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
            self.assertFalse(t.is_alive(), "worker thread timed out")

        self.assertEqual(errors, [])
        records = list(self.store.iter_candidates())
        self.assertEqual(len(records), num_threads * writes_per_thread)
        seen_ids = {rec["node_id"] for rec in records}
        self.assertEqual(len(seen_ids), num_threads * writes_per_thread)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)

    def test_concurrent_cross_process_writers_large_payloads_and_0600(self):
        writes_per_proc = 20
        worker_code = (
            "import sys\n"
            "from analysis.label_store import CandidateLabelStore\n"
            "path, pid_tag, count = sys.argv[1], sys.argv[2], int(sys.argv[3])\n"
            "store = CandidateLabelStore(path)\n"
            "pad = 'p' * 9000\n"
            "for i in range(count):\n"
            "    nid = f'{pid_tag}-{i}-{pad}'\n"
            "    if i % 2 == 0:\n"
            "        store.append(nid, 'claim', 'slow-v1', i)\n"
            "    else:\n"
            "        store.append_expert(nid, 'finding', i)\n"
        )
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = os.environ.copy()
        env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", worker_code, self.path, f"proc{p}", str(writes_per_proc)],
                cwd=repo_root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for p in range(2)
        ]
        for proc in procs:
            out, err = proc.communicate(timeout=30)
            self.assertEqual(proc.returncode, 0, f"subprocess failed: stdout={out!r} stderr={err!r}")

        records = list(self.store.iter_candidates())
        self.assertEqual(len(records), 2 * writes_per_proc)
        seen_ids = {rec["node_id"] for rec in records}
        self.assertEqual(len(seen_ids), 2 * writes_per_proc)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)

    def test_subclass_with_own_lock_does_not_deadlock_super_append(self):
        class _SubclassStore(CandidateLabelStore):
            def __init__(self, path):
                super().__init__(path)
                self._lock = threading.Lock()

            def append(self, node_id, label, model_version, timestamp):
                with self._lock:
                    super().append(node_id, label, model_version, timestamp)

        sub = _SubclassStore(self.path)
        sub.append("n1", "claim", "slow-v1", 1)
        self.assertEqual(len(list(sub.iter_candidates())), 1)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)


class IngestDemoCorrectionsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.corr_dir = os.path.join(self._tmp.name, "corrections")
        self.labels_path = os.path.join(self._tmp.name, "labels.jsonl")
        self.store = CandidateLabelStore(self.labels_path)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_corr(self, filename, payload):
        os.makedirs(self.corr_dir, exist_ok=True)
        path = os.path.join(self.corr_dir, filename)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        return path

    def test_missing_dir_returns_zero_counts(self):
        missing = os.path.join(self._tmp.name, "does-not-exist")
        result = ingest_demo_corrections(missing, self.store)
        self.assertEqual(result, {"files_read": 0, "ingested": 0, "skipped_existing": 0})
        self.assertFalse(os.path.exists(self.labels_path))

    def test_multi_file_sorted_ingestion_and_idempotent_rerun(self):
        self._write_corr(
            "sample-b.corrections.json",
            [{"block": 2, "label": "method", "previous": "gap", "source": "expert", "timestamp": 20}],
        )
        self._write_corr(
            "sample-a.corrections.json",
            [
                {"block": 0, "label": "finding", "previous": "context", "source": "expert", "timestamp": 10},
                {"block": 1, "label": "gap", "previous": "context", "source": "expert", "timestamp": 15.5},
            ],
        )
        # Non-matching file should be ignored
        with open(os.path.join(self.corr_dir, "notes.txt"), "w", encoding="utf-8") as fh:
            fh.write("ignored\n")

        first = ingest_demo_corrections(self.corr_dir, self.store)
        self.assertEqual(first, {"files_read": 2, "ingested": 3, "skipped_existing": 0})

        records = list(self.store.iter_candidates())
        self.assertEqual(
            records,
            [
                {"node_id": "sample-a#block-0", "label": "finding", "source": "expert", "timestamp": 10},
                {"node_id": "sample-a#block-1", "label": "gap", "source": "expert", "timestamp": 15.5},
                {"node_id": "sample-b#block-2", "label": "method", "source": "expert", "timestamp": 20},
            ],
        )

        # Idempotent re-run writes zero duplicate lines
        with open(self.labels_path, "rb") as fh:
            raw_before = fh.read()
        second = ingest_demo_corrections(self.corr_dir, self.store)
        self.assertEqual(second, {"files_read": 2, "ingested": 0, "skipped_existing": 3})
        with open(self.labels_path, "rb") as fh:
            self.assertEqual(fh.read(), raw_before)

    def test_malformed_records_fail_closed(self):
        bad_payloads = [
            {"block": 0, "label": "finding", "source": "expert", "timestamp": 1},  # not a list
            [{"block": -1, "label": "finding", "source": "expert", "timestamp": 1}],
            [{"block": True, "label": "finding", "source": "expert", "timestamp": 1}],
            [{"block": "0", "label": "finding", "source": "expert", "timestamp": 1}],
            [{"block": 0, "label": "", "source": "expert", "timestamp": 1}],
            [{"block": 0, "label": "finding", "source": "slow_layer", "timestamp": 1}],
            [{"block": 0, "label": "finding", "source": "expert", "timestamp": True}],
            [{"block": 0, "label": "finding", "source": "expert", "timestamp": "1"}],
            [
                {"block": 0, "label": "finding", "source": "expert", "timestamp": 1},
                {"block": 1, "label": "gap", "source": "fast", "timestamp": 2},
            ],
        ]
        for idx, payload in enumerate(bad_payloads):
            with self.subTest(idx=idx):
                sub_dir = os.path.join(self._tmp.name, f"bad-{idx}")
                os.makedirs(sub_dir, exist_ok=True)
                with open(os.path.join(sub_dir, "s.corrections.json"), "w", encoding="utf-8") as fh:
                    json.dump(payload, fh)
                sub_store = CandidateLabelStore(os.path.join(self._tmp.name, f"out-{idx}.jsonl"))
                with self.assertRaises(ValueError):
                    ingest_demo_corrections(sub_dir, sub_store)
                self.assertFalse(os.path.exists(sub_store.path))

    def test_symlink_refused_fail_closed(self):
        # 1. Symlinked corrections file
        os.makedirs(self.corr_dir, exist_ok=True)
        real_file = os.path.join(self._tmp.name, "real.json")
        with open(real_file, "w", encoding="utf-8") as fh:
            json.dump([{"block": 0, "label": "finding", "source": "expert", "timestamp": 1}], fh)
        os.symlink(real_file, os.path.join(self.corr_dir, "linked.corrections.json"))
        with self.assertRaises((ValueError, OSError)):
            ingest_demo_corrections(self.corr_dir, self.store)

        # 2. Symlinked corrections directory
        real_dir = os.path.join(self._tmp.name, "real-dir")
        os.makedirs(real_dir, exist_ok=True)
        link_dir = os.path.join(self._tmp.name, "link-dir")
        os.symlink(real_dir, link_dir)
        with self.assertRaises((ValueError, OSError)):
            ingest_demo_corrections(link_dir, self.store)

        # 3. Symlinked store path
        clean_dir = os.path.join(self._tmp.name, "clean-dir")
        os.makedirs(clean_dir, exist_ok=True)
        with open(os.path.join(clean_dir, "a.corrections.json"), "w", encoding="utf-8") as fh:
            json.dump([{"block": 0, "label": "finding", "source": "expert", "timestamp": 1}], fh)
        secret = os.path.join(self._tmp.name, "store-secret.txt")
        with open(secret, "w", encoding="utf-8") as fh:
            fh.write("DO_NOT_TOUCH\n")
        link_store = os.path.join(self._tmp.name, "link-store.jsonl")
        os.symlink(secret, link_store)
        with self.assertRaises((ValueError, OSError)):
            ingest_demo_corrections(clean_dir, CandidateLabelStore(link_store))

    def test_end_to_end_ds01_ds02_ds03_expert_outranks_slow_and_llm_consensus(self):
        # Synthetic corpus: 5 documents, 2 blocks each (10 nodes), linearly separable 2D vectors.
        # Every block has a slow_layer label; some have llm_consensus; expert corrections overrule
        # conflicting slow_layer + llm_consensus labels (even with higher timestamps on those layers).
        document_of = {}
        vectors = {}
        llm_consensus_candidates = []

        for d in range(5):
            stem = f"synthetic-doc-{d}"
            n0 = f"{stem}#block-0"
            n1 = f"{stem}#block-1"
            document_of[n0] = stem
            document_of[n1] = stem
            vectors[n0] = [3.0, -3.0]   # true class: "finding"
            vectors[n1] = [-3.0, 3.0]   # true class: "context"

            # Put WRONG slow_layer and llm_consensus labels on block-0 with newer timestamps!
            self.store.append(n0, "context", "slow-v1", 9000 + d)
            self.store.append(n1, "context", "slow-v1", 9000 + d)
            llm_consensus_candidates.append({
                "node_id": n0,
                "label": "context",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 8000 + d,
            })
            llm_consensus_candidates.append({
                "node_id": n1,
                "label": "context",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 8000 + d,
            })

            # Expert inspector corrections fix block-0 to "finding" with an EARLIER timestamp (100 + d).
            self._write_corr(
                f"{stem}.corrections.json",
                [{"block": 0, "label": "finding", "previous": "context", "source": "expert", "timestamp": 100 + d}],
            )

        ingest_stats = ingest_demo_corrections(self.corr_dir, self.store)
        self.assertEqual(ingest_stats, {"files_read": 5, "ingested": 5, "skipped_existing": 0})

        # DS-02 verification: expert outranks slow_layer on all 5 corrected nodes
        ds02_winners = resolve_labels(self.store.iter_candidates())
        for d in range(5):
            n0 = f"synthetic-doc-{d}#block-0"
            self.assertEqual(ds02_winners[n0]["source"], "expert")
            self.assertEqual(ds02_winners[n0]["label"], "finding")

        # DS-03 verification: run_distillation_cycle uses expert > llm_consensus > slow_layer
        out_dir = os.path.join(self._tmp.name, "distill-out")
        record = run_distillation_cycle(
            config=DistillConfig(
                retrain_id="in05-bridge-e2e",
                model_type="logreg",
                seed=0,
                held_out_fraction=0.4,
                min_reference_samples=1,
                calibrate_temperature=False,
                export_onnx_on_adopt=False,
                epochs=50,
            ),
            document_of=document_of,
            vectors=vectors,
            label_store=self.store,
            candidates=llm_consensus_candidates,
            out_dir=out_dir,
        )
        self.assertTrue(record.adopted)
        self.assertGreaterEqual(record.expert_count, 1)
        self.assertGreaterEqual(record.consensus_count, 1)
        self.assertEqual(record.candidate_macro_f1, 1.0)
        self.assertTrue(os.path.exists(os.path.join(out_dir, "in05-bridge-e2e.json")))


if __name__ == "__main__":
    unittest.main()
