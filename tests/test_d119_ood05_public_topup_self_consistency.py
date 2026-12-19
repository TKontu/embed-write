"""Offline tests for OOD-05 Step 1 (D-119 self-consistency-filtered public top-up set).

Synthetic text only; the only server contacted is a loopback mock. No DeepSeek call, no corpus read.
"""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from experiments import d117_ood02_deepseek_tiebreaker as tb
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d119_ood05_public_topup_self_consistency as mod
from experiments import move_tagger_multi as mtm

KEY = "sk-test-secret-ood05"
SENTS = (
    "The index is defined as the ratio of wet mass to dry mass in run {n}.",
    "Unlike the older kiln, the new kiln was faster than expected in run {n}.",
    "Operators should recommend a lower feed rate before starting run {n}.",
    "The estimate is limited because the sensor failed during run {n}.",
    "We measured the results shown in Table 2 after heating sample {n}.",
    "Previous studies by Smith et al. (2001) found a small loss in run {n}.",
    "The yield increased because the inlet valve was opened wider in run {n}.",
    "These data conclusively demonstrate that the seal leaked in run {n}.",
    "The panels clearly confirm the same steady drift over time in run {n}.",
    "A robust and highly effective filter was placed at the outlet in run {n}.",
    "The team walked to the river and returned by evening on day {n}.",
    "Water moved slowly through the long channel near gate number {n}.",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _make_pool(root: Path) -> Path:
    """Four public documents, two sections each; the first 4 sentences of sec-1 are OOD-01 eval."""
    ood = root / "public-ood-eval"
    (ood / "raw").mkdir(parents=True)
    domains = (("arxiv_cs", "stem_arxiv"), ("arxiv_stat", "stem_arxiv"),
               ("gutenberg_essays_humanities", "gutenberg_prose"), ("arxiv_eess", "stem_arxiv"))
    sections, docs, stretches = [], [], []
    n = 0
    for d, (domain, sup) in enumerate(domains):
        doc = f"pub_doc_{d}"
        raw = ood / "raw" / f"{doc}.txt"
        raw.write_text(f"synthetic raw {d}\n", encoding="utf-8")
        for s in (1, 2):
            frame = []
            for tpl in SENTS:
                n += 1
                frame.append(tpl.format(n=n))
            # Two paragraphs, so a paragraph-local sentence index would be caught; one heading is empty.
            sections.append({"doc": doc, "section": f"sec-{s}", "domain": domain, "super_domain": sup,
                             "source": "synthetic", "heading": "" if (d, s) == (0, 1) else f"Part {s}",
                             "paragraphs": [{"paragraph": i, "text": " ".join(f), "frame": f}
                                            for i, f in enumerate((frame[:5], frame[5:]))]})
        stretches.append({"doc": doc, "section": "sec-1", "start": 0, "end": 4, "n_sentences": 4})
        gut = sup == "gutenberg_prose"
        docs.append({
            "doc_id": doc, "domain": domain, "super_domain": sup,
            "url": f"https://www.gutenberg.org/{d}" if gut else f"https://arxiv.org/html/{d}",
            # pub_doc_3 is share-alike: approved for OOD-01 evaluation, outside the top-up allowlist
            "license": "Public Domain (Project Gutenberg)" if gut else ("CC BY-SA 4.0" if d == 3 else "CC BY 4.0"),
            "raw_path": f"raw/{doc}.txt", "raw_sha256": _sha(raw),
        })
    _write_jsonl(ood / "sections.jsonl", sections)
    (ood / "eval_plan.json").write_text(
        json.dumps({"n_eval_sentences": 16, "stretches": stretches}), encoding="utf-8")
    (ood / "manifest.json").write_text(
        json.dumps({"sections_sha256": _sha(ood / "sections.jsonl"), "documents": docs}), encoding="utf-8")
    return ood


class _Mock:
    """Loopback judge: agrees with itself except on sentences containing `flip`."""

    def __init__(self, flip: str = "\0", usage: dict | None = None, status: int = 200):
        self.flip, self.status, self.payloads, self.prompts = flip, status, [], []
        self.usage = usage or {"prompt_tokens": 500, "completion_tokens": 100, "prompt_cache_hit_tokens": 0}

    def _decide(self, prompt: str, sid: str, text: str) -> dict:
        second = prompt in (mod.ROLE_PROMPTS[2], mod.MARK_PROMPTS[2])
        if prompt in mod.ROLE_PROMPTS.values():
            role = tb.SYNTHETIC_ROLE_EXPECTED.get(sid)
            if role is None:
                role = next((r for r, cue in (
                    ("define_or_classify", "defined as"), ("compare_or_contrast", "Unlike"),
                    ("propose_or_recommend", "should"), ("state_limitation_or_caveat", "limited"),
                    ("explain_mechanism_or_cause", "because"), ("provide_background_or_context", "Previous"),
                    ("describe_method_or_procedure", "measured")) if cue in text), "other")
                if second and self.flip in text:
                    role = "report_finding_or_observation"
            return {"sent_id": sid, "boundary_rule_applied": "core_role_1_3_4", "primary_role": role,
                    "secondary_plausible_role": None, "ambiguous_boundary": False}
        ec = tb.SYNTHETIC_MARK_EXPECTED.get(sid) or ("yes" if "conclusively" in text else "no")
        if second and self.flip in text:
            ec = "no" if ec == "yes" else "yes"
        rule = "explicit_epistemic_booster" if ec == "yes" else "plain_declarative_or_routine_proof"
        return {"sent_id": sid, "epistemic_certainty": ec, "ec_rule": rule,
                "boosted": "yes" if ec == "yes" or "clearly" in text else "no"}

    @contextlib.contextmanager
    def serve(self):
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = body["messages"][0]["content"]
                payload = json.loads(body["messages"][1]["content"])
                outer.prompts.append(prompt)
                outer.payloads.append(payload)
                rows = [outer._decide(prompt, t["sent_id"], t["text"]) for t in payload["targets"]]
                if prompt in mod.ROLE_PROMPTS.values():
                    for r in rows:
                        if r["primary_role"] == "state_limitation_or_caveat":
                            r["boundary_rule_applied"] = "limitation_priority"
                raw = json.dumps({"choices": [{"message": {"content": json.dumps({"decisions": rows})}}],
                                  "usage": outer.usage}).encode()
                self.send_response(outer.status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ood = _make_pool(self.root)
        self.out = self.root / "public-ood-topup"
        self.rec = self.root / "record.json"
        self.paths = {"ood_dir": self.ood, "out_dir": self.out, "record_path": self.rec}
        for name, value in (("ALLOWED_POOL_ROOT", self.ood), ("ALLOWED_OUT_ROOT", self.out),
                            ("RETRY_SLEEP_S", 0.0)):
            self.patch(name, value)
        self.pin()

    def patch(self, name, value):
        p = mock.patch.object(mod, name, value)
        p.start()
        self.addCleanup(p.stop)

    def pin(self):
        self.patch("EXPECTED_POOL_SHA256", {n: _sha(self.ood / n) for n in mod.EXPECTED_POOL_SHA256})

    def manifest(self) -> dict:
        return json.loads((self.out / "batches_manifest.json").read_text())

    def adjudicate(self, judge: _Mock, **kw) -> dict:
        with judge.serve() as url:
            return mod.adjudicate(**self.paths, api_url=url, api_key=KEY, allow_cloud=True, **kw)


class TestStep1Blindness(Base):
    def test_freeze_and_verify_parse_no_upstream_file(self):
        # Every upstream file is unparseable: hashing works, parsing would raise.
        for name in mod.EXPECTED_POOL_SHA256:
            (self.ood / name).write_bytes(b"\xff\x00 not json")
        self.pin()
        with mock.patch("numpy.load", side_effect=AssertionError("np.load")), \
                mock.patch.object(tb, "_post_chat_completion", side_effect=AssertionError("network")):
            res = mod.freeze(**self.paths)
            vf = mod.verify_freeze(**self.paths)
        self.assertTrue(res["ok"] and vf["ok"])
        self.assertEqual(vf["files"], ["freeze.json"])
        self.assertEqual([p.name for p in self.out.iterdir()], ["freeze.json"])
        frz = json.loads((self.out / "freeze.json").read_text())
        self.assertEqual((frz["requests_sent"], frz["gpu_runs"], frz["actual_spend_usd"]), (0, 0, 0.0))

    def test_freeze_refuses_pool_that_is_not_the_published_one(self):
        (self.ood / "sections.jsonl").write_text("changed\n")
        with self.assertRaises(SystemExit):
            mod.freeze(**self.paths)
        self.assertFalse(self.out.exists())

    def test_verify_refuses_bool_and_nonfinite_counters(self):
        mod.freeze(**self.paths)
        frz_path = self.out / "freeze.json"
        good_f, good_r = json.loads(frz_path.read_text()), json.loads(self.rec.read_text())
        for key, bad in (("requests_sent", False), ("gpu_runs", False), ("actual_spend_usd", False),
                         ("actual_spend_usd", float("nan")), ("step2_run", 0), ("requests_sent", 1)):
            with self.subTest(key=key, bad=bad):
                frz_path.write_text(json.dumps({**good_f, key: bad}))
                # A consistent record must not rescue a wrong-typed counter.
                self.rec.write_text(json.dumps({**good_r, key: bad, "freeze_sha256": _sha(frz_path)}))
                with self.assertRaises(SystemExit):
                    mod.verify_freeze(**self.paths)

    def test_verify_refuses_extra_file_and_changed_inputs(self):
        mod.freeze(**self.paths)
        extra = self.out / "journal.jsonl"
        extra.write_text("")
        with self.assertRaises(SystemExit):
            mod.verify_freeze(**self.paths)
        with self.assertRaises(SystemExit):
            mod.freeze(**self.paths)
        extra.unlink()
        mod.verify_freeze(**self.paths)
        raw = self.ood / "raw" / "pub_doc_0.txt"
        raw.write_text("tampered")
        with self.assertRaises(SystemExit):
            mod.verify_freeze(**self.paths)

    def test_verify_refuses_changed_protocol(self):
        mod.freeze(**self.paths)
        with mock.patch.object(mod, "MIN_ROLE_ACCEPTANCE", 0.1), self.assertRaises(SystemExit):
            mod.verify_freeze(**self.paths)


    def test_freeze_carries_amendment_1_and_the_row_format_of_the_reader(self):
        mod.freeze(**self.paths)
        frz = json.loads((self.out / "freeze.json").read_text())
        self.assertEqual(frz["version"], "d119-ood05-public-topup-self-consistency-v2")
        amendment = frz["planner_amendment_1"]
        self.assertEqual(amendment["title"], "Planner Amendment 1 (pre-run)")
        self.assertEqual(amendment["supersedes_freeze_sha256"],
                         "6a2c374b59344a8e1a548058baa81bcb28802022afe0e8da717e7350dedc1481")
        self.assertEqual(amendment["known_when_fixed"]["judge_replies"], 0)
        self.assertEqual(amendment["known_when_fixed"]["role_candidates"], 837)
        reader = mv122.SPEC["topup"]
        self.assertEqual(frz["dataset"]["row_format"], reader["row_format"])
        self.assertEqual(frz["dataset"]["sources"], reader["sources"])
        self.assertTrue(set(frz["dataset"]["marks"]) <= set(mv122.MARKS))


class TestI9(Base):
    def test_every_subcommand_refuses_paths_outside_the_public_roots(self):
        private = self.root / "private"
        private.mkdir()
        link = self.root / "innocent"
        link.symlink_to(private)
        mod.freeze(**self.paths)
        calls = (mod.freeze, mod.verify_freeze, mod.build_batches, mod.evaluate,
                 lambda **kw: mod.adjudicate(**kw, api_key=KEY, allow_cloud=True))
        for fn in calls:
            for bad in ({"ood_dir": private}, {"ood_dir": link}, {"out_dir": private}):
                with self.subTest(fn=fn, bad=bad), self.assertRaisesRegex(ValueError, "I9"):
                    fn(**{**self.paths, **bad})

    def test_default_roots_are_the_two_public_directories(self):
        self.assertEqual(str(mod.DEFAULT_OOD_DIR), "/work/embed-write/output/public-ood-eval")
        self.assertEqual(str(mod.DEFAULT_OUT), "/work/embed-write/output/public-ood-topup")

    def _rewrite_doc(self, **change):
        path = self.ood / "manifest.json"
        man = json.loads(path.read_text())
        man["documents"][0].update(change)
        path.write_text(json.dumps(man))
        self.pin()
        mod.freeze(**self.paths)

    def test_build_refuses_bad_license_url_or_raw_hash(self):
        for change in ({"license": "All Rights Reserved"}, {"url": "https://example.com/x"},
                       {"raw_sha256": "0" * 64}, {"raw_path": "../record.json"}):
            with self.subTest(change=change):
                self._rewrite_doc(**change)
                with self.assertRaises(ValueError):
                    mod.build_batches(**self.paths)

    def test_source_needs_a_licence_and_a_host_that_belong_together(self):
        arxiv, gut = "https://arxiv.org/html/1", "https://www.gutenberg.org/1"
        for licence, url, want in (
                ("CC BY 4.0", arxiv, "arxiv_cc_by"), ("CC-BY-4.0", "https://export.arxiv.org/1", "arxiv_cc_by"),
                ("Public Domain (Project Gutenberg)", gut, "project_gutenberg"),
                ("CC BY 4.0", gut, None), ("Public Domain (Project Gutenberg)", arxiv, None),
                ("CC BY-SA 4.0", arxiv, None), ("CC BY 4.0", "https://example.com/arxiv.org", None)):
            with self.subTest(licence=licence, url=url):
                self.assertEqual(mod.topup_source({"license": licence, "url": url}), want)

    def test_adjudicate_is_offline_unless_opted_in(self):
        mod.freeze(**self.paths)
        mod.build_batches(**self.paths)
        with mock.patch.object(tb, "_post_chat_completion", side_effect=AssertionError("network")):
            with self.assertRaisesRegex(SystemExit, "allow-cloud"):
                mod.adjudicate(**self.paths, api_key=KEY)


class TestBuildBatches(Base):
    def setUp(self):
        super().setUp()
        mod.freeze(**self.paths)
        self.res = mod.build_batches(**self.paths)
        self.man = self.manifest()

    def test_candidates_avoid_eval_sentences_and_share_alike_documents(self):
        self.assertTrue(self.man["candidates"])
        for sid, c in self.man["candidates"].items():
            self.assertFalse(c["section"] == "sec-1" and c["index"] < 4, sid)
            self.assertNotEqual(c["doc"], "pub_doc_3")
        self.assertEqual(self.man["counts"]["documents_excluded_by_license"], 1)

    def test_two_reads_cover_the_same_targets_in_reversed_order(self):
        for kind in ("role", "mark"):
            reads = {1: {}, 2: {}}
            for b in self.man["batches"]:
                if b["kind"] == kind:
                    reads[b["read"]].setdefault((b["doc"], b["section"]), []).extend(b["sent_ids"])
            self.assertTrue(reads[1])
            self.assertEqual(reads[1].keys(), reads[2].keys())
            for key, ids in reads[1].items():
                self.assertEqual(reads[2][key], ids[::-1])

    def test_rebuild_is_deterministic(self):
        before = _sha(self.out / "batches_manifest.json")
        mod.build_batches(**self.paths)
        self.assertEqual(_sha(self.out / "batches_manifest.json"), before)

    def test_quota_shrinks_to_the_preflight_target_or_refuses(self):
        # Quotas small enough to bind on the synthetic pool.
        self.patch("STRATA", {k: tuple((s, c, 6) for s, c, _ in v) for k, v in mod.STRATA.items()})
        (self.out / "batches_manifest.json").unlink()
        mod.freeze(**self.paths)
        full = mod.build_batches(**self.paths)["estimate_usd"]
        (self.out / "batches_manifest.json").unlink()
        (self.out / "freeze.json").unlink()
        with mock.patch.object(mod, "PREFLIGHT_TARGET_USD", full * 0.9):
            mod.freeze(**self.paths)
            res = mod.build_batches(**self.paths)
            self.assertLess(res["quota_scale"], 1.0)
            self.assertLessEqual(res["estimate_usd"], full * 0.9)
        (self.out / "batches_manifest.json").unlink()
        (self.out / "freeze.json").unlink()
        with mock.patch.object(mod, "PREFLIGHT_TARGET_USD", 1e-9):
            mod.freeze(**self.paths)
            with self.assertRaises(SystemExit):
                mod.build_batches(**self.paths)


class TestPrompts(unittest.TestCase):
    def test_second_role_prompt_has_identical_definitions_in_another_order(self):
        one, two = mod.ROLE_PROMPTS[1], mod.ROLE_PROMPTS[2]
        self.assertEqual(one, tb.ROLE_SYSTEM_PROMPT)
        self.assertNotEqual(one, two)
        a, b = mod.split_role_prompt(one)[1], mod.split_role_prompt(two)[1]
        self.assertEqual(len(a), 9)
        self.assertEqual(b, a[::-1])

    def test_scope_or_limitation_is_not_asked(self):
        for prompt in (*mod.ROLE_PROMPTS.values(), *mod.MARK_PROMPTS.values()):
            for word in ("scope_or_limitation", "flags_limitation", "scope_bounded", "lim_rule"):
                self.assertNotIn(word, prompt)
            self.assertIsNone(tb.STRICT_LEAKAGE_PATTERN.search(prompt))
        self.assertNotEqual(mod.MARK_PROMPTS[1], mod.MARK_PROMPTS[2])
        self.assertEqual(mod.MARK_HEADS, ("epistemic_certainty", "boosted"))

    def test_mark_parser_is_strict(self):
        good = {"sent_id": "a", "epistemic_certainty": "yes", "ec_rule": "explicit_epistemic_booster",
                "boosted": "yes"}

        def status(row):
            return mod.parse_mark_response(json.dumps({"decisions": [row]}), ["a"])["status"]

        self.assertEqual(status(good), "ok")
        for bad in ({"boosted": True}, {"ec_rule": "magnitude_or_stat_sig"}, {"sent_id": "b"},
                    {"scope_or_limitation": "no"}, {"epistemic_certainty": "no"}):
            self.assertEqual(status({**good, **bad}), "error", bad)
        dup = mod.parse_mark_response(json.dumps({"decisions": [good, good]}), ["a"])
        self.assertNotEqual(dup["status"], "ok")


class TestBudget(Base):
    def setUp(self):
        super().setUp()
        mod.freeze(**self.paths)
        mod.build_batches(**self.paths)

    def test_cap_constants(self):
        self.assertLessEqual(mod.RUN_CAP_USD, 10.0)
        self.assertLessEqual(mod.PRIOR_PROJECT_SPEND_USD + mod.RUN_CAP_USD, 48.0)

    def test_stops_before_the_cap_and_stays_stopped_on_resume(self):
        judge = _Mock(usage={"prompt_tokens": 1000, "completion_tokens": 1000})
        (self.out / "spend_ledger.jsonl").write_text(
            json.dumps({"event": "reserve", "id": 1, "usd": 9.975}) + "\n")
        # The live breaker alone, with the preflight estimate out of the way.
        (self.out / "batches_manifest.json").unlink()
        with mock.patch.object(mod, "estimate_run_usd", return_value=0.0):
            mod.build_batches(**self.paths)
            first = self.adjudicate(judge)
            sent = len(judge.payloads)
            second = self.adjudicate(judge)
        self.assertTrue(first["budget_halted"] and second["budget_halted"])
        self.assertGreater(sent, 0)
        self.assertLess(sent, len(self.manifest()["batches"]))
        self.assertEqual(len(judge.payloads), sent)
        self.assertGreater(first["actual_spend_usd"], 9.975)
        self.assertLessEqual(second["actual_spend_usd"], mod.RUN_CAP_USD)

    def test_halts_when_a_reply_is_billed_above_its_reservation(self):
        judge = _Mock(usage={"prompt_tokens": 1_000_000, "completion_tokens": 0})
        res = self.adjudicate(judge)
        self.assertTrue(res["budget_halted"])
        self.assertEqual(len(judge.payloads), 1)
        self.assertAlmostEqual(res["actual_spend_usd"], 1.32)

    def test_preflight_refuses_before_any_request(self):
        judge = _Mock()
        ledger = self.out / "spend_ledger.jsonl"
        ledger.write_text(json.dumps({"event": "reserve", "id": 1, "usd": 9.9999}) + "\n")
        with self.assertRaisesRegex(SystemExit, "preflight"):
            self.adjudicate(judge)
        self.assertEqual(judge.payloads, [])

    def test_unsettled_reservation_counts_as_spent(self):
        path = self.out / "spend_ledger.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in (
            {"event": "reserve", "id": 1, "usd": 0.5}, {"event": "settle", "id": 1, "usd": 0.1},
            {"event": "reserve", "id": 2, "usd": 0.3})))
        self.assertAlmostEqual(mod.SpendLedger(path).spent, 0.4)

    def test_ledger_refuses_corrupt_amounts(self):
        path = self.out / "spend_ledger.jsonl"
        for bad in (True, -1.0, float("nan"), "0.1", None):
            path.write_text(json.dumps({"event": "reserve", "id": 1, "usd": bad}) + "\n")
            with self.assertRaises(SystemExit):
                mod.SpendLedger(path)

    def test_client_error_aborts_at_once_without_leaking_the_key(self):
        judge = _Mock(status=401)
        with self.assertRaises(SystemExit) as ctx:
            self.adjudicate(judge)
        self.assertEqual(len(judge.payloads), 1)
        self.assertNotIn(KEY, str(ctx.exception))
        self.assertGreater(mod.SpendLedger(self.out / "spend_ledger.jsonl").spent, 0.0)


class TestSelfConsistencyFilter(unittest.TestCase):
    @staticmethod
    def _role(role, amb=False):
        return {"primary_role": role, "secondary_plausible_role": None, "ambiguous_boundary": amb}

    def test_role_kept_only_when_both_reads_agree(self):
        r = self._role
        self.assertEqual(mod.accept_role(r("define_or_classify"), r("define_or_classify")), "define_or_classify")
        self.assertIsNone(mod.accept_role(r("define_or_classify"), r("compare_or_contrast")))
        self.assertIsNone(mod.accept_role(r("define_or_classify"), None))
        self.assertIsNone(mod.accept_role(None, None))
        self.assertIsNone(mod.accept_role(r("other"), r("other")))

    def test_marks_are_filtered_per_head(self):
        a = {"epistemic_certainty": "yes", "boosted": "yes"}
        b = {"epistemic_certainty": "no", "boosted": "yes"}
        self.assertEqual(mod.accept_marks(a, b), {"epistemic_certainty": None, "boosted": "yes"})
        self.assertEqual(mod.accept_marks(a, None), {"epistemic_certainty": None, "boosted": None})


class TestEndToEnd(Base):
    def setUp(self):
        super().setUp()
        for name, value in (("MIN_ROLE_ACCEPTED", 8), ("ROLE_HEAD_FLOOR", 1), ("MIN_ROLE_HEADS_AT_FLOOR", 4),
                            ("MIN_ROLE_ACCEPTED_LOWER", 8), ("ROLE_HEAD_FLOOR_LOWER", 1),
                            ("MARK_POSITIVE_FLOOR", 2), ("MARK_POSITIVE_DOC_FLOOR", 2)):
            self.patch(name, value)

    def run_all(self, judge):
        mod.freeze(**self.paths)
        mod.build_batches(**self.paths)
        self.summary = self.adjudicate(judge)
        res = mod.evaluate(**self.paths)
        self.sections, rows = ([json.loads(x) for x in (self.out / name).read_text().splitlines()]
                               for name in ("topup_dataset.jsonl", "topup_sentences.jsonl"))
        return res, rows

    def assert_top_level_equals_nested(self, res):
        self.assertEqual(res["topup_gate_verdict"], res["verdicts"]["topup_gate_verdict"])
        self.assertEqual(res["i9_violations"], res["metrics"]["i9_violations"])
        self.assertIs(type(res["i9_violations"]), int)

    def test_mv122_reader_accepts_a_passed_run_and_refuses_the_rest(self):
        res, rows = self.run_all(_Mock())
        self.assert_top_level_equals_nested(res)
        self.assertEqual(res["eligible_mark_heads"], ["epistemic_certainty", "boosted"])
        got = mv122.load_topup(self.out, {"locked-01"})
        self.assertEqual(got["dataset_sha256"], _sha(self.out / "topup_dataset.jsonl"))
        self.assertEqual(got["documents"], 3)
        self.assertEqual(len(got["sections"]), len(self.sections))

        # Every accepted label arrives under the sentence it was given for, and nothing else does.
        text = {(s["doc"], s["section"]): [x for p in s["paragraphs"] for x in p["frame"]] for s in got["sections"]}
        table = {(t["doc"], t["section"], t["sentence"]): t for t in got["table"]}
        want = {(r["doc"], r["section"], r["index"]): r for r in rows
                if r["role"] or r["marks"]["epistemic_certainty"]}
        self.assertEqual(table.keys(), want.keys())
        self.assertTrue(any(key[2] >= 5 for key in want))  # second paragraph
        for key, r in want.items():
            self.assertEqual(text[key[:2]][key[2]], r["text"])
            self.assertEqual(table[key]["role"]["A"], r["role"])
            self.assertEqual(table[key]["marks"]["epistemic_certainty"]["A"], r["marks"]["epistemic_certainty"])
        # The trainer's own parsers take the rows as well, beside one synthetic discovery document per fold.
        main = [{"doc": f"disc-{f}", "section": "s", "area": "synthetic", "use": "main"}
                for f in range(5)]
        joined = {
            "sections": [{**m, "heading": None, "paragraphs": [{"text": "x", "frame": ["x"]}]} for m in main],
            "table": [{**got["table"][0], **m, "sentence": 0, "fold": int(m["doc"][-1]), "counts": True,
                       "top_up": []} for m in main]}
        files = {k: self.root / f"{k}.jsonl" for k in joined}
        for k, path in files.items():
            _write_jsonl(path, joined[k] + got[k])
        by_key, _ = mtm._read_sections(files["sections"])
        read = mtm._read_table(files["table"], by_key, mv122.ROLE_CLASSES, mv122.MARKS)[0]
        self.assertEqual(len(read), len(main) + len(want))

        with self.assertRaisesRegex(SystemExit, "private"):
            mv122.load_topup(self.out, {"pub_doc_0"})
        with (self.out / "topup_dataset.jsonl").open("a") as fh:
            fh.write("\n")
        with self.assertRaisesRegex(SystemExit, "topup_dataset_sha256"):
            mv122.load_topup(self.out, {"locked-01"})

    def test_mv122_reader_refuses_a_failed_gate(self):
        self.patch("MIN_ROLE_HEADS_AT_FLOOR", 9)
        res, _ = self.run_all(_Mock())
        self.assertTrue(self.sections)
        self.assert_top_level_equals_nested(res)
        self.assertEqual(res["topup_gate_verdict"], "topup_gate_failed")
        with self.assertRaisesRegex(SystemExit, "topup_gate_verdict"):
            mv122.load_topup(self.out, {"locked-01"})

    def test_i9_violation_reaches_the_top_level_and_drops_the_rows(self):
        self.run_all(_Mock())
        with mock.patch.object(mod, "topup_source", return_value=None):
            res = mod.evaluate(**self.paths)
        self.assertEqual(res["i9_violations"], len(self.manifest()["candidates"]))
        self.assert_top_level_equals_nested(res)
        self.assertEqual(res["topup_gate_verdict"], "topup_gate_failed")
        self.assertEqual((self.out / "topup_dataset.jsonl").read_text(), "")

    def test_section_rows_follow_the_frozen_format(self):
        res, rows = self.run_all(_Mock())
        pool = {(r["doc"], r["section"]): r
                for r in map(json.loads, (self.ood / "sections.jsonl").read_text().splitlines())}
        keys = [(s["doc"], s["section"]) for s in self.sections]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(res["n_dataset_rows"], len(self.sections))
        self.assertEqual(res["n_sentence_rows"], len(rows))
        self.assertEqual(res["topup_sentences_sha256"], _sha(self.out / "topup_sentences.jsonl"))
        self.assertGreater(res["use_limits"]["ood01_eval_sentences_as_unlabelled_context"], 0)
        for s in self.sections:
            src = pool[(s["doc"], s["section"])]
            self.assertEqual(set(s), {"doc", "section", "area", "source", "heading", "paragraphs", "labels"})
            self.assertEqual(s["area"], src["domain"])
            self.assertEqual(s["source"], "project_gutenberg" if s["doc"] == "pub_doc_2" else "arxiv_cc_by")
            self.assertEqual(s["heading"], src["heading"] or None)
            self.assertEqual(s["paragraphs"], [{"text": p["text"], "frame": p["frame"]} for p in src["paragraphs"]])
            self.assertTrue(s["labels"])
            for label in s["labels"]:
                self.assertEqual(set(label), {"sentence", "role", "marks"})
                self.assertTrue(label["role"] or label["marks"])
                self.assertTrue(set(label["marks"]) <= {"epistemic_certainty"})
                self.assertTrue(set(label["marks"].values()) <= {"yes", "no"})

    def test_results_show_planned_and_effective_floors(self):
        res, _ = self.run_all(_Mock())
        n = self.manifest()["counts"]["candidates"]["role"]
        self.assertEqual(res["role_floors"], {
            "n_role_candidates": n, "planned_role_candidates": 1350,
            "min_role_accepted": {"planned": 8, "effective": 8},
            "role_head_floor": {"planned": 1, "effective": 1}, "min_role_heads_at_floor": 4})

    def test_agreeing_judge_passes_and_dataset_is_pinned(self):
        judge = _Mock()
        res, rows = self.run_all(judge)
        self.assertEqual(res["verdicts"]["run_integrity_verdict"], "valid_run", res["metrics"])
        self.assertEqual(res["verdicts"]["topup_gate_verdict"], "topup_gate_passed", res["metrics"])
        self.assertEqual(res["metrics"]["i9_violations"], 0)
        self.assertEqual(res["metrics"]["role_acceptance_rate"], 1.0)
        self.assertEqual(res["topup_dataset_sha256"], _sha(self.out / "topup_dataset.jsonl"))
        self.assertEqual(json.loads((self.out / "results.json").read_text()), res)
        self.assertTrue(rows)
        for row in rows:
            self.assertNotIn("scope_or_limitation", json.dumps(row))
            self.assertEqual(set(row["marks"]), set(mod.MARK_HEADS))
            self.assertNotEqual(row["role"], "other")
            self.assertIn(row["license"], mod.TOPUP_LICENSES)
        # Outbound payloads carry only the three blinded keys, and the key is in no output file.
        for p in judge.payloads:
            self.assertEqual(set(p), {"doc_domain", "section_context", "targets"})
        for f in self.out.iterdir():
            self.assertNotIn(KEY, f.read_text())
        # Both framings were really used, and a resume sends nothing.
        self.assertEqual(set(judge.prompts), {*mod.ROLE_PROMPTS.values(), *mod.MARK_PROMPTS.values()})
        sent = len(judge.payloads)
        again = self.adjudicate(judge)
        self.assertEqual(len(judge.payloads), sent)
        self.assertEqual(again["actual_spend_usd"], self.summary["actual_spend_usd"])

    def test_disagreeing_labels_are_dropped(self):
        res, rows = self.run_all(_Mock(flip="defined as"))
        self.assertLess(res["metrics"]["role_acceptance_rate"], 1.0)
        self.assertEqual(res["metrics"]["role_head_counts"]["define_or_classify"], 0)
        self.assertFalse([r for r in rows if "defined as" in r["text"] and r["role"]])
        self.assertTrue([r for r in rows if r["role"] == "compare_or_contrast"])

    def test_mark_head_below_floor_is_masked(self):
        self.patch("MARK_POSITIVE_FLOOR", 10_000)
        res, rows = self.run_all(_Mock())
        self.assertEqual(res["verdicts"]["mark_topup_verdict"], "rare_marks_masked")
        self.assertEqual(res["eligible_mark_heads"], [])
        self.assertTrue(all(v is None for r in rows for v in r["marks"].values()))
        self.assertTrue(self.sections)
        self.assertTrue(all(label["marks"] == {} for s in self.sections for label in s["labels"]))
        mv122.load_topup(self.out, {"locked-01"})
        self.assertGreater(res["metrics"]["mark_heads"]["epistemic_certainty"]["positives"], 0)
        self.assertEqual(res["verdicts"]["topup_gate_verdict"], "topup_gate_passed")

    def test_halted_run_fails_the_gate(self):
        res, _ = self.run_all(_Mock(usage={"prompt_tokens": 1_000_000, "completion_tokens": 0}))
        self.assertEqual(res["verdicts"]["run_integrity_verdict"], "invalid_run")
        self.assertEqual(res["verdicts"]["topup_gate_verdict"], "topup_gate_failed")

    def test_evaluate_refuses_a_journal_for_other_payloads(self):
        self.run_all(_Mock())
        path = self.out / "journal.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        rows[0]["payload_sha256"] = "0" * 64
        _write_jsonl(path, rows)
        with self.assertRaises(SystemExit):
            mod.evaluate(**self.paths)


class TestVerdicts(unittest.TestCase):
    GOOD = {
        "role_read_coverage": 0.99, "mark_read_coverage": 0.99, "i9_violations": 0,
        "eval_sentence_overlap": 0, "actual_spend_usd": 5.0, "run_cap_usd": 10.0,
        "smoke_passed": True, "budget_halted": False, "role_acceptance_rate": 0.8,
        "n_role_candidates": 1350, "n_role_accepted": 900, "n_role_heads_at_floor": 8,
        "mark_heads": {h: {"agreement": 0.97, "positives": 40, "positive_docs": 15}
                       for h in ("epistemic_certainty", "boosted")},
    }

    def gate(self, **change):
        return mod.evaluate_verdicts({**self.GOOD, **change})

    def test_branches(self):
        good = self.gate()
        self.assertEqual(good, {
            "run_integrity_verdict": "valid_run", "role_topup_verdict": "role_topup_sufficient",
            "mark_topup_verdict": "epistemic_certainty_ready", "topup_gate_verdict": "topup_gate_passed"})
        for change in ({"role_acceptance_rate": 0.59}, {"n_role_accepted": 499}, {"n_role_heads_at_floor": 5}):
            v = self.gate(**change)
            self.assertEqual(v["role_topup_verdict"], "role_topup_insufficient", change)
            self.assertEqual(v["topup_gate_verdict"], "topup_gate_failed", change)
        low = {"agreement": 0.97, "positives": 3, "positive_docs": 3}
        ok = self.GOOD["mark_heads"]["boosted"]
        self.assertEqual(self.gate(mark_heads={"epistemic_certainty": low, "boosted": ok})["mark_topup_verdict"],
                         "boosted_only_ready")
        self.assertEqual(self.gate(mark_heads={"epistemic_certainty": low, "boosted": low})["mark_topup_verdict"],
                         "rare_marks_masked")

    def test_role_floors_follow_the_number_of_candidates(self):
        self.assertEqual(mod.PLANNED_ROLE_CANDIDATES, 1350)
        for n, want in ((837, (310, 25)), (838, (311, 25)), (1350, (500, 40)), (5000, (500, 40)),
                        (675, (250, 20)), (100, (250, 20)), (1, (250, 20))):
            with self.subTest(n=n):
                self.assertEqual(mod.role_floors(n), want)
        for bad in (None, 0, -1, True, False, 837.0, float("nan"), "837"):
            with self.subTest(bad=bad):
                self.assertIsNone(mod.role_floors(bad))
                v = self.gate(n_role_candidates=bad)
                self.assertEqual(v["run_integrity_verdict"], "valid_run")
                self.assertEqual(v["role_topup_verdict"], "role_topup_insufficient")
                self.assertEqual(v["topup_gate_verdict"], "topup_gate_failed")
        missing = {k: v for k, v in self.GOOD.items() if k != "n_role_candidates"}
        self.assertEqual(mod.evaluate_verdicts(missing)["topup_gate_verdict"], "topup_gate_failed")

    def test_verdict_uses_the_effective_floor(self):
        self.assertEqual(self.gate(n_role_candidates=837, n_role_accepted=310)["topup_gate_verdict"],
                         "topup_gate_passed")
        self.assertEqual(self.gate(n_role_candidates=837, n_role_accepted=309)["topup_gate_verdict"],
                         "topup_gate_failed")

    def test_integrity_is_fail_closed(self):
        nan, inf = float("nan"), float("inf")
        bad = {
            "role_read_coverage": (None, nan, inf, True, 0.94), "mark_read_coverage": (None, nan, True, 0.94),
            "i9_violations": (None, False, 1, 0.0), "eval_sentence_overlap": (None, False, 1),
            "actual_spend_usd": (None, nan, False, -1.0, 10.01), "run_cap_usd": (None, inf, True, 10.5),
            "smoke_passed": (None, 1, False), "budget_halted": (None, 0, True),
        }
        for key, values in bad.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    self.assertEqual(self.gate(**{key: value}), {
                        "run_integrity_verdict": "invalid_run", "role_topup_verdict": "blocked_by_invalid_run",
                        "mark_topup_verdict": "blocked_by_invalid_run", "topup_gate_verdict": "topup_gate_failed"})
        self.assertEqual(mod.evaluate_verdicts({})["topup_gate_verdict"], "topup_gate_failed")

    def test_yield_values_are_fail_closed(self):
        for key in ("role_acceptance_rate", "n_role_accepted", "n_role_heads_at_floor"):
            for value in (None, True, float("nan"), float("inf")):
                self.assertEqual(self.gate(**{key: value})["topup_gate_verdict"], "topup_gate_failed")
        self.assertEqual(self.gate(mark_heads=None)["mark_topup_verdict"], "rare_marks_masked")


if __name__ == "__main__":
    unittest.main()
