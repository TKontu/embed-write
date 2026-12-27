"""Tests for local app-shell document I/O, atomic save, external-change detection,
and recent-files store (AP-02, ED-05, I8, I9).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from service.document_io import (
    RECENT_FILES_SCHEMA_VERSION,
    SIDECAR_SUFFIX,
    DocumentIOError,
    ExternalChangeError,
    ExternalChangeStatus,
    OpenedDocument,
    RecentFileEntry,
    RecentFilesError,
    RecentFilesStore,
    SaveResult,
    SidecarError,
    atomic_write_bytes,
    atomic_write_text,
    check_external_change,
    open_document,
    save_document,
    sidecar_path,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TestOpenDocumentAndSidecar(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sidecar_path_appends_stw_json_suffix(self) -> None:
        doc = self.root / "report.md"
        self.assertEqual(SIDECAR_SUFFIX, ".stw.json")
        self.assertEqual(sidecar_path(doc), self.root / "report.md.stw.json")
        self.assertEqual(sidecar_path(str(doc)), self.root / "report.md.stw.json")

    def test_open_document_verbatim_utf8_and_absent_sidecar(self) -> None:
        # CRLF + trailing spaces + non-ASCII must be preserved byte-for-byte.
        text = "# Synthetic Report\r\n\r\nLine with café — naïve.\r\n"
        doc_path = self.root / "sample.md"
        doc_path.write_bytes(text.encode("utf-8"))

        opened = open_document(doc_path)
        self.assertIsInstance(opened, OpenedDocument)
        self.assertEqual(opened.path, doc_path)
        self.assertEqual(opened.content, text)
        self.assertEqual(opened.content_sha256, _sha256_text(text))
        self.assertEqual(opened.size_bytes, len(text.encode("utf-8")))
        self.assertGreater(opened.mtime_ns, 0)
        self.assertEqual(opened.sidecar_path, sidecar_path(doc_path))
        self.assertEqual(opened.sidecar_status, "absent")
        self.assertIsNone(opened.sidecar_raw)
        self.assertIsNone(opened.sidecar_error)

    def test_open_document_with_valid_sidecar_is_immutable(self) -> None:
        doc_path = self.root / "with_sidecar.md"
        doc_path.write_text("# Title\n\nBody.\n", encoding="utf-8")
        sc_path = sidecar_path(doc_path)
        payload = {"schema_version": 1, "blocks": [{"id": "b1", "kind": "paragraph"}]}
        sc_path.write_text(json.dumps(payload), encoding="utf-8")

        opened = open_document(doc_path)
        self.assertEqual(opened.sidecar_status, "ok")
        self.assertIsNone(opened.sidecar_error)
        self.assertIsNotNone(opened.sidecar_raw)
        assert opened.sidecar_raw is not None
        self.assertEqual(opened.sidecar_raw["schema_version"], 1)
        self.assertEqual(opened.sidecar_raw["blocks"][0]["id"], "b1")

        # Caller cannot mutate top-level or nested structures.
        with self.assertRaises(TypeError):
            opened.sidecar_raw["schema_version"] = 99  # type: ignore[index]
        self.assertIsInstance(opened.sidecar_raw["blocks"], tuple)
        with self.assertRaises(TypeError):
            opened.sidecar_raw["blocks"][0]["id"] = "mutated"  # type: ignore[index]

    def test_open_document_with_corrupt_sidecar_does_not_mutate_disk(self) -> None:
        doc_path = self.root / "corrupt_sc.md"
        doc_path.write_text("# Doc\n", encoding="utf-8")
        sc_path = sidecar_path(doc_path)
        corrupt_bytes = b"{not valid json: SECRET_SIDECAR_PAYLOAD"
        sc_path.write_bytes(corrupt_bytes)

        opened = open_document(doc_path)
        self.assertEqual(opened.sidecar_status, "corrupt")
        self.assertIsNone(opened.sidecar_raw)
        self.assertIsInstance(opened.sidecar_error, str)
        self.assertTrue(opened.sidecar_error)
        self.assertNotIn("SECRET_SIDECAR_PAYLOAD", opened.sidecar_error or "")
        # Disk must be completely untouched by read-only open.
        self.assertEqual(sc_path.read_bytes(), corrupt_bytes)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["corrupt_sc.md", "corrupt_sc.md.stw.json"])

    def test_open_document_with_non_object_sidecar_reports_corrupt(self) -> None:
        doc_path = self.root / "list_sc.md"
        doc_path.write_text("# Doc\n", encoding="utf-8")
        sc_path = sidecar_path(doc_path)
        sc_path.write_text('["not", "an", "object"]', encoding="utf-8")

        opened = open_document(doc_path)
        self.assertEqual(opened.sidecar_status, "corrupt")
        self.assertIsNone(opened.sidecar_raw)
        self.assertIn("object", (opened.sidecar_error or "").lower())

    def test_open_document_refuses_symlink_sidecar_without_mutation(self) -> None:
        doc_path = self.root / "sym_sc.md"
        doc_path.write_text("# Doc\n", encoding="utf-8")
        target = self.root / "elsewhere.json"
        target.write_text('{"a": 1}\n', encoding="utf-8")
        sc_path = sidecar_path(doc_path)
        sc_path.symlink_to(target)

        with self.assertRaises(SidecarError):
            open_document(doc_path)
        self.assertTrue(sc_path.is_symlink())
        self.assertEqual(target.read_text(encoding="utf-8"), '{"a": 1}\n')

    def test_open_document_refuses_symlink_directory_nul_and_invalid_utf8(self) -> None:
        real_doc = self.root / "real.md"
        real_doc.write_text("ok\n", encoding="utf-8")
        link_doc = self.root / "link.md"
        link_doc.symlink_to(real_doc)
        with self.assertRaises(DocumentIOError):
            open_document(link_doc)

        broken_link = self.root / "broken.md"
        broken_link.symlink_to(self.root / "does_not_exist.md")
        with self.assertRaises(DocumentIOError):
            open_document(broken_link)

        subdir = self.root / "folder.md"
        subdir.mkdir()
        with self.assertRaises(DocumentIOError):
            open_document(subdir)

        with self.assertRaises(DocumentIOError):
            open_document(f"{self.root}/bad\x00name.md")

        bad_utf8 = self.root / "bad_utf8.md"
        bad_utf8.write_bytes(b"SECRET_PREFIX\xff\xfeSECRET_SUFFIX")
        with self.assertRaises(DocumentIOError) as ctx:
            open_document(bad_utf8)
        self.assertNotIn("SECRET_PREFIX", str(ctx.exception))
        self.assertNotIn("SECRET_SUFFIX", str(ctx.exception))


class TestAtomicSaveAndExternalChangeGuard(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_atomic_save_creates_file_and_cleans_up_temp_on_failure(self) -> None:
        doc_path = self.root / "draft.md"
        first = save_document(doc_path, "v1\r\n")
        self.assertIsInstance(first, SaveResult)
        self.assertEqual(first.path, doc_path)
        self.assertEqual(first.content_sha256, _sha256_text("v1\r\n"))
        self.assertEqual(first.size_bytes, 4)
        self.assertFalse(first.sidecar_written)
        self.assertIsNone(first.quarantined_sidecar)
        self.assertEqual(doc_path.read_bytes(), b"v1\r\n")

        # Simulate crash during os.replace: original file intact, zero leftover temp files.
        with mock.patch("service.document_io.os.replace", side_effect=OSError("simulated crash")):
            with self.assertRaises(DocumentIOError):
                save_document(doc_path, "v2\r\n", expected_sha256=first.content_sha256)

        self.assertEqual(doc_path.read_bytes(), b"v1\r\n")
        leftovers = [p.name for p in self.root.iterdir() if p.name != "draft.md"]
        self.assertEqual(leftovers, [])

    def test_atomic_write_helpers_refuse_symlink_and_directory(self) -> None:
        target = self.root / "target.txt"
        target.write_text("orig", encoding="utf-8")
        link = self.root / "link.txt"
        link.symlink_to(target)
        with self.assertRaises(DocumentIOError):
            atomic_write_text(link, "new")
        with self.assertRaises(DocumentIOError):
            atomic_write_bytes(self.root, b"nope")
        self.assertEqual(target.read_text(encoding="utf-8"), "orig")

    def test_external_change_refuses_modified_file_and_leaves_bytes_and_sidecar_untouched(self) -> None:
        doc_path = self.root / "guarded.md"
        doc_path.write_text("initial\n", encoding="utf-8")
        sc_path = sidecar_path(doc_path)
        orig_sidecar = '{"version": 1}\n'
        sc_path.write_text(orig_sidecar, encoding="utf-8")

        opened = open_document(doc_path)
        # Another process modifies the file on disk.
        external_text = "external writer edit\n"
        doc_path.write_text(external_text, encoding="utf-8")

        with self.assertRaises(ExternalChangeError) as ctx:
            save_document(
                doc_path,
                "my local edit\n",
                expected_sha256=opened.content_sha256,
                sidecar={"version": 2},
            )

        err = ctx.exception
        self.assertEqual(err.expected_sha256, opened.content_sha256)
        self.assertEqual(err.actual_sha256, _sha256_text(external_text))
        # Both document and sidecar are untouched.
        self.assertEqual(doc_path.read_text(encoding="utf-8"), external_text)
        self.assertEqual(sc_path.read_text(encoding="utf-8"), orig_sidecar)

    def test_external_change_refuses_deleted_file_without_writing(self) -> None:
        doc_path = self.root / "deleted.md"
        doc_path.write_text("initial\n", encoding="utf-8")
        opened = open_document(doc_path)
        doc_path.unlink()

        with self.assertRaises(ExternalChangeError) as ctx:
            save_document(
                doc_path,
                "my local edit\n",
                expected_sha256=opened.content_sha256,
                sidecar={"version": 2},
            )

        self.assertEqual(ctx.exception.expected_sha256, opened.content_sha256)
        self.assertIsNone(ctx.exception.actual_sha256)
        self.assertFalse(doc_path.exists())
        self.assertFalse(sidecar_path(doc_path).exists())

    def test_overwrite_external_true_succeeds_after_modification_or_deletion(self) -> None:
        doc_path = self.root / "force.md"
        doc_path.write_text("v1\n", encoding="utf-8")
        opened = open_document(doc_path)

        doc_path.write_text("external v2\n", encoding="utf-8")
        res1 = save_document(
            doc_path,
            "my v3\n",
            expected_sha256=opened.content_sha256,
            overwrite_external=True,
        )
        self.assertEqual(doc_path.read_text(encoding="utf-8"), "my v3\n")
        self.assertEqual(res1.content_sha256, _sha256_text("my v3\n"))

        doc_path.unlink()
        res2 = save_document(
            doc_path,
            "my v4\n",
            expected_sha256=res1.content_sha256,
            overwrite_external=True,
        )
        self.assertEqual(doc_path.read_text(encoding="utf-8"), "my v4\n")
        self.assertEqual(res2.content_sha256, _sha256_text("my v4\n"))

    def test_sidecar_atomic_save_canonical_json_and_quarantine_bad_increment(self) -> None:
        doc_path = self.root / "quarantine.md"
        doc_path.write_text("hello\n", encoding="utf-8")
        sc_path = sidecar_path(doc_path)
        bad_one_bytes = b"{corrupt #1"
        sc_path.write_bytes(bad_one_bytes)

        res1 = save_document(
            doc_path,
            "hello v2\n",
            expected_sha256=_sha256_text("hello\n"),
            sidecar={"z": 1, "a": [2, 3]},
            quarantine_corrupt_sidecar=True,
        )
        self.assertTrue(res1.sidecar_written)
        expected_bad1 = Path(f"{sc_path}.bad-1")
        self.assertEqual(res1.quarantined_sidecar, expected_bad1)
        self.assertEqual(expected_bad1.read_bytes(), bad_one_bytes)
        self.assertEqual(
            sc_path.read_text(encoding="utf-8"),
            '{\n  "a": [\n    2,\n    3\n  ],\n  "z": 1\n}\n',
        )

        # Corrupt the sidecar again and save -> must quarantine to .bad-2 without overwriting .bad-1.
        bad_two_bytes = b"not-json-#2"
        sc_path.write_bytes(bad_two_bytes)
        res2 = save_document(
            doc_path,
            "hello v3\n",
            expected_sha256=res1.content_sha256,
            sidecar={"a": 1},
            quarantine_corrupt_sidecar=True,
        )
        expected_bad2 = Path(f"{sc_path}.bad-2")
        self.assertEqual(res2.quarantined_sidecar, expected_bad2)
        self.assertEqual(expected_bad1.read_bytes(), bad_one_bytes)
        self.assertEqual(expected_bad2.read_bytes(), bad_two_bytes)

        # Saving over a valid sidecar with quarantine_corrupt_sidecar=True creates no .bad-3.
        res3 = save_document(
            doc_path,
            "hello v4\n",
            expected_sha256=res2.content_sha256,
            sidecar={"a": 2},
            quarantine_corrupt_sidecar=True,
        )
        self.assertIsNone(res3.quarantined_sidecar)
        self.assertFalse(Path(f"{sc_path}.bad-3").exists())

    def test_save_refuses_symlink_sidecar_and_nan_before_touching_markdown(self) -> None:
        doc_path = self.root / "sym_save.md"
        doc_path.write_text("original\n", encoding="utf-8")
        outside = self.root / "outside.json"
        outside.write_text("{}\n", encoding="utf-8")
        sc_path = sidecar_path(doc_path)
        sc_path.symlink_to(outside)

        with self.assertRaises(SidecarError):
            save_document(
                doc_path,
                "changed\n",
                sidecar={"ok": True},
                quarantine_corrupt_sidecar=True,
            )
        # Markdown must not have been overwritten when sidecar pre-check fails.
        self.assertEqual(doc_path.read_text(encoding="utf-8"), "original\n")
        self.assertEqual(outside.read_text(encoding="utf-8"), "{}\n")

        sc_path.unlink()
        with self.assertRaises(SidecarError):
            save_document(doc_path, "changed\n", sidecar={"bad": float("nan")})
        self.assertEqual(doc_path.read_text(encoding="utf-8"), "original\n")

    def test_save_round_trips_frozen_opened_sidecar_raw_with_nested_mappings(self) -> None:
        doc_path = self.root / "nested_sidecar.md"
        doc_path.write_text("# Heading\n\nBody.\n", encoding="utf-8")
        sc_path = sidecar_path(doc_path)
        initial_sidecar = {
            "schema_version": 1,
            "meta": {"genre": "report", "nested": {"flags": [1, {"k": "v"}]}},
            "blocks": [{"id": "b1", "attrs": {"level": 1}}],
        }
        sc_path.write_text(json.dumps(initial_sidecar), encoding="utf-8")

        opened = open_document(doc_path)
        self.assertEqual(opened.sidecar_status, "ok")
        assert opened.sidecar_raw is not None

        res = save_document(
            doc_path,
            "# Heading\n\nUpdated body.\n",
            expected_sha256=opened.content_sha256,
            sidecar=opened.sidecar_raw,
        )
        self.assertTrue(res.sidecar_written)
        reloaded = json.loads(sc_path.read_text(encoding="utf-8"))
        self.assertEqual(reloaded, initial_sidecar)

    def test_save_and_atomic_write_text_catch_lone_utf16_surrogates_as_document_io_error(self) -> None:
        doc_path = self.root / "surrogate.md"
        doc_path.write_text("clean\n", encoding="utf-8")
        bad_text = "SECRET_BEFORE\ud800SECRET_AFTER"

        with self.assertRaises(DocumentIOError) as ctx1:
            save_document(doc_path, bad_text)
        self.assertNotIn("SECRET_BEFORE", str(ctx1.exception))
        self.assertNotIn("SECRET_AFTER", str(ctx1.exception))
        self.assertEqual(doc_path.read_text(encoding="utf-8"), "clean\n")

        with self.assertRaises(DocumentIOError) as ctx2:
            atomic_write_text(doc_path, bad_text)
        self.assertNotIn("SECRET_BEFORE", str(ctx2.exception))
        self.assertNotIn("SECRET_AFTER", str(ctx2.exception))
        self.assertEqual(doc_path.read_text(encoding="utf-8"), "clean\n")

    def test_save_refuses_non_dict_and_inf_sidecar_inputs_without_touching_markdown(self) -> None:
        doc_path = self.root / "bad_sidecar_inputs.md"
        doc_path.write_text("untouched\n", encoding="utf-8")

        for bad_sidecar in (["not", "a", "dict"], "string-sidecar", 42, True):
            with self.assertRaises(SidecarError):
                save_document(doc_path, "changed\n", sidecar=bad_sidecar)  # type: ignore[arg-type]
            self.assertEqual(doc_path.read_text(encoding="utf-8"), "untouched\n")

        for bad_float in (float("inf"), float("-inf")):
            with self.assertRaises(SidecarError):
                save_document(doc_path, "changed\n", sidecar={"nested": {"val": bad_float}})
            self.assertEqual(doc_path.read_text(encoding="utf-8"), "untouched\n")


class TestCheckExternalChange(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_check_external_change_statuses(self) -> None:
        doc_path = self.root / "watch.md"
        doc_path.write_text("alpha\n", encoding="utf-8")
        expected = _sha256_text("alpha\n")

        unchanged = check_external_change(doc_path, expected)
        self.assertIsInstance(unchanged, ExternalChangeStatus)
        self.assertEqual(unchanged.status, "unchanged")
        self.assertEqual(unchanged.current_sha256, expected)
        self.assertEqual(unchanged.size_bytes, 6)
        self.assertIsNotNone(unchanged.mtime_ns)

        doc_path.write_text("beta\n", encoding="utf-8")
        changed = check_external_change(doc_path, expected)
        self.assertEqual(changed.status, "changed")
        self.assertEqual(changed.expected_sha256, expected)
        self.assertEqual(changed.current_sha256, _sha256_text("beta\n"))

        doc_path.unlink()
        missing = check_external_change(doc_path, expected)
        self.assertEqual(missing.status, "missing")
        self.assertIsNone(missing.current_sha256)
        self.assertIsNone(missing.size_bytes)
        self.assertIsNone(missing.mtime_ns)

        # Symlink -> unreadable with reason, no exception.
        real = self.root / "real.md"
        real.write_text("alpha\n", encoding="utf-8")
        link = self.root / "link.md"
        link.symlink_to(real)
        unreadable_sym = check_external_change(link, expected)
        self.assertEqual(unreadable_sym.status, "unreadable")
        self.assertIsNone(unreadable_sym.current_sha256)
        self.assertIn("symlink", (unreadable_sym.reason or "").lower())

        # Directory -> unreadable, no exception.
        folder = self.root / "dir.md"
        folder.mkdir()
        unreadable_dir = check_external_change(folder, expected)
        self.assertEqual(unreadable_dir.status, "unreadable")


class TestRecentFilesStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store_path = self.root / "state" / "recent.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_record_dedup_newest_first_and_cap_eviction(self) -> None:
        store = RecentFilesStore(self.store_path, max_entries=3)
        self.assertEqual(store.list_recent(), ())

        files = [self.root / f"doc{i}.md" for i in range(4)]
        for f in files:
            f.write_text(f"# {f.name}\n", encoding="utf-8")

        store.record_open(files[0], content_sha256="h0", opened_at="2026-12-15T10:00:00Z")
        store.record_open(files[1], content_sha256="h1", opened_at="2026-12-15T10:01:00Z")
        store.record_open(files[2], content_sha256="h2", opened_at="2026-12-15T10:02:00Z")
        # Re-open doc0 via non-normalized relative-like segment -> moves to front, no duplicate.
        non_norm = self.root / "sub" / ".." / "doc0.md"
        entry = store.record_open(non_norm, content_sha256="h0b", opened_at="2026-12-15T10:03:00Z")
        self.assertIsInstance(entry, RecentFileEntry)
        self.assertEqual(entry.path, str(files[0].resolve()))

        recent = store.list_recent()
        self.assertIsInstance(recent, tuple)
        self.assertEqual([e.path for e in recent], [str(files[0].resolve()), str(files[2].resolve()), str(files[1].resolve())])
        self.assertEqual(recent[0].content_sha256, "h0b")

        # 4th distinct file evicts oldest (files[1]).
        store.record_open(files[3], content_sha256="h3", opened_at="2026-12-15T10:04:00Z")
        recent2 = store.list_recent()
        self.assertEqual([e.path for e in recent2], [str(files[3].resolve()), str(files[0].resolve()), str(files[2].resolve())])

        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["schema_version"], RECENT_FILES_SCHEMA_VERSION)
        self.assertEqual(len(raw["entries"]), 3)

    def test_existing_only_prune_missing_remove_and_clear(self) -> None:
        store = RecentFilesStore(self.store_path, max_entries=5)
        f1 = self.root / "a.md"
        f2 = self.root / "b.md"
        f3 = self.root / "c.md"
        for f in (f1, f2, f3):
            f.write_text("x\n", encoding="utf-8")
            store.record_open(f)

        f2.unlink()
        # existing_only filters without mutating store.
        existing = store.list_recent(existing_only=True)
        self.assertEqual([e.path for e in existing], [str(f3.resolve()), str(f1.resolve())])
        self.assertEqual(len(store.list_recent(existing_only=False)), 3)

        # prune_missing persists the filtered list.
        pruned = store.prune_missing()
        self.assertEqual([e.path for e in pruned], [str(f3.resolve()), str(f1.resolve())])
        self.assertEqual(len(store.list_recent(existing_only=False)), 2)

        # remove existing & non-existing.
        self.assertTrue(store.remove(f1))
        self.assertFalse(store.remove(f1))
        self.assertEqual([e.path for e in store.list_recent()], [str(f3.resolve())])

        # clear empties store atomically.
        store.clear()
        self.assertEqual(store.list_recent(), ())

    def test_recent_store_refuses_corrupt_wrong_version_float_version_bool_and_symlinks(self) -> None:
        # Invalid max_entries.
        for bad_max in (0, -1, True):
            with self.assertRaises(RecentFilesError):
                RecentFilesStore(self.store_path, max_entries=bad_max)  # type: ignore[arg-type]

        store = RecentFilesStore(self.store_path)

        # Corrupt JSON.
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text("{corrupt", encoding="utf-8")
        with self.assertRaises(RecentFilesError):
            store.list_recent()

        # Wrong schema_version: 2, 1.0 (float), True (bool), "1" (str).
        for bad_ver in (2, 1.0, True, "1"):
            self.store_path.write_text(
                json.dumps({"schema_version": bad_ver, "entries": []}),
                encoding="utf-8",
            )
            with self.assertRaises(RecentFilesError):
                store.list_recent()

        # Non-list entries.
        self.store_path.write_text(
            json.dumps({"schema_version": 1, "entries": {}}),
            encoding="utf-8",
        )
        with self.assertRaises(RecentFilesError):
            store.list_recent()

        # Symlink store refused on read and write.
        real_store = self.root / "real_store.json"
        real_store.write_text('{"schema_version": 1, "entries": []}\n', encoding="utf-8")
        sym_store = self.root / "sym_store.json"
        sym_store.symlink_to(real_store)
        s = RecentFilesStore(sym_store)
        with self.assertRaises(RecentFilesError):
            s.list_recent()
        doc = self.root / "doc.md"
        doc.write_text("hi\n", encoding="utf-8")
        with self.assertRaises(RecentFilesError):
            s.record_open(doc)

        # Symlink target document refused on record_open.
        sym_doc = self.root / "sym_doc.md"
        sym_doc.symlink_to(doc)
        clean_store = RecentFilesStore(self.root / "clean_recent.json")
        with self.assertRaises(RecentFilesError):
            clean_store.record_open(sym_doc)
        with self.assertRaises(RecentFilesError):
            clean_store.record_open(f"{self.root}/bad\x00.md")

    def test_recent_store_refuses_malformed_entry_items(self) -> None:
        store = RecentFilesStore(self.store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)

        malformed_payloads = [
            ["not-an-object-root"],
            {"schema_version": 1, "entries": ["not-a-dict"]},
            {"schema_version": 1, "entries": [123]},
            {"schema_version": 1, "entries": [{"opened_at": "2026-12-27T00:00:00Z"}]},
            {"schema_version": 1, "entries": [{"path": "   ", "opened_at": "2026-12-27T00:00:00Z"}]},
            {"schema_version": 1, "entries": [{"path": "/tmp/a\x00b.md", "opened_at": "2026-12-27T00:00:00Z"}]},
            {"schema_version": 1, "entries": [{"path": "/tmp/a.md"}]},
            {"schema_version": 1, "entries": [{"path": "/tmp/a.md", "opened_at": "  "}]},
            {"schema_version": 1, "entries": [{"path": "/tmp/a.md", "opened_at": 12345}]},
            {"schema_version": 1, "entries": [{"path": "/tmp/a.md", "opened_at": "2026-12-27T00:00:00Z", "content_sha256": ""}]},
            {"schema_version": 1, "entries": [{"path": "/tmp/a.md", "opened_at": "2026-12-27T00:00:00Z", "content_sha256": 999}]},
        ]
        for payload in malformed_payloads:
            self.store_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(RecentFilesError):
                store.list_recent()


class TestInvariantsI8AndI9(unittest.TestCase):
    def test_zero_aggregate_quality_score_keys_and_stdlib_only_offline(self) -> None:
        module_path = Path(__file__).resolve().parent.parent / "service" / "document_io.py"
        source = module_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(module_path))

        forbidden_network = {"socket", "http", "urllib", "requests", "httpx", "aiohttp", "ftplib", "smtplib"}
        stdlib = getattr(sys, "stdlib_module_names", frozenset())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, forbidden_network)
                    if stdlib:
                        self.assertIn(top, stdlib, f"non-stdlib import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertNotIn(top, forbidden_network)
                if stdlib:
                    self.assertIn(top, stdlib, f"non-stdlib import: {node.module}")

        # Invariant I8: no aggregate/combined quality score fields in any public dataclass or schema.
        forbidden_i8_substrings = ("quality_score", "overall_score", "composite_score", "aggregate_score")
        for cls in (OpenedDocument, SaveResult, ExternalChangeStatus, RecentFileEntry):
            for field_name in cls.__dataclass_fields__:
                for bad in forbidden_i8_substrings:
                    self.assertNotIn(bad, field_name.lower())


if __name__ == "__main__":
    unittest.main()
