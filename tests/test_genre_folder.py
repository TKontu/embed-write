"""Tests for service.genre_folder (AP-03 local genre folder & per-document selection)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from service.genre import content_hash
from service.genre_folder import (
    DocumentGenreSelection,
    DocumentGenreStore,
    GenreCatalog,
    GenreEntry,
    GenreFolderError,
    ResolvedDocumentGenre,
    load_genre_folder,
)

SYNTHETIC_GENRE_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "genre_synthetic.json"
)


def _make_genre(
    genre_id: str = "synthetic-alpha",
    *,
    version: int = 1,
    display_name: str | None = None,
    definition: str | None = None,
) -> dict:
    with open(SYNTHETIC_GENRE_FIXTURE, encoding="utf-8") as fh:
        obj = json.load(fh)
    obj["genre"] = genre_id
    obj["version"] = version
    if display_name is not None:
        obj["display_name"] = display_name
    else:
        obj.pop("display_name", None)
    if definition is not None:
        obj["moves"][0]["definition"] = definition
    return obj


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


class LoadGenreFolderTests(unittest.TestCase):
    def test_missing_folder_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist"
            with self.assertRaises(GenreFolderError) as cm:
                load_genre_folder(missing)
            self.assertIn("does-not-exist", str(cm.exception))

    def test_file_as_folder_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp) / "not-a-dir.json"
            file_path.write_text("{}", encoding="utf-8")
            with self.assertRaises(GenreFolderError) as cm:
                load_genre_folder(file_path)
            self.assertIn("not-a-dir.json", str(cm.exception))

    def test_symlink_folder_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            real_dir = Path(tmp) / "real"
            real_dir.mkdir()
            link_dir = Path(tmp) / "link"
            os.symlink(real_dir, link_dir)
            with self.assertRaises(GenreFolderError) as cm:
                load_genre_folder(link_dir)
            self.assertIn("link", str(cm.exception))

    def test_empty_folder_returns_empty_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = load_genre_folder(tmp)
            self.assertIsInstance(catalog, GenreCatalog)
            self.assertEqual(catalog.folder, Path(tmp))
            self.assertEqual(len(catalog), 0)
            self.assertEqual(catalog.list_genres(), ())
            self.assertEqual(catalog.genre_ids(), ())
            self.assertIsNone(catalog.get("anything"))
            self.assertNotIn("anything", catalog)
            with self.assertRaises(GenreFolderError) as cm:
                catalog.require("missing-id")
            self.assertIn("missing-id", str(cm.exception))

    def test_loads_multiple_genres_in_deterministic_sorted_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            g_zeta = _make_genre("zeta", version=2, display_name="Zeta Genre")
            g_alpha = _make_genre("alpha", version=1)  # no display_name -> fallback
            _write_json(folder / "b_zeta.json", g_zeta)
            _write_json(folder / "a_alpha.json", g_alpha)
            # Ignored: dotfile, non-json file, subdirectory (even with .json suffix)
            _write_json(folder / ".hidden.json", {"broken": True})
            (folder / "readme.txt").write_text("ignored", encoding="utf-8")
            sub = folder / "nested"
            sub.mkdir()
            _write_json(sub / "inner.json", _make_genre("inner"))
            sub_json = folder / "subdir.json"
            sub_json.mkdir()

            catalog = load_genre_folder(folder)
            self.assertEqual(len(catalog), 2)
            self.assertEqual(catalog.genre_ids(), ("alpha", "zeta"))
            self.assertIn("alpha", catalog)
            self.assertIn("zeta", catalog)
            self.assertNotIn("inner", catalog)

            entries = catalog.list_genres()
            self.assertEqual(len(entries), 2)
            self.assertIsInstance(entries[0], GenreEntry)
            self.assertEqual(entries[0].genre_id, "alpha")
            self.assertEqual(entries[0].display_name, "alpha")
            self.assertEqual(entries[0].version, 1)
            self.assertEqual(entries[0].content_hash, content_hash(g_alpha))
            self.assertEqual(entries[0].path, folder / "a_alpha.json")

            self.assertEqual(entries[1].genre_id, "zeta")
            self.assertEqual(entries[1].display_name, "Zeta Genre")
            self.assertEqual(entries[1].version, 2)
            self.assertEqual(entries[1].content_hash, content_hash(g_zeta))
            self.assertEqual(entries[1].path, folder / "b_zeta.json")

            fetched = catalog.get("zeta")
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched.display_name, "Zeta Genre")
            self.assertEqual(catalog.require("alpha").genre_id, "alpha")

    def test_symlinked_json_file_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "outside.json"
            _write_json(outside, _make_genre("outside-genre"))
            folder = Path(tmp) / "genres"
            folder.mkdir()
            os.symlink(outside, folder / "linked.json")

            with self.assertRaises(GenreFolderError) as cm:
                load_genre_folder(folder)
            self.assertIn("linked.json", str(cm.exception))

    def test_malformed_json_file_refused_naming_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "broken.json").write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(GenreFolderError) as cm:
                load_genre_folder(folder)
            self.assertIn("broken.json", str(cm.exception))

    def test_invalid_genre_schema_refused_naming_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            bad = _make_genre("bad-genre")
            del bad["legend"]
            _write_json(folder / "invalid_schema.json", bad)
            with self.assertRaises(GenreFolderError) as cm:
                load_genre_folder(folder)
            self.assertIn("invalid_schema.json", str(cm.exception))

    def test_duplicate_genre_id_refused_naming_both_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            _write_json(folder / "first.json", _make_genre("dup-id", version=1))
            _write_json(folder / "second.json", _make_genre("dup-id", version=2))
            with self.assertRaises(GenreFolderError) as cm:
                load_genre_folder(folder)
            msg = str(cm.exception)
            self.assertIn("dup-id", msg)
            self.assertIn("first.json", msg)
            self.assertIn("second.json", msg)

    def test_defensive_isolation_against_mutating_returned_genre_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            _write_json(folder / "one.json", _make_genre("isolated"))
            catalog = load_genre_folder(folder)

            entry = catalog.require("isolated")
            entry.genre["genre"] = "mutated"
            entry.genre["moves"][0]["id"] = "hacked"
            entry.genre["legend"]["colors"]["alpha"] = "#000000"

            fresh = catalog.get("isolated")
            self.assertIsNotNone(fresh)
            self.assertEqual(fresh.genre["genre"], "isolated")
            self.assertEqual(fresh.genre["moves"][0]["id"], "alpha")
            self.assertEqual(fresh.genre["legend"]["colors"]["alpha"], "#1f77b4")

            listed = catalog.list_genres()[0]
            self.assertEqual(listed.genre["moves"][0]["id"], "alpha")


class DocumentGenreStoreTests(unittest.TestCase):
    def _build_catalog(self, folder: Path, genres: list[tuple[str, dict]]) -> GenreCatalog:
        for filename, payload in genres:
            _write_json(folder / filename, payload)
        return load_genre_folder(folder)

    def test_select_persists_atomically_and_reloads_across_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            genres_dir = Path(tmp) / "genres"
            genres_dir.mkdir()
            g1 = _make_genre("genre-one", version=1, display_name="Genre One")
            catalog = self._build_catalog(genres_dir, [("one.json", g1)])
            store_path = Path(tmp) / "state" / "doc_genres.json"

            store1 = DocumentGenreStore(store_path)
            sel = store1.select(
                "docs/paper.md",
                "genre-one",
                catalog,
                now=lambda: "2026-12-15T20:00:00Z",
            )
            self.assertIsInstance(sel, DocumentGenreSelection)
            self.assertEqual(sel.doc_key, "docs/paper.md")
            self.assertEqual(sel.genre_id, "genre-one")
            self.assertEqual(sel.version, 1)
            self.assertEqual(sel.content_hash, content_hash(g1))
            self.assertEqual(sel.selected_at, "2026-12-15T20:00:00Z")

            # Verify no leftover temp files in store directory
            sibling_names = [p.name for p in store_path.parent.iterdir()]
            self.assertEqual(sibling_names, ["doc_genres.json"])

            # Verify persisted schema
            raw = json.loads(store_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["schema_version"], 1)
            self.assertIn("docs/paper.md", raw["selections"])

            # Reload from a fresh store instance
            store2 = DocumentGenreStore(store_path)
            loaded = store2.get("docs/paper.md")
            self.assertEqual(loaded, sel)
            self.assertEqual(store2.all_selections(), {"docs/paper.md": sel})

    def test_default_timestamp_is_utc_iso_z(self):
        with tempfile.TemporaryDirectory() as tmp:
            genres_dir = Path(tmp) / "genres"
            genres_dir.mkdir()
            catalog = self._build_catalog(genres_dir, [("one.json", _make_genre("g1"))])
            store = DocumentGenreStore(Path(tmp) / "store.json")
            sel = store.select("doc.md", "g1", catalog)
            self.assertTrue(sel.selected_at.endswith("Z"))
            self.assertIn("T", sel.selected_at)

    def test_doc_key_validation_refuses_empty_nul_and_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            genres_dir = Path(tmp) / "genres"
            genres_dir.mkdir()
            catalog = self._build_catalog(genres_dir, [("one.json", _make_genre("g1"))])
            store = DocumentGenreStore(Path(tmp) / "store.json")

            bad_keys = [
                "",
                "   ",
                "a\x00b",
                "..",
                "../secret.md",
                "a/../b.md",
                "a\\..\\b.md",
            ]
            for bad in bad_keys:
                with self.subTest(bad=bad):
                    with self.assertRaises(GenreFolderError):
                        store.select(bad, "g1", catalog)
                    with self.assertRaises(GenreFolderError):
                        store.get(bad)
                    with self.assertRaises(GenreFolderError):
                        store.clear(bad)
                    with self.assertRaises(GenreFolderError):
                        store.resolve(bad, catalog)

    def test_select_unknown_genre_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            genres_dir = Path(tmp) / "genres"
            genres_dir.mkdir()
            catalog = self._build_catalog(genres_dir, [("one.json", _make_genre("g1"))])
            store_path = Path(tmp) / "store.json"
            store = DocumentGenreStore(store_path)

            with self.assertRaises(GenreFolderError) as cm:
                store.select("doc.md", "unknown-genre", catalog)
            self.assertIn("unknown-genre", str(cm.exception))
            self.assertFalse(store_path.exists())

    def test_clear_removes_entry_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            genres_dir = Path(tmp) / "genres"
            genres_dir.mkdir()
            catalog = self._build_catalog(genres_dir, [("one.json", _make_genre("g1"))])
            store_path = Path(tmp) / "store.json"
            store = DocumentGenreStore(store_path)

            self.assertFalse(store.clear("doc.md"))
            store.select("doc.md", "g1", catalog, now=lambda: "2026-12-15T20:00:00Z")
            self.assertTrue(store.clear("doc.md"))
            self.assertIsNone(store.get("doc.md"))
            self.assertFalse(store.clear("doc.md"))

            reloaded = DocumentGenreStore(store_path)
            self.assertIsNone(reloaded.get("doc.md"))
            self.assertEqual(reloaded.all_selections(), {})

    def test_resolve_statuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            genres_dir = Path(tmp) / "genres"
            genres_dir.mkdir()
            g_v1 = _make_genre("g1", version=1)
            catalog_v1 = self._build_catalog(genres_dir, [("g1.json", g_v1)])
            store = DocumentGenreStore(Path(tmp) / "store.json")

            # 1. unassigned
            res_unassigned = store.resolve("doc.md", catalog_v1)
            self.assertIsInstance(res_unassigned, ResolvedDocumentGenre)
            self.assertEqual(res_unassigned.doc_key, "doc.md")
            self.assertEqual(res_unassigned.status, "unassigned")
            self.assertIsNone(res_unassigned.selection)
            self.assertIsNone(res_unassigned.entry)

            # 2. ok
            sel = store.select("doc.md", "g1", catalog_v1, now=lambda: "2026-12-15T20:00:00Z")
            res_ok = store.resolve("doc.md", catalog_v1)
            self.assertEqual(res_ok.status, "ok")
            self.assertEqual(res_ok.selection, sel)
            self.assertIsNotNone(res_ok.entry)
            self.assertEqual(res_ok.entry.genre_id, "g1")

            # 3a. version_changed via version bump (same content hash)
            g_v2_same_content = copy.deepcopy(g_v1)
            g_v2_same_content["version"] = 2
            _write_json(genres_dir / "g1.json", g_v2_same_content)
            catalog_v2 = load_genre_folder(genres_dir)
            res_bumped = store.resolve("doc.md", catalog_v2)
            self.assertEqual(res_bumped.status, "version_changed")
            self.assertEqual(res_bumped.selection, sel)
            self.assertIsNotNone(res_bumped.entry)
            self.assertEqual(res_bumped.entry.version, 2)
            # Must not silently rewrite stored selection
            self.assertEqual(store.get("doc.md"), sel)

            # 3b. version_changed via content_hash drift (same version=1)
            g_v1_drifted = _make_genre("g1", version=1, definition="Edited definition.")
            _write_json(genres_dir / "g1.json", g_v1_drifted)
            catalog_drifted = load_genre_folder(genres_dir)
            res_drifted = store.resolve("doc.md", catalog_drifted)
            self.assertEqual(res_drifted.status, "version_changed")
            self.assertEqual(res_drifted.selection, sel)
            self.assertIsNotNone(res_drifted.entry)
            self.assertNotEqual(res_drifted.entry.content_hash, sel.content_hash)

            # 4. missing_genre (never silently falls back to another genre)
            (genres_dir / "g1.json").unlink()
            _write_json(genres_dir / "other.json", _make_genre("other-genre", version=1))
            catalog_missing = load_genre_folder(genres_dir)
            res_missing = store.resolve("doc.md", catalog_missing)
            self.assertEqual(res_missing.status, "missing_genre")
            self.assertEqual(res_missing.selection, sel)
            self.assertIsNone(res_missing.entry)

    def test_corrupt_store_fails_closed_without_overwriting_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            genres_dir = Path(tmp) / "genres"
            genres_dir.mkdir()
            catalog = self._build_catalog(genres_dir, [("g1.json", _make_genre("g1"))])

            bad_payloads = [
                b"{not json at all",
                b'["not", "an", "object"]',
                b'{"schema_version": 99, "selections": {}}',
                b'{"schema_version": 1, "selections": []}',
                b'{"schema_version": 1, "selections": {"doc.md": {"genre_id": "g1"}}}',
            ]
            for i, raw_bytes in enumerate(bad_payloads):
                with self.subTest(case=i):
                    store_path = Path(tmp) / f"corrupt_{i}.json"
                    store_path.write_bytes(raw_bytes)
                    store = DocumentGenreStore(store_path)

                    with self.assertRaises(GenreFolderError):
                        store.get("doc.md")
                    with self.assertRaises(GenreFolderError):
                        store.all_selections()
                    with self.assertRaises(GenreFolderError):
                        store.resolve("doc.md", catalog)
                    with self.assertRaises(GenreFolderError):
                        store.select("doc.md", "g1", catalog)
                    with self.assertRaises(GenreFolderError):
                        store.clear("doc.md")

                    # Disk bytes must remain untouched
                    self.assertEqual(store_path.read_bytes(), raw_bytes)


if __name__ == "__main__":
    unittest.main()
