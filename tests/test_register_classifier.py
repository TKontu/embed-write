"""Unit tests for RG-03 corpus-vs-LLM classifier on sentence embeddings."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import unittest
from collections.abc import Iterator

from analysis.register_classifier import (
    CLASSES,
    CORPUS_LABEL,
    DEFAULT_MIN_SUPPORT,
    LEVEL,
    LLM_LABEL,
    METHOD_REF,
    BinaryEvalMetrics,
    CorpusVsLLMClassifier,
    RegisterClassifierAssessment,
    RegisterExample,
    emit_classifier_signal,
    split_by_document,
)
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from service.vectors import CrossLevelError, Level, LevelVector


def _make_separable_examples(
    num_docs_per_class: int = 12,
    sentences_per_doc: int = 3,
    *,
    prefix: str = "",
) -> list[RegisterExample]:
    """Build deterministic separable synthetic sentence embeddings."""
    examples: list[RegisterExample] = []
    for doc_idx in range(num_docs_per_class):
        c_doc = f"{prefix}corpus-doc-{doc_idx:02d}"
        l_doc = f"{prefix}llm-doc-{doc_idx:02d}"
        for sent_idx in range(sentences_per_doc):
            jitter = 0.05 * ((doc_idx + sent_idx) % 5 - 2)
            examples.append(
                RegisterExample(
                    node_id=f"{c_doc}-s{sent_idx}",
                    document_id=c_doc,
                    source=CORPUS_LABEL,
                    level=LEVEL,
                    vector=(1.0 + jitter, -0.8 + 0.5 * jitter, 0.2, -0.1),
                )
            )
            examples.append(
                RegisterExample(
                    node_id=f"{l_doc}-s{sent_idx}",
                    document_id=l_doc,
                    source=LLM_LABEL,
                    level=LEVEL,
                    vector=(-1.0 + jitter, 0.8 + 0.5 * jitter, -0.2, 0.1),
                )
            )
    return examples


class TestConstantsAndDataclasses(unittest.TestCase):
    def test_module_constants(self) -> None:
        self.assertEqual(CORPUS_LABEL, "corpus")
        self.assertEqual(LLM_LABEL, "llm")
        self.assertEqual(CLASSES, ("corpus", "llm"))
        self.assertEqual(LEVEL, "sentence")
        self.assertEqual(METHOD_REF, "rg-03-corpus-vs-llm-classifier")
        self.assertEqual(DEFAULT_MIN_SUPPORT, 5)

    def test_register_example_valid_and_frozen(self) -> None:
        ex = RegisterExample(
            node_id="s1",
            document_id="d1",
            source="corpus",
            level="sentence",
            vector=[1, 2.5, -3],
        )
        self.assertEqual(ex.vector, (1.0, 2.5, -3.0))
        with self.assertRaises(AttributeError):
            ex.source = "llm"  # type: ignore[misc]

    def test_register_example_validation(self) -> None:
        with self.assertRaises(ValueError):
            RegisterExample("", "d1", "corpus", "sentence", (1.0, 0.0))
        with self.assertRaises(ValueError):
            RegisterExample("s1", "   ", "corpus", "sentence", (1.0, 0.0))
        with self.assertRaises(ValueError):
            RegisterExample("s1", "d1", "expert", "sentence", (1.0, 0.0))
        with self.assertRaises(ValueError):
            RegisterExample("s1", "d1", "corpus", "paragraph", (1.0, 0.0))
        with self.assertRaises(ValueError):
            RegisterExample("s1", "d1", "corpus", 123, (1.0, 0.0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RegisterExample("s1", "d1", "corpus", "sentence", ())
        with self.assertRaises(ValueError):
            RegisterExample("s1", "d1", "corpus", "sentence", (0.0, 0.0))
        with self.assertRaises(ValueError):
            RegisterExample("s1", "d1", "corpus", "sentence", (math.nan, 1.0))
        with self.assertRaises(ValueError):
            RegisterExample("s1", "d1", "corpus", "sentence", (math.inf, 1.0))
        with self.assertRaises(ValueError):
            RegisterExample("s1", "d1", "corpus", "sentence", (True, 1.0))
        with self.assertRaises(ValueError):
            RegisterExample("s1", "d1", "corpus", "sentence", "123")  # type: ignore[arg-type]

    def test_register_example_i2_cross_level(self) -> None:
        for bad_level in ("block", "section"):
            with self.assertRaises(CrossLevelError):
                RegisterExample("s1", "d1", "corpus", bad_level, (1.0, 0.0))

    def test_register_example_level_vector_i2(self) -> None:
        raw_vec = (1.0, -0.5, 0.25)
        from_lv = RegisterExample(
            "s1", "d1", "corpus", "sentence", LevelVector(Level.SENTENCE, raw_vec)  # type: ignore[arg-type]
        )
        from_tuple = RegisterExample("s1", "d1", "corpus", "sentence", raw_vec)
        self.assertEqual(from_lv, from_tuple)
        self.assertEqual(from_lv.vector, raw_vec)

        for wrong_level in (Level.BLOCK, Level.SECTION):
            with self.subTest(wrong_level=wrong_level):
                with self.assertRaises(CrossLevelError):
                    RegisterExample(
                        "s1",
                        "d1",
                        "corpus",
                        "sentence",
                        LevelVector(wrong_level, raw_vec),  # type: ignore[arg-type]
                    )

    def test_i9_lazy_import_hygiene_subprocess(self) -> None:
        code = (
            "import sys, analysis.register_profile, analysis.register_classifier; "
            "forbidden = {'torch', 'transformers', 'numpy', 'onnxruntime'}; "
            "loaded = sorted(forbidden & set(sys.modules)); "
            "assert not loaded, f'unexpected heavy imports: {loaded}'; "
            "print('I9_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr!r}")
        self.assertIn("I9_OK", proc.stdout)


class TestSplitByDocument(unittest.TestCase):
    def test_whole_document_non_overlap_and_determinism(self) -> None:
        examples = _make_separable_examples(num_docs_per_class=15, sentences_per_doc=3)
        train_a, held_a = split_by_document(examples, held_out_fraction=0.25, seed=7)
        train_b, held_b = split_by_document(
            reversed(examples), held_out_fraction=0.25, seed=7
        )
        self.assertEqual(train_a, train_b)
        self.assertEqual(held_a, held_b)
        self.assertEqual(len(train_a) + len(held_a), len(examples))
        self.assertGreater(len(train_a), 0)
        self.assertGreater(len(held_a), 0)

        train_docs = {ex.document_id for ex in train_a}
        held_docs = {ex.document_id for ex in held_a}
        self.assertTrue(train_docs.isdisjoint(held_docs))

    def test_split_validation_refusals(self) -> None:
        examples = _make_separable_examples(num_docs_per_class=2, sentences_per_doc=1)
        with self.assertRaises(ValueError):
            split_by_document([])
        with self.assertRaises(ValueError):
            split_by_document(examples, held_out_fraction=0.0)
        with self.assertRaises(ValueError):
            split_by_document(examples, held_out_fraction=1.0)
        with self.assertRaises(ValueError):
            split_by_document(examples, held_out_fraction=-0.1)
        with self.assertRaises(ValueError):
            split_by_document(examples, held_out_fraction=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            split_by_document(examples, held_out_fraction=math.nan)
        with self.assertRaises(ValueError):
            split_by_document(examples, seed=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            split_by_document(["not-an-example"])  # type: ignore[list-item]
        dup = [examples[0], examples[0]]
        with self.assertRaises(ValueError):
            split_by_document(dup)


class TestCorpusVsLLMClassifier(unittest.TestCase):
    def test_logreg_and_mlp_fit_predict_evaluate_and_roundtrip(self) -> None:
        examples = _make_separable_examples(num_docs_per_class=12, sentences_per_doc=3)
        train, held_out = split_by_document(examples, held_out_fraction=0.25, seed=42)

        for model_kind in ("logreg", "mlp"):
            with self.subTest(model_kind=model_kind):
                clf1 = CorpusVsLLMClassifier(
                    model_kind, seed=11, epochs=120, learning_rate=0.3, hidden=8
                ).fit(iter(train))
                clf2 = CorpusVsLLMClassifier(
                    model_kind, seed=11, epochs=120, learning_rate=0.3, hidden=8
                ).fit(reversed(train))

                self.assertEqual(clf1.dimension, 4)
                self.assertEqual(clf1.train_examples, len(train))
                self.assertEqual(
                    clf1.document_support, len({ex.document_id for ex in train})
                )
                self.assertEqual(
                    clf1.corpus_documents,
                    len({ex.document_id for ex in train if ex.source == CORPUS_LABEL}),
                )
                self.assertEqual(
                    clf1.llm_documents,
                    len({ex.document_id for ex in train if ex.source == LLM_LABEL}),
                )

                preds1 = clf1.predict_batch(held_out)
                preds2 = clf2.predict_batch(held_out)
                self.assertEqual(preds1, preds2)
                self.assertEqual(len(preds1), len(held_out))
                for ex, pred in zip(held_out, preds1):
                    self.assertIsInstance(pred, RegisterClassifierAssessment)
                    self.assertEqual(pred.node_id, ex.node_id)
                    self.assertEqual(pred.level, LEVEL)
                    self.assertAlmostEqual(pred.p_corpus + pred.p_llm, 1.0, places=9)
                    self.assertGreaterEqual(pred.p_corpus, 0.0)
                    self.assertLessEqual(pred.p_corpus, 1.0)
                    self.assertGreaterEqual(pred.p_llm, 0.0)
                    self.assertLessEqual(pred.p_llm, 1.0)
                    expected_label = LLM_LABEL if pred.p_llm >= 0.5 else CORPUS_LABEL
                    self.assertEqual(pred.predicted_source, expected_label)
                    expected_conf = min(
                        1.0, clf1.document_support / clf1.min_support
                    ) * max(pred.p_corpus, pred.p_llm)
                    self.assertAlmostEqual(pred.confidence, expected_conf, places=9)
                    self.assertEqual(
                        pred.sufficient_support,
                        clf1.document_support >= clf1.min_support,
                    )

                metrics = clf1.evaluate(held_out)
                self.assertIsInstance(metrics, BinaryEvalMetrics)
                self.assertEqual(metrics.examples, len(held_out))
                self.assertEqual(
                    metrics.documents, len({ex.document_id for ex in held_out})
                )
                self.assertGreaterEqual(metrics.macro_f1, 0.95)
                self.assertIsNotNone(metrics.roc_auc)
                assert metrics.roc_auc is not None
                self.assertGreaterEqual(metrics.roc_auc, 0.95)

                # JSON round-trip equivalence
                payload = clf1.to_dict()
                encoded = json.dumps(payload)
                restored = CorpusVsLLMClassifier.from_dict(json.loads(encoded))
                self.assertEqual(restored.predict_batch(held_out), preds1)
                self.assertEqual(restored.evaluate(held_out), metrics)

    def test_roc_auc_edge_cases(self) -> None:
        # Train a simple linear classifier where positive x[0] => llm, negative => corpus.
        train = [
            RegisterExample(f"c{i}", f"cd{i}", CORPUS_LABEL, LEVEL, (-1.0, 0.0))
            for i in range(6)
        ] + [
            RegisterExample(f"l{i}", f"ld{i}", LLM_LABEL, LEVEL, (1.0, 0.0))
            for i in range(6)
        ]
        clf = CorpusVsLLMClassifier("logreg", seed=0, epochs=100, learning_rate=0.5).fit(
            train
        )

        # Perfect separation => 1.0
        perfect = [
            RegisterExample("p_c1", "d1", CORPUS_LABEL, LEVEL, (-1.0, 0.0)),
            RegisterExample("p_c2", "d2", CORPUS_LABEL, LEVEL, (-0.5, 0.0)),
            RegisterExample("p_l1", "d3", LLM_LABEL, LEVEL, (0.5, 0.0)),
            RegisterExample("p_l2", "d4", LLM_LABEL, LEVEL, (1.0, 0.0)),
        ]
        m_perfect = clf.evaluate(perfect)
        self.assertEqual(m_perfect.roc_auc, 1.0)
        self.assertEqual(m_perfect.accuracy, 1.0)
        self.assertEqual(m_perfect.macro_f1, 1.0)

        # Inverted labels => 0.0
        inverted = [
            RegisterExample("i_l1", "d1", LLM_LABEL, LEVEL, (-1.0, 0.0)),
            RegisterExample("i_l2", "d2", LLM_LABEL, LEVEL, (-0.5, 0.0)),
            RegisterExample("i_c1", "d3", CORPUS_LABEL, LEVEL, (0.5, 0.0)),
            RegisterExample("i_c2", "d4", CORPUS_LABEL, LEVEL, (1.0, 0.0)),
        ]
        m_inverted = clf.evaluate(inverted)
        self.assertEqual(m_inverted.roc_auc, 0.0)
        self.assertEqual(m_inverted.accuracy, 0.0)

        # All ties (identical vectors) => 0.5
        tied = [
            RegisterExample("t_c1", "d1", CORPUS_LABEL, LEVEL, (0.2, 0.5)),
            RegisterExample("t_c2", "d2", CORPUS_LABEL, LEVEL, (0.2, 0.5)),
            RegisterExample("t_l1", "d3", LLM_LABEL, LEVEL, (0.2, 0.5)),
            RegisterExample("t_l2", "d4", LLM_LABEL, LEVEL, (0.2, 0.5)),
        ]
        m_tied = clf.evaluate(tied)
        self.assertEqual(m_tied.roc_auc, 0.5)

        # Single-class held-out => roc_auc is None
        only_corpus = [
            RegisterExample("sc1", "d1", CORPUS_LABEL, LEVEL, (-1.0, 0.0)),
            RegisterExample("sc2", "d2", CORPUS_LABEL, LEVEL, (-0.8, 0.0)),
        ]
        m_single_c = clf.evaluate(only_corpus)
        self.assertIsNone(m_single_c.roc_auc)
        self.assertEqual(m_single_c.llm_count, 0)
        self.assertEqual(m_single_c.corpus_count, 2)

        only_llm = [
            RegisterExample("sl1", "d1", LLM_LABEL, LEVEL, (1.0, 0.0)),
            RegisterExample("sl2", "d2", LLM_LABEL, LEVEL, (0.8, 0.0)),
        ]
        m_single_l = clf.evaluate(only_llm)
        self.assertIsNone(m_single_l.roc_auc)
        self.assertEqual(m_single_l.corpus_count, 0)
        self.assertEqual(m_single_l.llm_count, 2)

    def test_i2_cross_level_refusals(self) -> None:
        examples = _make_separable_examples(num_docs_per_class=4, sentences_per_doc=1)
        clf = CorpusVsLLMClassifier("logreg", seed=0, epochs=50).fit(examples)

        for bad_level in ("block", "section"):
            with self.assertRaises(CrossLevelError):
                clf.predict_one(node_id="n1", level=bad_level, vector=(1.0, 0.0, 0.0, 0.0))

        # Construct a forged RegisterExample-like instance via object.__new__ to test
        # defensive I2 checks in fit() and predict_batch().
        for bad_level in ("block", "section"):
            forged = object.__new__(RegisterExample)
            object.__setattr__(forged, "node_id", "forged-1")
            object.__setattr__(forged, "document_id", "d-forged")
            object.__setattr__(forged, "source", CORPUS_LABEL)
            object.__setattr__(forged, "level", bad_level)
            object.__setattr__(forged, "vector", (1.0, 0.0, 0.0, 0.0))

            with self.assertRaises(CrossLevelError):
                CorpusVsLLMClassifier("logreg").fit([*examples, forged])
            with self.assertRaises(CrossLevelError):
                clf.predict_batch([forged])

    def test_validation_and_refusals(self) -> None:
        # Bad hyperparameters
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("svm")
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg", seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg", epochs=0)
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg", epochs=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg", learning_rate=0.0)
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg", learning_rate=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg", l2=-1e-4)
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg", batch_size=0)
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg", hidden=0)
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg", min_support=0)

        # Unfitted calls raise RuntimeError
        unfitted = CorpusVsLLMClassifier("logreg")
        with self.assertRaises(RuntimeError):
            unfitted.predict_one(node_id="s1", level=LEVEL, vector=(1.0, 0.0))
        with self.assertRaises(RuntimeError):
            unfitted.predict_batch([])
        with self.assertRaises(RuntimeError):
            unfitted.evaluate([])
        with self.assertRaises(RuntimeError):
            unfitted.to_dict()

        # Fit refusals
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg").fit([])
        with self.assertRaises(TypeError):
            CorpusVsLLMClassifier("logreg").fit(["bad"])  # type: ignore[list-item]

        # Single-class training set
        only_corpus = [
            RegisterExample("c1", "d1", CORPUS_LABEL, LEVEL, (1.0, 0.0)),
            RegisterExample("c2", "d2", CORPUS_LABEL, LEVEL, (0.9, 0.1)),
        ]
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg").fit(only_corpus)

        # Dimension mismatch in fit
        dim_mismatch = [
            RegisterExample("c1", "d1", CORPUS_LABEL, LEVEL, (1.0, 0.0)),
            RegisterExample("l1", "d2", LLM_LABEL, LEVEL, (1.0, 0.0, 0.5)),
        ]
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg").fit(dim_mismatch)

        # Duplicate node_id in fit
        dup_id = [
            RegisterExample("same", "d1", CORPUS_LABEL, LEVEL, (1.0, 0.0)),
            RegisterExample("same", "d2", LLM_LABEL, LEVEL, (-1.0, 0.0)),
        ]
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier("logreg").fit(dup_id)

        # Fitted predict/evaluate refusals
        examples = _make_separable_examples(num_docs_per_class=3, sentences_per_doc=1)
        clf = CorpusVsLLMClassifier("logreg", seed=0, epochs=30).fit(examples)
        with self.assertRaises(ValueError):
            clf.predict_one(node_id="", level=LEVEL, vector=(1.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            clf.predict_one(node_id="s1", level="unknown", vector=(1.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            clf.predict_one(node_id="s1", level=LEVEL, vector=(1.0, 0.0))
        with self.assertRaises(ValueError):
            clf.predict_one(node_id="s1", level=LEVEL, vector=(0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            clf.predict_one(node_id="s1", level=LEVEL, vector=(math.nan, 0.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            clf.predict_one(node_id="s1", level=LEVEL, vector=(True, 0.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            clf.evaluate([])
        with self.assertRaises(TypeError):
            clf.predict_batch(["bad"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            clf.evaluate(["bad"])  # type: ignore[list-item]

    def test_bare_str_bytes_bytearray_refusals(self) -> None:
        examples = _make_separable_examples(num_docs_per_class=3, sentences_per_doc=1)
        clf = CorpusVsLLMClassifier("logreg", seed=0, epochs=30).fit(examples)
        bad_inputs: tuple[object, ...] = (
            "",
            "abc",
            b"",
            b"abc",
            bytearray(),
            bytearray(b"abc"),
        )
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    split_by_document(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    CorpusVsLLMClassifier("logreg").fit(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    clf.predict_batch(bad)  # type: ignore[arg-type]
                # iter_predict_batch must reject eagerly on call, before next()
                with self.assertRaises(TypeError):
                    clf.iter_predict_batch(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    clf.evaluate(bad)  # type: ignore[arg-type]

        # iter_predict_batch must also validate fitted state eagerly on call
        unfitted = CorpusVsLLMClassifier("logreg")
        with self.assertRaises(RuntimeError):
            unfitted.iter_predict_batch([])

    def test_predict_one_level_vector_i2(self) -> None:
        examples = _make_separable_examples(num_docs_per_class=4, sentences_per_doc=1)
        clf = CorpusVsLLMClassifier("logreg", seed=0, epochs=50).fit(examples)
        raw_vec = (1.0, -0.8, 0.2, -0.1)

        from_tuple = clf.predict_one(node_id="s-lv", level=LEVEL, vector=raw_vec)
        from_lv = clf.predict_one(
            node_id="s-lv",
            level=LEVEL,
            vector=LevelVector(Level.SENTENCE, raw_vec),
        )
        self.assertEqual(from_lv, from_tuple)

        for wrong_level in (Level.BLOCK, Level.SECTION):
            with self.subTest(wrong_level=wrong_level):
                with self.assertRaises(CrossLevelError):
                    clf.predict_one(
                        node_id="s-lv",
                        level=LEVEL,
                        vector=LevelVector(wrong_level, raw_vec),
                    )

    def test_iter_predict_batch_parity_and_laziness(self) -> None:
        examples = _make_separable_examples(num_docs_per_class=6, sentences_per_doc=2)
        train, held_out = split_by_document(examples, held_out_fraction=0.25, seed=9)
        clf = CorpusVsLLMClassifier("logreg", seed=3, epochs=60).fit(train)

        expected = clf.predict_batch(held_out)

        yielded_count = 0

        def single_pass_gen():
            nonlocal yielded_count
            for ex in held_out:
                yielded_count += 1
                yield ex

        it = clf.iter_predict_batch(single_pass_gen())
        self.assertIsInstance(it, Iterator)
        # Lazy: generator not consumed yet before first next()
        self.assertEqual(yielded_count, 0)

        streamed = list(it)
        self.assertEqual(yielded_count, len(held_out))
        self.assertEqual(streamed, expected)

    def test_iter_predict_batch_streaming_scale_100k(self) -> None:
        dim = 8
        train = [
            RegisterExample(
                f"c-{i}",
                f"cdoc-{i}",
                CORPUS_LABEL,
                LEVEL,
                (1.0, -0.5, 0.2, -0.1, 0.3, -0.2, 0.1, 0.05 * (i % 3)),
            )
            for i in range(6)
        ] + [
            RegisterExample(
                f"l-{i}",
                f"ldoc-{i}",
                LLM_LABEL,
                LEVEL,
                (-1.0, 0.5, -0.2, 0.1, -0.3, 0.2, -0.1, -0.05 * (i % 3)),
            )
            for i in range(6)
        ]
        clf = CorpusVsLLMClassifier("logreg", seed=0, epochs=60).fit(train)

        vec_a = (1.0, -0.5, 0.2, -0.1, 0.3, -0.2, 0.1, 0.05)
        vec_b = (-1.0, 0.5, -0.2, 0.1, -0.3, 0.2, -0.1, -0.05)

        def stream_100k():
            for idx in range(100_000):
                is_llm = (idx & 1) == 1
                yield RegisterExample(
                    node_id=f"s-{idx}",
                    document_id=f"doc-{idx // 200}",
                    source=LLM_LABEL if is_llm else CORPUS_LABEL,
                    level=LEVEL,
                    vector=vec_b if is_llm else vec_a,
                )

        t0 = time.perf_counter()
        count = 0
        for assessment in clf.iter_predict_batch(stream_100k()):
            count += 1
            if abs((assessment.p_corpus + assessment.p_llm) - 1.0) > 1e-9:
                self.fail(
                    f"probabilities did not sum to 1.0: "
                    f"{assessment.p_corpus} + {assessment.p_llm}"
                )
        elapsed = time.perf_counter() - t0

        self.assertEqual(count, 100_000)
        self.assertLess(elapsed, 10.0)

    def test_from_dict_strict_validation(self) -> None:
        examples = _make_separable_examples(num_docs_per_class=4, sentences_per_doc=1)
        clf = CorpusVsLLMClassifier("logreg", seed=0, epochs=30).fit(examples)
        valid = clf.to_dict()

        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier.from_dict("not-a-dict")  # type: ignore[arg-type]

        # Missing key
        bad = dict(valid)
        bad.pop("dimension")
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier.from_dict(bad)

        # Extra key
        bad = dict(valid)
        bad["extra"] = 1
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier.from_dict(bad)

        # Wrong level
        bad = dict(valid)
        bad["level"] = "block"
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier.from_dict(bad)

        # Wrong classes
        bad = dict(valid)
        bad["classes"] = ["llm", "corpus"]
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier.from_dict(bad)

        # Corrupted weights (NaN / wrong shape / bool)
        bad = json.loads(json.dumps(valid))
        bad["model"]["params"]["w"][0][0] = math.nan
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier.from_dict(bad)

        bad = json.loads(json.dumps(valid))
        bad["model"]["params"]["w"][0] = [0.1, 0.2]
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier.from_dict(bad)

        bad = json.loads(json.dumps(valid))
        bad["model"]["params"]["b"][0] = True
        with self.assertRaises(ValueError):
            CorpusVsLLMClassifier.from_dict(bad)


class TestEmitClassifierSignal(unittest.TestCase):
    def _assessment(self, *, sufficient_support: bool = True) -> RegisterClassifierAssessment:
        doc_support = 8 if sufficient_support else 2
        return RegisterClassifierAssessment(
            node_id="sent-42",
            level=LEVEL,
            p_corpus=0.2,
            p_llm=0.8,
            predicted_source=LLM_LABEL,
            confidence=0.8 if sufficient_support else 0.32,
            document_support=doc_support,
            sufficient_support=sufficient_support,
        )

    def test_i6_default_flags_suppressed(self) -> None:
        assessment = self._assessment(sufficient_support=True)
        self.assertIsNone(
            emit_classifier_signal(assessment, computed_at="2026-12-15T00:00:00Z")
        )
        # Missing register_fit flag also returns None
        self.assertIsNone(
            emit_classifier_signal(
                assessment,
                computed_at="2026-12-15T00:00:00Z",
                flags={},
            )
        )

    def test_enabled_flag_emits_signal_and_support_gating(self) -> None:
        flags = dict(default_flags())
        flags["register_fit"] = SignalFlag("register_fit", ("G-06",), enabled=True)

        sufficient = self._assessment(sufficient_support=True)
        sig = emit_classifier_signal(
            sufficient,
            computed_at="2026-12-15T00:00:00Z",
            flags=flags,
        )
        self.assertIsInstance(sig, Signal)
        assert sig is not None
        self.assertEqual(sig.node_id, "sent-42")
        self.assertEqual(sig.level, "sentence")
        self.assertEqual(sig.kind, "register_fit")
        self.assertEqual(sig.confidence, 0.8)
        self.assertEqual(sig.method_ref, METHOD_REF)
        self.assertEqual(sig.layer, "provisional")
        self.assertEqual(sig.computed_at, "2026-12-15T00:00:00Z")
        self.assertEqual(
            sig.value,
            {
                "arm": "corpus_vs_llm",
                "p_corpus": 0.2,
                "p_llm": 0.8,
                "predicted_source": "llm",
                "document_support": 8,
                "sufficient_support": True,
            },
        )

        # Low support suppressed by default
        low_support = self._assessment(sufficient_support=False)
        self.assertIsNone(
            emit_classifier_signal(
                low_support,
                computed_at="2026-12-15T00:00:00Z",
                flags=flags,
            )
        )

        # Emitted when require_sufficient_support=False
        sig_low = emit_classifier_signal(
            low_support,
            computed_at="2026-12-15T00:00:00Z",
            flags=flags,
            layer="confirmed",
            require_sufficient_support=False,
        )
        self.assertIsNotNone(sig_low)
        assert sig_low is not None
        self.assertEqual(sig_low.layer, "confirmed")
        self.assertFalse(sig_low.value["sufficient_support"])

    def test_emit_validation_refusals(self) -> None:
        assessment = self._assessment(sufficient_support=True)
        with self.assertRaises(TypeError):
            emit_classifier_signal("not-an-assessment", computed_at="2026-12-15T00:00:00Z")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            emit_classifier_signal(assessment, computed_at="")
        with self.assertRaises(ValueError):
            emit_classifier_signal(
                assessment, computed_at="2026-12-15T00:00:00Z", layer="unknown"
            )
        with self.assertRaises(ValueError):
            emit_classifier_signal(
                assessment, computed_at="2026-12-15T00:00:00Z", method_ref=""
            )
        with self.assertRaises(ValueError):
            emit_classifier_signal(
                assessment,
                computed_at="2026-12-15T00:00:00Z",
                require_sufficient_support=1,  # type: ignore[arg-type]
            )


if __name__ == "__main__":
    unittest.main()
