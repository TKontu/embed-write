"""GE-03 proposal flow: several candidates per request, near-duplicates removed.

``propose`` is the offline library-level flow behind one proposal request. It
renders the GE-01/GE-02 prompt with its ordered exemplar ids, asks the local
client for ``n`` candidates with varied sampling, records every raw candidate
so each is reproducible, drops near-duplicates through caller-supplied vectors,
and builds one verification panel per kept candidate. It only returns data:
no candidate is applied to a document, no edit is logged and nothing is
finalized (invariant I5).

Unwired by design until UX-01/VF-08 consume ``propose``; no editor or UI is
involved here.

Memory holds one prompt, ``n`` candidates, ``n`` vectors and the kept panels;
``n`` is bounded only by ``vary_sampling``'s validity check. There is no
request-size cap beyond that, and large-request performance is untested.
Vectors must share one level and dimension with ``cutoff`` from the caller; no
model, network policy or corpus access lives in this module (invariant I9).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import json
from typing import Any

from generation.candidates import remove_near_duplicates, vary_sampling
from generation.context import GenerationContext
from generation.exemplars import Exemplar, render_prompt, select_exemplars
from generation.run_record import GenerationRunRecord, SamplingParams
from service.vectors import LevelVector
from service.verify_panel import AxisEntry, VerificationPanel, build_panel

PROMPT_FORMAT_LEGACY_JSON = "legacy_json"
PROMPT_FORMAT_STRUCTURED_TEXT = "structured_text"
VALID_PROMPT_FORMATS: frozenset[str] = frozenset(
    {PROMPT_FORMAT_LEGACY_JSON, PROMPT_FORMAT_STRUCTURED_TEXT}
)


@dataclass(frozen=True)
class Proposal:
    """One request's record, kept candidates, aligned panels and drop count."""

    record: GenerationRunRecord
    candidates: tuple[str, ...]
    panels: tuple[VerificationPanel, ...]
    dropped_count: int


def _validate_axis_builders(
    axis_builders: Mapping[str, Callable[[str, str], AxisEntry]] | None,
) -> dict[str, Callable[[str, str], AxisEntry]] | None:
    if axis_builders is None:
        return None
    if not isinstance(axis_builders, Mapping):
        raise TypeError(
            f"axis_builders must be a Mapping or None, got {type(axis_builders).__name__}"
        )
    validated: dict[str, Callable[[str, str], AxisEntry]] = {}
    for key, builder in axis_builders.items():
        if not isinstance(key, str):
            raise TypeError(
                f"axis_builders keys must be str, got {type(key).__name__}"
            )
        if not callable(builder):
            raise TypeError(
                f"axis_builders[{key!r}] must be callable, got {type(builder).__name__}"
            )
        validated[key] = builder
    return validated


def _format_signals_context_block(signals_context: Mapping[str, Any]) -> str:
    payload = json.dumps(
        dict(signals_context),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return (
        "\n\nConditioning note: Rewrite only the selected passage; exemplars illustrate "
        "rhetorical move and style only (never copy their topic, facts, or citations). "
        "Keep all numbers, units, and citation keys from the original passage verbatim.\n"
        "Evidence context (read-only observations; writer decides):\n"
        f"{payload}"
    )


def _validate_prompt_format(prompt_format: Any) -> str:
    if not isinstance(prompt_format, str) or prompt_format not in VALID_PROMPT_FORMATS:
        raise ValueError(
            f"prompt_format must be one of {sorted(VALID_PROMPT_FORMATS)}, got {prompt_format!r}"
        )
    return prompt_format


def _render_structured_text_prompt(
    context: GenerationContext,
    selected: tuple[Exemplar, ...],
    signals_context: Mapping[str, Any] | None = None,
) -> str:
    parts: list[str] = [
        (
            "Rewrite ONLY the <target_passage> below for clarity while preserving its "
            f"exact rhetorical move ({context.passage.move}), meaning, and every number, "
            "unit, and citation key verbatim. Return ONLY the rewritten passage with no "
            "preamble, quotes, or commentary."
        )
    ]

    if selected:
        ex_lines = [
            "<style_exemplars>",
            (
                "Style and rhetorical-move examples from OTHER papers "
                "(DO NOT rewrite these and NEVER copy their topic, facts, numbers, or citations):"
            ),
        ]
        for ex in selected:
            ex_lines.append(f"- [{ex.move}] {ex.text}")
        ex_lines.append("</style_exemplars>")
        parts.append("\n".join(ex_lines))

    if context.section_title or context.before or context.after:
        ctx_lines = [
            "<surrounding_context>",
            "READ-ONLY surrounding context (DO NOT rewrite or merge these sentences into your output):",
        ]
        if context.section_title:
            ctx_lines.append(f"Section: {context.section_title}")
        for p in context.before:
            ctx_lines.append(f"Before: {p.text}")
        for p in context.after:
            ctx_lines.append(f"After: {p.text}")
        ctx_lines.append("</surrounding_context>")
        parts.append("\n".join(ctx_lines))

    if signals_context is not None:
        payload = json.dumps(
            dict(signals_context),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        parts.append(
            "\n".join(
                [
                    "<evidence_context>",
                    "Read-only observations (writer decides):",
                    payload,
                    "</evidence_context>",
                ]
            )
        )

    parts.append(
        "\n".join(
            [
                "<target_passage>",
                context.passage.text,
                "</target_passage>",
                "",
                "Rewritten passage:",
            ]
        )
    )
    return "\n\n".join(parts)


def propose(
    context: GenerationContext,
    exemplars: Iterable[Exemplar],
    *,
    client,
    base_sampling: SamplingParams,
    n: int,
    embed: Callable[[list[str]], list[LevelVector]],
    cutoff: float,
    current_document_id: str,
    section_type: str,
    exemplar_limit: int,
    axis_builders: Mapping[str, Callable[[str, str], AxisEntry]] | None = None,
    signals_context: Mapping[str, Any] | None = None,
    on_token: Callable[[int, str], None] | None = None,
    prompt_format: str = PROMPT_FORMAT_LEGACY_JSON,
) -> Proposal:
    """Generate, record, deduplicate and panel one batch of candidate rewrites.

    Calls ``client.complete`` (or ``client.stream_complete`` when ``on_token`` is
    provided and supported) once per varied sampling setting, in order, with the
    same rendered prompt; no retries. The record keeps all raw candidates and the
    exact rendered prompt (including any optional ``signals_context`` block for
    I7 reproducibility), while ``candidates`` and ``panels`` hold only those kept
    by ``remove_near_duplicates``, in input order. ``embed`` is called once with
    all raw candidates. Errors from the client, sampling, embedder or panel
    propagate and no partial ``Proposal`` is returned.
    """
    validated_builders = _validate_axis_builders(axis_builders)
    validated_format = _validate_prompt_format(prompt_format)
    if signals_context is not None and not isinstance(signals_context, Mapping):
        raise TypeError(
            f"signals_context must be a Mapping or None, got {type(signals_context).__name__}"
        )
    if on_token is not None and not callable(on_token):
        raise TypeError(
            f"on_token must be callable or None, got {type(on_token).__name__}"
        )

    if validated_format == PROMPT_FORMAT_STRUCTURED_TEXT:
        selected = select_exemplars(
            exemplars,
            current_document_id=current_document_id,
            section_type=section_type,
            move=context.passage.move,
            limit=exemplar_limit,
        )
        exemplar_ids = tuple(ex.id for ex in selected)
        prompt = _render_structured_text_prompt(
            context,
            selected,
            signals_context=signals_context,
        )
    else:
        prompt, exemplar_ids = render_prompt(
            context, exemplars, current_document_id=current_document_id,
            section_type=section_type, limit=exemplar_limit)
        if signals_context is not None:
            prompt = prompt + _format_signals_context_block(signals_context)
    sampling = vary_sampling(base_sampling, n)

    use_stream = on_token is not None and callable(getattr(client, "stream_complete", None))
    raw: list[str] = []
    for idx, params in enumerate(sampling):
        if use_stream:
            raw.append(
                client.stream_complete(
                    prompt,
                    params,
                    on_token=lambda tok, _idx=idx: on_token(_idx, tok),
                )
            )
        else:
            raw.append(client.complete(prompt, params))

    record = GenerationRunRecord.build(prompt, exemplar_ids, client.model,
                                       sampling, raw)
    vectors = embed(raw)
    if len(vectors) != len(raw):
        raise ValueError('embed must return one vector per candidate')
    kept = remove_near_duplicates(raw, vectors, cutoff)
    if validated_builders:
        panels = tuple(
            build_panel(
                context.passage.text,
                candidate,
                axis_entries={
                    axis: builder(context.passage.text, candidate)
                    for axis, builder in validated_builders.items()
                },
            )
            for candidate in kept
        )
    else:
        panels = tuple(build_panel(context.passage.text, candidate) for candidate in kept)
    return Proposal(record, tuple(kept), panels, len(raw) - len(kept))
