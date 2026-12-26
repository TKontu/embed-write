"""Stage 2 per-move draft generation orchestrator (todo-07 AD-03).

Architecture §5.11: connects the move-sequence planner (AD-01 ``SectionPlan``),
source selection (AD-02 ``select_sources``), same-level exemplar retrieval
(EX-01/EX-02 ``ExemplarIndex``), bounded local LLM client (GE-04 ``LLMClient``),
reproducible run records (GE-06 ``GenerationRunRecord``), sentence-level
grounding checks (AD-04 ``check_grounding``), quantity checks (AD-05
``check_quantities``), and Markdown draft assembly (AD-06 ``assemble_draft``).

Pure stdlib plus internal modules, deterministic, local only by default (I9).
Assembled drafts always carry ``draft`` status and ``machine`` provenance (I5);
promotion belongs solely to ``service.draft_status.mark_reviewed``. No combined
quality metric is computed (I8). Cross-level exemplar queries are refused via
``ExemplarIndex`` (I2).

Unwired in live UI/editor by design until AD-08 (review flow) and gates
G-02 / G-05 pass (I6). Memory is O(sections * moves + selected sources).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import re

from analysis.exemplar_index import ExemplarIndex
from generation.exemplars import Exemplar
from generation.llm_client import LLMClient
from generation.run_record import GenerationRunRecord, SamplingParams
from service.draft_assembly import AssembledDraft, assemble_draft
from service.draft_planner import SectionPlan
from service.grounding_check import GroundingReport, check_grounding, sentences_from_text
from service.source_items import SourceItem
from service.source_selection import SelectionReport, lexical_score, select_sources

__all__ = [
    "GeneratedDraft",
    "GeneratedMove",
    "GeneratedSection",
    "generate_draft",
    "generate_section",
    "render_move_prompt",
]

_HEADING_LINE = re.compile(r"^#", re.MULTILINE)


@dataclass(frozen=True)
class GeneratedMove:
    section_type: str
    move: str
    text: str
    source_ids: tuple[str, ...]
    exemplar_ids: tuple[str, ...]
    run_record: GenerationRunRecord
    grounding: GroundingReport


@dataclass(frozen=True)
class GeneratedSection:
    heading: str
    section_type: str
    moves: tuple[GeneratedMove, ...]
    selection_report: SelectionReport
    insufficient_support: bool


@dataclass(frozen=True)
class GeneratedDraft:
    genre: str
    sections: tuple[GeneratedSection, ...]
    assembled: AssembledDraft
    run_records: tuple[GenerationRunRecord, ...]
    grounding_reports: tuple[GroundingReport, ...]
    total_flagged_sentences: int


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty str")
    return value


def _require_single_line_str(name: str, value: object) -> str:
    text = _require_non_empty_str(name, value)
    if "\n" in text or "\r" in text:
        raise ValueError(f"{name} must be a single-line str: {text!r}")
    return text.strip()


def _require_sequence(name: str, value: object) -> Sequence[object]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence, got {type(value).__name__}")
    return value


def _require_int(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool)")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool)")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return num


def _validate_source_items(items: object, *, require_unique_ids: bool) -> tuple[SourceItem, ...]:
    seq = _require_sequence("items", items)
    result: list[SourceItem] = []
    seen: set[str] = set()
    for item in seq:
        if not isinstance(item, SourceItem):
            raise TypeError(f"item must be SourceItem, got {type(item).__name__}")
        if require_unique_ids:
            if item.id in seen:
                raise ValueError(f"duplicate source item id: {item.id!r}")
            seen.add(item.id)
        result.append(item)
    return tuple(result)


def render_move_prompt(
    *,
    genre: str,
    section_type: str,
    move: str,
    source_items: Sequence[SourceItem],
    exemplars: Sequence[Exemplar],
    previous_moves: Sequence[tuple[str, str]] = (),
) -> str:
    """Format a deterministic plain-text prompt for generating one move."""
    genre_val = _require_non_empty_str("genre", genre)
    section_val = _require_non_empty_str("section_type", section_type)
    move_val = _require_non_empty_str("move", move)

    validated_items = _validate_source_items(source_items, require_unique_ids=False)

    exemplar_seq = _require_sequence("exemplars", exemplars)
    validated_exemplars: list[Exemplar] = []
    for ex in exemplar_seq:
        if not isinstance(ex, Exemplar):
            raise TypeError(f"exemplar must be Exemplar, got {type(ex).__name__}")
        validated_exemplars.append(ex)

    prev_seq = _require_sequence("previous_moves", previous_moves)
    validated_prev: list[tuple[str, str]] = []
    for entry in prev_seq:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError("each previous_moves entry must be a (move, text) 2-tuple")
        prev_move, prev_text = entry
        validated_prev.append(
            (
                _require_non_empty_str("previous move name", prev_move),
                _require_non_empty_str("previous move text", prev_text),
            )
        )

    lines: list[str] = [
        f"Genre: {genre_val}",
        f"Section type: {section_val}",
        f"Target move: {move_val}",
        "",
        "Source items:",
    ]
    if validated_items:
        for item in validated_items:
            units_str = ", ".join(item.units) if item.units else "none"
            lines.append(
                f"- [{item.id}] ({item.type}; source={item.provenance.source}; "
                f"units={units_str}): {item.content}"
            )
    else:
        lines.append("(none)")

    lines.extend(["", "Exemplars:"])
    if validated_exemplars:
        for ex in validated_exemplars:
            lines.append(f"- [{ex.id}] ({ex.move}): {ex.text}")
    else:
        lines.append("(none)")

    lines.extend(["", "Previous moves:"])
    if validated_prev:
        for prev_move, prev_text in validated_prev:
            lines.append(f"- {prev_move}: {prev_text}")
    else:
        lines.append("(none)")

    return "\n".join(lines)


def generate_section(
    plan: SectionPlan,
    *,
    heading: str,
    items: Sequence[SourceItem],
    client: LLMClient,
    sampling: SamplingParams,
    score: Callable[[str, SourceItem], float] = lexical_score,
    k_sources: int = 5,
    min_source_score: float = 0.0,
    coverage_penalty: float = 0.0,
    exemplar_index: ExemplarIndex | None = None,
    query_vector_for_move: Callable[[str], Sequence[float]] | None = None,
    query_level: str = "sentence",
    current_document_id: str | None = None,
    exemplar_limit: int = 3,
    max_exemplars_per_document: int | None = 1,
    query_for_move: Callable[[str], str] | None = None,
    is_claim: Callable[[str], bool] | None = None,
) -> GeneratedSection:
    """Generate one planned section move by move with source and grounding checks."""
    if not isinstance(plan, SectionPlan):
        raise TypeError(f"plan must be SectionPlan, got {type(plan).__name__}")
    clean_heading = _require_single_line_str("heading", heading)
    validated_items = _validate_source_items(items, require_unique_ids=True)
    if not isinstance(client, LLMClient):
        raise TypeError(f"client must be LLMClient, got {type(client).__name__}")
    if not isinstance(sampling, SamplingParams):
        raise TypeError(f"sampling must be SamplingParams, got {type(sampling).__name__}")
    if not callable(score):
        raise TypeError(f"score must be callable, got {type(score).__name__}")
    _require_int("k_sources", k_sources, minimum=1)
    _require_finite_number("min_source_score", min_source_score)
    cov_penalty = _require_finite_number("coverage_penalty", coverage_penalty)
    if cov_penalty < 0.0:
        raise ValueError(f"coverage_penalty must be >= 0.0, got {coverage_penalty!r}")
    _require_int("exemplar_limit", exemplar_limit, minimum=0)
    if max_exemplars_per_document is not None:
        _require_int("max_exemplars_per_document", max_exemplars_per_document, minimum=1)
    if query_for_move is not None and not callable(query_for_move):
        raise TypeError(
            f"query_for_move must be callable or None, got {type(query_for_move).__name__}"
        )
    if is_claim is not None and not callable(is_claim):
        raise TypeError(f"is_claim must be callable or None, got {type(is_claim).__name__}")

    if exemplar_index is not None:
        if not isinstance(exemplar_index, ExemplarIndex):
            raise TypeError(
                f"exemplar_index must be ExemplarIndex or None, got {type(exemplar_index).__name__}"
            )
        if query_vector_for_move is None:
            raise ValueError("query_vector_for_move is required when exemplar_index is provided")
        if not callable(query_vector_for_move):
            raise TypeError(
                "query_vector_for_move must be callable when exemplar_index is provided"
            )
        _require_non_empty_str("current_document_id", current_document_id)
        _require_non_empty_str("query_level", query_level)

    if plan.insufficient_support or not plan.moves:
        report = select_sources(
            (),
            validated_items,
            score,
            k=k_sources,
            min_score=min_source_score,
            coverage_penalty=cov_penalty,
        )
        return GeneratedSection(
            heading=clean_heading,
            section_type=plan.section_type,
            moves=(),
            selection_report=report,
            insufficient_support=True,
        )

    selection_report = select_sources(
        plan.to_move_requests(query_for_move),
        validated_items,
        score,
        k=k_sources,
        min_score=min_source_score,
        coverage_penalty=cov_penalty,
    )
    items_by_id = {item.id: item for item in validated_items}
    selection_by_move = {ms.move: ms for ms in selection_report.moves}

    generated_moves: list[GeneratedMove] = []
    previous_moves: list[tuple[str, str]] = []

    for planned in plan.moves:
        move_sel = selection_by_move[planned.move]
        selected_source_ids = tuple(sel.item_id for sel in move_sel.selected)
        selected_items = tuple(items_by_id[item_id] for item_id in selected_source_ids)

        if exemplar_index is not None:
            assert query_vector_for_move is not None
            assert current_document_id is not None
            retrieved = exemplar_index.retrieve(
                genre=plan.genre,
                section_type=plan.section_type,
                move=planned.move,
                query_vector=query_vector_for_move(planned.move),
                query_level=query_level,
                current_document_id=current_document_id,
                limit=exemplar_limit,
                max_per_document=max_exemplars_per_document,
            )
            exemplars = tuple(r.to_exemplar() for r in retrieved)
        else:
            exemplars = ()

        prompt = render_move_prompt(
            genre=plan.genre,
            section_type=plan.section_type,
            move=planned.move,
            source_items=selected_items,
            exemplars=exemplars,
            previous_moves=tuple(previous_moves),
        )
        text = client.complete(prompt, sampling).strip()
        if not text:
            raise ValueError(
                f"empty generated text in section {plan.section_type!r}, move {planned.move!r}"
            )
        if _HEADING_LINE.search(text):
            raise ValueError(
                f"generated text contains a Markdown heading line: "
                f"{plan.section_type!r}/{planned.move!r}"
            )

        exemplar_ids = tuple(ex.id for ex in exemplars)
        run_record = GenerationRunRecord.build(
            prompt=prompt,
            exemplar_ids=exemplar_ids,
            model=client.model,
            sampling=(sampling,),
            candidates=(text,),
        )
        grounding = check_grounding(
            sentences_from_text(text, selected_source_ids),
            selected_items,
            is_claim=is_claim,
        )

        previous_moves.append((planned.move, text))
        generated_moves.append(
            GeneratedMove(
                section_type=plan.section_type,
                move=planned.move,
                text=text,
                source_ids=selected_source_ids,
                exemplar_ids=exemplar_ids,
                run_record=run_record,
                grounding=grounding,
            )
        )

    return GeneratedSection(
        heading=clean_heading,
        section_type=plan.section_type,
        moves=tuple(generated_moves),
        selection_report=selection_report,
        insufficient_support=False,
    )


def generate_draft(
    plans: Sequence[SectionPlan],
    *,
    headings: Sequence[str] | None = None,
    items: Sequence[SourceItem],
    client: LLMClient,
    sampling: SamplingParams,
    score: Callable[[str, SourceItem], float] = lexical_score,
    k_sources: int = 5,
    min_source_score: float = 0.0,
    coverage_penalty: float = 0.0,
    exemplar_index: ExemplarIndex | None = None,
    query_vector_for_move: Callable[[str], Sequence[float]] | None = None,
    query_level: str = "sentence",
    current_document_id: str | None = None,
    exemplar_limit: int = 3,
    max_exemplars_per_document: int | None = 1,
    query_for_move: Callable[[str], str] | None = None,
    is_claim: Callable[[str], bool] | None = None,
) -> GeneratedDraft:
    """Generate and assemble a multi-section Stage 2 draft."""
    plan_seq = _require_sequence("plans", plans)
    if not plan_seq:
        raise ValueError("plans must be non-empty")
    validated_plans: list[SectionPlan] = []
    for plan in plan_seq:
        if not isinstance(plan, SectionPlan):
            raise TypeError(f"plan must be SectionPlan, got {type(plan).__name__}")
        validated_plans.append(plan)

    genre = _require_non_empty_str("plan.genre", validated_plans[0].genre)
    for plan in validated_plans[1:]:
        if plan.genre != genre:
            raise ValueError(
                f"all section plans must share the same genre: {genre!r} vs {plan.genre!r}"
            )

    if headings is None:
        resolved_headings = tuple(
            _require_single_line_str("heading", plan.section_type)
            for plan in validated_plans
        )
    else:
        heading_seq = _require_sequence("headings", headings)
        if len(heading_seq) != len(validated_plans):
            raise ValueError(
                f"headings length ({len(heading_seq)}) must match plans length "
                f"({len(validated_plans)})"
            )
        resolved_headings = tuple(
            _require_single_line_str("heading", h) for h in heading_seq
        )

    validated_items = _validate_source_items(items, require_unique_ids=True)

    generated_sections = tuple(
        generate_section(
            plan,
            heading=heading,
            items=validated_items,
            client=client,
            sampling=sampling,
            score=score,
            k_sources=k_sources,
            min_source_score=min_source_score,
            coverage_penalty=coverage_penalty,
            exemplar_index=exemplar_index,
            query_vector_for_move=query_vector_for_move,
            query_level=query_level,
            current_document_id=current_document_id,
            exemplar_limit=exemplar_limit,
            max_exemplars_per_document=max_exemplars_per_document,
            query_for_move=query_for_move,
            is_claim=is_claim,
        )
        for plan, heading in zip(validated_plans, resolved_headings, strict=True)
    )

    sections_with_moves = [
        (sec.heading, [(m.move, m.text) for m in sec.moves])
        for sec in generated_sections
        if sec.moves
    ]
    if not sections_with_moves:
        raise ValueError("no sections had sufficient support to assemble a draft")

    assembled = assemble_draft(sections_with_moves, items=validated_items)
    run_records = tuple(m.run_record for sec in generated_sections for m in sec.moves)
    grounding_reports = tuple(m.grounding for sec in generated_sections for m in sec.moves)
    total_flagged_sentences = sum(report.flagged_count for report in grounding_reports)

    return GeneratedDraft(
        genre=genre,
        sections=generated_sections,
        assembled=assembled,
        run_records=run_records,
        grounding_reports=grounding_reports,
        total_flagged_sentences=total_flagged_sentences,
    )
