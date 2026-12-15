"""Section move-sequence planner for Stage 2 automatic drafting (todo-07 AD-01).

Architecture §5.11: plans an ordered sequence of moves per section type for a
chosen genre from corpus transition statistics (SQ-01 ``TransitionStats``) and
expected-move presence rates (SQ-02 ``ExpectedMoves``), respecting corpus
support (SQ-04 ``min_support``, default 5) and emitting
``service.source_selection.MoveRequest``-compatible steps with full corpus
evidence (I2, I8). Never invents unsupported sequences.

Pure stdlib, deterministic, local only (I9). Memory is O(moves per section
type). Unwired in live Stage 2 drafting by design until AD-03 (per-move
generation) and gates G-02 / G-05 pass (I5, I6).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from analysis.expected_moves import EXPECTED, OPTIONAL, ExpectedMoves, MovePresence
from analysis.transitions import START, TransitionStats
from service.source_selection import MoveRequest


@dataclass(frozen=True)
class PlannedMove:
    move: str
    role: str
    presence_rate: float
    documents_with: int
    transition_probability: float
    transition_support: int


@dataclass(frozen=True)
class SectionPlan:
    genre: str
    section_type: str
    moves: tuple[PlannedMove, ...]
    section_count: int
    min_support: int
    insufficient_support: bool
    omitted_moves: tuple[str, ...]

    def to_move_requests(
        self,
        query_for_move: Callable[[str], str] | None = None,
    ) -> tuple[MoveRequest, ...]:
        if query_for_move is not None and not callable(query_for_move):
            raise TypeError(
                f"query_for_move must be callable or None, got {type(query_for_move).__name__}"
            )
        requests: list[MoveRequest] = []
        for planned in self.moves:
            if query_for_move is None:
                query = f"{self.section_type}: {planned.move}"
            else:
                query = query_for_move(planned.move)
                if not isinstance(query, str) or not query.strip():
                    raise ValueError(
                        f"query_for_move({planned.move!r}) must return a non-empty str"
                    )
            requests.append(MoveRequest(move=planned.move, query=query))
        return tuple(requests)


def _validate_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < 1:
        raise ValueError(f"require {name} >= 1")
    return value


def _validate_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty str")
    return value


def plan_section(
    genre: str,
    section_type: str,
    transitions: TransitionStats,
    expected: ExpectedMoves,
    *,
    include_optional: bool = False,
    min_support: int = 5,
    max_moves: int | None = None,
) -> SectionPlan:
    _validate_non_empty_str("genre", genre)
    _validate_non_empty_str("section_type", section_type)
    if not isinstance(transitions, TransitionStats):
        raise TypeError(
            f"expected TransitionStats, got {type(transitions).__name__}"
        )
    if not isinstance(expected, ExpectedMoves):
        raise TypeError(
            f"expected ExpectedMoves, got {type(expected).__name__}"
        )
    if not isinstance(include_optional, bool):
        raise TypeError(
            f"include_optional must be a bool, got {type(include_optional).__name__}"
        )
    _validate_positive_int("min_support", min_support)
    if max_moves is not None:
        _validate_positive_int("max_moves", max_moves)

    section_count = expected.section_count(section_type)
    allowed_roles = (EXPECTED, OPTIONAL) if include_optional else (EXPECTED,)

    remaining: dict[str, MovePresence] = {}
    omitted: list[str] = []
    for presence in expected.moves(section_type):
        if presence.role not in allowed_roles:
            continue
        if presence.documents_with >= min_support:
            remaining[presence.move] = presence
        else:
            omitted.append(presence.move)

    omitted_moves = tuple(sorted(omitted))
    if section_count < min_support or not remaining:
        return SectionPlan(
            genre=genre,
            section_type=section_type,
            moves=(),
            section_count=section_count,
            min_support=min_support,
            insufficient_support=True,
            omitted_moves=omitted_moves,
        )

    planned: list[PlannedMove] = []
    prev = START
    while remaining and (max_moves is None or len(planned) < max_moves):
        chosen = min(
            remaining,
            key=lambda m: (
                -transitions.probability(section_type, prev, m),
                -transitions.support(section_type, prev, m),
                -remaining[m].rate,
                m,
            ),
        )
        pres = remaining.pop(chosen)
        planned.append(
            PlannedMove(
                move=chosen,
                role=pres.role,
                presence_rate=pres.rate,
                documents_with=pres.documents_with,
                transition_probability=transitions.probability(section_type, prev, chosen),
                transition_support=transitions.support(section_type, prev, chosen),
            )
        )
        prev = chosen

    return SectionPlan(
        genre=genre,
        section_type=section_type,
        moves=tuple(planned),
        section_count=section_count,
        min_support=min_support,
        insufficient_support=False,
        omitted_moves=omitted_moves,
    )


def plan_report(
    genre: str,
    section_types: Sequence[str],
    transitions: TransitionStats,
    expected: ExpectedMoves,
    *,
    include_optional: bool = False,
    min_support: int = 5,
    max_moves: int | None = None,
) -> tuple[SectionPlan, ...]:
    if isinstance(section_types, (str, bytes)) or not isinstance(section_types, Sequence):
        raise TypeError(
            f"section_types must be a sequence of str, got {type(section_types).__name__}"
        )
    if not section_types:
        raise ValueError("section_types must be non-empty")
    return tuple(
        plan_section(
            genre,
            section_type,
            transitions,
            expected,
            include_optional=include_optional,
            min_support=min_support,
            max_moves=max_moves,
        )
        for section_type in section_types
    )
