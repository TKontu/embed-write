"""Local edit log (EL-01 schema, EL-02 capture, EL-03 SQLite store,
EL-04/05 pairs and negatives, EL-06 correction-gap report).

Unwired in the live editor UI by design until the app shell wires UX-02/UX-03
and gates G-02/G-05 pass.
Stdlib only; the store opens a local file and never a network connection (I9).
"""

from editlog.capture import (CaptureResult, EditLogCapture, PROVENANCES,
                             PROVENANCE_EDITED, PROVENANCE_HUMAN,
                             PROVENANCE_MACHINE, TrackedBlock,
                             UnloggedProvenanceChangeError, panel_to_values)
from editlog.gaps import (FeatureCount, GapReport, MoveCount,
                          SectionMoveCount, gap_report)
from editlog.pairs import (NegativeRecord, TrainingPair, iter_negatives,
                           iter_training_pairs)
from editlog.schema import ACTIONS, EditLogEntry, validate_entry
from editlog.store import EditLogStore

__all__ = ['ACTIONS', 'CaptureResult', 'EditLogCapture', 'EditLogEntry',
           'EditLogStore', 'FeatureCount', 'GapReport', 'MoveCount',
           'NegativeRecord', 'PROVENANCES', 'PROVENANCE_EDITED',
           'PROVENANCE_HUMAN', 'PROVENANCE_MACHINE', 'SectionMoveCount',
           'TrackedBlock', 'TrainingPair', 'UnloggedProvenanceChangeError',
           'gap_report', 'iter_negatives', 'iter_training_pairs',
           'panel_to_values', 'validate_entry']
