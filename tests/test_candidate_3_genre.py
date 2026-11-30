"""R284/A4: the editable MV-01 draft uses the existing genre schema."""

from pathlib import Path
import unittest

from experiments.prelabel import valid_labels
from service.genre import load_genre
from service.genre_scaffold import placeholders


PATH = Path(__file__).resolve().parents[1] / 'examples' / 'candidate-3' / 'genre.json'


class Candidate3GenreTest(unittest.TestCase):
    def test_loads_eight_draft_classes_for_expert_editing(self):
        self.assertTrue(PATH.is_file(), 'candidate-3 scaffold must be provided')
        obj = load_genre(PATH)
        self.assertEqual(obj['genre'], 'candidate-3')
        self.assertEqual(valid_labels(obj), [
            'context', 'question', 'method', 'observation', 'interpretation',
            'claim', 'limitation', 'other',
        ])
        # The schema reserves other outside moves; its definition is a comment.
        drafts = obj['moves'] + [obj['legend']['_other']]
        for move in drafts:
            with self.subTest(move=move['id']):
                self.assertTrue(move['definition'].strip())
                self.assertEqual(move['_status'], 'draft: expert to confirm')
        self.assertEqual(obj['legend']['_other']['id'], 'other')
        self.assertNotIn('section_types', obj)
        # Required examples remain placeholders, not invented expert evidence.
        self.assertEqual(len(placeholders(obj)), 21)


if __name__ == '__main__':
    unittest.main()
