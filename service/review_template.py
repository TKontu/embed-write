"""Fill the shared review page templates (vendored verbatim in ``review_templates/``).

Source: ``/work/reviewserver/templates/<name>/index.html`` (doc-review/1, label-review/1). The template part is never
edited per page; a builder only replaces the JSON data block and adds ``ew_answers.js``, which keeps embed-write's
``/api/answer/<page>`` answer shape. Callers: ``review_flag_comments.render_page`` (doc-review).
"""
from __future__ import annotations

import json
from pathlib import Path

TEMPLATES = Path(__file__).with_name('review_templates')
# sha256 of the vendored copies as taken from the reviewserver templates; a refresh updates both.
VENDORED = {'doc-review': '20b655578a2f982b5f619b747e8bb8b89d8ff5b10bb9143fc3ec5684e0abe85f'}
DATA_ID = {'doc-review': 'review-data'}


def _blob(data) -> str:
    return json.dumps(data, ensure_ascii=False).replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')


def fill(name: str, data: dict) -> str:
    """The template ``name`` with its data block replaced by ``data`` and the answer adapter after it."""
    tag = f'<script type="application/json" id="{DATA_ID[name]}">'  # KeyError: not a vendored template
    html = (TEMPLATES / f'{name}.html').read_text(encoding='utf-8')
    start = html.index(tag) + len(tag)
    end = html.index('</script>', start) + len('</script>')
    adapter = (TEMPLATES / 'ew_answers.js').read_text(encoding='utf-8')
    return html[:start] + '\n' + _blob(data) + '\n</script>\n<script>\n' + adapter + '</script>' + html[end:]


def data_of(html: str, name: str = 'doc-review') -> dict:
    """The data block of a filled page (tests and checks)."""
    tag = f'<script type="application/json" id="{DATA_ID[name]}">'
    start = html.index(tag) + len(tag)
    return json.loads(html[start:html.index('</script>', start)])
