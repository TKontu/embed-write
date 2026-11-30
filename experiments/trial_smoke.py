"""R286 live smoke for D-019 trial providers; one fixed synthetic prompt via cloud_model.

Prints only provider, model id, HTTP outcome, finish_reason, usage counts, think presence and
reply length (plus at most 200 chars of the synthetic reply). Never prints credentials.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.request
from unittest import mock

from experiments import trial_provider

PROMPT = ('Label the following synthetic sentence with exactly one word from: finding, method, '
          'other. Reply with only the label.\nSentence: "The test sample showed no measurable change."')
_HTTP = re.compile(r'HTTP (\d+)')


class _Capture:
    """Wraps an opener so the raw reply can be inspected without changing cloud_model."""

    def __init__(self):
        self.raw = None

    def wrap_build_opener(self, real):
        def build(*handlers):
            opener = real(*handlers)
            open_ = opener.open

            def open_capture(req, timeout=None):
                with open_(req, timeout=timeout) as resp:
                    self.status = getattr(resp, 'status', None)
                    self.raw = resp.read()
                return io.BytesIO(self.raw)
            opener.open = open_capture
            return opener
        return build


def summarize(raw):
    out = {}
    try:
        data = json.loads(raw)
        choice = data['choices'][0]
        msg = choice.get('message') or {}
    except Exception:
        return {'parse': 'unparseable reply'}
    out['finish_reason'] = choice.get('finish_reason')
    usage = data.get('usage') or {}
    out['usage'] = {k: v for k, v in usage.items() if isinstance(v, int)}
    details = usage.get('completion_tokens_details') or {}
    if isinstance(details.get('reasoning_tokens'), int):
        out['usage']['reasoning_tokens'] = details['reasoning_tokens']
    content = msg.get('content') if isinstance(msg.get('content'), str) else ''
    out['reasoning_field'] = any(msg.get(k) for k in ('reasoning_content', 'reasoning_details', 'reasoning'))
    out['think_text'] = '<think>' in content.lower() or '</think>' in content.lower()
    return out


def run(provider, opener_factory=urllib.request.build_opener):
    cap = _Capture()
    lines = {'provider': provider}
    with mock.patch.object(trial_provider.urllib.request, 'build_opener',
                           cap.wrap_build_opener(opener_factory)):
        try:
            model = trial_provider.cloud_model(provider, timeout=60.0)
            lines['model'] = model.model_id
            reply = model(PROMPT)
            lines['outcome'] = 'ok'
        except trial_provider.TrialProviderError as exc:
            reply = None
            lines['outcome'] = 'error: ' + str(exc)
    m = _HTTP.search(lines['outcome'])
    lines['http'] = int(m.group(1)) if m else (getattr(cap, 'status', None) or 200 if cap.raw else None)
    if cap.raw is not None:
        lines.update(summarize(cap.raw))
    if reply is not None:
        lines['reply_len'] = len(reply)
        lines['reply_head'] = reply[:200]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', choices=tuple(trial_provider.PROVIDERS), required=True)
    args = parser.parse_args(argv)
    result = run(args.provider)
    for k, v in result.items():
        print(f'{k}: {v}')
    return 0 if result['outcome'] == 'ok' else 1


if __name__ == '__main__':
    sys.exit(main())
