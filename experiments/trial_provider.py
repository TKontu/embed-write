"""D-019 cloud trials only; callers: prelabel, g02_notes and g02_generate CLIs.

No intake wiring. Explicit --provider is the trial opt-in, not a gate verdict.
Only fixed HTTPS endpoints are reachable; redirects and environment proxies are disabled.
Credentials come from the environment (including an explicit empty value) or this checkout's
ignored .env. No shell evaluation, interpolation, environment mutation or credential logging.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

from service.network_guard import NetworkPolicy, check_url

# provider: (host, base URL, model id, credential environment name)
PROVIDERS = {
    'minimax': ('api.minimax.io', 'https://api.minimax.io/v1', 'MiniMax-M3', 'MINIMAX_API_KEY'),
    'deepseek': ('api.deepseek.com', 'https://api.deepseek.com', 'deepseek-v4-flash', 'DEEPSEEK_API_KEY'),
}
# Reasoning-off request field per provider: DeepSeek disables thinking; MiniMax has no documented
# off switch, so its reasoning is split out of message content (think blocks are stripped anyway).
_REASONING_OFF = {
    'minimax': {'reasoning_split': True},
    'deepseek': {'thinking': {'type': 'disabled'}},
}
MAX_TOKENS = 1024  # explicit reply budget; labels, notes, candidates and scores are short
_THINK = re.compile(r'(?:<think>.*?(?:</think>|\Z))|(?:\A.*?</think>)', re.IGNORECASE | re.DOTALL)
_ENV_FILE = Path(__file__).resolve().parents[1] / '.env'


class TrialProviderError(ValueError):
    """Safe, credential-free configuration or transport failure.

    ``retryable`` is False for failures a retry cannot fix (HTTP 401/403)."""

    def __init__(self, message, *, retryable=True):
        super().__init__(message)
        self.retryable = retryable


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise TrialProviderError('trial provider redirects are refused')


def _key(name):
    value = os.environ.get(name)
    if value is None:
        try:
            with _ENV_FILE.open(encoding='utf-8') as fh:
                for line in fh:
                    key, sep, raw = line.strip().removeprefix('export ').partition('=')
                    if sep and key.strip() == name:
                        value = raw.strip()
                        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                            value = value[1:-1]
                        break
        except FileNotFoundError:
            pass
        except (OSError, UnicodeError):
            raise TrialProviderError(f'cannot read .env; set {name} in the environment') from None
    if not value or not value.strip():
        raise TrialProviderError(f'missing credential: set {name} in the environment or .env')
    if any(c.isspace() for c in value) or not value.isascii():
        raise TrialProviderError(f'invalid credential format for {name}')
    return value


def cloud_model(provider, *, timeout=120.0, max_tokens=None, extra_body=None):
    """Fixed authenticated transport selected only by the three trial CLIs.

    ``max_tokens`` (optional, EP-47) overrides the reply budget; ``None`` keeps ``MAX_TOKENS``.
    ``extra_body`` (optional, MV-14, default off): extra documented request fields for one caller (the MV-14
    probe); it cannot replace the model, messages, budget or temperature.
    After each call ``call.last_failure_meta`` is None on success, else a whitelisted dict (see ``_failure_meta``)."""
    budget = MAX_TOKENS if max_tokens is None else int(max_tokens)
    if provider not in PROVIDERS:
        raise TrialProviderError('unsupported trial provider')
    extra = dict(extra_body or {})
    if set(extra) & {'model', 'messages', 'max_tokens', 'temperature'}:
        raise TrialProviderError('extra_body may not replace core request fields')
    host, base, model_id, env = PROVIDERS[provider]
    url = base + '/chat/completions'
    check_url(url, NetworkPolicy.allow_remote([host]))
    key = _key(env)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def call(prompt, temperature=None):
        call.last_reply_meta = None
        call.last_failure_meta = None
        # Never serialize raw transport exceptions or response bodies into diagnostics. The only failure
        # diagnostic is ``last_failure_meta``, built from a fixed whitelist (kind, HTTP status, exception class
        # name, normalised finish reason, integer token counts, pattern-checked provider code/type and body key
        # names, character lengths); never a body, a provider message, headers, the prompt or the credential.
        state = {'kind': 'other', 'data': None}
        try:
            body = json.dumps({'model': model_id, 'temperature': 0 if temperature is None else temperature,
                               'max_tokens': budget, **_REASONING_OFF[provider], **extra,
                               'messages': [{'role': 'user', 'content': prompt}]}).encode()
            req = urllib.request.Request(url, data=body, headers={
                'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read()
            state['kind'] = 'not_json'
            data = json.loads(raw)
            state['kind'], state['data'] = 'no_choices', data
            choice = data['choices'][0]
            message = choice['message']
            state['message'] = message
            state['kind'] = 'invalid_content'
            content = message['content']
            if not isinstance(content, str):
                raise ValueError('invalid content')
            text = _THINK.sub('', content).strip()
            if choice.get('finish_reason') == 'length' or not text:
                state['kind'] = 'length' if choice.get('finish_reason') == 'length' else 'empty'
                raise TrialProviderError(f'{provider} trial reply truncated or empty')
            call.last_reply_meta = reply_meta(choice.get('finish_reason'), data.get('usage'))
            # A misbehaving service might echo headers; never persist the credential.
            return text.replace(key, '[REDACTED]')
        except TrialProviderError as exc:
            call.last_failure_meta = _failure_meta(state, exc, key)
            raise
        except urllib.error.HTTPError as exc:
            code = exc.code if isinstance(exc.code, int) else 0
            state['kind'], state['http_status'] = 'http_status', code
            call.last_failure_meta = _failure_meta(state, exc, key)
            raise TrialProviderError(f'{provider} trial request failed: HTTP {code}',
                                     retryable=code not in (401, 403)) from None
        except Exception as exc:
            if state['kind'] == 'other':
                state['kind'] = _transport_kind(exc)
            call.last_failure_meta = _failure_meta(state, exc, key)
            raise TrialProviderError(f'{provider} trial request failed') from None

    call.model_id = model_id
    call.provider = provider
    call.last_reply_meta = None
    call.last_failure_meta = None
    return call


_SAFE_TOKEN = re.compile(r'^[A-Za-z0-9_.-]{1,40}$')
_USAGE_INT_FIELDS = ('prompt_tokens', 'completion_tokens', 'total_tokens')


def _transport_kind(exc):
    reason = getattr(exc, 'reason', None)  # URLError wraps the socket error
    for e in (exc, reason):
        if isinstance(e, TimeoutError):  # socket.timeout is TimeoutError
            return 'timeout'
    if isinstance(exc, (ConnectionError, urllib.error.URLError)):
        return 'connection'
    return 'other'


def _count(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _safe_token(v, key):
    """An int, or a short pattern-matching string that does not contain the credential; else None."""
    if isinstance(v, int) and not isinstance(v, bool):
        return v
    if isinstance(v, str) and _SAFE_TOKEN.match(v) and key not in v:
        return v
    return None


def _failure_meta(state, exc, key):
    """Whitelisted failure diagnostic (MV-14). Only fixed fields, ints, lengths and pattern-checked short codes."""
    meta = {'kind': state['kind']}
    if 'http_status' in state:
        meta['http_status'] = state['http_status']
    if not isinstance(exc, TrialProviderError):
        meta['exception'] = type(exc).__name__
    data = state.get('data')
    if isinstance(data, dict):
        choices = data.get('choices')
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        if choice is not None and choice.get('finish_reason') is not None:
            fr = normalise_finish_reason(choice.get('finish_reason'))
            if fr:
                meta['finish_reason'] = fr
        usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
        for f in _USAGE_INT_FIELDS:
            if _count(usage.get(f)) is not None:
                meta[f] = usage[f]
        details = usage.get('completion_tokens_details')
        for src in (usage, details if isinstance(details, dict) else {}):
            if _count(src.get('reasoning_tokens')) is not None:
                meta['reasoning_tokens'] = src['reasoning_tokens']
        if state['kind'] == 'no_choices':
            base, err = data.get('base_resp'), data.get('error')
            code = None
            for v in ((base or {}).get('status_code') if isinstance(base, dict) else None,
                      err.get('code') if isinstance(err, dict) else None):
                code = _safe_token(v, key) if code is None else code
            ptype = _safe_token(err.get('type'), key) if isinstance(err, dict) else None
            if code is not None:
                meta['provider_code'] = code
            if ptype is not None:
                meta['provider_type'] = ptype
            meta['body_keys'] = sorted(k for k in data if _safe_token(k, key) == k and isinstance(k, str))[:12]
    message = state.get('message')
    if isinstance(message, dict):
        for name, field in (('content_chars', 'content'), ('reasoning_chars', 'reasoning_content')):
            if isinstance(message.get(field), str):
                meta[name] = len(message[field])
    return meta


REPLY_META_FIELDS = ('finish_reason', 'prompt_tokens', 'completion_tokens', 'total_tokens')
FINISH_REASONS = frozenset({'stop', 'length', 'content_filter', 'tool_calls', 'function_call'})


def normalise_finish_reason(value):
    """Allowlisted value kept; any other non-empty string -> ``"other"``; else null.

    Nothing provider-supplied beyond the allowlist is stored, so no key or long text can be."""
    if not isinstance(value, str) or not value:
        return None
    return value if value in FINISH_REASONS else 'other'


def reply_meta(finish_reason, usage):
    """Per-reply normalised finish reason and token counts; each null when the reply lacks it."""
    usage = usage if isinstance(usage, dict) else {}
    meta = {'finish_reason': normalise_finish_reason(finish_reason)}
    for f in REPLY_META_FIELDS[1:]:
        v = usage.get(f)
        meta[f] = v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None
    return meta


def metadata(model):
    """Trial provenance for records and summaries written by the three CLI callers."""
    provider = getattr(model, 'provider', None)
    return {'trial': True, 'provider': provider, 'model': model.model_id} if provider else {}


def check_provenance(out_path, model):
    """Prevent resuming local/trial or different-provider records into the same output."""
    expected = metadata(model)
    try:
        with open(out_path, encoding='utf-8') as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # prelabel already supports a torn final line
                if not isinstance(row, dict):
                    continue
                if (row.get('provider') != expected.get('provider') or
                        bool(row.get('trial')) != bool(expected.get('trial'))):
                    raise TrialProviderError('output provenance differs; use a separate output for this run')
    except FileNotFoundError:
        pass


def add_arguments(parser):
    """Shared provider opt-in used by the three experiment CLIs."""
    parser.add_argument('--provider', choices=tuple(PROVIDERS),
                        help='D-019 cloud trial opt-in; fixed model and endpoint; results are trials')


def select_model(args, parser, local_factory):
    """Resolve CLI configuration without widening the default loopback policy."""
    if args.provider:
        if args.model_url or args.model_name != 'local':
            parser.error('--provider cannot be combined with --model-url or --model-name')
        try:
            return cloud_model(args.provider)
        except TrialProviderError as exc:
            parser.error(str(exc))
    if not args.model_url:
        parser.error('--model-url is required unless a model is injected or --provider is given')
    return local_factory(args.model_url, model=args.model_name)
