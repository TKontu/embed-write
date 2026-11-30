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
import urllib.request

from service.network_guard import NetworkPolicy, check_url

# provider: (host, base URL, model id, credential environment name)
PROVIDERS = {
    'minimax': ('api.minimax.io', 'https://api.minimax.io/v1', 'MiniMax-M3', 'MINIMAX_API_KEY'),
    'deepseek': ('api.deepseek.com', 'https://api.deepseek.com', 'deepseek-v4-flash', 'DEEPSEEK_API_KEY'),
}
_ENV_FILE = Path(__file__).resolve().parents[1] / '.env'


class TrialProviderError(ValueError):
    """Safe, credential-free configuration or transport failure."""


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


def cloud_model(provider, *, timeout=120.0):
    """Fixed authenticated transport selected only by the three trial CLIs."""
    if provider not in PROVIDERS:
        raise TrialProviderError('unsupported trial provider')
    host, base, model_id, env = PROVIDERS[provider]
    url = base + '/chat/completions'
    check_url(url, NetworkPolicy.allow_remote([host]))
    key = _key(env)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def call(prompt, temperature=None):
        # Never serialize raw transport exceptions or response bodies into diagnostics.
        try:
            body = json.dumps({'model': model_id, 'temperature': 0 if temperature is None else temperature,
                               'messages': [{'role': 'user', 'content': prompt}]}).encode()
            req = urllib.request.Request(url, data=body, headers={
                'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
            with opener.open(req, timeout=timeout) as resp:
                content = json.load(resp)['choices'][0]['message']['content']
            if not isinstance(content, str):
                raise ValueError('invalid content')
            # A misbehaving service might echo headers; never persist the credential.
            return content.replace(key, '[REDACTED]')
        except Exception:
            raise TrialProviderError(f'{provider} trial request failed') from None

    call.model_id = model_id
    call.provider = provider
    return call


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
