"""RS-01 synthetic HTTP and lifecycle checks, adapted from domain-mapper GS-02."""
import contextlib
import http.client
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer

from tests.test_server import OversizeBodyChecks


class ReviewServerTests(unittest.TestCase):
    def setUp(self):
        from service import review_server
        self.rs = review_server
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'pages').mkdir()
        (self.root / 'pages/alpha.html').write_text('<p>alpha page</p>')
        (self.root / 'pages/hidden.html').write_text('hidden')
        (self.root / 'pages.json').write_text(json.dumps({'alpha': 'Alpha review'}))

    def server(self):
        srv = ThreadingHTTPServer(('127.0.0.1', 0), self.rs._make_handler(self.root))
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def request(self, port, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        if headers is None:
            headers = {'Content-Type': 'application/json'} if method == 'POST' else {}
        try:
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def cli(self, command, *args):
        return subprocess.run([sys.executable, '-m', 'service.review_server', command,
                               '--root', str(self.root), *args], capture_output=True,
                              text=True, timeout=20)

    def test_doc_review_routes_share_store_and_require_current_build(self):
        build = 'd' * 64
        (self.root / 'pages/alpha.html').write_text(json.dumps({'page_sha256': build}))
        port = self.server()
        get, post = '/api/answers/alpha', '/api/submit/alpha'
        answer = {'doc_id': 'alpha:' + build, 'page_id': 'alpha', 'schema': 'doc-review-answers/1',
                  'answers': {'unit': {'choice': 'Yes'}}}
        body = json.dumps(answer)
        self.assertEqual(self.request(port, 'GET', get), (204, b''))
        for method, route in [('POST', post), ('GET', get)]:
            self.assertEqual(self.request(port, method, route.replace('alpha', 'hidden'))[0], 404)
            self.assertEqual(self.request(port, method, route, headers={'Host': 'outside.example'})[0], 421)
        self.assertEqual(self.request(port, 'POST', post, body, {'Content-Type': 'text/plain'})[0], 415)
        self.assertEqual(self.request(port, 'POST', post, ' '*(self.rs._MAX_BODY+1))[0], 413)
        self.assertEqual(self.request(port, 'POST', post, '[]')[0], 400)
        self.assertEqual(self.request(port, 'POST', post, body)[0], 200)
        self.assertEqual(json.loads(self.request(port, 'GET', get)[1]), answer)
        record, = (self.root / 'history').glob('*.json')
        self.assertEqual(json.loads(record.read_text())['answer'], answer)
        self.assertEqual(self.cli('restore', '--page', 'alpha', '--snapshot', record.name).returncode, 0)
        self.assertEqual(self.request(port, 'POST', post, body.replace(build, 'e'*64))[0], 409)
        self.assertEqual(len(list((self.root / 'history').iterdir())), 1)
        (self.root / 'answers.json').write_text('broken')
        self.assertEqual(self.request(port, 'POST', post, body)[0], 500)
        self.assertEqual((self.root / 'answers.json').read_text(), 'broken')

    def test_overflow_floats_rejected_without_writes(self):
        port = self.server()
        for number in ('1e999', '-1e999'):
            with self.subTest(number=number):
                self.assertEqual(self.request(port, 'POST', '/api/answer/alpha',
                                              '{"q":' + number + '}')[0], 400)
        self.assertFalse((self.root / 'answers.json').exists())

    def test_nested_json_rejected_without_writes(self):
        port = self.server()
        for depth in (1000, 2000, 3000):
            with self.subTest(depth=depth):
                body = '{"q":' + '[' * depth + '0' + ']' * depth + '}'
                try:
                    status = self.request(port, 'POST', '/api/answer/alpha', body)[0]
                except http.client.RemoteDisconnected:
                    self.fail('nested JSON dropped the connection')
                self.assertEqual(status, 400)
        self.assertFalse((self.root / 'answers.json').exists())

    def test_load_answer_handles_recursion_error(self):
        with patch.object(self.rs.json, 'loads', side_effect=RecursionError):
            (self.root / 'answers.json').write_text('{}')
            self.assertIsNone(self.rs._load_answer(self.root, 'alpha'))

    def test_second_serve_refuses_same_root(self):
        try:
            self.assertEqual(self.cli('start', '--port', '0').returncode, 0)
            before = (self.root / '.review_server.pid').read_bytes()
            proc = subprocess.Popen([sys.executable, '-m', 'service.review_server',
                                     'serve', '--root', str(self.root), '--port', '0'],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                out, err = proc.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.communicate(timeout=5)
                self.fail('second serve started instead of refusing')
            self.assertEqual(proc.returncode, 2, out + err)
            self.assertNotIn('Traceback', err)
            self.assertEqual((self.root / '.review_server.pid').read_bytes(), before)
        finally:
            # Restore ownership metadata if the unfixed second process overwrote it.
            if 'before' in locals():
                (self.root / '.review_server.pid').write_bytes(before)
            self.cli('stop')

    def test_stale_pid_file_with_reused_pid_does_not_block_start(self):
        # A pid file left by a crash whose pid now names an unrelated live process.
        (self.root / '.review_server.pid').write_text(json.dumps(
            {'pid': os.getpid(), 'host': '127.0.0.1', 'port': 1, 'start': 'stale', 'module': 'x'}))
        try:
            result = self.cli('start', '--port', '0')
            self.assertEqual(result.returncode, 0, result.stderr)
            info = json.loads((self.root / '.review_server.pid').read_text())
            self.assertNotEqual(info['pid'], os.getpid())
        finally:
            self.cli('stop')

    def test_host_trailing_junk_rejected(self):
        port = self.server()
        for host in ('localhost:abc', '127.0.0.1:80:garbage', '[::1]junk',
                     '[::1]:80junk', '[::1', 'localhost:', 'localhost:65536'):
            with self.subTest(host=host):
                self.assertEqual(self.request(port, 'GET', '/', headers={'Host': host})[0], 421)

    def test_start_forwards_allow_host(self):
        try:
            result = self.cli('start', '--port', '0', '--allow-host', 'box.lan',
                              '--allow-host', 'second.lan')
            self.assertEqual(result.returncode, 0, result.stderr)
            info = self.rs._read_pid(self.root)
            for host in ('box.lan', 'second.lan'):
                self.assertEqual(self.request(info['port'], 'GET', '/',
                                              headers={'Host': host})[0], 200)
        finally:
            self.cli('stop')

    def test_bind_rules(self):
        for host in ['127.0.0.1', '172.19.0.3', '10.1.2.3', '192.168.1.1', '169.254.1.1']:
            self.rs._check_bind(host, False)
        for host in ['8.8.8.8', '0.0.0.0', 'localhost', '172.32.0.1', '::', '::1']:
            with self.subTest(host=host), self.assertRaises(ValueError):
                self.rs._check_bind(host, False)
        self.rs._check_bind('0.0.0.0', True)
        with self.assertRaises(ValueError):
            self.rs._check_bind('::', True)

    def test_registered_pages_only(self):
        port = self.server()
        status, body = self.request(port, 'GET', '/')
        self.assertEqual(status, 200)
        self.assertIn(b'Alpha review', body)
        self.assertNotIn(b'hidden', body)
        self.assertEqual(self.request(port, 'GET', '/p/alpha'), (200, b'<p>alpha page</p>'))
        for path in ['/p/hidden', '/p/../secret', '/p/%2e%2e%2fsecret', '/p/' + 'a'*65,
                     '/pages/alpha.html', '/api/answer/hidden']:
            self.assertEqual(self.request(port, 'GET', path)[0], 404)
        self.assertEqual(self.request(port, 'POST', '/api/answer/hidden', b'{}')[0], 404)

    def test_store_history_resume_and_atomic_replace(self):
        port = self.server()
        # Nothing saved yet: 200 with JSON null, so a page's first load logs no 404.
        self.assertEqual(self.request(port, 'GET', '/api/answer/alpha'), (200, b'null'))
        self.assertEqual(self.request(port, 'GET', '/favicon.ico'), (204, b''))
        with patch.object(self.rs.os, 'replace', wraps=os.replace) as replace:
            for answer in [{'q': 'yes'}, {'q': 'no'}]:
                status, body = self.request(port, 'POST', '/api/answer/alpha', json.dumps(answer))
                self.assertEqual((status, json.loads(body)), (200, {'ok': True}))
            self.assertEqual(replace.call_count, 4)
        self.assertEqual(json.loads((self.root / 'answers.json').read_text()), {'alpha': {'q': 'no'}})
        status, body = self.request(port, 'GET', '/api/answer/alpha')
        self.assertEqual((status, json.loads(body)), (200, {'q': 'no'}))
        history = [json.loads(p.read_text()) for p in (self.root / 'history').glob('*.json')]
        self.assertEqual(len(history), 2)
        self.assertEqual({r['answer']['q'] for r in history}, {'yes', 'no'})
        for record in history:
            self.assertEqual(set(record), {'page_id', 'received_at', 'answer'})
            self.assertEqual(record['page_id'], 'alpha')
        self.assertFalse(list(self.root.rglob('*.tmp')))

    def test_bad_bodies(self):
        port = self.server()
        for body in [b'[]', b'null', b'"text"', b'{bad', b'\xff']:
            self.assertEqual(self.request(port, 'POST', '/api/answer/alpha', body)[0], 400)
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        try:
            conn.putrequest('POST', '/api/answer/alpha')
            conn.putheader('Content-Type', 'application/json')
            conn.putheader('Content-Length', str(1024*1024+1))
            conn.endheaders()
            self.assertEqual(conn.getresponse().status, 413)
        finally:
            conn.close()
        for body in [b'{"q": NaN}', b'{"q": Infinity}', b'{"q": -Infinity}', b'[' * 100000]:
            self.assertEqual(self.request(port, 'POST', '/api/answer/alpha', body)[0], 400)
        self.assertFalse((self.root / 'answers.json').exists())
        body = b'{"q":"' + b'x'*(1024*1024-8) + b'"}'
        self.assertEqual(len(body), 1024*1024)
        self.assertEqual(self.request(port, 'POST', '/api/answer/alpha', body)[0], 200)

    def test_content_type_required(self):
        port = self.server()
        for headers in [{}, {'Content-Type': 'text/plain'}]:
            status = self.request(port, 'POST', '/api/answer/alpha', b'{}', headers)[0]
            self.assertEqual(status, 415)
        ctype = {'Content-Type': 'Application/JSON; charset=utf-8'}
        self.assertEqual(self.request(port, 'POST', '/api/answer/alpha', b'{}', ctype)[0], 200)

    def test_host_header_checked(self):
        port = self.server()
        for host in ['evil.example', f'evil.example:{port}', 'localhost.evil.example']:
            for method in ['GET', 'POST']:
                headers = {'Host': host, 'Content-Type': 'application/json'}
                status = self.request(port, method, '/p/alpha', b'{}', headers)[0]
                self.assertEqual(status, 421, (host, method))
        for host in [f'127.0.0.1:{port}', f'localhost:{port}', '192.168.1.5:9999', '10.0.0.1',
                     '[::1]:80']:
            self.assertEqual(self.request(port, 'GET', '/p/alpha', headers={'Host': host})[0], 200)

    def test_allow_host_names(self):
        srv = ThreadingHTTPServer(('127.0.0.1', 0), self.rs._make_handler(self.root, ('Box.Lan',)))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        port = srv.server_address[1]
        for host, code in [('box.lan:8742', 200), ('BOX.lan', 200), ('evil.example', 421)]:
            self.assertEqual(self.request(port, 'GET', '/p/alpha', headers={'Host': host})[0], code)

    def test_corrupt_answers_not_overwritten(self):
        port = self.server()
        for text in ['{broken', '[]']:
            (self.root / 'answers.json').write_text(text)
            self.assertEqual(self.request(port, 'POST', '/api/answer/alpha', b'{"q": 1}')[0], 500)
            self.assertEqual((self.root / 'answers.json').read_text(), text)
        self.assertFalse((self.root / 'history').exists())

    def test_bind_failure_is_clean(self):
        srv = ThreadingHTTPServer(('127.0.0.1', 0), self.rs._make_handler(self.root))
        self.addCleanup(srv.server_close)
        result = self.cli('serve', '--port', str(srv.server_address[1]))
        self.assertEqual(result.returncode, 2)
        self.assertNotIn('Traceback', result.stderr)
        self.assertEqual(len(result.stderr.strip().splitlines()), 1)

    def test_foreground_serve_relative_root(self):
        repo = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(repo))
        proc = subprocess.Popen([sys.executable, '-m', 'service.review_server', 'serve',
                                 '--root', self.root.name, '--port', '0'],
                                cwd=self.root.parent, env=env, stdout=subprocess.DEVNULL)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        pidfile = self.root / '.review_server.pid'
        for _ in range(200):
            if pidfile.exists() and self.rs._read_pid(self.root):
                break
            time.sleep(0.05)
        self.assertEqual(self.cli('status').returncode, 0)
        self.assertIsNone(proc.poll())
        stopped = self.cli('stop')
        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertEqual(proc.wait(timeout=10), 0)
        self.assertFalse(pidfile.exists())

    def test_start_status_stop(self):
        self.assertEqual(self.cli('status').returncode, 1)
        try:
            started = self.cli('start', '--port', '0')
            self.assertEqual(started.returncode, 0, started.stderr)
            info = json.loads((self.root / '.review_server.pid').read_text())
            self.assertEqual(self.request(info['port'], 'GET', '/p/alpha')[0], 200)
            self.assertEqual(self.cli('status').returncode, 0)
            self.assertEqual(self.cli('start', '--port', '0').returncode, 1)
        finally:
            stopped = self.cli('stop')
        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertEqual(self.cli('status').returncode, 1)

    def test_foreign_pid_is_not_signalled(self):
        (self.root / '.review_server.pid').write_text(json.dumps({'pid': os.getpid()}))
        self.assertEqual(self.cli('status').returncode, 1)
        self.assertEqual(self.cli('stop').returncode, 1)
        self.assertTrue((self.root / '.review_server.pid').exists())

    def test_root_must_be_outside_git_or_ignored(self):
        subprocess.run(['git', 'init', '-q', str(self.root)], check=True)
        self.assertEqual(self.cli('serve', '--port', '0').returncode, 2)
        (self.root / '.gitignore').write_text('private/\n')
        private = self.root / 'private'
        private.mkdir()
        self.rs._check_root(private)
        self.rs._check_root(private / 'new-child')
        with self.assertRaises(ValueError):
            self.rs._check_root(self.root / 'unignored')


class ReviewServerOversizeTests(OversizeBodyChecks, unittest.TestCase):
    def serve(self, ends):
        from service import review_server
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / 'pages').mkdir()
        (root / 'pages/alpha.html').write_text('<p>alpha page</p>')
        (root / 'pages.json').write_text(json.dumps({'alpha': 'Alpha review'}))
        handler = self.recording(review_server._make_handler(root), ends)
        srv = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv.server_address[1], '/api/answer/alpha'


class WithdrawnAnswerTests(unittest.TestCase):
    """RS-11: retire a withdrawn page's answer, restore one from a history snapshot."""
    MARK = 'PLANTEDSECRET'
    BUILD = 'b' * 64
    UNLISTED = '--allow-unlisted-build'

    setUp = ReviewServerTests.setUp
    cli = ReviewServerTests.cli
    request = ReviewServerTests.request

    def seed(self):
        # Deliberately unlike the server's own formatting: the copy must be of bytes.
        raw = json.dumps({'gone': {'q': self.MARK}, 'alpha': {'q': [1, 1.5, 'ä ' + self.MARK]},
                          'old': {'x': None}}, ensure_ascii=False).encode() + b'  \n\n'
        (self.root / 'answers.json').write_bytes(raw)
        return raw

    def digest(self):
        return {str(p.relative_to(self.root)): (p.is_symlink(), p.is_file() and p.read_bytes(),
                                                p.lstat().st_mtime_ns)
                for p in self.root.rglob('*')}

    def copies(self):
        return [p.read_bytes() for p in (self.root / 'history').glob('answers-superseded-*.json')]

    def snapshot(self, page='gone', answer=None, name=None, **extra):
        history = self.root / 'history'
        history.mkdir(exist_ok=True)
        stamp = '20260101T000000.000001Z'
        path = history / (name or f'{stamp}-{page}-0.json')
        answer = {'q': 'old ' + self.MARK, 'page_sha256': self.BUILD} if answer is None else answer
        path.write_text(json.dumps({'page_id': page, 'received_at': stamp, 'answer': answer, **extra},
                                   indent=2, sort_keys=True) + '\n')
        return path.name

    def clean(self, result):
        text = result.stdout + result.stderr
        self.assertNotIn(self.MARK, text)
        self.assertNotIn('Traceback', text)
        return result

    def ok(self, *args):
        result = self.clean(self.cli(*args))
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def refused(self, *args):
        before = self.digest()
        result = self.clean(self.cli(*args))
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual(len(result.stderr.splitlines()), 1, result.stderr)
        self.assertEqual(result.stdout, '')
        self.assertEqual(self.digest(), before)
        return result.stderr

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.rs.main([args[0], '--root', str(self.root), *args[1:]])
        self.assertNotIn(self.MARK, out.getvalue() + err.getvalue())
        return code

    def test_retire_dry_run_changes_nothing(self):
        self.seed()
        before = self.digest()
        out = self.ok('retire', '--page', 'gone')
        self.assertIn('applied=0 answers=1', out)
        self.assertIn('live server', out)
        self.assertEqual(self.digest(), before)

    def test_retire_go_archives_bytes_and_removes_one_key(self):
        raw = self.seed()
        self.assertIn('applied=1 answers=1', self.ok('retire', '--page', 'gone', '--go'))
        self.assertEqual(self.copies(), [raw])
        expected = json.loads(raw)
        del expected['gone']
        self.assertEqual(json.loads((self.root / 'answers.json').read_text()), expected)
        after = (self.root / 'answers.json').read_bytes()
        self.assertIn('answers=0', self.ok('retire', '--page', 'gone', '--go'))
        self.assertEqual(self.copies(), [raw])
        self.assertEqual((self.root / 'answers.json').read_bytes(), after)

    def test_retire_without_stored_answer_reports_zero(self):
        self.assertIn('answers=0', self.ok('retire', '--page', 'gone'))
        self.assertIn('answers=0', self.ok('retire', '--page', 'gone', '--go'))
        self.assertFalse((self.root / 'answers.json').exists())
        self.assertFalse((self.root / 'history').exists())

    def test_retire_refuses_listed_page_even_without_its_html(self):
        self.seed()
        (self.root / 'pages/alpha.html').unlink()
        for go in ((), ('--go',)):
            self.assertIn('listed', self.refused('retire', '--page', 'alpha', *go))

    def test_retire_refuses_unusable_registry(self):
        self.seed()
        pages = self.root / 'pages.json'
        for bad in (None, b'', b'{', b'[]', b'null', b'\xff', b'{"a/b": "x"}', b'{"alpha": 1}',
                    b'[' * 200000):
            with self.subTest(bad=bad and bad[:12]):
                pages.unlink(missing_ok=True)
                if bad is not None:
                    pages.write_bytes(bad)
                self.refused('retire', '--page', 'gone')
                self.refused('retire', '--page', 'gone', '--go')
        pages.unlink()
        pages.mkdir()
        self.refused('retire', '--page', 'gone', '--go')

    def test_corrupt_answers_refused(self):
        name = self.snapshot()
        mark = self.MARK.encode()
        for bad in (b'', b'{"gone": "' + mark, b'["' + mark + b'"]', b'\xff' + mark, b'[' * 200000):
            with self.subTest(bad=bad[:12]):
                (self.root / 'answers.json').write_bytes(bad)
                for go in ((), ('--go',)):
                    self.refused('retire', '--page', 'gone', *go)
                    self.refused('restore', '--page', 'gone', self.UNLISTED, '--snapshot', name, *go)

    def test_bad_arguments_refused(self):
        self.seed()
        self.refused('retire')
        self.refused('retire', '--page', '../' + self.MARK, '--go')
        self.refused('restore', '--page', 'gone', '--go')

    def test_live_server_excludes_go_but_not_dry_run(self):
        self.seed()
        name = self.snapshot()
        try:
            self.assertEqual(self.cli('start', '--port', '0').returncode, 0)
            before = self.digest()
            self.assertIn('answers=1', self.ok('retire', '--page', 'gone'))
            self.ok('restore', '--page', 'gone', self.UNLISTED, '--snapshot', name)
            self.assertEqual(self.digest(), before)
            commands = (('retire', '--page', 'gone', '--go'),
                        ('restore', '--page', 'gone', self.UNLISTED, '--snapshot', name, '--go'))
            for command in commands:
                self.assertIn('server', self.refused(*command))
            # The flock alone is enough: hide the pid file.
            pid = self.root / '.review_server.pid'
            saved = pid.read_bytes()
            pid.unlink()
            try:
                for command in commands:
                    self.refused(*command)
            finally:
                pid.write_bytes(saved)
            # The pid file alone is enough: replace the lock inode.
            (self.root / '.review_server.lock').unlink()
            for command in commands:
                self.refused(*command)
        finally:
            self.cli('stop')
        self.ok('retire', '--page', 'gone', '--go')

    def test_lock_is_held_while_writing(self):
        self.seed()
        from service import review_import
        real, seen = review_import.atomic_write, []

        def write(path, text):
            seen.append(self.cli('serve', '--port', '0').returncode)
            real(path, text)
        with patch.object(review_import, 'atomic_write', write):
            self.assertEqual(self.run_main('retire', '--page', 'gone', '--go'), 0)
        self.assertEqual(seen, [2])

    def test_failure_between_copy_and_rewrite_resumes_with_one_copy(self):
        from service import review_import
        for command in ('retire', 'restore'):
            with self.subTest(command=command):
                raw = self.seed()
                args = ['--page', 'gone', '--go']
                if command == 'restore':
                    args += [self.UNLISTED, '--snapshot', self.snapshot()]
                with patch.object(review_import.os, 'replace', side_effect=OSError(self.MARK)):
                    self.assertEqual(self.run_main(command, *args), 2)
                self.assertEqual((self.root / 'answers.json').read_bytes(), raw)
                self.assertEqual(self.copies(), [raw])
                for _ in range(2):  # a rerun after completion changes nothing either
                    self.assertEqual(self.run_main(command, *args), 0)
                    self.assertEqual(self.copies(), [raw])

    def test_two_posts_stop_restore_first_start_get(self):
        build = f'<script>const initial={{"page_sha256": "{self.BUILD}"}};</script>'
        (self.root / 'pages/alpha.html').write_text(build)
        first = {'q': 'first ä ' + self.MARK, 'page_sha256': self.BUILD}
        second = {'q': 'second', 'page_sha256': self.BUILD}
        try:
            self.assertEqual(self.cli('start', '--port', '0').returncode, 0)
            port = self.rs._read_pid(self.root)['port']
            for answer in (first, second):
                self.assertEqual(self.request(port, 'POST', '/api/answer/alpha',
                                              json.dumps(answer))[0], 200)
            self.assertEqual(self.cli('stop').returncode, 0)
            names = sorted(p.name for p in (self.root / 'history').iterdir())
            raw = (self.root / 'answers.json').read_bytes()
            before = self.digest()
            self.assertIn('applied=0', self.ok('restore', '--page', 'alpha', '--snapshot', names[0]))
            self.assertEqual(self.digest(), before)
            self.ok('restore', '--page', 'alpha', '--snapshot', names[0], '--go')
            self.assertEqual(self.copies(), [raw])
            self.assertEqual(self.cli('start', '--port', '0').returncode, 0)
            port = self.rs._read_pid(self.root)['port']
            status, body = self.request(port, 'GET', '/api/answer/alpha')
            self.assertEqual((status, json.loads(body)), (200, first))
        finally:
            self.cli('stop')

    def test_restore_unlisted_page_without_answers_file(self):
        name = self.snapshot()
        (self.root / 'pages.json').unlink()
        self.ok('restore', '--page', 'gone', self.UNLISTED, '--snapshot', name, '--go')
        self.assertEqual(json.loads((self.root / 'answers.json').read_text()),
                         {'gone': {'q': 'old ' + self.MARK, 'page_sha256': self.BUILD}})
        self.assertEqual(self.copies(), [])

    def test_restore_distinguishes_true_from_one(self):
        (self.root / 'answers.json').write_text('{"gone": {"q": 1}}')
        self.ok('restore', '--page', 'gone', self.UNLISTED, '--snapshot', self.snapshot(answer={'q': True, 'page_sha256': self.BUILD}), '--go')
        self.assertIs(json.loads((self.root / 'answers.json').read_text())['gone']['q'], True)

    def test_restore_accepts_largest_text_submission(self):
        # Two-byte characters are stored as six-byte escapes, so the file exceeds the body limit.
        answer = {'q': 'ä' * (self.rs._MAX_BODY // 2 - 60), 'page_sha256': self.BUILD}
        self.rs._store_answer(self.root, 'gone', answer)
        (self.root / 'answers.json').unlink()
        name = next((self.root / 'history').iterdir()).name
        self.assertGreater((self.root / 'history' / name).stat().st_size, self.rs._MAX_BODY)
        self.ok('restore', '--page', 'gone', self.UNLISTED, '--snapshot', name, '--go')
        self.assertEqual(self.rs._load_answer(self.root, 'gone'), answer)

    def test_restore_refuses_bad_names_and_files(self):
        self.seed()
        good = self.snapshot()
        history = self.root / 'history'
        (self.root / 'outside.json').write_bytes((history / good).read_bytes())
        (history / 'sub').mkdir()
        (history / 'sub' / good).write_bytes((history / good).read_bytes())
        stamp = '20260102T000000.000000Z-gone-'
        (history / f'{stamp}0.json').symlink_to(history / good)
        os.mkfifo(history / f'{stamp}1.json')
        (history / f'{stamp}2.json').mkdir()
        wrong = self.snapshot(page='other', name=f'{stamp}3.json')
        (history / 'answers-superseded-x.json').write_bytes((history / good).read_bytes())
        names = ['../outside.json', '../history/' + good, 'sub/' + good, './' + good,
                 str(history / good), '', '.', '..', good + '\n', 'missing.json',
                 'answers-superseded-x.json', f'{stamp}0.json', f'{stamp}1.json', f'{stamp}2.json',
                 wrong, f'{stamp}9.json', self.snapshot(page='other')]
        for name in names:
            with self.subTest(name=name):
                self.refused('restore', '--page', 'gone', self.UNLISTED, '--snapshot', name)
                self.refused('restore', '--page', 'gone', self.UNLISTED, '--snapshot', name, '--go')
        history.rename(self.root / 'real')
        history.symlink_to(self.root / 'real')
        self.refused('restore', '--page', 'gone', self.UNLISTED, '--snapshot', good, '--go')
        self.refused('retire', '--page', 'gone', '--go')

    def test_restore_refuses_malformed_and_oversized_records(self):
        self.seed()
        name = self.snapshot()
        path = self.root / 'history' / name
        mark = self.MARK
        good = {'page_id': 'gone', 'received_at': 'x', 'answer': {'q': mark, 'page_sha256': self.BUILD}}
        bad = ['', '{"answer": "' + mark, '[]', 'null', '[' * 200000,
               json.dumps({**good, 'answer': [mark]}), json.dumps({**good, 'extra': 1}),
               json.dumps({'page_id': 'gone', 'answer': {}}), json.dumps({**good, 'received_at': 1}),
               '{"page_id": "gone", "received_at": "x", "answer": {"q": NaN}}',
               '{"page_id": "gone", "received_at": "x", "answer": {"q": 1e999}}',
               json.dumps({**good, 'answer': {'q': 'x' * self.rs._MAX_BODY}}),
               json.dumps(good) + ' ' * self.rs._MAX_SNAPSHOT]
        for text in bad:
            with self.subTest(text=text[:40], size=len(text)):
                path.write_text(text)
                self.refused('restore', '--page', 'gone', self.UNLISTED, '--snapshot', name)
                self.refused('restore', '--page', 'gone', self.UNLISTED, '--snapshot', name, '--go')


class MissingBehaviorTest(unittest.TestCase):
    def test_cli_exists(self):
        result = subprocess.run([sys.executable, '-m', 'service.review_server', '--help'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
