"""RS-01 synthetic HTTP and lifecycle checks, adapted from domain-mapper GS-02."""
import http.client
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


class MissingBehaviorTest(unittest.TestCase):
    def test_cli_exists(self):
        result = subprocess.run([sys.executable, '-m', 'service.review_server', '--help'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
