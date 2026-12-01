"""RS-01 synthetic HTTP and lifecycle checks, adapted from domain-mapper GS-02."""
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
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

    def request(self, port, method, path, body=None):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        try:
            conn.request(method, path, body=body)
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def cli(self, command, *args):
        return subprocess.run([sys.executable, '-m', 'service.review_server', command,
                               '--root', str(self.root), *args], capture_output=True,
                              text=True, timeout=20)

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
        self.assertEqual(self.request(port, 'GET', '/api/answer/alpha')[0], 404)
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
        self.assertEqual(self.request(port, 'POST', '/api/answer/alpha', b'x'*(1024*1024+1))[0], 413)
        self.assertFalse((self.root / 'answers.json').exists())
        body = b'{"q":"' + b'x'*(1024*1024-8) + b'"}'
        self.assertEqual(len(body), 1024*1024)
        self.assertEqual(self.request(port, 'POST', '/api/answer/alpha', body)[0], 200)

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
