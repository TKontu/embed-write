"""AP-06 / invariant I9: process-tree offline network enforcement tests."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from service.network_guard import NetworkGuardError, NetworkPolicy
from service.offline_gate import (
    ControlCheck,
    OfflineGateReport,
    OfflineSuiteReport,
    install_offline_guard,
    main,
    offline_environment,
    verify_node_guard_controls,
    verify_python_guard_controls,
    write_node_offline_preload,
    write_python_sitecustomize,
)


class _LoopbackTCPServer:
    """Minimal loopback TCP server for positive loopback connectivity checks."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.port = self.sock.getsockname()[1]
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        try:
            while True:
                conn, _ = self.sock.accept()
                conn.close()
        except OSError:
            pass

    def close(self) -> None:
        self.sock.close()


class PythonOfflineGuardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _LoopbackTCPServer()

    def tearDown(self) -> None:
        self.server.close()

    def test_blocks_non_loopback_tcp_udp_and_dns_and_restores(self) -> None:
        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex
        orig_sendto = socket.socket.sendto
        orig_create = socket.create_connection
        orig_getaddrinfo = socket.getaddrinfo
        orig_gethostbyname = socket.gethostbyname
        orig_gethostbyname_ex = socket.gethostbyname_ex
        orig_getfqdn = socket.getfqdn

        with offline_environment():
            # Non-loopback TCP connect / connect_ex / create_connection blocked
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                with self.assertRaises(NetworkGuardError):
                    s.connect(("8.8.8.8", 53))
                with self.assertRaises(NetworkGuardError):
                    s.connect_ex(("192.0.2.1", 80))
            finally:
                s.close()

            with self.assertRaises(NetworkGuardError):
                socket.create_connection(("example.com", 443), timeout=1)

            # Non-loopback UDP sendto blocked
            udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                with self.assertRaises(NetworkGuardError):
                    udp.sendto(b"ping", ("8.8.8.8", 53))
            finally:
                udp.close()

            # Non-loopback DNS lookups blocked
            with self.assertRaises(NetworkGuardError):
                socket.getaddrinfo("example.com", 443)
            with self.assertRaises(NetworkGuardError):
                socket.gethostbyname("example.com")
            with self.assertRaises(NetworkGuardError):
                socket.gethostbyname_ex("example.com")
            with self.assertRaises(NetworkGuardError):
                socket.getfqdn("example.com")

            # LP-17: IPv4-mapped IPv6 loopback denied
            with self.assertRaises(NetworkGuardError):
                socket.getaddrinfo("::ffff:127.0.0.1", 80)
            with self.assertRaises(NetworkGuardError):
                socket.create_connection(("::ffff:127.0.0.1", 80), timeout=1)

            # Loopback TCP, UDP, passive getaddrinfo(None, ...), and loopback DNS allowed
            with socket.create_connection(("127.0.0.1", self.server.port), timeout=2):
                pass
            self.assertTrue(socket.getaddrinfo(None, 0, socket.AF_INET, socket.SOCK_STREAM, 0, socket.AI_PASSIVE))
            self.assertTrue(socket.getaddrinfo("127.0.0.1", self.server.port))
            self.assertEqual(socket.gethostbyname("127.0.0.1"), "127.0.0.1")
            self.assertIsInstance(socket.getfqdn(""), str)

        # Originals restored on exit
        self.assertIs(socket.socket.connect, orig_connect)
        self.assertIs(socket.socket.connect_ex, orig_connect_ex)
        self.assertIs(socket.socket.sendto, orig_sendto)
        self.assertIs(socket.create_connection, orig_create)
        self.assertIs(socket.getaddrinfo, orig_getaddrinfo)
        self.assertIs(socket.gethostbyname, orig_gethostbyname)
        self.assertIs(socket.gethostbyname_ex, orig_gethostbyname_ex)
        self.assertIs(socket.getfqdn, orig_getfqdn)

    def test_restores_on_exception_and_allows_unix_sockets(self) -> None:
        orig_getaddrinfo = socket.getaddrinfo
        with self.assertRaises(RuntimeError):
            with offline_environment():
                self.assertIsNot(socket.getaddrinfo, orig_getaddrinfo)
                with tempfile.TemporaryDirectory() as tmp:
                    sock_path = os.path.join(tmp, "ipc.sock")
                    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        srv.bind(sock_path)
                        srv.listen(1)
                        cli.connect(sock_path)
                    finally:
                        cli.close()
                        srv.close()
                raise RuntimeError("expected")
        self.assertIs(socket.getaddrinfo, orig_getaddrinfo)

    def test_install_offline_guard_explicit_restore_and_policy(self) -> None:
        orig_gethostbyname = socket.gethostbyname
        restore = install_offline_guard(NetworkPolicy())
        try:
            self.assertIsNot(socket.gethostbyname, orig_gethostbyname)
            with self.assertRaises(NetworkGuardError):
                socket.gethostbyname("example.com")
        finally:
            restore()
        self.assertIs(socket.gethostbyname, orig_gethostbyname)


class SubprocessControlsTest(unittest.TestCase):
    def test_sitecustomize_activates_in_child_process_only_when_env_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sc_path = write_python_sitecustomize(Path(tmp))
            self.assertTrue(sc_path.is_file())
            self.assertEqual(sc_path.name, "sitecustomize.py")

            repo_root = str(Path(__file__).resolve().parent.parent)
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{tmp}{os.pathsep}{repo_root}"
            env["EMBED_WRITE_OFFLINE_GUARD"] = "1"
            code = (
                "import socket; "
                "from service.network_guard import NetworkGuardError\n"
                "try:\n"
                "    socket.getaddrinfo('example.com', 443)\n"
                "except NetworkGuardError:\n"
                "    print('BLOCKED_OK')\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("BLOCKED_OK", proc.stdout)

            # Verify sitecustomize does not import repo modules at startup
            clean_proc = subprocess.run(
                [sys.executable, "-c", "import sys; print('CLEAN' if 'service' not in sys.modules else 'DIRTY')"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(clean_proc.returncode, 0, clean_proc.stderr)
            self.assertEqual(clean_proc.stdout.strip(), "CLEAN")

    def test_python_positive_controls_pass(self) -> None:
        controls = verify_python_guard_controls()
        self.assertGreaterEqual(len(controls), 6)
        for ctrl in controls:
            self.assertIsInstance(ctrl, ControlCheck)
            self.assertTrue(ctrl.passed, f"control failed: {ctrl}")

    def test_node_preload_and_positive_controls_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            preload = write_node_offline_preload(Path(tmp))
            self.assertTrue(preload.is_file())
            self.assertEqual(preload.name, "offline_guard.cjs")

        controls = verify_node_guard_controls()
        self.assertGreaterEqual(len(controls), 5)
        for ctrl in controls:
            self.assertIsInstance(ctrl, ControlCheck)
            self.assertTrue(ctrl.passed, f"control failed: {ctrl}")


class CliAndReportTest(unittest.TestCase):
    def test_cli_fails_closed_when_positive_control_fails(self) -> None:
        failed_ctrl = [ControlCheck(name="python_tcp_block", passed=False, detail="did not block")]
        with mock.patch("service.offline_gate.verify_python_guard_controls", return_value=failed_ctrl), \
                mock.patch("service.offline_gate._run_python_suite") as run_suite:
            buf_out: list[str] = []
            with mock.patch("builtins.print", side_effect=lambda s: buf_out.append(str(s))):
                rc = main(["--suite", "python", "--json"])
            self.assertEqual(rc, 1)
            run_suite.assert_not_called()
            payload = json.loads("\n".join(buf_out))
            self.assertFalse(payload["passed"])
            self.assertFalse(payload["controls_passed"])
            self.assertEqual(payload["suites"], [])

    def test_report_json_has_no_aggregate_score_keys(self) -> None:
        report = OfflineGateReport(
            suite_arg="python",
            controls_passed=True,
            controls=(ControlCheck(name="c1", passed=True, detail="ok"),),
            suites=(
                OfflineSuiteReport(
                    suite="python",
                    passed=True,
                    returncode=0,
                    tests_run=10,
                    tests_passed=10,
                    tests_failed=0,
                    tests_skipped=0,
                    duration_seconds=0.5,
                    summary="Ran 10 tests in 0.5 s, skipped=0: OK",
                ),
            ),
            passed=True,
        )
        data = report.to_dict()
        forbidden = {"score", "quality", "grade", "rating", "overall_score", "quality_score"}
        all_keys = set(data.keys())
        for s in data["suites"]:
            all_keys.update(s.keys())
        for c in data["controls"]:
            all_keys.update(c.keys())
        self.assertTrue(all_keys.isdisjoint(forbidden))


if __name__ == "__main__":
    unittest.main()
