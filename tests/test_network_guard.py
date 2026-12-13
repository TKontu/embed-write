"""SV-05: network guard fails closed (invariant I9)."""

import ipaddress
import socket
import threading
import unittest
from unittest.mock import patch

from service.network_guard import (
    NetworkGuardError,
    NetworkPolicy,
    check_host,
    check_url,
    guard_sockets,
)


def _later_is_loopback(address):
    """IPv6Address.is_loopback as later 3.12 releases answer it (seen on 3.12.14)."""
    mapped = address.ipv4_mapped
    return mapped.is_loopback if mapped is not None else int(address) == 1


def later_release():
    """Stand in for a later 3.12 on any 3.12 (LP-17)."""
    return patch.object(ipaddress.IPv6Address, "is_loopback", property(_later_is_loopback))


# dotted and hex spellings of one address, per class
MAPPED_LOOPBACK = ("::ffff:127.0.0.1", "::ffff:7f00:1", "::ffff:127.5.6.7", "::ffff:7f05:607")
MAPPED_OTHER = ("::ffff:192.168.1.1", "::ffff:c0a8:101",  # private
                "::ffff:169.254.1.1", "::ffff:a9fe:101",  # link-local
                "::ffff:8.8.8.8", "::ffff:808:808")  # public


class DefaultPolicyTest(unittest.TestCase):
    def test_default_denies_public_ip_and_hostname(self):
        p = NetworkPolicy()
        self.assertFalse(p.remote_enabled)
        for url in ("http://8.8.8.8/", "https://example.com/v1", "http://10.0.0.5:80/"):
            with self.assertRaises(NetworkGuardError, msg=url):
                check_url(url, p)
        with self.assertRaises(NetworkGuardError):
            check_host("example.com", 443, p)

    def test_loopback_allowed(self):
        p = NetworkPolicy()
        for url in ("http://127.0.0.1:8080/v1", "http://localhost/", "http://[::1]:9/",
                    "http://127.5.6.7/", "http://LOCALHOST./"):
            check_url(url, p)
        check_host("::1", 1, p)

    def test_opt_in_allows_only_named_host(self):
        p = NetworkPolicy.allow_remote(["api.example.com"])
        self.assertTrue(p.remote_enabled)
        check_url("https://API.example.com/v1", p)
        for url in ("https://example.com/", "https://evil.api.example.com/", "http://8.8.8.8/"):
            with self.assertRaises(NetworkGuardError, msg=url):
                check_url(url, p)

    def test_opt_in_requires_hosts(self):
        with self.assertRaises(ValueError):
            NetworkPolicy.allow_remote([])
        with self.assertRaises(ValueError):
            NetworkPolicy.allow_remote([""])

    def test_policy_frozen(self):
        with self.assertRaises(Exception):
            NetworkPolicy().allowed_hosts = frozenset({"x"})

    def test_malformed_denied(self):
        p = NetworkPolicy.allow_remote(["api.example.com"])
        for url in ("", "not a url", "http://", "http:///path", "http://[::1", "file:///etc/passwd",
                    "http://127.0.0.1:99999/", None, 42):
            with self.assertRaises(NetworkGuardError, msg=repr(url)):
                check_url(url, p)
        for host in ("", None, "  "):
            with self.assertRaises(NetworkGuardError):
                check_host(host, 80, p)


class MappedAddressTest(unittest.TestCase):
    """LP-17: an IPv4-mapped address is not local on every Python 3.12."""

    def check_denied(self, hosts):
        p = NetworkPolicy()
        for host in hosts:
            for spelling in (host, f"[{host}]", f"{host}%eth0", f"[{host}%eth0]"):
                with self.subTest(host=spelling), self.assertRaises(NetworkGuardError):
                    check_host(spelling, 80, p)
            with self.subTest(url=host), self.assertRaises(NetworkGuardError):
                check_url(f"http://[{host}]:8080/v1", p)
            check_host(host, 80, NetworkPolicy.allow_remote([host]))

    def test_stand_in_answers_as_a_later_release(self):
        with later_release():
            for host in MAPPED_LOOPBACK + ("::1",):
                self.assertTrue(ipaddress.ip_address(host).is_loopback, host)
            for host in MAPPED_OTHER + ("::2",):
                self.assertFalse(ipaddress.ip_address(host).is_loopback, host)

    def test_mapped_loopback_is_denied_on_this_release(self):
        self.check_denied(MAPPED_LOOPBACK)

    def test_mapped_loopback_is_denied_on_a_later_release(self):
        with later_release():
            self.check_denied(MAPPED_LOOPBACK)

    def test_other_mapped_addresses_are_denied(self):
        self.check_denied(MAPPED_OTHER)
        with later_release():
            self.check_denied(MAPPED_OTHER)

    def test_plain_local_hosts_stay_local_on_a_later_release(self):
        with later_release():
            for host in ("localhost", "LOCALHOST.", "127.0.0.1", "127.5.6.7", "::1", "[::1]", "::1%lo"):
                with self.subTest(host=host):
                    check_host(host, 80, NetworkPolicy())


class GuardSocketsTest(unittest.TestCase):
    def setUp(self):
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(4)
        self.port = self.srv.getsockname()[1]
        self.t = threading.Thread(target=self._accept, daemon=True)
        self.t.start()

    def _accept(self):
        try:
            while True:
                c, _ = self.srv.accept()
                c.close()
        except OSError:
            pass

    def tearDown(self):
        self.srv.close()

    def test_denied_connect_raises_loopback_succeeds_and_restores(self):
        orig_connect = socket.socket.connect
        orig_cc = socket.create_connection
        with guard_sockets(NetworkPolicy()):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                with self.assertRaises(NetworkGuardError):
                    s.connect(("192.0.2.1", 80))  # TEST-NET-1, never reached
            finally:
                s.close()
            with self.assertRaises(NetworkGuardError):
                socket.create_connection(("example.com", 80), timeout=1)
            with socket.create_connection(("127.0.0.1", self.port), timeout=2):
                pass
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.connect(("127.0.0.1", self.port))
            s.close()
        self.assertIs(socket.socket.connect, orig_connect)
        self.assertIs(socket.create_connection, orig_cc)

    def test_restores_on_exception(self):
        orig_connect = socket.socket.connect
        orig_cc = socket.create_connection
        with self.assertRaises(RuntimeError):
            with guard_sockets(NetworkPolicy()):
                self.assertIsNot(socket.socket.connect, orig_connect)
                raise RuntimeError("boom")
        self.assertIs(socket.socket.connect, orig_connect)
        self.assertIs(socket.create_connection, orig_cc)


if __name__ == "__main__":
    unittest.main()
