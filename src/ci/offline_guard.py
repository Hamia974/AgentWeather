"""Day 23: run one test module with the network switched off.

Offline tests must never reach Hopsworks, Groq or a weather API. This wrapper blocks every
non-local connection made through Python sockets (requests, urllib3 and hopsworks.login all use
them) and remembers each attempt. A blocked attempt fails the module even if the code under test
caught the error, so a test cannot quietly depend on the network.

Run:  python -m src.ci.offline_guard src.features.pipeline_test
"""
import runpy
import socket
import sys

EXIT_NETWORK = 97  # exit code used when a test tried to reach the network
attempts = []


class NetworkBlocked(OSError):
    """Raised instead of opening a connection."""


def is_local(host):
    if isinstance(host, bytes):
        host = host.decode("utf-8", "replace")
    return host in (None, "", "localhost", "0.0.0.0", "::1") or str(host).startswith("127.")


def _block(host):
    attempts.append(str(host))
    raise NetworkBlocked(f"network access is blocked in offline tests (host: {host})")


def install():
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def check(address):
        if isinstance(address, tuple) and not is_local(address[0]):  # str/bytes = a local unix socket
            _block(address[0])

    def connect(self, address):
        check(address)
        return real_connect(self, address)

    def connect_ex(self, address):
        check(address)
        return real_connect_ex(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if not is_local(host):
            _block(host)
        return real_getaddrinfo(host, *args, **kwargs)

    socket.socket.connect, socket.socket.connect_ex = connect, connect_ex
    socket.getaddrinfo = getaddrinfo


def main(module):
    install()
    sys.argv = [module]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    if attempts:
        print(f"[ERROR] {module} tried to reach the network: {sorted(set(attempts))}")
        return EXIT_NETWORK
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m src.ci.offline_guard <test module>")
    raise SystemExit(main(sys.argv[1]))
