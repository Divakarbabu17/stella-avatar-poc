"""Optional sign-in for the orchestrator (Phase 1 "basic sign-in").

Off unless STELLA_AUTH_USERS is set. Then every request except GET /health (the
container health check) needs HTTP Basic credentials; the browser shows its own
sign-in dialog and re-sends the credentials for the page, API calls and media.
Use it together with HTTPS (STELLA_TLS_CERTFILE/KEYFILE): Basic credentials are
only encoded, not encrypted, on plain HTTP.

    STELLA_AUTH_USERS=alice=pbkdf2_sha256:600000:<salt>:<hash>,bob=pbkdf2_sha256:...

Only password hashes are stored (PBKDF2-HMAC-SHA256, random salt). The format has
no "$", so Docker Compose does not try to interpolate it in .env. Create an entry:

    docker compose -f compose.gpu.yaml run --rm --no-deps orchestrator python -m app.orchestrator.auth alice

This is the interim sign-in; phase 2 replaces it with Keycloak connected to the
customer's identity provider.
"""

import base64
import binascii
import getpass
import hashlib
import hmac
import re
import secrets
import sys
import threading
import time

ALGORITHM = "pbkdf2_sha256"
ITERATIONS = 600_000
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9._@-]{1,64}$")
EXEMPT_PATHS = frozenset({"/health"})
# A verified Authorization header is remembered, so PBKDF2 runs once per user, not per request.
CACHE_SECONDS = 600
# Failed sign-ins per client address before it is refused for a while (slows password guessing).
MAX_FAILURES = 10
FAILURE_WINDOW_SECONDS = 300


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str, iterations: int = ITERATIONS, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{ALGORITHM}:{iterations}:{_b64(salt)}:{_b64(digest)}"


def verify_password(password: str, encoded: str) -> bool:
    algorithm, iterations, salt, expected = encoded.split(":")
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), _unb64(salt), int(iterations))
    return algorithm == ALGORITHM and hmac.compare_digest(digest, _unb64(expected))


def parse_users(value: str) -> dict[str, str]:
    """STELLA_AUTH_USERS -> {username: encoded hash}. Raises ValueError on any malformed entry,
    so a typo fails the start instead of silently turning sign-in off."""
    users: dict[str, str] = {}
    for entry in filter(None, (part.strip() for part in value.split(","))):
        name, sep, encoded = entry.partition("=")
        if not sep or not USERNAME_PATTERN.match(name):
            raise ValueError(f"STELLA_AUTH_USERS: expected 'user=pbkdf2_sha256:...', got '{entry[:20]}...'.")
        parts = encoded.split(":")
        try:
            valid = len(parts) == 4 and parts[0] == ALGORITHM and int(parts[1]) >= 100_000
            valid = valid and len(_unb64(parts[2])) >= 16 and len(_unb64(parts[3])) == 32
        except (ValueError, binascii.Error):
            valid = False
        if not valid:
            raise ValueError(f"STELLA_AUTH_USERS: the hash for '{name}' is malformed (create it with python -m app.orchestrator.auth).")
        users[name] = encoded
    return users


class Authenticator:
    def __init__(self, users: dict[str, str]):
        self.users = users
        self._lock = threading.Lock()
        self._verified: dict[str, tuple[str, float]] = {}  # sha256(header) -> (user, expires_at)
        self._failures: dict[str, list[float]] = {}  # client address -> failure times
        # Unknown user names are checked against this, so a wrong name takes as long as a wrong password.
        self._dummy = hash_password(secrets.token_urlsafe(16)) if users else ""

    @property
    def enabled(self) -> bool:
        return bool(self.users)

    def blocked(self, client: str) -> bool:
        now = time.monotonic()
        with self._lock:
            recent = [t for t in self._failures.get(client, []) if now - t < FAILURE_WINDOW_SECONDS]
            self._failures[client] = recent
            return len(recent) >= MAX_FAILURES

    def check(self, header: str | None, client: str) -> str | None:
        """The signed-in user name, or None. Runs PBKDF2 (slow by design) unless cached."""
        if not header or not header.startswith("Basic "):
            return None
        key = hashlib.sha256(header.encode("utf-8")).hexdigest()
        now = time.monotonic()
        with self._lock:
            cached = self._verified.get(key)
            if cached and cached[1] > now:
                return cached[0]
        try:
            name, _, password = base64.b64decode(header[6:], validate=True).decode("utf-8").partition(":")
        except (binascii.Error, UnicodeDecodeError):
            name, password = "", ""
        known = name in self.users
        if verify_password(password, self.users.get(name, self._dummy)) and known:
            with self._lock:
                if len(self._verified) > 1000:
                    self._verified.clear()
                self._verified[key] = (name, now + CACHE_SECONDS)
            return name
        with self._lock:
            self._failures.setdefault(client, []).append(now)
        return None


def main() -> None:
    """python -m app.orchestrator.auth <username>  -> prints one STELLA_AUTH_USERS entry."""
    if len(sys.argv) != 2 or not USERNAME_PATTERN.match(sys.argv[1]):
        raise SystemExit("Usage: python -m app.orchestrator.auth <username>  (letters, digits, . _ @ -)")
    name = sys.argv[1]
    if sys.stdin.isatty():
        password = getpass.getpass(f"Password for {name}: ")
        if password != getpass.getpass("Repeat: "):
            raise SystemExit("Passwords do not match.")
    else:
        password = sys.stdin.readline().rstrip("\r\n")
    if len(password) < 12:
        raise SystemExit("Use at least 12 characters.")
    print(f"{name}={hash_password(password)}")


if __name__ == "__main__":
    main()
