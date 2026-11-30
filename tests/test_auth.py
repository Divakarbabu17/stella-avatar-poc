"""Phase 1: optional sign-in (HTTP Basic) for the orchestrator."""

import base64

import pytest

from app.orchestrator import auth
from conftest import post_turn

# A low iteration count keeps the tests fast; production entries use auth.ITERATIONS.
ALICE = f"alice={auth.hash_password('correct horse battery', iterations=100_000)}"


def basic(user: str, password: str) -> dict:
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()}


def test_hash_round_trip_and_format():
    encoded = auth.hash_password("s3cret-password", iterations=100_000)
    assert "$" not in encoded  # safe in Docker Compose .env files
    assert auth.verify_password("s3cret-password", encoded)
    assert not auth.verify_password("wrong", encoded)


@pytest.mark.parametrize("value", [
    "alice", "alice=plaintext", "alice=pbkdf2_sha256:1000:abc:def", "bad name=pbkdf2_sha256:600000:x:y",
])
def test_malformed_user_lists_are_rejected(value):
    with pytest.raises(ValueError):
        auth.parse_users(value)


def test_sign_in_off_by_default(orchestrator):
    client, _ = orchestrator()
    assert client.get("/").status_code == 200
    assert client.get("/api/system/status").status_code == 200


def test_sign_in_required_when_users_configured(orchestrator):
    client, _ = orchestrator(env={"STELLA_AUTH_USERS": ALICE})

    for path in ("/", "/api/system/status", "/metrics", "/static/app.js"):
        response = client.get(path)
        assert response.status_code == 401, path
        assert response.headers["WWW-Authenticate"].startswith("Basic ")
    assert post_turn(client).status_code == 401
    assert client.get("/health").status_code == 200  # container health check stays open

    assert client.get("/api/system/status", headers=basic("alice", "wrong password")).status_code == 401
    assert client.get("/api/system/status", headers=basic("mallory", "correct horse battery")).status_code == 401
    assert client.get("/api/system/status", headers=basic("alice", "correct horse battery")).status_code == 200
    client.headers.update(basic("alice", "correct horse battery"))
    assert post_turn(client).status_code == 200


def test_repeated_failures_are_blocked(orchestrator, monkeypatch):
    monkeypatch.setattr(auth, "MAX_FAILURES", 3)
    client, _ = orchestrator(env={"STELLA_AUTH_USERS": ALICE})

    for _ in range(3):
        assert client.get("/", headers=basic("alice", "guess")).status_code == 401
    assert client.get("/", headers=basic("alice", "correct horse battery")).status_code == 429


def test_malformed_auth_config_fails_the_start(orchestrator):
    with pytest.raises(ValueError):
        orchestrator(env={"STELLA_AUTH_USERS": "alice=oops"})
