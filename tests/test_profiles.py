"""Phase 1: each avatar speaks with the voice in its profile.json."""

import json

import pytest

from app.orchestrator.profiles import ProfileError, parse_profile
from conftest import post_turn


def write_avatar(tmp_path, avatar_id, profile=None, raw=None):
    folder = tmp_path / "avatars" / avatar_id
    folder.mkdir(parents=True, exist_ok=True)
    if raw is not None:
        (folder / "profile.json").write_text(raw, encoding="utf-8")
    elif profile is not None:
        (folder / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
    return folder


# ---------- profile rules ----------

def test_valid_profile_and_defaults():
    p = parse_profile("arjun", {"gender": "male", "voice": "am_michael"})
    assert (p.voice, p.gender, p.language, p.speed, p.display_name) == ("am_michael", "male", "en-US", 1.0, "Arjun")
    assert "system_prompt" not in p.public()


@pytest.mark.parametrize("data, message", [
    ({"gender": "male", "voice": "af_heart"}, "female voice"),
    ({"gender": "female", "voice": "bm_george"}, "male voice"),
    ({"gender": "robot", "voice": "af_heart"}, "gender"),
    ({"gender": "female", "voice": "jf_alpha"}, "not an English voice"),
    ({"gender": "female", "voice": "heart"}, "Invalid voice"),
    ({"gender": "female", "voice": "bf_emma", "language": "en-US"}, "en-GB"),
    ({"gender": "female", "voice": "af_heart", "speed": 3}, "speed"),
    ({"gender": "female", "voice": "af_heart", "speed": "fast"}, "speed"),
])
def test_invalid_profiles_are_rejected(data, message):
    with pytest.raises(ProfileError, match=message):
        parse_profile("x", data)


# ---------- the turn uses the avatar's voice ----------

def test_turn_uses_profile_voice_and_ignores_browser_voice(orchestrator, tmp_path):
    write_avatar(tmp_path, "arjun", {"display_name": "Arjun", "gender": "male", "voice": "am_michael", "speed": 1.1})
    client, fakes = orchestrator()

    response = post_turn(client, avatar_id="arjun", voice="af_heart")

    assert response.status_code == 200
    assert fakes["kokoro"].voices == [("am_michael", 1.1)]
    assert response.json()["voice"] == {"voice": "am_michael", "speed": 1.1, "source": "profile"}
    assert response.json()["avatar_id"] == "arjun"


def test_profile_system_prompt_reaches_qwen(orchestrator, tmp_path):
    write_avatar(tmp_path, "arjun", {"gender": "male", "voice": "am_michael", "system_prompt": "You are Arjun."})
    client, fakes = orchestrator()
    seen = []
    original = fakes["qwen"].generate
    fakes["qwen"].generate = lambda prompt, system_prompt=None, *a: seen.append(system_prompt) or original(prompt)

    assert post_turn(client, avatar_id="arjun").status_code == 200
    assert seen == ["You are Arjun."]


def test_avatar_without_profile_keeps_browser_voice(orchestrator, tmp_path):
    write_avatar(tmp_path, "legacy")
    client, fakes = orchestrator()

    response = post_turn(client, avatar_id="legacy", voice="bf_emma")

    assert response.status_code == 200
    assert fakes["kokoro"].voices == [("bf_emma", None)]
    assert response.json()["voice"]["source"] == "request"


def test_same_avatar_goes_to_musetalk(orchestrator, tmp_path):
    write_avatar(tmp_path, "arjun", {"gender": "male", "voice": "am_michael"})
    client, fakes = orchestrator(env={"MUSETALK_ENABLED": "true"})
    rendered = []
    original = fakes["musetalk"].generate
    fakes["musetalk"].generate = lambda wav, avatar_id: rendered.append(avatar_id) or original(wav, avatar_id)

    response = post_turn(client, avatar_id="arjun", avatar="true")

    assert response.json()["avatar"]["status"] == "ready"
    assert rendered == ["arjun"]
    assert fakes["kokoro"].voices[0][0] == "am_michael"


def test_invalid_profile_blocks_the_avatar(orchestrator, tmp_path):
    write_avatar(tmp_path, "broken", {"gender": "male", "voice": "af_heart"})
    write_avatar(tmp_path, "badjson", raw="{not json")
    client, fakes = orchestrator()

    for avatar_id in ("broken", "badjson"):
        response = post_turn(client, avatar_id=avatar_id)
        assert response.status_code == 422
        assert "profile.json is invalid" in response.json()["detail"]
    assert fakes["whisper"].tracker.calls == 0  # refused before any model work

    listed = {a["id"]: a for a in client.get("/api/avatar/avatars").json()["avatars"]}
    assert listed["broken"]["usable"] is False and "female voice" in listed["broken"]["profile_error"]


def test_unknown_avatar_is_rejected(orchestrator):
    client, _ = orchestrator()
    assert post_turn(client, avatar_id="nobody").status_code == 422
    assert post_turn(client, avatar_id="../etc").status_code == 422


def test_avatar_status_returns_profile(orchestrator, tmp_path):
    write_avatar(tmp_path, "arjun", {"gender": "male", "voice": "am_michael", "system_prompt": "secret persona"})
    client, _ = orchestrator()

    data = client.get("/api/avatar/status", params={"avatar_id": "arjun"}).json()

    assert data["avatar_id"] == "arjun"
    assert data["profile"]["voice"] == "am_michael"
    assert "system_prompt" not in data["profile"]  # stays on the server


def test_profile_with_bom_is_accepted(orchestrator, tmp_path):
    folder = write_avatar(tmp_path, "bom")
    (folder / "profile.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"gender": "female", "voice": "bf_emma"}).encode())
    client, fakes = orchestrator()

    assert post_turn(client, avatar_id="bom").status_code == 200
    assert fakes["kokoro"].voices[0][0] == "bf_emma"


def test_repository_stella_profile_is_valid():
    from pathlib import Path

    from app.orchestrator.profiles import load_profile

    profile = load_profile(Path("avatars"), "stella")
    assert profile is not None and profile.voice == "af_heart" and profile.gender == "female"
