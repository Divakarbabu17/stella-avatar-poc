"""Avatar profiles: avatars/<id>/profile.json fixes how each avatar sounds.

The browser chooses an avatar, never a voice. The orchestrator reads the avatar's
profile and sends that voice to Kokoro and that avatar ID to MuseTalk in the same
turn, so a face and its voice always match.

    {
      "display_name": "Arjun",
      "gender": "male",
      "voice": "am_michael",
      "speed": 1.0,
      "language": "en-US",
      "system_prompt": "You are Arjun, a friendly voice assistant. ..."   (optional)
    }

Checks (an avatar whose profile fails them is not offered):
  - voice is an English Kokoro voice ID (a* = American, b* = British);
  - the voice's second letter matches gender (f = female, m = male);
  - language, if given, matches the voice's accent;
  - speed is between 0.5 and 2.0.

Whether the voice file itself is available to Kokoro (offline servers need it
pre-downloaded) is checked by Kokoro on first use; see avatars/README.md.
"""

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from ..services import InvalidInputError
from ..services.kokoro import validate_voice

logger = logging.getLogger("stella.profiles")

PROFILE_FILE = "profile.json"
GENDER_LETTER = {"female": "f", "male": "m"}
LANGUAGE_BY_PREFIX = {"a": "en-US", "b": "en-GB"}
MAX_SYSTEM_PROMPT_CHARS = 4000


class ProfileError(ValueError):
    """profile.json exists but is unreadable or breaks a rule."""


@dataclass(frozen=True)
class AvatarProfile:
    avatar_id: str
    display_name: str
    gender: str
    voice: str
    speed: float
    language: str
    system_prompt: str | None = None

    def public(self) -> dict:
        """What the browser may see (the system prompt stays on the server)."""
        body = asdict(self)
        body.pop("system_prompt")
        return body


def parse_profile(avatar_id: str, data) -> AvatarProfile:
    if not isinstance(data, dict):
        raise ProfileError("profile.json must contain a JSON object.")

    gender = str(data.get("gender", "")).strip().lower()
    if gender not in GENDER_LETTER:
        raise ProfileError(f"gender must be 'female' or 'male', not {data.get('gender')!r}.")

    try:
        voice = validate_voice(str(data.get("voice", "")))
    except InvalidInputError as error:
        raise ProfileError(str(error)) from error
    if voice[1] != GENDER_LETTER[gender]:
        kind = "female" if voice[1] == "f" else "male"
        raise ProfileError(f"voice '{voice}' is a {kind} voice, but the avatar's gender is {gender}.")

    accent = LANGUAGE_BY_PREFIX[voice[0]]
    language = str(data.get("language") or accent).strip()
    if language != accent:
        raise ProfileError(f"voice '{voice}' speaks {accent}, but language is {language!r}.")

    try:
        speed = float(data.get("speed", 1.0))
    except (TypeError, ValueError) as error:
        raise ProfileError(f"speed must be a number, not {data.get('speed')!r}.") from error
    if not 0.5 <= speed <= 2.0:
        raise ProfileError(f"speed must be between 0.5 and 2.0, not {speed}.")

    display_name = str(data.get("display_name") or avatar_id.replace("-", " ").replace("_", " ").title()).strip()
    system_prompt = data.get("system_prompt")
    if system_prompt is not None:
        system_prompt = str(system_prompt).strip() or None
        if system_prompt and len(system_prompt) > MAX_SYSTEM_PROMPT_CHARS:
            raise ProfileError(f"system_prompt is longer than {MAX_SYSTEM_PROMPT_CHARS} characters.")

    return AvatarProfile(avatar_id, display_name[:64], gender, voice, speed, language, system_prompt)


def load_profile(avatars_dir: Path, avatar_id: str) -> AvatarProfile | None:
    """The avatar's profile, None if it has no profile.json. Raises ProfileError if invalid."""
    path = avatars_dir / avatar_id / PROFILE_FILE
    if not path.is_file():
        return None
    try:
        # utf-8-sig: tolerate a BOM (files saved by Windows PowerShell 5.1 / Notepad).
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ProfileError(f"cannot read {PROFILE_FILE}: {error}") from error
    return parse_profile(avatar_id, data)


def check_all(avatars_dir: Path, avatar_ids: list[str]) -> None:
    """Log the profile of every avatar at startup, so mistakes show in the logs at once."""
    for avatar_id in avatar_ids:
        try:
            profile = load_profile(avatars_dir, avatar_id)
        except ProfileError as error:
            logger.warning("Avatar %s is NOT offered: invalid %s: %s", avatar_id, PROFILE_FILE, error)
            continue
        if profile is None:
            logger.warning("Avatar %s has no %s; its voice is not fixed (the browser's voice choice is used).",
                           avatar_id, PROFILE_FILE)
        else:
            logger.info("Avatar %s: %s, %s voice %s (%s, speed %s)", avatar_id, profile.display_name,
                        profile.gender, profile.voice, profile.language, profile.speed)
