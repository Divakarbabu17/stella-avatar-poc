# Stella avatar

The folder name (`stella`) is the avatar ID (`MUSETALK_AVATAR_ID` in `.env`;
the same value is passed to the musetalk service). IDs: lowercase letters,
digits, `-` and `_`.

## Files

| File | Used by | Required |
|---|---|---|
| `reference.mp4` | musetalk service | One of these two. A video is recommended. |
| `reference.png` / `reference.jpg` | musetalk service | Used only if there is no video. |
| `idle.png` / `idle.jpg` / `idle.webp` | Web page, shown while idle/processing | Optional |
| `profile.json` | Orchestrator: name, voice and speed for this avatar | Recommended (in git) |

## Voice profile (`profile.json`)

The page lets users choose an avatar, never a voice. The orchestrator reads the
chosen avatar's `profile.json`, sends its voice to Kokoro and the same avatar ID to
MuseTalk, so the face and the voice always match.

```json
{
  "display_name": "Stella",
  "gender": "female",
  "voice": "af_heart",
  "speed": 1.0,
  "language": "en-US"
}
```

| Field | Rule |
|---|---|
| `gender` | `female` or `male` |
| `voice` | Kokoro English voice. The second letter must match `gender`: `af_*`/`bf_*` female, `am_*`/`bm_*` male (e.g. `af_heart`, `am_michael`, `bf_emma`, `bm_george`) |
| `language` | Optional. `en-US` for `a*` voices, `en-GB` for `b*` voices |
| `speed` | Optional, 0.5 to 2.0 (default 1.0) |
| `display_name` | Optional. Shown in the page (default: the folder name) |
| `system_prompt` | Optional. The persona Qwen3 uses for this avatar (e.g. "You are Arjun, ..."). Default: the built-in Stella prompt |

An avatar whose `profile.json` breaks a rule is not offered, and the orchestrator
log says why (`docker compose logs orchestrator`). An avatar without a
`profile.json` still works the old way: the page shows a voice list.

**Offline servers:** Kokoro downloads a voice (~0.5 MB) the first time it is used.
On a server without internet access (`HF_HUB_OFFLINE=1`), download every voice
named in a profile while the server is still online, for example:

```
docker compose -f compose.gpu.yaml exec kokoro python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('hexgrad/Kokoro-82M', 'voices/am_michael.pt', cache_dir='/app/models/huggingface'))"
```

MuseTalk looks for `reference.mp4`, `.mov`, `.mkv`, `.avi`, then `.png`, `.jpg`,
`.jpeg`, in that order.

## What the official MuseTalk code supports

- **Video** (`.mp4/.mov/.mkv/.avi`): the real-time pipeline extracts every frame
  and loops them forward and backward while Stella speaks, so subtle natural
  head motion and blinking carry over. The service re-encodes it to **25 fps**,
  the frame rate MuseTalk was trained on.
- **Image** (`.png/.jpg`): supported by MuseTalk (as a one-frame sequence), but
  only the mouth region moves, so the result looks static.

## Recommended reference video

- 5-15 seconds, one person, face clearly visible and roughly frontal.
- Neutral expression, mouth closed or relaxed, little head movement.
- Even lighting; no hands, microphones or hair covering the mouth or jaw.
- 720p or 1080p. MuseTalk generates the face region at 256 x 256 and blends it
  back into the frame.
- Use footage of a person who has consented to being used as Stella.

## Replacing the avatar

1. Put the new `reference.mp4` (or `.png`) in this folder.
2. Restart the service: `docker compose restart musetalk`.
   The service fingerprints the reference file and re-prepares the avatar
   automatically when it changes (face detection, masks and latents, typically
   tens of seconds on a GPU).
3. Optionally put a matching `idle.png` here. If you don't, the page shows a
   neutral placeholder.

To add another avatar, create `avatars/<new-id>/` with its own `reference.mp4`,
`idle.png` and `profile.json`, then restart the orchestrator. It appears in the
page's Avatar list; users switch between avatars there. `MUSETALK_AVATAR_ID`
only sets the default avatar (the one MuseTalk prepares at startup; others are
prepared on their first use, which takes about as long as the first start).
