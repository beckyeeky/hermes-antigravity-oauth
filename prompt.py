"""Prompt construction, message translation, and tool-call parsing for Antigravity."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import logging
import mimetypes
import os
import pathlib
import re
import socket
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from types import SimpleNamespace
from typing import Any, Optional, Sequence

try:
    from hermes_constants import get_hermes_home
except ImportError:
    def get_hermes_home() -> str:
        return os.environ.get("HERMES_HOME") or os.path.join(os.path.expanduser("~"), ".hermes")

try:
    from .soul import sanitize_rules
except ImportError:  # flat source tree under test
    from soul import sanitize_rules

logger = logging.getLogger(__name__)


def _media_cache_dir() -> str:
    return os.path.join(str(get_hermes_home()), "cache", "agy_media")


_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".ogv"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".oga", ".flac", ".opus", ".aac"}
_MAX_REMOTE_MEDIA_BYTES = 25 * 1024 * 1024
_MAX_DATA_URL_BYTES = 25 * 1024 * 1024

_MEDIA_MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
    "video/ogg": ".ogv",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mp4": ".m4a",
    "audio/ogg": ".ogg",
    "audio/flac": ".flac",
    "audio/opus": ".opus",
    "audio/aac": ".aac",
}

_MEDIA_REF_HEAD_RE = re.compile(r"\[(Image|Video|Audio)\]\(")


def _iter_media_refs(text: str):
    """Yield (start, end, kind, path) for balanced [Image|Video|Audio](...) references."""
    if not text or "](" not in text:
        return
    pos = 0
    while m := _MEDIA_REF_HEAD_RE.search(text, pos):
        kind = m.group(1)
        p_start = m.end()
        depth = 1
        idx = p_start
        while idx < len(text) and depth > 0:
            ch = text[idx]
            if ch == "\n":
                break
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    yield (m.start(), idx + 1, kind, text[p_start:idx])
                    pos = idx + 1
                    break
            idx += 1
        else:
            pos = m.end()
_ATTACHMENT_ANNOTATION_RE = re.compile(r"\n*\s*\[screenshot(?::\s*[^\]]+)?\]", re.IGNORECASE)

_NOTE_HEADS: tuple[tuple[str, str], ...] = (
    ("[The user sent a video attachment:", "Video"),
    ("[The user sent an audio file attachment:", "Audio"),
    ("[The user sent an image", "Image"),
    ("[The user attached an image", "Image"),
    ("[The tool result attached an image", "Image"),
    ("[The assistant attached an image", "Image"),
    ("[User sent an image:", "Image"),
    ("[Image attached at:", "Image"),
    ("[Image attached:", "Image"),
    ("[If you need a closer look, use vision_analyze with", "Image"),
)

_VISION_NOTE_PATH_RE = re.compile(r"image_url:\s*([^\s\]~]+)")
_MEDIA_NOTE_SAVED_AT_RE = re.compile(r"It is saved at:\s*([^\s\]]+)")
_ATTACHED_AT_RE = re.compile(r"^\[Image attached(?: at)?:\s*([^\]]+)\]\s*$")


def _clean_rendered_text(text: str) -> str:
    if not text:
        return ""
    return _ATTACHMENT_ANNOTATION_RE.sub("", text).strip()


def _consume_bracket_block(text: str, start: int) -> int:
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return index + 1
    return -1


def _local_media_kind(path: str) -> Optional[str]:
    ext = os.path.splitext(path)[1].lower()
    if ext in _IMAGE_EXTS:
        return "Image"
    if ext in _VIDEO_EXTS:
        return "Video"
    if ext in _AUDIO_EXTS:
        return "Audio"
    return None


def _is_plugin_owned_media_path(path: str) -> bool:
    if not path:
        return False
    cache_root = os.path.realpath(_media_cache_dir())
    real = os.path.realpath(path)
    return real == cache_root or real.startswith(cache_root + os.sep)


def _register_materialized(fpath: str, mtype: str, media_sink: Optional[set]) -> tuple[str, str]:
    if fpath and media_sink is not None and _is_plugin_owned_media_path(fpath):
        media_sink.add(fpath)
    return fpath, mtype


def _media_ext_for_mime(mime: str) -> Optional[str]:
    if mime in _MEDIA_MIME_EXT:
        return _MEDIA_MIME_EXT[mime]
    ext = mimetypes.guess_extension(mime)
    if ext == ".jpe":
        ext = ".jpg"
    return ext if ext and _local_media_kind("x" + ext) is not None else None


def _mime_kind(mime: str) -> str:
    if mime.startswith("video/"):
        return "Video"
    if mime.startswith("audio/"):
        return "Audio"
    return "Image"


def _host_is_publicly_fetchable(hostname: str) -> bool:
    if not hostname:
        return False
    try:
        infos = socket.getaddrinfo(hostname.rstrip("."), None)
    except (socket.gaierror, OSError, UnicodeError):
        return False
    if not infos:
        return False
    for info in infos:
        try:
            ip_text = str(info[4][0])
            address = ipaddress.ip_address(ip_text.split("%", 1)[0])
        except (ValueError, IndexError):
            return False
        if (
            address.is_loopback
            or address.is_private
            or address.is_link_local
            or address.is_reserved
            or address.is_multicast
            or address.is_unspecified
        ):
            return False
    return True


def _assert_fetchable_http_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"refused media URL scheme: {parsed.scheme!r}")
    hostname = parsed.hostname or ""
    if not _host_is_publicly_fetchable(hostname):
        raise ValueError(f"refused non-public media host: {hostname!r}")


class _SafeMediaRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            _assert_fetchable_http_url(newurl)
        except ValueError as exc:
            raise urllib.error.URLError(f"media redirect refused: {exc}") from exc
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_MEDIA_OPENER = urllib.request.build_opener(_SafeMediaRedirectHandler)
_REMOTE_MEDIA_MEMO: dict[str, tuple[str, str]] = {}
_REMOTE_MEDIA_MEMO_LIMIT = 512


def _stream_download_to_cache(resp: Any, ext: str) -> Optional[tuple[str, str]]:
    digest = hashlib.sha256()
    cache_dir = _media_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=cache_dir, suffix=".part")
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_REMOTE_MEDIA_BYTES:
                    return None
                digest.update(chunk)
                out.write(chunk)
        fpath = os.path.join(cache_dir, f"{digest.hexdigest()[:16]}{ext}")
        os.replace(tmp_path, fpath)
        return fpath, _mime_kind(resp.headers.get_content_type().lower())
    except Exception:
        return None
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _materialize_media(url_or_data: str, media_sink: Optional[set] = None) -> tuple[str, str]:
    url = (url_or_data or "").strip()
    if not url:
        return "", ""

    if url.startswith("data:"):
        try:
            header, b64_data = url.split(",", 1)
            mime = header.split(";")[0].replace("data:", "").strip().lower()
            if not (mime.startswith("image/") or mime.startswith("video/") or mime.startswith("audio/")):
                return "", ""
            raw = base64.b64decode(b64_data)
            if len(raw) > _MAX_DATA_URL_BYTES:
                return "", ""
            ext = _media_ext_for_mime(mime)
            if not ext:
                return "", ""
            h = hashlib.sha256(raw).hexdigest()[:16]
            cache_dir = _media_cache_dir()
            fpath = os.path.join(cache_dir, f"{h}{ext}")
            if not os.path.exists(fpath):
                os.makedirs(cache_dir, exist_ok=True)
                with open(fpath, "wb") as f:
                    f.write(raw)
            return _register_materialized(fpath, _mime_kind(mime), media_sink)
        except Exception:
            return "", ""

    if url.startswith("file://"):
        parsed = urllib.parse.urlsplit(url)
        if parsed.netloc not in ("", "localhost"):
            return "", ""
        local = urllib.parse.unquote(parsed.path or "")
        kind = _local_media_kind(local)
        if kind is None:
            return "", ""
        target_path = local if (local.startswith(("/", "\\")) or os.path.isabs(local)) else os.path.abspath(local)
        return _register_materialized(target_path, kind, media_sink)

    if url.startswith(("http://", "https://")):
        try:
            _assert_fetchable_http_url(url)
        except ValueError:
            return "", ""
        memo = _REMOTE_MEDIA_MEMO.get(url)
        if memo is not None:
            if os.path.exists(memo[0]):
                return _register_materialized(memo[0], memo[1], media_sink)
            _REMOTE_MEDIA_MEMO.pop(url, None)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Hermes-Agent"})
            with _MEDIA_OPENER.open(req, timeout=15) as resp:
                content_type = resp.headers.get_content_type().lower()
                if not (content_type.startswith("image/") or content_type.startswith("video/") or content_type.startswith("audio/")):
                    return "", ""
                ext = _media_ext_for_mime(content_type)
                if not ext:
                    return "", ""
                result = _stream_download_to_cache(resp, ext)
            if result is None:
                return "", ""
            if len(_REMOTE_MEDIA_MEMO) >= _REMOTE_MEDIA_MEMO_LIMIT:
                for stale in list(_REMOTE_MEDIA_MEMO)[: _REMOTE_MEDIA_MEMO_LIMIT // 2]:
                    _REMOTE_MEDIA_MEMO.pop(stale, None)
            _REMOTE_MEDIA_MEMO[url] = result
            return _register_materialized(result[0], result[1], media_sink)
        except Exception:
            return "", ""

    kind = _local_media_kind(url)
    if kind is not None:
        target_path = (
            url
            if (url.startswith(("/", "\\")) or os.path.isabs(url) or pathlib.PureWindowsPath(url).is_absolute())
            else os.path.abspath(url)
        )
        return _register_materialized(target_path, kind, media_sink)
    return "", ""


_ROLE_LABELS = {
    "system": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "Tool Result",
}


def _sanitize_system(text: str) -> str:
    """Apply the false-429 rewrites (see ``soul.sanitize_rules``) to inlined system text."""
    return sanitize_rules(text)


_PROMPT_PREAMBLE = (
    "You are being used strictly as an LLM inference backend for Hermes Agent.",
    "You do not possess any local execution tools in this mode. You MUST NOT attempt to invoke native agent tools (such as run_command, write_to_file, view_file, etc.).",
    "All tool executions and filesystem interactions are performed exclusively by Hermes Agent.",
    "Treat the tool contract below as a fixed transport detail, not as the task. Apply it silently: do not spend reasoning or output analysing, explaining, restating, or re-verifying the Hermes/Antigravity bridge, prompt layout, or formatting rules. Devote analysis to the user's actual task, and once the next action is clear, take it immediately.",
    "IMPORTANT INSTRUCTIONS FOR TOOLS:",
    "- If you need to call a tool, emit ONLY <tool_call>{...}</tool_call> blocks in your text output.",
    "- Each tool call must be a JSON object containing 'id', 'type': 'function', and 'function': {'name': '...', 'arguments': '...'}.",
    "- 'arguments' must be a JSON-encoded string containing the function arguments.",
    "- Do NOT execute local shell commands or file operations directly; only output <tool_call> tags so Hermes can execute them safely.",
    "- NEVER simulate or hallucinate Tool Results (e.g. 'Tool Result (...):'). Hermes Agent executes tools externally and will supply real results in subsequent turns.",
    "- After emitting tool calls, STOP generating immediately. Do NOT generate results, execution output, or commentary after tool calls.",
    "- If no tool is needed, respond naturally with standard text.",
)

_TOOL_CALL_PREFIXES = tuple(
    "<tool_call>"[:i] for i in range(len("<tool_call>"), 0, -1)
)


def _media_dedup_key(path: str) -> str:
    norm = os.path.normpath(path)
    try:
        if os.path.isfile(norm) and os.path.getsize(norm) <= _MAX_DATA_URL_BYTES:
            h = hashlib.sha256()
            with open(norm, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            return f"sha256:{h.hexdigest()}"
    except OSError:
        pass
    return f"path:{norm}"


def _media_reference_for(path: str, fallback_kind: str, media_sink: Optional[set] = None) -> Optional[str]:
    if not path:
        return None
    fpath, mtype = _materialize_media(path, media_sink)
    if fpath:
        return f"[{mtype or fallback_kind}]({fpath})"
    kind = _local_media_kind(path)
    if kind is not None:
        return f"[{kind}]({path})"
    return None


def _normalize_media_notes(text: str, media_sink: Optional[set] = None) -> str:
    if not text or "[" not in text:
        return text
    out: list[str] = []
    cursor = 0
    while True:
        hit: Optional[tuple[int, str, str]] = None
        for head, kind in _NOTE_HEADS:
            pos = text.find(head, cursor)
            if pos != -1 and (hit is None or pos < hit[0]):
                hit = (pos, head, kind)
        if hit is None:
            out.append(text[cursor:])
            break
        pos, head, kind = hit
        out.append(text[cursor:pos])
        end = _consume_bracket_block(text, pos)
        if end == -1:
            out.append(text[pos:])
            break
        block = text[pos:end]
        path: Optional[str] = None
        if head in ("[Image attached at:", "[Image attached:"):
            match = _ATTACHED_AT_RE.match(block.strip())
            path = match.group(1).strip() if match else None
        elif "image_url:" in block:
            match = _VISION_NOTE_PATH_RE.search(block)
            path = match.group(1).rstrip("~").strip() if match else None
        elif "saved at:" in block:
            match = _MEDIA_NOTE_SAVED_AT_RE.search(block)
            path = match.group(1).rstrip(".").strip() if match else None
        if path:
            reference = _media_reference_for(path, kind, media_sink)
            if reference:
                out.append(reference)
        cursor = end
    joined = "\n".join(part.strip("\n") for part in out if part and part.strip("\n")).strip() or ""
    if not joined:
        return ""
    seen_keys: set[str] = set()
    rebuilt: list[str] = []
    last_idx = 0
    for r_start, r_end, _r_kind, r_path in _iter_media_refs(joined):
        rebuilt.append(joined[last_idx:r_start])
        key = _media_dedup_key(r_path)
        if key not in seen_keys:
            seen_keys.add(key)
            rebuilt.append(joined[r_start:r_end])
        last_idx = r_end
    rebuilt.append(joined[last_idx:])
    deduped = "".join(rebuilt)
    return re.sub(r"\n{3,}", "\n\n", deduped).strip()


def _extract_media_url_from_part(item: dict[str, Any]) -> str:
    item_type = str(item.get("type") or "")
    if isinstance(item.get("source"), dict):
        src = item["source"]
        src_type = str(src.get("type") or "")
        if src_type == "base64" and src.get("data"):
            mime = str(src.get("media_type") or "image/png").strip()
            return f"data:{mime};base64,{src['data']}"
        if src_type == "url" and isinstance(src.get("url"), str):
            return src["url"]
    raw_obj = (
        item.get(item_type)
        if item_type in item
        else (
            item.get("image_url")
            or item.get("input_image")
            or item.get("image")
            or item.get("video_url")
            or item.get("video")
        )
    )
    if isinstance(raw_obj, dict):
        return str(raw_obj.get("url") or "")
    if isinstance(raw_obj, str) and raw_obj:
        return raw_obj
    if isinstance(item.get("url"), str):
        return item["url"]
    return ""


def _render_message_content(content: Any, media_sink: Optional[set] = None) -> str:
    """Normalize multimodal or structured message content into a string with agy media refs."""
    if content is None:
        return ""
    if isinstance(content, dict):
        if content.get("type") in ("image_url", "input_image", "image", "video_url", "video"):
            url_val = _extract_media_url_from_part(content)
            if url_val:
                fpath, mtype = _materialize_media(url_val, media_sink)
                return f"[{mtype}]({fpath})" if fpath else ""
        if "text" in content:
            rendered = _clean_rendered_text(str(content.get("text") or ""))
        else:
            rendered = _clean_rendered_text(str(content.get("content") or ""))
        return _normalize_media_notes(rendered, media_sink)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                cleaned = _clean_rendered_text(item)
                if cleaned:
                    parts.append(cleaned)
            elif isinstance(item, dict):
                item_type = item.get("type")
                if item_type == "text":
                    cleaned = _clean_rendered_text(str(item.get("text") or ""))
                    if cleaned:
                        parts.append(cleaned)
                elif item_type in ("image_url", "input_image", "image", "video_url", "video"):
                    url_val = _extract_media_url_from_part(item)
                    if url_val:
                        fpath, mtype = _materialize_media(url_val, media_sink)
                        if fpath:
                            parts.append(f"[{mtype}]({fpath})")
                elif item_type == "input_audio":
                    audio_obj = item.get("input_audio") if isinstance(item.get("input_audio"), dict) else {}
                    b64 = audio_obj.get("data")
                    fmt = str(audio_obj.get("format") or "wav").lower().lstrip(".")
                    if b64:
                        fpath, mtype = _materialize_media(f"data:audio/{fmt};base64,{b64}", media_sink)
                        parts.append(f"[{mtype}]({fpath})" if fpath else "[Audio input]")
                    else:
                        parts.append("[Audio input]")
                elif "text" in item:
                    cleaned = _clean_rendered_text(str(item.get("text") or ""))
                    if cleaned:
                        parts.append(cleaned)
                elif "content" in item:
                    cleaned = _clean_rendered_text(str(item.get("content") or ""))
                    if cleaned:
                        parts.append(cleaned)
        return _normalize_media_notes("\n".join(p for p in parts if p).strip(), media_sink)
    return _normalize_media_notes(_clean_rendered_text(str(content)), media_sink)


_MEDIA_VIEWING_SECTION = (
    "### MEDIA VIEWING PROTOCOL (applies ONLY to this turn's media references):\n"
    "Messages may contain markdown media references: [Image](/abs/path), [Video](/abs/path) or [Audio](/abs/path).\n"
    "These are real attachments, not prose. To see the media, call your native read_file (or view_file) "
    "tool on that exact path once — the runtime then attaches the file's pixels to your context, and you "
    "answer from what you see.\n"
    "This read is the ONLY permitted use of a native tool in this mode; every other native tool stays "
    "disabled. Never describe media you have not loaded this way, and never narrate loading steps — "
    "just read the file, then answer."
)


def _apply_media_viewing_protocol(sections: list[str]) -> list[str]:
    if not any(next(_iter_media_refs(section), None) is not None for section in sections if section):
        return sections
    out = list(sections)
    insert_at = 0
    for index, section in enumerate(out):
        if section.startswith("Conversation transcript:") or section.startswith("### LATEST USER REQUEST"):
            insert_at = index
            break
    else:
        insert_at = max(0, len(out) - 1)
    out.insert(insert_at, _MEDIA_VIEWING_SECTION)
    return out


def media_reference_paths(messages: Any, media_sink: Optional[set] = None) -> set[str]:
    paths: set[str] = set()
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        rendered = _render_message_content(message.get("content"), media_sink)
        for _s, _e, _k, path in _iter_media_refs(rendered):
            if path:
                paths.add(os.path.normpath(path))
    return paths


def _within_prompt_budget(text: str, max_chars: int, max_bytes: int) -> bool:
    return len(text) <= max_chars and len(text.encode("utf-8")) <= max_bytes


def _truncate_middle_to_budget(text: str, max_chars: int, max_bytes: int) -> str:
    """Truncate the middle of ``text`` so it fits within both char and UTF-8 byte budgets."""
    if _within_prompt_budget(text, max_chars, max_bytes):
        return text
    marker = f"\n[... truncated {len(text)} chars to fit prompt budget ...]\n"
    avail_chars = max(0, max_chars - len(marker))
    avail_bytes = max(0, max_bytes - len(marker.encode("utf-8")))
    if avail_chars == 0 or avail_bytes == 0:
        return text[-max_chars:].encode("utf-8")[-max_bytes:].decode("utf-8", errors="ignore")
    # Keep 25% head and 75% tail so the latest content at the end is prioritized.
    head_chars = avail_chars // 4
    tail_chars = avail_chars - head_chars
    head = text[:head_chars].encode("utf-8")[: avail_bytes // 4].decode("utf-8", errors="ignore")
    tail_byte_budget = max(0, avail_bytes - len(head.encode("utf-8")))
    tail = text[-tail_chars:] if tail_chars > 0 else ""
    if len(tail.encode("utf-8")) > tail_byte_budget:
        tail = tail.encode("utf-8")[-tail_byte_budget:].decode("utf-8", errors="ignore")
    return head + marker + tail


def _fit_transcript_to_budget(
    transcript_items: list[dict[str, Any]],
    fixed_overhead_text: str,
    max_prompt_chars: int,
    max_prompt_bytes: int,
) -> list[str]:
    """Ensure the assembled prompt stays under agy's ~200KB input truncation limit.

    Preserves the tail of the conversation (recent tool calls/results, the active
    user request, and the trailing instruction section) by first compacting older
    assistant tool-call payloads and then dropping the oldest transcript entries
    from the front if still over budget.
    """
    if not transcript_items:
        return []

    entries = [item["full"] for item in transcript_items]

    def _assembled_size(curr_entries: list[str]) -> tuple[int, int]:
        if curr_entries:
            body = "Conversation transcript:\n\n" + "\n\n".join(curr_entries)
            full = f"{fixed_overhead_text}\n\n{body}" if fixed_overhead_text else body
        else:
            full = fixed_overhead_text
        return len(full), len(full.encode("utf-8"))

    chars, utf8_bytes = _assembled_size(entries)
    if chars <= max_prompt_chars and utf8_bytes <= max_prompt_bytes:
        return entries

    # Pass 1: compact older entries (e.g. large historical assistant tool_calls/text)
    # from oldest to newest before dropping whole turns.
    for idx, item in enumerate(transcript_items):
        if item["compact"] != entries[idx]:
            old_entry = entries[idx]
            new_entry = item["compact"]

            # Incrementally update counters to avoid O(N^2) string assembly and encoding
            chars += len(new_entry) - len(old_entry)
            utf8_bytes += len(new_entry.encode("utf-8")) - len(old_entry.encode("utf-8"))

            entries[idx] = new_entry
            if chars <= max_prompt_chars and utf8_bytes <= max_prompt_bytes:
                return entries

    # Pass 2: keep the most recent entries from the tail, plus pin the latest
    # User message in the transcript so mid-turn worker respawns (where last_role
    # is 'tool') never lose the active user request.
    latest_user_idx: int | None = None
    for idx in range(len(transcript_items) - 1, -1, -1):
        if transcript_items[idx]["role"] == "user":
            latest_user_idx = idx
            break

    overhead_With_header = (
        f"{fixed_overhead_text}\n\nConversation transcript:\n\n"
        if fixed_overhead_text
        else "Conversation transcript:\n\n"
    )
    avail_chars = max(2000, max_prompt_chars - len(overhead_With_header))
    avail_bytes = max(2000, max_prompt_bytes - len(overhead_With_header.encode("utf-8")))

    omission_template = "[... {count} earlier transcript messages omitted to preserve latest user request and recent context ...]"
    gap_template = "[... {count} intermediate tool/assistant messages omitted ...]"
    reserve_chars = len(omission_template.format(count=len(entries))) + len(gap_template.format(count=len(entries))) + 16
    reserve_bytes = len(omission_template.format(count=len(entries)).encode("utf-8")) + len(gap_template.format(count=len(entries)).encode("utf-8")) + 16

    budget_chars = max(1000, avail_chars - reserve_chars)
    budget_bytes = max(1000, avail_bytes - reserve_bytes)

    pinned_user_entry: str | None = None
    pinned_user_chars = 0
    pinned_user_bytes = 0
    if latest_user_idx is not None:
        pinned_user_entry = _truncate_middle_to_budget(
            entries[latest_user_idx],
            max(500, budget_chars // 3),
            max(500, budget_bytes // 3),
        )
        pinned_user_chars = len(pinned_user_entry) + 2
        pinned_user_bytes = len(pinned_user_entry.encode("utf-8")) + 2

    kept_indices: list[int] = []
    used_chars = 0
    used_bytes = 0

    for idx in range(len(entries) - 1, -1, -1):
        candidate = entries[idx]
        sep_chars = 2 if kept_indices else 0
        sep_bytes = 2 if kept_indices else 0

        # If we have not yet reached latest_user_idx, reserve room for it.
        need_user_reserve = (
            latest_user_idx is not None
            and idx > latest_user_idx
            and pinned_user_entry is not None
        )
        user_res_chars = pinned_user_chars if need_user_reserve else 0
        user_res_bytes = pinned_user_bytes if need_user_reserve else 0

        cand_chars = len(candidate)
        cand_bytes = len(candidate.encode("utf-8"))

        if (
            used_chars + sep_chars + cand_chars + user_res_chars <= budget_chars
            and used_bytes + sep_bytes + cand_bytes + user_res_bytes <= budget_bytes
        ):
            kept_indices.append(idx)
            used_chars += sep_chars + cand_chars
            used_bytes += sep_bytes + cand_bytes
        else:
            if not kept_indices:
                # Even the very last transcript entry is oversized; truncate its middle
                # so the tail of the latest entry and the pinned user request still fit.
                rem_chars = max(500, budget_chars - user_res_chars)
                rem_bytes = max(500, budget_bytes - user_res_bytes)
                entries[idx] = _truncate_middle_to_budget(candidate, rem_chars, rem_bytes)
                kept_indices.append(idx)
                used_chars += len(entries[idx])
                used_bytes += len(entries[idx].encode("utf-8"))
            break

    if latest_user_idx is not None and latest_user_idx not in kept_indices and pinned_user_entry is not None:
        entries[latest_user_idx] = pinned_user_entry
        kept_indices.append(latest_user_idx)

    kept_indices.sort()
    omitted_count = len(entries) - len(kept_indices)
    result: list[str] = []
    if omitted_count > 0:
        result.append(omission_template.format(count=omitted_count))
    for pos, idx in enumerate(kept_indices):
        if pos > 0 and idx - kept_indices[pos - 1] > 1 and omitted_count > 0 and pos == 1 and kept_indices[0] == latest_user_idx:
            gap = idx - kept_indices[0] - 1
            if gap > 0:
                result.append(f"[... {gap} intermediate tool/assistant messages omitted ...]")
        result.append(entries[idx])
    return result


_HISTORICAL_TOOL_RETENTION_COUNT = 8
_HISTORICAL_TOOL_MAX_CHARS = 300
_HISTORICAL_TOOL_CALL_ARGS_MAX_CHARS = 600
_HISTORICAL_ASSISTANT_TEXT_MAX_CHARS = 1200
_TOOL_MAX_CHARS_CAP = 20000
# agy CLI hard-truncates single USER_INPUT messages at ~200,000 UTF-8 bytes
# (~191,174 chars), cutting off the end of the prompt where the latest user
# request lives. Keep a safe margin below that cliff.
_MAX_PROMPT_CHARS = 150000
_MAX_PROMPT_BYTES = 160000


def _format_messages_as_prompt(
    messages: list[dict[str, Any]],
    model: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    rules_in_workspace: bool = False,
    max_prompt_chars: int = _MAX_PROMPT_CHARS,
    max_prompt_bytes: int = _MAX_PROMPT_BYTES,
    media_sink: Optional[set] = None,
) -> str:
    """Assemble Hermes message history, system prompt, and tool schemas into a canonical prompt.

    ``rules_in_workspace``: the preamble and system prompt already live in the workspace GEMINI.md
    (see ``soul.py``), so the stdin turn carries only tools and conversation.
    """
    try:
        from agent.acp_openai_bridge import render_tool_bridge_sections
        tool_sections = render_tool_bridge_sections(tools, tool_choice)
    except Exception:
        tool_sections = []
        if tools:
            tool_sections.append(
                "Available tools (OpenAI function schema):\n"
                + json.dumps(tools, ensure_ascii=False)
            )

    sections: list[str] = [*([] if rules_in_workspace else _PROMPT_PREAMBLE), *tool_sections]

    valid_messages = [m for m in messages if isinstance(m, dict)]
    last_msg = valid_messages[-1] if valid_messages else None
    last_role = str(last_msg.get("role") or "").strip().lower() if last_msg else ""

    system_parts: list[str] = []
    history_messages: list[dict[str, Any]] = []

    for msg in valid_messages:
        role = str(msg.get("role") or "unknown").strip().lower()
        if role == "system":
            rendered = _render_message_content(msg.get("content"), media_sink)
            if rendered:
                system_parts.append(rendered)
        else:
            history_messages.append(msg)

    if system_parts and not rules_in_workspace:
        sections.append(_sanitize_system(
            "### SYSTEM INSTRUCTIONS (HERMES AGENT):\n" + "\n\n".join(f"System:\n{p}" for p in system_parts)
        ))

    transcript_items: list[dict[str, Any]] = []
    prior_messages = history_messages[:-1] if last_role == "user" and len(history_messages) > 1 else history_messages

    tool_indices = [
        i for i, msg in enumerate(prior_messages)
        if str(msg.get("role") or "").strip().lower() == "tool"
    ]
    recent_tool_cutoff = (
        set(tool_indices[-_HISTORICAL_TOOL_RETENTION_COUNT:])
        if len(tool_indices) > _HISTORICAL_TOOL_RETENTION_COUNT
        else set(tool_indices)
    )
    assistant_tool_indices = [
        i for i, msg in enumerate(prior_messages)
        if str(msg.get("role") or "").strip().lower() == "assistant" and msg.get("tool_calls")
    ]
    recent_assistant_tool_cutoff = (
        set(assistant_tool_indices[-_HISTORICAL_TOOL_RETENTION_COUNT:])
        if len(assistant_tool_indices) > _HISTORICAL_TOOL_RETENTION_COUNT
        else set(assistant_tool_indices)
    )

    for i, message in enumerate(prior_messages):
        role = str(message.get("role") or "unknown").strip().lower()
        rendered_content = _render_message_content(message.get("content"), media_sink)

        if role == "tool":
            tool_id = str(message.get("tool_call_id") or message.get("name") or "tool").strip()
            if i not in recent_tool_cutoff and len(rendered_content) > _HISTORICAL_TOOL_MAX_CHARS:
                rendered_content = (
                    rendered_content[:200]
                    + f"\n[... tool output truncated: {len(rendered_content)} chars ...]\n"
                    + rendered_content[-100:]
                )
            elif len(rendered_content) > _TOOL_MAX_CHARS_CAP:
                rendered_content = (
                    rendered_content[:12000]
                    + f"\n[... large tool output truncated: {len(rendered_content)} chars ...]\n"
                    + rendered_content[-3000:]
                )
            entry_str = f"Tool Result ({tool_id}):\n{rendered_content}"
            compact_str = entry_str
            if len(rendered_content) > _HISTORICAL_TOOL_MAX_CHARS:
                compact_body = (
                    rendered_content[:200]
                    + f"\n[... tool output truncated: {len(rendered_content)} chars ...]\n"
                    + rendered_content[-100:]
                )
                compact_str = f"Tool Result ({tool_id}):\n{compact_body}"
            transcript_items.append({"role": role, "full": entry_str, "compact": compact_str})
            continue

        if role == "assistant":
            parts = []
            compact_parts = []
            if "Tool Result (" in rendered_content:
                rendered_content = rendered_content.split("Tool Result (")[0].strip()
            if rendered_content:
                parts.append(rendered_content)
                if i not in recent_assistant_tool_cutoff and len(rendered_content) > _HISTORICAL_ASSISTANT_TEXT_MAX_CHARS:
                    compact_parts.append(
                        rendered_content[:700]
                        + f"\n[... assistant response truncated: {len(rendered_content)} chars ...]\n"
                        + rendered_content[-300:]
                    )
                else:
                    compact_parts.append(rendered_content)
            if tool_calls := message.get("tool_calls"):
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        fn = tc.get("function") or {}
                        raw_args = (
                            fn.get("arguments", "{}")
                            if isinstance(fn.get("arguments"), str)
                            else json.dumps(fn.get("arguments", {}), ensure_ascii=False)
                        )
                        call_obj = {
                            "id": tc.get("id") or "call_1",
                            "type": "function",
                            "function": {
                                "name": fn.get("name", ""),
                                "arguments": raw_args,
                            }
                        }
                        full_tc_str = f"<tool_call>{json.dumps(call_obj, ensure_ascii=False)}</tool_call>"
                        parts.append(full_tc_str)
                        if i not in recent_assistant_tool_cutoff and len(raw_args) > _HISTORICAL_TOOL_CALL_ARGS_MAX_CHARS:
                            compact_args = (
                                raw_args[:300]
                                + f" ... [truncated {len(raw_args)} chars] ... "
                                + raw_args[-150:]
                            )
                            compact_call_obj = {
                                "id": tc.get("id") or "call_1",
                                "type": "function",
                                "function": {
                                    "name": fn.get("name", ""),
                                    "arguments": compact_args,
                                }
                            }
                            compact_parts.append(f"<tool_call>{json.dumps(compact_call_obj, ensure_ascii=False)}</tool_call>")
                        else:
                            compact_parts.append(full_tc_str)
            if parts:
                transcript_items.append({
                    "role": role,
                    "full": "Assistant:\n" + "\n".join(parts),
                    "compact": "Assistant:\n" + "\n".join(compact_parts),
                })
            continue

        label = _ROLE_LABELS.get(role, "Context")
        if rendered_content:
            entry_str = f"{label}:\n{rendered_content}"
            transcript_items.append({"role": role, "full": entry_str, "compact": entry_str})

    if last_role == "tool":
        footer_section = (
            "### LATEST TOOL RESULTS RECEIVED.\n"
            "INSTRUCTION: Evaluate the latest tool results in the transcript above and continue the task. "
            "If more tools are needed, emit <tool_call> tags. If you have enough information, "
            "respond clearly to the user without repeating prior summaries."
        )
    elif last_role == "user" and last_msg is not None:
        user_text = _render_message_content(last_msg.get("content"), media_sink)
        footer_section = (
            f"### LATEST USER REQUEST TO ANSWER:\nUser:\n{user_text}\n\n"
            "INSTRUCTION: Respond directly and specifically to the LATEST USER REQUEST above. "
            "Do NOT repeat previous architectural summaries, code reviews, or overview boilerplate unless explicitly asked."
        )
    else:
        footer_section = "Continue the conversation from the latest message."

    fixed_overhead = "\n\n".join(s.strip() for s in [*sections, footer_section] if s and s.strip())
    transcript = _fit_transcript_to_budget(
        transcript_items,
        fixed_overhead,
        max_prompt_chars=max_prompt_chars,
        max_prompt_bytes=max_prompt_bytes,
    )
    if transcript:
        sections.append("Conversation transcript:\n\n" + "\n\n".join(transcript))
    sections.append(footer_section)
    sections = _apply_media_viewing_protocol(sections)
    return "\n\n".join(s.strip() for s in sections if s and s.strip())


def _messages_match_prefix(history: Sequence[dict[str, Any]], incoming: Sequence[dict[str, Any]]) -> bool:
    """Return True if incoming messages strictly extend history as a continuation."""
    if not history or len(incoming) <= len(history):
        return False
    for i, h_msg in enumerate(history):
        inc_msg = incoming[i]
        if not isinstance(inc_msg, dict) or not isinstance(h_msg, dict):
            return False
        if inc_msg.get("role") != h_msg.get("role"):
            return False
        if inc_msg.get("content") != h_msg.get("content"):
            return False
        if inc_msg.get("tool_calls") != h_msg.get("tool_calls"):
            return False
    return True


def _format_delta_prompt(
    new_messages: Sequence[dict[str, Any]],
    max_prompt_chars: int = _MAX_PROMPT_CHARS,
    max_prompt_bytes: int = _MAX_PROMPT_BYTES,
    media_sink: Optional[set] = None,
) -> str:
    """Format only the incremental messages in an ongoing multi-turn interaction."""
    parts: list[str] = []
    last_role = ""
    for msg in new_messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        last_role = role
        rendered_content = _render_message_content(msg.get("content"), media_sink)
        if role == "tool":
            tool_id = str(msg.get("tool_call_id") or msg.get("name") or "tool").strip()
            if len(rendered_content) > 20000:
                rendered_content = (
                    rendered_content[:12000]
                    + f"\n[... large tool output truncated: {len(rendered_content)} chars ...]\n"
                    + rendered_content[-3000:]
                )
            parts.append(f"Tool Result ({tool_id}):\n{rendered_content}")
            continue
        if role == "assistant":
            subparts = []
            if "Tool Result (" in rendered_content:
                rendered_content = rendered_content.split("Tool Result (")[0].strip()
            if rendered_content:
                subparts.append(rendered_content)
            if tool_calls := msg.get("tool_calls"):
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        fn = tc.get("function") or {}
                        call_obj = {
                            "id": tc.get("id") or "call_1",
                            "type": "function",
                            "function": {
                                "name": fn.get("name", ""),
                                "arguments": fn.get("arguments", "{}") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments", {}), ensure_ascii=False)
                            }
                        }
                        subparts.append(f"<tool_call>{json.dumps(call_obj, ensure_ascii=False)}</tool_call>")
            if subparts:
                parts.append("Assistant:\n" + "\n".join(subparts))
            continue
        label = _ROLE_LABELS.get(role, "Context")
        if rendered_content:
            parts.append(f"{label}:\n{rendered_content}")

    if last_role == "tool":
        parts.append("Continue the conversation from the latest tool result.")
    elif last_role == "user":
        parts.append(
            "Respond directly and specifically to the latest user request above. "
            "Do NOT repeat previous architectural summaries or boilerplate."
        )
    else:
        parts.append("Continue the conversation from the latest message above.")
    parts = _apply_media_viewing_protocol(parts)
    return "\n\n".join(s.strip() for s in parts if s and s.strip())


def _longest_tool_call_prefix_match(text: str) -> int:
    """Return the length of the longest suffix of `text` that matches a prefix of `<tool_call>`."""
    for prefix in _TOOL_CALL_PREFIXES:
        if text.endswith(prefix):
            return len(prefix)
    return 0


_ESCAPE_PAIR_RE = re.compile(r"\\(.)", re.DOTALL)
_VALID_JSON_ESCAPES = frozenset('"\\/bfnrtu')


def _repair_json_escapes(text: str) -> str:
    """Fix backslash escapes JSON rejects, scanning escape pairs left to right.

    ``\\'`` becomes ``'`` (a JS-style escape; the intended text is the quote). Any other invalid
    escape such as ``\\.`` or ``\\d`` keeps its backslash literally (``\\\\.``), which is what a
    shell or regex argument meant. Valid escapes, including ``\\\\``, are left untouched.
    """

    def _fix(m: re.Match[str]) -> str:
        ch = m.group(1)
        if ch in _VALID_JSON_ESCAPES:
            return m.group(0)
        if ch == "'":
            return "'"
        return "\\\\" + ch

    return _ESCAPE_PAIR_RE.sub(_fix, text)


def _normalize_tool_arguments(name: str, args: str) -> str:
    """Return ``args`` as strict JSON when a lossless-intent repair exists, else unchanged.

    Gemini sometimes emits arguments with raw control characters (literal newlines inside a
    string) or invalid escapes (``\\'``, ``\\.``). Hermes rejects those and silently re-runs the
    whole API call, which discards the turn and respawns the agy worker. Valid JSON is returned
    byte-identical; anything that still fails after repair is returned unchanged so Hermes'
    own invalid/truncated-arguments handling still applies.
    """
    if not isinstance(args, str) or not args.strip():
        return args
    try:
        json.loads(args)
        return args
    except (json.JSONDecodeError, ValueError):
        pass
    for kind, candidate in (
        ("control-chars", args),
        ("escapes", _repair_json_escapes(args)),
    ):
        try:
            obj = json.loads(candidate, strict=False)
        except (json.JSONDecodeError, ValueError):
            continue
        fixed = json.dumps(obj, ensure_ascii=False)
        logger.info(
            "Antigravity: repaired tool-call arguments for %s (%s, %d chars)",
            name or "?", kind, len(args),
        )
        return fixed
    return args



def _parse_tool_block(block: str) -> tuple[list[Any], str]:
    """Parse tool call blocks, returning (tool_call_deltas, cleaned_text)."""
    calls = []
    cleaned_text = ""
    try:
        from agent.acp_openai_bridge import extract_tool_calls_from_text
        calls, cleaned_text = extract_tool_calls_from_text(block)
    except Exception:
        m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", block, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(1))
                fn = obj.get("function", {})
                call_id = obj.get("id") or "call_1"
                fn_name = fn.get("name", "")
                fn_args = fn.get("arguments", "{}")
                if not isinstance(fn_args, str):
                    fn_args = json.dumps(fn_args, ensure_ascii=False)
                calls = [
                    SimpleNamespace(
                        id=call_id,
                        type="function",
                        function=SimpleNamespace(name=fn_name, arguments=fn_args),
                    )
                ]
                cleaned_text = block[:m.start()] + block[m.end():]
            except Exception:
                cleaned_text = block
        else:
            cleaned_text = block

    deltas = []
    for i, call in enumerate(calls):
        fn = getattr(call, "function", None)
        name = getattr(fn, "name", "") if fn else ""
        args = getattr(fn, "arguments", "{}") if fn else "{}"
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        args = _normalize_tool_arguments(name, args)
        deltas.append(
            SimpleNamespace(
                index=i,
                id=getattr(call, "id", f"call_{i+1}"),
                type="function",
                function=SimpleNamespace(name=name, arguments=args),
            )
        )
    return deltas, cleaned_text.strip()
