"""Make GPT-SoVITS TTS sound more emotional.

GPT-SoVITS does not expose an "emotion" switch.  Its emotion is mainly carried
by the reference audio, with temperature/speed adding nuance.  This plugin
patches the AstrBot GSV provider so each reply chooses a matching reference
audio and a small prosody profile.

It also exposes an LLM tool (``speak``) so the model itself can decide, from the
conversation context, when a line is worth saying out loud instead of relying on
a random TTS trigger probability.  When the model stays quiet, a deterministic
fallback speaks short, emotionally loaded replies on its own so the voice is not
limited to explicit user requests.
"""

from __future__ import annotations

import asyncio
import contextvars
import difflib
import json
import random
import re
import time
import types
import unicodedata
import uuid
import wave
from collections import Counter
from collections.abc import Iterable
from itertools import groupby
from pathlib import Path
from threading import Lock
from typing import Any

import astrbot.api.message_components as Comp
import imageio_ffmpeg
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import (
    AstrMessageEvent,
    MessageChain,
    MessageEventResult,
    ResultContentType,
    filter,
)
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star
from astrbot.core.agent.message import TextPart
from astrbot.core.platform.astr_message_event import current_message_event
from astrbot.core.utils.astrbot_path import (
    get_astrbot_plugin_data_path,
    get_astrbot_temp_path,
)

_THOUGHT_BLOCK_RE = re.compile(
    r"(?:```(?:xml|text)?\s*)?<(thought|thinking|reasoning)(?=[\s>])[^<>]*>"
    r"(?:.*?</\1\s*>(?:\s*```)?|.*\Z)|</(?:thought|thinking|reasoning)\s*>",
    re.I | re.S,
)
_REASONING_PREFIX_RE = re.compile(r"^🤔\s*思考[:：][\s\S]*?────\s*")
_SPEAK_TAG_RE = re.compile(
    r"<speak(?=[\s/>])(?P<standalone>[^<>]*?)/\s*>|"
    r"<speak(?=[\s>])(?P<attrs>[^<>]*)>(?P<body>(?:(?!<speak(?=[\s/>])).)*?)</speak\s*>|"
    r"<speak(?=[\s>])[^<>]*>|</speak\s*>",
    re.I | re.S,
)
_SPEAK_ATTR_RE = re.compile(
    r"""\b(text|emotion)\s*=\s*(?:"([^"]*)"|'([^']*)')""",
    re.IGNORECASE,
)
# 语音后的中文字幕：日文/英文翻译成中文，中文原样作为字幕。
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")
_MAX_SPOKEN_CHARS = 800
# 自动语音（模型没调用 speak 时，由插件按情绪补一条）
_AUTO_MIN_CHARS = 4
_AUTO_VOICE_EMOTION_WEIGHT = {
    "soft": 1.6,
    "sad": 1.6,
    "happy": 1.2,
    "angry": 0.9,
    "sharp": 0.7,
}
# Keep the standalone preference parser and event protocol aligned with contextual_voice_trigger.
_MUTE_STATE = "_voice_mute_until"
_MUTE_CHECKED = "_voice_preference_checked"
_RESUME_VOICE = (
    r"可以发语音|恢复语音|现在方便听|取消静音|解除静音|\bvoice\s+(?:on|okay)\b"
)
_TEXT_ONLY = (
    r"(?:别|不要|不用|不能|不可以|不准|不许|暂不)(?:再)?发语音|"
    r"不要语音|不用语音|不方便听|听不了|只[想用要发]*文字|"
    r"只打字|打字聊|用文字回复|\btext[ -]only\b|\bno (?:audio|voice)\b|"
    r"(?<![^\s，。；！？,.;!?])/?(?:请|先|暂时|开启|打开)*静音(?:一下|吧)?(?=$|[\s，。；！？,.;!?])"
)
_VOICE_PREFERENCE = re.compile(
    rf"(?P<mute>{_TEXT_ONLY})|"
    r"(?P<negated>(?:别|不要|不用|不必|不能|不可以|暂不|不想|不准|不许|不是说|不|\b(?:do not|don't|not)\b)"
    rf"\s*(?:(?:再|重新)\s*)?(?:{_RESUME_VOICE}|静音))|"
    rf"(?P<resume>{_RESUME_VOICE})",
    re.I,
)
_VOICE_REQUEST_RE = re.compile(
    r"(?:^|[\s，。！？；,!?;]|请|能不能|能否|能|可以|帮我|麻烦|给我|再)"
    r"(?:再)?(?:发|来|回|录)(?:给我)?\s*(?:个|一?[段条个])?\s*(?:长?语音|音频)|"
    r"(?:说|念|读)给我听|用(?:语音|声音)(?:回(?:复)?|讲|说|念|读|聊)|"
    r"(?:想听|听听)(?:你|你的)(?:声音|语音)"
)
_EMPHASIS_RE = re.compile(r"[！!～~…]\s*$")
_UNSUITABLE_RE = re.compile(r"https?://|```|www\.|\[图片\]|\[文件\]")
_COMPANION_TOKEN_RE = re.compile(r"\[\[(?:PCTTS|TTSBLOCK):[0-9a-f]{16}\]\]")
_SENSITIVE_RE = re.compile(
    r"密码|口令|令牌|密钥|(?:私密|私人|私有|个人)日记|"
    r"(?<![A-Za-z0-9_])(?:password|passphrase|bearer|(?:(?:access|refresh)[ _-]?)?token|"
    r"authorization|cookie|api[ _-]?key|(?:private|personal)[ _-]+diar(?:y|ies))"
    r"(?![A-Za-z0-9_])|"
    r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]+(?![A-Za-z0-9_])|-----BEGIN [A-Z ]*PRIVATE KEY-----",
    re.I | re.ASCII,
)
_MUTE_TTL = 20 * 60
_GROUP_VOICE_COOLDOWN = 30.0
_SYNTHESIS_TIMEOUT = 45.0
_EMOTION_STATE_RESCAN = 60.0
_TTS_PENDING = "_tts_speak"
_TTS_SCHEDULED = "_tts_voice_scheduled"
_TTS_REPLY_STATE = "_tts_reply_state"
_TTS_DECORATED_VOICE = "_tts_decorated_voice"
_TTS_REPLY_EMOTION = "_tts_reply_emotion"
_GROUP_VOICE_RESERVED = "_tts_group_voice_reserved"
_NOT_QUEUED = "当前未排入语音，请直接用文字回复。"
_TRANSLATION_SYSTEM_PROMPT = (
    "你是字幕翻译。把用户给出的台词翻译成自然、口语化的简体中文。"
    "只输出一段完整译文，不要解释、不要加引号、不要分段、不要保留日文假名。"
    "保持原文语气；不要增删内容。"
)
_SUBTITLE_PREFIX = "字幕："
_SILENT_VOICE_TOOLS = frozenset({"speak", "select_contextual_voice"})
_DRAFT_DEDUP_MIN_SUBSTRING_CHARS = 6
_DRAFT_DEDUP_SIMILARITY_THRESHOLD = 0.65


class _VoiceTurn:
    """Track the terminal response and tool replies still queued for decoration."""

    def __init__(self, request: ProviderRequest | None = None) -> None:
        self.request = request
        batches = getattr(request, "tool_calls_result", None)
        self.initial_batches = (
            len(batches) if isinstance(batches, list) else int(batches is not None)
        )
        self.tool_texts: Counter[str] = Counter()
        self.tool_names: set[str] = set()
        self.rendered: Counter[str] = Counter()
        self.intermediate_result: MessageEventResult | None = None
        self.final: tuple[LLMResponse, str, list[dict[str, str]]] | None = None
        self.buffered: tuple[MessageEventResult, list[str], int] | None = None
        self.sensitive_response: LLMResponse | None = None
        self.sensitive_result: MessageEventResult | None = None


def _extract_tool_call_names(tool_calls: Any) -> set[str]:
    """Extract normalized tool names from AstrBot response or history entries."""
    names: set[str] = set()
    if not tool_calls:
        return names
    if isinstance(tool_calls, str):
        if cleaned := tool_calls.strip():
            names.add(cleaned)
        return names
    for call in tool_calls:
        if isinstance(call, str):
            name = call
        elif isinstance(call, dict):
            func = call.get("function")
            name = func.get("name") if isinstance(func, dict) else call.get("name")
        else:
            func = getattr(call, "function", None)
            name = (
                getattr(func, "name", None)
                if func is not None
                else getattr(call, "name", None)
            )
        if isinstance(name, str) and (cleaned := name.strip()):
            names.add(cleaned)
    return names


def _visible_chain_text(parts: Iterable[Comp.BaseMessageComponent]) -> str:
    """Collect plain text after stripping serialized reasoning and companion tokens."""
    chunks: list[str] = []
    for part in parts:
        if isinstance(part, Comp.Plain) and isinstance(part.text, str):
            cleaned = _COMPANION_TOKEN_RE.sub("", _without_reasoning(part.text)).strip()
            if cleaned:
                chunks.append(cleaned)
    return " ".join(chunks)


def _normalize_dedup_text(text: str) -> str:
    """Strip whitespace and punctuation so near-duplicate drafts can be compared."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in folded if char.isalnum())


def _is_duplicate_draft(prefix_text: str, terminal_text: str) -> bool:
    """Return whether a tool-step draft largely duplicates the terminal reply."""
    norm_prefix = _normalize_dedup_text(prefix_text)
    norm_terminal = _normalize_dedup_text(terminal_text)
    if not norm_prefix or not norm_terminal:
        return False
    if norm_prefix == norm_terminal:
        return True
    shorter, longer = (
        (norm_prefix, norm_terminal)
        if len(norm_prefix) <= len(norm_terminal)
        else (norm_terminal, norm_prefix)
    )
    if len(shorter) >= _DRAFT_DEDUP_MIN_SUBSTRING_CHARS and shorter in longer:
        return True
    return (
        difflib.SequenceMatcher(None, norm_prefix, norm_terminal).ratio()
        >= _DRAFT_DEDUP_SIMILARITY_THRESHOLD
    )


def _is_subsequence(short: str, source: str) -> bool:
    """Return whether every character of ``short`` appears in source order."""
    position = 0
    for char in short:
        position = source.find(char, position)
        if position < 0:
            return False
        position += 1
    return True


def _terminal_split(rendered: str, prefix: str, terminal: str) -> int | None:
    """Find the earliest split whose two sides the original texts explain.

    Upstream decorators delete markup but keep character order, so both sides
    become subsequences of the original tool progress and terminal response.
    Preferring the earliest valid split keeps terminal words that also occurred
    in a deleted tag instead of letting the tag consume them twice.

    Args:
        rendered: Plain text of the decorated chain without whitespace.
        prefix: Compressed tool progress text known before decoration.
        terminal: Compressed terminal response text known before decoration.

    Returns:
        The first character offset of the terminal text, or ``None`` when no
        split explains the decorated text.
    """
    length = len(rendered)
    prefix_ok = [False] * (length + 1)
    prefix_ok[0] = True
    position = 0
    for index, char in enumerate(rendered):
        position = prefix.find(char, position)
        if position < 0:
            break
        position += 1
        prefix_ok[index + 1] = True

    suffix_ok = [False] * (length + 1)
    suffix_ok[length] = True
    position = len(terminal)
    for index in range(length - 1, -1, -1):
        if not suffix_ok[index + 1]:
            break
        position = terminal.rfind(rendered[index], 0, position)
        if position < 0:
            break
        suffix_ok[index] = True

    return next(
        (
            index
            for index in range(length + 1)
            if prefix_ok[index] and suffix_ok[index]
        ),
        None,
    )


def _split_chain_at_rendered_offset(
    chain: list[Comp.BaseMessageComponent], offset: int
) -> tuple[list[Comp.BaseMessageComponent], list[Comp.BaseMessageComponent]]:
    """Split a decorated chain into (prefix, terminal) at a non-whitespace offset."""
    if offset <= 0:
        return [], list(chain)
    seen = 0
    for index, part in enumerate(chain):
        if not isinstance(part, Comp.Plain):
            continue
        for position, char in enumerate(part.text):
            if char.isspace():
                continue
            if seen == offset:
                prefix = list(chain[:index])
                if part.text[:position]:
                    prefix.append(Comp.Plain(part.text[:position]))
                terminal = [Comp.Plain(part.text[position:]), *chain[index + 1 :]]
                return prefix, terminal
            seen += 1
    return list(chain), []


def _chain_from_rendered_offset(
    chain: list[Comp.BaseMessageComponent], offset: int
) -> list[Comp.BaseMessageComponent]:
    """Split a decorated chain at the given non-whitespace character offset."""
    return _split_chain_at_rendered_offset(chain, offset)[1]


def _align_plain_parts(
    part_texts: list[str],
    original_texts: list[str],
) -> list[int] | None:
    """Match surviving plain parts to distinct original parts in order.

    Prefer exact component matches, breaking ties toward earlier indices so
    ambiguous progress text stays on the prefix side instead of leaking into
    the terminal reply.

    Args:
        part_texts: Surviving non-empty plain texts without whitespace.
        original_texts: Pre-decoration plain texts without whitespace.

    Returns:
        Matched indices into ``original_texts``, or ``None`` if components
        were merged or rewritten beyond component-level deletions.
    """
    m, n = len(part_texts), len(original_texts)
    if m == 0 or m > n:
        return None
    if m == n:
        return (
            list(range(n))
            if all(
                _is_subsequence(part_text, original_texts[index])
                for index, part_text in enumerate(part_texts)
            )
            else None
        )

    def better(
        candidate: tuple[int, tuple[int, ...]],
        current: tuple[int, tuple[int, ...]] | None,
    ) -> bool:
        if current is None:
            return True
        if candidate[0] != current[0]:
            return candidate[0] > current[0]
        return candidate[1] < current[1]

    prev_row: list[tuple[int, tuple[int, ...]] | None] = [None] * n
    for j in range(n - m + 1):
        if _is_subsequence(part_texts[0], original_texts[j]):
            prev_row[j] = (int(part_texts[0] == original_texts[j]), (j,))

    for i in range(1, m):
        curr_row: list[tuple[int, tuple[int, ...]] | None] = [None] * n
        best_prev: tuple[int, tuple[int, ...]] | None = None
        for j in range(i, n - m + i + 1):
            prev_cell = prev_row[j - 1]
            if prev_cell is not None and better(prev_cell, best_prev):
                best_prev = prev_cell
            if best_prev is not None and _is_subsequence(
                part_texts[i], original_texts[j]
            ):
                curr_row[j] = (
                    best_prev[0] + int(part_texts[i] == original_texts[j]),
                    (*best_prev[1], j),
                )
        prev_row = curr_row

    best_final: tuple[int, tuple[int, ...]] | None = None
    for cell in prev_row:
        if cell is not None and better(cell, best_final):
            best_final = cell
    return list(best_final[1]) if best_final is not None else None


def _split_decorated_chain(
    chain: list[Comp.BaseMessageComponent],
    original_texts: list[str],
    terminal_start: int,
) -> tuple[list[Comp.BaseMessageComponent], list[Comp.BaseMessageComponent]]:
    """Split a buffered reply into (tool-prefix components, terminal components)."""
    if terminal_start >= len(original_texts):
        return list(chain), []
    plain_parts = [
        (index, part, "".join(part.text.split()))
        for index, part in enumerate(chain)
        if isinstance(part, Comp.Plain) and "".join(part.text.split())
    ]
    rendered = "".join(text for _, _, text in plain_parts)
    if not rendered:
        return list(chain), []

    # Decorators usually recreate Plain objects in place while deleting tag text
    # or entire markup-only parts. Component-level alignment identifies the
    # terminal boundary without letting removed tags or reasoning pull progress
    # text into the terminal side.
    alignment = _align_plain_parts(
        [part_text for _, _, part_text in plain_parts],
        original_texts,
    )
    if alignment is not None:
        first_terminal = next(
            (
                part_index
                for part_index, orig_index in enumerate(alignment)
                if orig_index >= terminal_start
            ),
            None,
        )
        if first_terminal is None:
            return list(chain), []
        split_index = plain_parts[first_terminal][0]
        return list(chain[:split_index]), list(chain[split_index:])

    # Components were merged or rewritten. Project the known text onto the
    # decorated text with the earliest safe boundary, then split the chain there.
    split = _terminal_split(
        rendered,
        "".join(original_texts[:terminal_start]),
        "".join(original_texts[terminal_start:]),
    )
    if split is None or split >= len(rendered):
        return list(chain), []
    return _split_chain_at_rendered_offset(chain, split)


def _decorated_terminal_chain(
    chain: list[Comp.BaseMessageComponent],
    original_texts: list[str],
    terminal_start: int,
) -> list[Comp.BaseMessageComponent]:
    """Find the surviving terminal components of a buffered reply.

    Args:
        chain: The chain after upstream decorators removed markup.
        original_texts: The unmodified plain parts without whitespace, in delivery order.
        terminal_start: Index of the first plain part from the terminal response.

    Returns:
        The terminal portion of the decorated chain, or an empty chain if none
        of its text can be identified.
    """
    return _split_decorated_chain(chain, original_texts, terminal_start)[1]



def _dedupe_repeated_lines(text: str) -> str:
    """Drop empty lines and consecutive duplicates left by tag clean-up."""
    lines: list[str] = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if lines and lines[-1] == line:
            continue
        lines.append(line)
    return "\n".join(lines)


def _strip_speak_protocol(text: str) -> tuple[str, list[dict[str, str]]]:
    """Convert leaked ``<speak>`` markup into visible text plus voice lines.

    Args:
        text: One outgoing plain-text component.

    Returns:
        A ``(visible_text, spoken_items)`` tuple.  ``spoken_items`` holds
        ``{"text": ..., "emotion": ...}`` entries that should be synthesised.
    """
    source = str(text or "")
    spoken: list[dict[str, str]] = []

    def replace_tag(match: re.Match[str]) -> str:
        raw_attrs = match["standalone"] or match["attrs"] or ""
        body = match["body"] or ""
        # Some models place an attribute-only payload between the tags.
        if body and not _SPEAK_ATTR_RE.sub("", body).strip():
            raw_attrs = f"{raw_attrs} {body}"
            body = ""
        fields: dict[str, str] = {}
        for attr in _SPEAK_ATTR_RE.finditer(raw_attrs):
            fields.setdefault(
                attr[1].lower(), (attr[2] if attr[2] is not None else attr[3]).strip()
            )
        spoken_text = " ".join(body.split()).strip("\"'") or fields.get("text", "")
        if spoken_text:
            spoken.append({"text": spoken_text, "emotion": fields.get("emotion", "")})
        return ""

    source, count = _SPEAK_TAG_RE.subn(replace_tag, source)
    return (_dedupe_repeated_lines(source) if count else source), spoken


def _without_reasoning(text: str) -> str:
    return _REASONING_PREFIX_RE.sub("", _THOUGHT_BLOCK_RE.sub("", text))


def _contains_sensitive_text(text: str) -> bool:
    return bool(_SENSITIVE_RE.search(unicodedata.normalize("NFKC", text)))


def _contains_sensitive_parts(chain: Iterable[Comp.BaseMessageComponent]) -> bool:
    """Check adjacent Plain parts both with and without AstrBot's inserted spaces.

    Args:
        chain: The original or decorated message components.

    Returns:
        Whether any group of adjacent text components contains sensitive text.
    """
    for is_plain, parts in groupby(
        chain, key=lambda part: isinstance(part, Comp.Plain)
    ):
        if is_plain:
            texts = [part.text for part in parts]
            if _contains_sensitive_text("".join(texts)) or (
                len(texts) > 1 and _contains_sensitive_text(" ".join(texts))
            ):
                return True
    return False


def _emotion_state_file() -> Path | None:
    """Find EmotionAI's state file in a worker thread."""
    root = Path(get_astrbot_plugin_data_path()) / "astrbot_plugin_emotionai"
    direct = root / "user_emotion_data.json"
    return direct if direct.is_file() else next(root.rglob(direct.name), None)


_CURRENT_EMOTION: contextvars.ContextVar[str] = contextvars.ContextVar(
    "tts_emotion",
    default="",
)

# The four reference clips that ship with this GPT-SoVITS voice.
_PROMPT_TEXTS = {
    "normal1": "ただなぁ、正直に言ってしまえば私の身の回りの世話を最低限できそうな人なら。",
    "normal2": "瑞穂がここへ着いてから、それほど時間は経ってないはずだが。",
    "asking": "おいおいデザインのために聞いたのか？だとすれば約束が違うだろ？",
    "soft": "朝日の悪いところは、入り込むと私の言うことすら聞かないところだな。",
}

_EMOTION_PROFILES = {
    "neutral": {
        "ref": "normal1",
        "speed_factor": "1.0",
        "temperature": "1.0",
        "top_k": "5",
        "top_p": "1.0",
        "fragment_interval": "0.45",
    },
    "question": {
        "ref": "asking",
        "speed_factor": "1.0",
        "temperature": "0.85",
        "top_k": "5",
        "top_p": "0.95",
        "fragment_interval": "0.45",
    },
    "sharp": {
        "ref": "asking",
        "speed_factor": "1.06",
        "temperature": "0.9",
        "top_k": "5",
        "top_p": "0.95",
        "fragment_interval": "0.3",
    },
    "angry": {
        "ref": "asking",
        "speed_factor": "1.18",
        "temperature": "0.95",
        "top_k": "4",
        "top_p": "0.95",
        "fragment_interval": "0.18",
    },
    "soft": {
        "ref": "soft",
        "speed_factor": "0.92",
        "temperature": "0.72",
        "top_k": "8",
        "top_p": "0.9",
        "fragment_interval": "0.5",
    },
    "sad": {
        "ref": "soft",
        "speed_factor": "0.85",
        "temperature": "0.62",
        "top_k": "10",
        "top_p": "0.88",
        "fragment_interval": "0.55",
    },
    "happy": {
        "ref": "normal2",
        "speed_factor": "1.20",
        "temperature": "0.82",
        "top_k": "8",
        "top_p": "0.95",
        "fragment_interval": "0.2",
    },
}

_ANGRY_WORDS = (
    "生气",
    "愤怒",
    "火大",
    "受够",
    "够了",
    "滚",
    "闭嘴",
    "怒",
    "キレ",
    "怒る",
    "うるさい",
    "黙れ",
)
_SHARP_WORDS = (
    "哼",
    "切",
    "嘁",
    "少来",
    "别碰",
    "别闹",
    "烦",
    "讨厌",
    "笨蛋",
    "蠢",
    "谁要",
    "凭什么",
    "可笑",
    "おい",
    "ふん",
    "別に",
    "嫌い",
)
_SAD_WORDS = (
    "难过",
    "伤心",
    "想哭",
    "舍不得",
    "对不起",
    "抱歉",
    "遗憾",
    "寂寞",
    "孤单",
    "悲しい",
    "寂しい",
    "ごめん",
    "泣",
)
_SOFT_WORDS = (
    "晚安",
    "谢谢",
    "喜欢",
    "抱",
    "陪",
    "辛苦",
    "小心",
    "早点",
    "温柔",
    "安心",
    "好き",
    "ありがとう",
    "おやすみ",
    "大丈夫",
)
_HAPPY_WORDS = (
    "哈哈",
    "开心",
    "高兴",
    "太好了",
    "好耶",
    "笑",
    "嬉しい",
    "楽しい",
    "やった",
)
_QUESTION_WORDS = (
    "?",
    "？",
    "吗",
    "呢",
    "怎么",
    "为什么",
    "谁",
    "什么",
    "哪",
    "如何",
    "なぜ",
    "どう",
    "なに",
)


class TtsEmotionPlugin(Star):
    """Patch GSV TTS requests with emotion-aware reference audio and prosody."""

    def __init__(self, context: Context, config: AstrBotConfig) -> None:
        super().__init__(context)
        self.config = config
        self.enabled = self._as_bool(config.get("enabled", True))
        self.use_reference_audio = self._as_bool(
            config.get("use_reference_audio", True)
        )
        self.use_prosody = self._as_bool(config.get("use_prosody", True))
        self.use_user_context = self._as_bool(config.get("use_user_context", True))
        self.auto_text_language = self._as_bool(config.get("auto_text_language", True))
        self.post_process_speed = self._as_bool(config.get("post_process_speed", True))
        self.voice_tool_enable = self._as_bool(config.get("voice_tool_enable", True))
        self.auto_voice_enable = self._as_bool(config.get("auto_voice_enable", True))
        self.auto_voice_probability = max(
            0, min(100, self._as_int(config.get("auto_voice_probability", 15), 15))
        )
        self.auto_voice_max_chars = max(
            8, min(200, self._as_int(config.get("auto_voice_max_chars", 80), 80))
        )
        self.auto_voice_min_interval_seconds = max(
            0,
            self._as_int(config.get("auto_voice_min_interval_seconds", 300), 300),
        )
        self._auto_voice_last: dict[str, float] = {}
        self._group_voice_until: dict[str, float] = {}
        self._prune_after = 0.0
        muted_until = getattr(context, _MUTE_STATE, None)
        if not isinstance(muted_until, dict):
            muted_until = {}
            setattr(context, _MUTE_STATE, muted_until)
        self._text_only_until: dict[str, float] = muted_until
        self._ffmpeg = (
            self._find_ffmpeg() if self.enabled and self.post_process_speed else None
        )
        self._patched: list[tuple[object, object, object, object, object]] = []
        self._emotion_state_lock = Lock()
        self._emotion_state_path: Path | None = None
        self._emotion_state_rescan_after = 0.0
        self._emotion_state_cache: tuple[int | None, dict] = (None, {})
        self._voice_tasks: set[asyncio.Task] = set()
        self._synthesis_slots = asyncio.Semaphore(2)

    @staticmethod
    def _as_bool(value) -> bool:
        if isinstance(value, str):
            return value.strip().lower() not in {"false", "0", "no", "off"}
        return bool(value)

    @staticmethod
    def _as_int(value, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _find_ffmpeg() -> str | None:
        try:
            path = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001 - optional speed post-processing
            return None
        return path if Path(path).is_file() else None

    @staticmethod
    def _remove_temp_file(path: str) -> None:
        try:
            target = Path(path)
            temp_root = Path(get_astrbot_temp_path()).resolve()
            resolved = target.resolve()
            if resolved != temp_root and resolved.is_relative_to(temp_root):
                target.unlink(missing_ok=True)
        except (OSError, RuntimeError):
            logger.debug("[TtsEmotion] Temporary audio cleanup failed")

    async def _apply_speed(self, source: str, speed: float) -> str:
        """Apply time-stretch with atempo when the API ignores speed_factor."""

        if not self._ffmpeg or abs(speed - 1.0) < 0.01:
            return source
        speed = min(2.0, max(0.5, speed))
        try:
            source_path = Path(source).resolve()
            temp_root = Path(get_astrbot_temp_path()).resolve()
            if not source_path.is_relative_to(temp_root) or not source_path.is_file():
                return source
        except (OSError, RuntimeError):
            return source
        output = source_path.with_name(
            f"{source_path.stem}_sp{int(speed * 100)}_{uuid.uuid4().hex[:6]}.wav"
        )
        command = [
            self._ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(source_path),
            "-filter:a",
            f"atempo={speed:.3f}",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(output),
        ]
        log_path = output.with_suffix(".ffmpeg.log")
        process = None
        completed = False
        try:
            with log_path.open("wb") as log_file:
                process = await asyncio.create_subprocess_exec(
                    *command,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=log_file,
                )
                try:
                    await asyncio.wait_for(process.wait(), timeout=30)
                finally:
                    # Cancellation must reap FFmpeg before removing its output.
                    if process.returncode is None:
                        try:
                            process.kill()
                        except OSError:
                            pass
                        await process.wait()
            completed = (
                process.returncode == 0
                and output.is_file()
                and output.stat().st_size > 44
            )
        except TimeoutError:
            logger.warning("[TtsEmotion] speed post-process timed out")
        except OSError as exc:
            logger.warning(
                "[TtsEmotion] speed post-process failed: %s", type(exc).__name__
            )
        finally:
            for path in (log_path,) if completed else (log_path, output):
                self._remove_temp_file(str(path))
        if not completed:
            return source
        # The original is a temporary TTS file; remove it after replacement.
        self._remove_temp_file(source)
        return str(output)

    @staticmethod
    def _detect_language(text: str, fallback: str = "ja") -> str:
        """Choose text_lang for mixed Chinese/Japanese replies."""

        text = str(text or "")
        if re.search(r"[\u3040-\u30ff]", text):
            return "ja"
        if re.search(r"[\u4e00-\u9fff]", text):
            return "zh"
        if re.search(r"[A-Za-z]", text):
            return "en"
        return fallback

    @staticmethod
    def _detect_emotion(text: str) -> str:
        """Classify a short reply segment with bilingual keyword cues."""

        text = str(text or "").casefold()
        if not text.strip():
            return "neutral"
        if any(word in text for word in _ANGRY_WORDS):
            return "angry"
        if any(word in text for word in _SHARP_WORDS):
            return "sharp"
        if any(word in text for word in _SAD_WORDS):
            return "sad"
        if any(word in text for word in _SOFT_WORDS):
            return "soft"
        if any(word in text for word in _HAPPY_WORDS):
            return "happy"
        if "?" in text or "？" in text or any(word in text for word in _QUESTION_WORDS):
            return "question"
        return "neutral"

    def _build_profiles(self, provider) -> dict[str, dict[str, str]]:
        """Create per-emotion parameter overlays from the provider defaults."""

        defaults = dict(getattr(provider, "default_params", {}) or {})
        ref_value = str(defaults.get("ref_audio_path", "") or "").strip()
        ref_dir = Path(ref_value).expanduser().parent if ref_value else None
        prompt_lang = str(defaults.get("prompt_lang", "ja") or "ja")

        profiles: dict[str, dict[str, str]] = {}
        for emotion, profile in _EMOTION_PROFILES.items():
            params: dict[str, str] = {}
            if self.use_reference_audio and ref_dir is not None:
                ref_name = profile["ref"]
                ref_path = ref_dir / f"{ref_name}.wav"
                if ref_path.is_file():
                    params.update(
                        {
                            "ref_audio_path": str(ref_path),
                            "prompt_text": _PROMPT_TEXTS[ref_name],
                            "prompt_lang": prompt_lang,
                        }
                    )
                else:
                    logger.warning(
                        "[TtsEmotion] reference audio missing for %s: %s",
                        emotion,
                        ref_path,
                    )
            if self.use_prosody:
                params.update(
                    {
                        "speed_factor": profile["speed_factor"],
                        "temperature": profile["temperature"],
                        "top_k": profile["top_k"],
                        "top_p": profile["top_p"],
                    }
                )
                if "fragment_interval" in profile:
                    params["fragment_interval"] = profile["fragment_interval"]
            if params:
                profiles[emotion] = params
        return profiles

    def _patch_provider(self, provider) -> None:
        if not self.enabled or type(provider).__name__ != "ProviderGSVTTS":
            return
        if getattr(provider, "_tts_emotion_patched", False):
            return
        original_build = getattr(provider, "build_synthesis_params", None)
        if not callable(original_build):
            return
        profiles = self._build_profiles(provider)
        if not profiles and not self.auto_text_language:
            return

        plugin = self

        def speech_emotion(text: str) -> str:
            event = current_message_event.get()
            chosen = event.get_extra(_TTS_REPLY_EMOTION) if event is not None else None
            return _CURRENT_EMOTION.get() or chosen or plugin._detect_emotion(text)

        def build_with_emotion(self, text: str) -> dict:
            params = original_build(text)
            if not plugin.enabled:
                return params
            if plugin.auto_text_language:
                params["text_lang"] = plugin._detect_language(
                    text,
                    str(params.get("text_lang", "ja") or "ja"),
                )
            emotion = speech_emotion(text)
            overlay = profiles.get(emotion) or profiles.get("neutral")
            if overlay:
                params.update(overlay)
            if plugin.use_prosody and plugin.post_process_speed and plugin._ffmpeg:
                # The local v2 API ignores speed_factor; apply atempo after
                # synthesis instead, so do not request speed changes twice.
                params["speed_factor"] = "1.0"
            return params

        provider.build_synthesis_params = types.MethodType(
            build_with_emotion,
            provider,
        )
        original_get_audio = getattr(provider, "get_audio", None)

        if plugin.post_process_speed and callable(original_get_audio):

            async def get_audio_with_speed(self, text: str) -> str:
                path = await original_get_audio(text)
                if not plugin.enabled or not plugin.use_prosody:
                    return path
                emotion = speech_emotion(text)
                profile = _EMOTION_PROFILES.get(
                    emotion,
                    _EMOTION_PROFILES["neutral"],
                )
                try:
                    speed = float(profile["speed_factor"])
                except (TypeError, ValueError):
                    speed = 1.0
                try:
                    return await plugin._apply_speed(path, speed)
                except asyncio.CancelledError:
                    # The provider returned the source before the outer waiter could see it.
                    if path:
                        plugin._remove_temp_file(path)
                    raise

            provider.get_audio = types.MethodType(
                get_audio_with_speed,
                provider,
            )

        provider._tts_emotion_patched = True
        provider._tts_emotion_original_build = original_build
        provider._tts_emotion_original_get_audio = original_get_audio
        provider._tts_emotion_owner = self
        self._patched.append(
            (
                provider,
                original_build,
                original_get_audio,
                provider.build_synthesis_params,
                provider.get_audio,
            )
        )
        logger.info(
            "[TtsEmotion] patched provider %s with %d emotion profiles",
            type(provider).__name__,
            len(profiles),
        )

    async def _ensure_patched(self) -> None:
        if not self.enabled or not getattr(self, "context", None):
            return
        try:
            providers = self.context.get_all_tts_providers()
        except Exception as exc:  # noqa: BLE001 - provider may not be ready
            logger.debug("[TtsEmotion] TTS providers unavailable: %s", exc)
            return
        for provider in providers:
            if type(provider).__name__ != "ProviderGSVTTS":
                continue
            self._patch_provider(provider)

    async def initialize(self) -> None:
        if not self.enabled:
            return
        await self._ensure_patched()
        self._warn_core_tts_probability()

    def _warn_core_tts_probability(self) -> None:
        """Warn when AstrBot's own random TTS trigger would double-send voice."""
        try:
            settings = self.context.get_config().get("provider_tts_settings", {})
            if not settings.get("enable"):
                return
            probability = float(settings.get("trigger_probability", 0) or 0)
        except Exception:  # noqa: BLE001 - config shape is best-effort
            return
        if probability > 0 and (self.auto_voice_enable or self.voice_tool_enable):
            logger.warning(
                "[TtsEmotion] 核心 TTS 触发概率为 %.2f：同一条回复可能被自动配音"
                "又被 speak/自动语音读一遍，建议设为 0。",
                probability,
            )

    async def terminate(self) -> None:
        # Retained wrappers become passive even if another plugin wrapped them.
        self.enabled = False
        tasks = list(self._voice_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._voice_tasks.clear()
        for (
            provider,
            original_build,
            original_get_audio,
            patched_build,
            patched_audio,
        ) in self._patched:
            try:
                if provider.build_synthesis_params is patched_build:
                    provider.build_synthesis_params = original_build
                if callable(original_get_audio) and provider.get_audio is patched_audio:
                    provider.get_audio = original_get_audio
                if getattr(provider, "_tts_emotion_owner", None) is self:
                    provider._tts_emotion_patched = False
                    del provider._tts_emotion_owner
            except Exception:  # noqa: BLE001 - best-effort restore
                logger.debug("[TtsEmotion] failed to restore provider")
        self._patched.clear()

    async def _emotion_ai_shows_thought(self, event: AstrMessageEvent) -> bool:
        """Read EmotionAI's display preference without scanning on the event loop."""
        umo = event.unified_msg_origin

        def lookup() -> bool:
            with self._emotion_state_lock:
                now = time.monotonic()
                try:
                    if (
                        self._emotion_state_path is None
                        and now >= self._emotion_state_rescan_after
                    ):
                        self._emotion_state_rescan_after = now + _EMOTION_STATE_RESCAN
                        self._emotion_state_path = _emotion_state_file()
                    path = self._emotion_state_path
                    if path is None:
                        return False
                    mtime = path.stat().st_mtime_ns
                    if self._emotion_state_cache[0] != mtime:
                        try:
                            data = json.loads(path.read_text(encoding="utf-8-sig"))
                        except (ValueError, RecursionError):
                            data = {}
                        self._emotion_state_cache = (
                            mtime,
                            data if isinstance(data, dict) else {},
                        )
                except (OSError, RuntimeError):
                    self._emotion_state_path = None
                    self._emotion_state_cache = (None, {})
                    return False
                state = self._emotion_state_cache[1].get(umo)
                return isinstance(state, dict) and bool(state.get("show_thought"))

        return await asyncio.to_thread(lookup)

    async def _strip_reasoning(self, event, *results) -> None:
        """Remove serialized reasoning from outgoing plain-text components."""
        targets = [
            (result, chain)
            for result in results
            if (chain := getattr(result, "chain", None))
            and any(
                isinstance(comp, Comp.Plain)
                and isinstance(comp.text, str)
                and _without_reasoning(comp.text) != comp.text
                for comp in chain
            )
        ]
        if not targets:
            return
        if await self._emotion_ai_shows_thought(event):
            return
        for result, chain in targets:
            new_chain = []
            for comp in chain:
                text = getattr(comp, "text", None)
                if isinstance(comp, Comp.Plain) and isinstance(text, str):
                    cleaned = _without_reasoning(text)
                    cleaned = cleaned.strip()
                    if not cleaned:
                        continue
                    if cleaned != text:
                        comp.text = cleaned
                new_chain.append(comp)
            result.chain = new_chain

    def _sanitize_speak_leak(self, result) -> list[dict[str, str]]:
        """Extract leaked speak markup and preserve its text when needed."""
        chain = getattr(result, "chain", None)
        if not chain:
            return []
        spoken: list[dict[str, str]] = []
        new_chain = []
        changed = False
        for comp in chain:
            text = getattr(comp, "text", None)
            if isinstance(comp, Comp.Plain) and isinstance(text, str):
                cleaned, items = _strip_speak_protocol(text)
                if cleaned != text or items:
                    changed = True
                    spoken.extend(items)
                    comp.text = cleaned
                    if not cleaned:
                        continue
            new_chain.append(comp)
        if not changed:
            return []
        visible = [
            comp.text
            for comp in new_chain
            if isinstance(comp, Comp.Plain) and comp.text.strip()
        ]
        if spoken and (not visible or not self.voice_tool_enable):
            seen = {" ".join(text.split()) for text in visible}
            seen.add(" ".join(" ".join(visible).split()))
            missing = []
            for item in spoken:
                text = " ".join(item["text"].split())
                if text not in seen:
                    seen.add(text)
                    missing.append(item["text"])
            if missing:
                new_chain.append(Comp.Plain(" ".join(missing)))
        result.chain = new_chain
        return spoken

    @filter.on_decorating_result(priority=500)
    async def sanitize_llm_result(self, event: AstrMessageEvent) -> None:
        if not self.enabled:
            return
        result = event.get_result()
        if result is None or not result.is_llm_result():
            return
        turn = event.get_extra(_TTS_REPLY_STATE)
        buffered = turn.buffered if turn is not None else None
        speech = result
        if buffered and buffered[0] is result:
            # Align terminal components before stripping reasoning so removed
            # thought blocks cannot cause tool progress text to fall back onto
            # the terminal side.
            prefix, terminal = _split_decorated_chain(
                result.chain, buffered[1], buffered[2]
            )
            # Sanitize the speech view independently, including any restored
            # speak payload.
            speech = MessageChain(
                chain=[
                    Comp.Plain(part.text) if isinstance(part, Comp.Plain) else part
                    for part in terminal
                ]
            )
            prefix_text = _visible_chain_text(prefix)
            terminal_text = _visible_chain_text(terminal)
            silent_voice_only = bool(turn.tool_names) and turn.tool_names.issubset(
                _SILENT_VOICE_TOOLS
            )
            if (
                prefix_text
                and terminal_text
                and (
                    silent_voice_only
                    or _is_duplicate_draft(prefix_text, terminal_text)
                )
            ):
                # Drop redundant tool-step Plain drafts while keeping non-Plain
                # attachments/images/faces from the prefix.
                kept_prefix = [
                    part for part in prefix if not isinstance(part, Comp.Plain)
                ]
                result.chain = [*kept_prefix, *terminal]
            await self._strip_reasoning(event, result, speech)
            self._sanitize_speak_leak(result)
        else:
            await self._strip_reasoning(event, result)
        spoken = self._sanitize_speak_leak(speech)
        event.set_extra(
            _TTS_DECORATED_VOICE,
            (result, speech, spoken) if speech is not result or spoken else None,
        )

    @filter.on_llm_request(priority=-270001)
    async def prepare_voice_preference(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        if not self.enabled:
            return
        event.set_extra(_TTS_REPLY_STATE, _VoiceTurn(req))
        if event.get_extra("action_type") != "live":
            self._voice_muted(event)

    @filter.on_llm_response(priority=200000)
    async def check_raw_response_sensitivity(
        self, event: AstrMessageEvent, response: LLMResponse | None
    ) -> None:
        """Check the final response before other hooks rewrite its text components.

        Args:
            event: The event receiving the response.
            response: The provider response before downstream response hooks.
        """
        if (
            not self.enabled
            or response is None
            or response.role != "assistant"
            or response.is_chunk
            or response.tools_call_name
        ):
            return
        turn = event.get_extra(_TTS_REPLY_STATE)
        if turn is None:
            turn = _VoiceTurn()
            event.set_extra(_TTS_REPLY_STATE, turn)
        if turn.sensitive_response is not response:
            chain = getattr(response.result_chain, "chain", ())
            turn.sensitive_response = (
                response
                if _contains_sensitive_text(response.completion_text or "")
                or _contains_sensitive_parts(chain)
                else None
            )

    @filter.on_llm_response(priority=-270001)
    async def track_final_response(
        self, event: AstrMessageEvent, response: LLMResponse | None
    ) -> None:
        if not self.enabled:
            return
        turn = event.get_extra(_TTS_REPLY_STATE)
        if turn is None:
            turn = _VoiceTurn()
            event.set_extra(_TTS_REPLY_STATE, turn)
        turn.final = None
        if response is None or response.role != "assistant" or response.is_chunk:
            return
        if response.tools_call_name:
            turn.tool_names.update(_extract_tool_call_names(response.tools_call_name))
            if text := (response.completion_text or "").strip():
                turn.tool_texts[text] += 1
            return

        # The native runner only calls this hook for the final response. Its
        # request still records tool-step messages queued for the output consumer.
        request = turn.request or event.get_extra("provider_request")
        batches = getattr(request, "tool_calls_result", None)
        if batches:
            if not isinstance(batches, list):
                batches = [batches]
            tool_texts: Counter[str] = Counter()
            for batch in batches[turn.initial_batches :]:
                info = getattr(batch, "tool_calls_info", None)
                turn.tool_names.update(
                    _extract_tool_call_names(getattr(info, "tool_calls", None))
                )
                parts = getattr(info, "content", None)
                text = (
                    parts
                    if isinstance(parts, str)
                    else " ".join(
                        part.text
                        for part in (parts or ())
                        if isinstance(part, TextPart)
                    )
                )
                if text := text.strip():
                    tool_texts[text] += 1
            turn.tool_texts |= tool_texts
        visible, markup = _strip_speak_protocol(
            _without_reasoning(response.completion_text or "")
        )
        turn.final = (response, _COMPANION_TOKEN_RE.sub("", visible).strip(), markup)

    @filter.on_decorating_result(priority=200000)
    async def identify_tool_reply(self, event: AstrMessageEvent) -> None:
        """Recognize queued tool-step output before decorators rewrite its text."""
        if not self.enabled:
            return
        turn = event.get_extra(_TTS_REPLY_STATE)
        result = event.get_result()
        if turn is None or result is None or not result.is_llm_result():
            return
        if turn.intermediate_result is result:
            return
        raw = result.get_plain_text().strip()
        if raw and (turn.final is None or turn.rendered[raw] < turn.tool_texts[raw]):
            turn.rendered[raw] += 1
            turn.intermediate_result = result
            return
        if turn.final is None:
            return
        if _contains_sensitive_parts(result.chain):
            turn.sensitive_result = result
        if not turn.tool_texts:
            return

        # Native buffered output appends the terminal response's components to
        # earlier messages. Establish that boundary before any decorators edit it.
        response = turn.final[0]
        if response.result_chain:
            terminal = [
                part.text.strip()
                for part in response.result_chain.chain
                if isinstance(part, Comp.Plain) and part.text.strip()
            ]
        else:
            text = (response.completion_text or "").strip()
            terminal = [text] if text else []
        parts = [
            part.text.strip()
            for part in result.chain
            if isinstance(part, Comp.Plain) and part.text.strip()
        ]
        start = len(parts) - len(terminal)
        if start > 0 and parts[start:] == terminal:
            turn.buffered = (result, ["".join(text.split()) for text in parts], start)

    @filter.on_agent_done(priority=-200001)
    async def finish_empty_reply(
        self, event: AstrMessageEvent, run_context, response: LLMResponse | None
    ) -> None:
        if not self.enabled or not self.voice_tool_enable:
            return
        turn = event.get_extra(_TTS_REPLY_STATE)
        if turn is None:
            return
        final = turn.final
        if (
            final is None
            or response is None
            or final[0] is not response
            or final[1]
            or not event.get_extra(_TTS_PENDING)
            or getattr(run_context, "run_end_reason", None)
            not in (None, "completed", "max_steps")
            or any(
                not isinstance(part, Comp.Plain)
                for part in getattr(response.result_chain, "chain", ())
            )
        ):
            return
        pending = self._take_pending_voice(event)
        if turn.sensitive_response is not response and not _contains_sensitive_parts(
            getattr(response.result_chain, "chain", ())
        ):
            self._schedule_voice(event, pending)

    @filter.on_decorating_result(priority=100)
    async def choose_emotion(self, event: AstrMessageEvent) -> None:
        """Choose emotion and schedule speech for the terminal assistant reply."""
        if not self.enabled:
            return
        turn = event.get_extra(_TTS_REPLY_STATE)
        result = event.get_result()
        if (
            turn is None
            or turn.final is None
            or result is None
            or result is turn.intermediate_result
            or (
                not result.is_llm_result()
                and result.result_content_type != ResultContentType.STREAMING_FINISH
            )
            or any(isinstance(comp, Comp.Record) for comp in result.chain)
        ):
            return
        response, final_text, final_markup = turn.final
        turn.final = None
        raw_sensitive = (
            turn.sensitive_response is response or turn.sensitive_result is result
        )
        turn.sensitive_response = None
        turn.sensitive_result = None

        if event.get_extra(_TTS_PENDING) and self.voice_tool_enable:
            pending = self._take_pending_voice(event)
        else:
            pending = []

        if result.is_llm_result():
            decorated = event.get_extra(_TTS_DECORATED_VOICE)
            speech = result
            leaked_voice = []
            if decorated and decorated[0] is result:
                _, speech, leaked_voice = decorated
                event.set_extra(_TTS_DECORATED_VOICE, None)
            elif turn.buffered and turn.buffered[0] is result:
                speech = MessageChain()
            visible = _COMPANION_TOKEN_RE.sub(
                "", _without_reasoning(speech.get_plain_text())
            ).strip()
            sensitive_chain = result.chain
        else:
            visible, leaked_voice = final_text, final_markup
            sensitive_chain = getattr(response.result_chain, "chain", result.chain)
        turn.buffered = None

        # Use the decorated dialogue even when it is empty. The raw completion
        # can still contain expressions removed by earlier hooks.
        if not visible and not pending and not leaked_voice:
            return
        if raw_sensitive or _contains_sensitive_parts(sensitive_chain):
            return
        await self._ensure_patched()
        emotion = self._detect_emotion(visible)
        if emotion == "neutral" and self.use_user_context:
            # A neutral reply such as "嗯。" should still sound soft when the
            # user was sad, or sharp when the user was provoking the bot.
            emotion = self._detect_emotion(event.get_message_str())
        event.set_extra(_TTS_REPLY_EMOTION, emotion)
        token = _CURRENT_EMOTION.set(emotion)
        try:
            if self.voice_tool_enable and (pending or leaked_voice):
                # The tool's accepted dialogue wins over markup that resembles the same call.
                self._schedule_voice(
                    event, pending or leaked_voice, visible_text=visible
                )
            elif (
                visible
                and result.is_llm_result()
                and self._should_auto_speak(event, visible, emotion)
            ):
                if self._schedule_voice(
                    event,
                    [{"text": visible, "emotion": emotion}],
                    visible_text=visible,
                    with_subtitle=False,
                ):
                    self._note_auto_voice(event, visible, emotion)
        finally:
            _CURRENT_EMOTION.reset(token)
        logger.debug("[TtsEmotion] selected emotion=%s", emotion)

    def _should_auto_speak(
        self,
        event: AstrMessageEvent,
        reply_text: str,
        emotion: str,
    ) -> bool:
        """Decide whether an unrequested reply is worth speaking out loud.

        The model's own ``speak`` call always wins; this is the deterministic
        fallback so an emotionally loaded line still gets a voice even when
        the model stays quiet.  It stays conservative on purpose: short lines
        only, no links/code, never right after the user asked for text, and at
        most one voice per session interval.

        Args:
            event: The message event that produced the reply.
            reply_text: Plain text of the reply about to be sent.
            emotion: Emotion chosen for this reply.

        Returns:
            True when the reply should also be synthesized and delivered.
        """
        if not self.auto_voice_enable or self._voice_blocked(event):
            return False
        user_text = str(event.get_message_str() or "")
        now = time.monotonic()
        if _UNSUITABLE_RE.search(reply_text):
            return False
        spoken = self._clean_for_tts(reply_text)
        if not spoken or len(spoken) > self.auto_voice_max_chars:
            return False
        if _VOICE_REQUEST_RE.search(user_text) or (
            event.is_private_chat()
            and re.fullmatch(r"长?语音[。！？!?]?", user_text.strip())
        ):
            return True
        if len(spoken) < _AUTO_MIN_CHARS:
            return False
        weight = _AUTO_VOICE_EMOTION_WEIGHT.get(emotion, 0.0)
        if weight <= 0:
            # 中性回复、以及「因为用户提问才被判成 question」的普通问答，
            # 都不该只因为对方问了一句就被念出来。
            return False
        last = self._auto_voice_last.get(event.unified_msg_origin)
        if last is not None and now - last < self.auto_voice_min_interval_seconds:
            return False
        if _EMPHASIS_RE.search(reply_text):
            weight *= 1.2
        probability = min(1.0, self.auto_voice_probability / 100.0 * weight)
        return random.random() < probability

    def _note_auto_voice(
        self,
        event: AstrMessageEvent,
        reply_text: str,
        emotion: str,
    ) -> None:
        """Record the auto-voice time and log why this reply got a voice."""
        umo = str(getattr(event, "unified_msg_origin", "") or "")
        if umo:
            self._auto_voice_last[umo] = time.monotonic()
        logger.info(
            "[TtsEmotion] Automatic voice: emotion=%s chars=%d",
            emotion,
            len(reply_text),
        )

    def _voice_muted(self, event: AstrMessageEvent) -> bool:
        now = time.monotonic()
        umo = event.unified_msg_origin
        if now >= self._prune_after:
            self._prune_after = now + _GROUP_VOICE_COOLDOWN
            for entries, offset in (
                (self._text_only_until, 0),
                (self._group_voice_until, 0),
                (self._auto_voice_last, self.auto_voice_min_interval_seconds),
            ):
                for key, stamp in list(entries.items()):
                    if stamp + offset <= now:
                        del entries[key]
        if not event.get_extra(_MUTE_CHECKED):
            preference = None
            for match in _VOICE_PREFERENCE.finditer(event.get_message_str()):
                if match.lastgroup != "negated":
                    preference = match.lastgroup
            if preference == "mute" and umo:
                self._text_only_until[umo] = now + _MUTE_TTL
            elif preference == "resume":
                self._text_only_until.pop(umo, None)
            event.set_extra(_MUTE_CHECKED, True)
        return self._text_only_until.get(umo, 0) > now

    def _voice_blocked(
        self, event: AstrMessageEvent, *, reserve_group: bool = False
    ) -> bool:
        if (
            not self.enabled
            or not event.unified_msg_origin
            or event.is_stopped()
            or event.get_extra("action_type") == "live"
            or event.get_extra("agent_stop_requested")
            or event.get_extra("agent_user_aborted")
            or self._voice_muted(event)
            or event.get_extra(_TTS_SCHEDULED)
            or event.get_extra("_contextual_voice_recording_requested")
            or event.get_extra("_contextual_voice_recording_selected")
            or self._companion_handles_voice(event)
            or _contains_sensitive_text(event.get_message_str() or "")
        ):
            return True
        if not event.is_private_chat() and not event.get_extra(_GROUP_VOICE_RESERVED):
            group_id = event.get_group_id()
            key = (
                f"{event.get_platform_id()}:{group_id}"
                if group_id
                else event.unified_msg_origin
            )
            now = time.monotonic()
            if self._group_voice_until.get(key, 0) > now:
                return True
            if reserve_group:
                self._group_voice_until[key] = now + _GROUP_VOICE_COOLDOWN
                event.set_extra(_GROUP_VOICE_RESERVED, True)
        return False

    @staticmethod
    def _clean_for_tts(text: str) -> str:
        """去掉 Markdown、链接、括号里的动作描写和 emoji；不按字数硬切句子。"""
        line = re.sub(r"```.*?```", " ", str(text or ""), flags=re.S)
        line = re.sub(r"https?://\S+", " ", line)
        # （动作/神态）是写给眼睛看的，念出来会很怪：连括号带内容整段丢掉。
        # 循环几轮是为了处理「（笑（很小声））」这种嵌套，最多 3 层。
        for _ in range(3):
            stripped = re.sub(r"[（(][^（()）]*[）)]", " ", line)
            if stripped == line:
                break
            line = stripped
        line = re.sub(r"[*_`#>~\[\]（）()]+", " ", line)
        line = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]", "", line)
        line = re.sub(r"\s+", " ", line).strip()
        return line

    @staticmethod
    def _needs_translation(text: str) -> bool:
        """日文/英文等非中文台词需要翻译；纯中文只做原文字幕。"""
        text = str(text or "")
        if _KANA_RE.search(text):
            return True
        return (
            not _CHINESE_RE.search(text) and sum(char.isalpha() for char in text) >= 5
        )

    @staticmethod
    def _truncate_spoken_text(text: str) -> str:
        """只在极端超长时按句子边界截断，避免从句子中间切开。"""
        text = str(text or "").strip()
        if len(text) <= _MAX_SPOKEN_CHARS:
            return text
        window = text[:_MAX_SPOKEN_CHARS]
        cut = max(
            window.rfind("。"),
            window.rfind("！"),
            window.rfind("？"),
            window.rfind("…"),
            window.rfind("."),
            window.rfind("!"),
            window.rfind("?"),
        )
        if cut < _MAX_SPOKEN_CHARS // 2:
            return window.rstrip() + "…"
        return text[: cut + 1].rstrip()

    @staticmethod
    def _normalize_repeated_clauses(text: str) -> str:
        """把「A、A、A」改成「A。A。A。」，避免 TTS 合并重复短句。"""
        source = str(text or "").strip()
        parts = [part.strip() for part in source.split("、")]
        if len(parts) < 3:
            return source
        cores = [part.rstrip("。！？!? ") for part in parts]
        if not cores[0] or len(set(cores)) != 1:
            return source
        return "。".join(cores) + "。"

    @staticmethod
    def _audio_duration(path: str) -> float:
        """Read a WAV duration for diagnostics; return 0 on failure."""
        try:
            with wave.open(path, "rb") as audio:
                return audio.getnframes() / audio.getframerate()
        except (OSError, EOFError, wave.Error):
            return 0.0

    async def _translate_voice_text(self, umo: str, text: str) -> str:
        """把语音文本整理成中文，供语音后的字幕使用。"""
        if _contains_sensitive_text(text):
            return ""
        if not self._needs_translation(text):
            return text
        getter = getattr(self.context, "get_using_provider_async", None)
        try:
            provider = (
                await getter(umo)
                if callable(getter)
                else self.context.get_using_provider(umo)
            )
        except Exception as exc:  # noqa: BLE001 - 翻译失败不影响语音
            logger.debug(
                "[TtsEmotion] Subtitle provider unavailable: %s", type(exc).__name__
            )
            return ""
        if provider is None:
            return ""
        try:
            response = await asyncio.wait_for(
                provider.text_chat(
                    prompt=text,
                    contexts=[],
                    system_prompt=_TRANSLATION_SYSTEM_PROMPT,
                ),
                timeout=5,
            )
        except Exception as exc:  # noqa: BLE001 - 翻译失败不影响语音
            logger.warning(
                "[TtsEmotion] Subtitle translation failed: %s", type(exc).__name__
            )
            return ""
        translated = str(getattr(response, "completion_text", "") or "").strip()
        translated = re.sub(r"^\s*(?:译文|翻译|字幕)\s*[:：]\s*", "", translated)
        translated = re.sub(r"\s*\n+\s*", " ", translated).strip().strip("\"'“”")
        if (
            translated == text
            or not _CHINESE_RE.search(translated)
            or _contains_sensitive_text(translated)
        ):
            return ""
        return translated

    @filter.llm_tool(name="speak")
    async def speak_tool(
        self,
        event: AstrMessageEvent,
        text: str,
        emotion: str = "auto",
    ):
        """用文字转语音朗读本轮要说的一段完整对白。文字照常发，语音在文字之后单独发一条。

        用户要真实亲吻声、轻笑、低语、轻叹或点名本地录音时，优先使用 select_contextual_voice。
        这些声音由录音工具负责，避免把“么么哒”、笑声或动作描述当台词念出来。

        什么时候该主动用：情绪到位、句子短、说出来比打出来更有味道的时候——
        撒娇、抱怨、生气、被逗笑、认真安慰、道晚安，或者对方明显在等你的态度。
        什么时候不用：解释、教程、列点、报信息、长段落、带链接/代码/文件，
        以及对方说想打字聊的时候。一条回复只调用一次，一次读完一整段。

        要发语音就调用本工具，不要在正文里手写 <speak> 标签或 text="..." 参数。
        调用 speak 时，本步只发起工具调用，不要在同一步提前写出最终回复正文；等工具返回后再输出完整的文字回复。

        Args:
            text(string): 要读出来的完整一段话，不超过 300 字，不要按句拆成多次调用，
                不要带 emoji、Markdown 或链接
            emotion(string): 语气，可选 neutral/soft/happy/sad/sharp/angry/question；
                默认 auto 按内容判断
        """
        if (
            not self.enabled
            or not self.voice_tool_enable
            or event.get_extra(_TTS_PENDING)
        ):
            return _NOT_QUEUED
        if not isinstance(text, str) or _contains_sensitive_text(text):
            return _NOT_QUEUED
        line = self._clean_for_tts(text)
        if not line or self._voice_blocked(event, reserve_group=True):
            return _NOT_QUEUED
        chosen = str(emotion or "").strip().lower()
        if chosen not in _EMOTION_PROFILES:
            chosen = self._detect_emotion(line)
        event.set_extra(_TTS_PENDING, [{"text": line, "emotion": chosen}])
        return "语音已排入本轮，回合结束后会尝试发送。请保留能独立读懂的文字回复。"

    def _take_pending_voice(self, event: AstrMessageEvent) -> list[dict[str, str]]:
        """Read and clear the voice lines queued by the ``speak`` tool."""
        pending = event.get_extra(_TTS_PENDING)
        if not pending:
            return []
        event.set_extra(_TTS_PENDING, None)
        return (
            [item for item in pending if isinstance(item, dict)]
            if isinstance(pending, list)
            else []
        )

    @staticmethod
    def _companion_handles_voice(event: AstrMessageEvent) -> bool:
        """Yield when Private Companion already owns voice synthesis for this turn."""
        if getattr(event, "_private_companion_skip_tts_enhancement", None):
            return False
        state = event.get_extra("_companion_v2_core_reply_context")
        if not isinstance(state, dict):
            return False
        if state.get("_voice_authored"):
            return True
        prepared = state.get("prepared")
        policy = (
            prepared.get("voice_reply_policy") if isinstance(prepared, dict) else None
        )
        if policy is None:
            return False
        mode = getattr(policy, "trigger_mode", "")
        delivery = getattr(policy, "delivery_mode", "")
        return mode == "always" or (mode == "request" and delivery == "voice_only")

    def _schedule_voice(
        self,
        event: AstrMessageEvent,
        items: list[dict[str, str]],
        *,
        visible_text: str = "",
        with_subtitle: bool = True,
    ) -> bool:
        """Schedule at most one voice per event while respecting text-only requests.

        Args:
            event: Event carrying the request and per-reply deduplication state.
            items: Voice lines to synthesize.
            visible_text: Existing reply used as a subtitle fallback.
            with_subtitle: Whether to send a subtitle after the voice.

        Returns:
            True if a background task was started.
        """
        lines = [
            item
            for item in items
            if isinstance(item, dict) and str(item.get("text") or "").strip()
        ]
        if (
            not lines
            or _contains_sensitive_text(visible_text)
            or any(_contains_sensitive_text(str(item["text"])) for item in lines)
            or self._voice_blocked(event, reserve_group=True)
        ):
            return False
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(
                self._deliver_voice(
                    event.unified_msg_origin,
                    lines,
                    visible_text=visible_text,
                    with_subtitle=with_subtitle,
                )
            )
        except RuntimeError:  # no running loop / shutting down
            logger.warning("[TtsEmotion] Could not start voice delivery")
            return False
        self._voice_tasks.add(task)
        task.add_done_callback(self._voice_task_done)
        event.set_extra(_TTS_SCHEDULED, True)
        return True

    def _voice_task_done(self, task: asyncio.Task) -> None:
        """Forget a finished voice task and surface unexpected failures."""
        self._voice_tasks.discard(task)
        if task.cancelled():
            return
        try:
            error = task.exception()
        except Exception:  # noqa: BLE001 - task state race
            return
        if error is not None:
            logger.warning(
                "[TtsEmotion] Voice delivery failed: %s", type(error).__name__
            )

    async def _deliver_voice(
        self,
        umo: str,
        items: list[dict[str, str]],
        *,
        visible_text: str = "",
        with_subtitle: bool = True,
    ) -> None:
        """Synthesize queued lines as one voice message, then send its subtitle."""
        if not self.enabled or self._text_only_until.get(umo, 0) > time.monotonic():
            return
        raw_lines = [str(item.get("text") or "") for item in items]
        if _contains_sensitive_text("\n".join([*raw_lines, visible_text])):
            return
        lines: list[str] = []
        emotions: list[str] = []
        for item, raw in zip(items, raw_lines, strict=True):
            line = self._clean_for_tts(raw)
            if line:
                lines.append(line)
                emotion = str(item.get("emotion") or "").strip().lower()
                emotions.append(
                    emotion
                    if emotion in _EMOTION_PROFILES
                    else self._detect_emotion(line)
                )
        if not lines:
            return

        spoken = self._truncate_spoken_text(
            self._normalize_repeated_clauses("\n".join(lines))
        )
        if not spoken or _contains_sensitive_text(spoken):
            return
        emotion = (
            emotions[0] if len(set(emotions)) == 1 else self._detect_emotion(spoken)
        )
        try:
            provider = await self.context.get_using_tts_provider_async(umo)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[TtsEmotion] Voice provider unavailable: %s", type(exc).__name__
            )
            return
        if provider is None:
            logger.warning("[TtsEmotion] No configured voice provider for this session")
            return
        try:
            # The provider may have been created after choose_emotion patched
            # its peers; patch this instance too so text_lang/emotion apply.
            self._patch_provider(provider)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "[TtsEmotion] Voice provider patch failed: %s", type(exc).__name__
            )

        audio_path = None
        try:
            async with self._synthesis_slots:
                if (
                    not self.enabled
                    or self._text_only_until.get(umo, 0) > time.monotonic()
                ):
                    return
                token = _CURRENT_EMOTION.set(emotion)
                try:
                    audio_path = await asyncio.wait_for(
                        provider.get_audio(spoken), timeout=_SYNTHESIS_TIMEOUT
                    )
                finally:
                    _CURRENT_EMOTION.reset(token)
            if (
                not audio_path
                or not self.enabled
                or self._text_only_until.get(umo, 0) > time.monotonic()
            ):
                return
            logger.info(
                "[TtsEmotion] Voice generated: chars=%d duration=%.2fs",
                len(spoken),
                self._audio_duration(str(audio_path)),
            )
            sent = await self.context.send_message(
                umo,
                MessageChain([Comp.Record.fromFileSystem(path=audio_path)]),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[TtsEmotion] Voice synthesis or send failed: %s", type(exc).__name__
            )
            return
        finally:
            if audio_path:
                self._remove_temp_file(audio_path)

        if not sent or not with_subtitle:
            return
        subtitle = await self._translate_voice_text(umo, spoken)
        if (
            not subtitle
            and _CHINESE_RE.search(visible_text)
            and visible_text.strip() != spoken
        ):
            subtitle = visible_text.strip()
        if subtitle:
            try:
                await self.context.send_message(
                    umo,
                    MessageChain([Comp.Plain(f"{_SUBTITLE_PREFIX}{subtitle}")]),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[TtsEmotion] Subtitle send failed: %s", type(exc).__name__
                )
