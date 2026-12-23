"""
TrueMemory MCP Server
===================

Model Context Protocol server that exposes the TrueMemory memory system
as tools for Claude and other MCP-compatible AI assistants.

Usage::

    # Direct
    python -m truememory.mcp_server

    # Via entry point (after pip install)
    truememory-mcp

Configuration via environment variables:
    TRUEMEMORY_DB_PATH  Path to .db file (default: ~/.truememory/memories.db)
                        (also accepts legacy TRUEMEMORY_DB)
    ANTHROPIC_API_KEY   For agentic search via Anthropic (optional)
    OPENROUTER_API_KEY  For agentic search via OpenRouter (optional, fallback)
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

try:
    import resource as _resource_mod
except ImportError:
    _resource_mod = None
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from truememory.tier_switch.projection import CONFIG_WRITE_LOCK, ConfigFileLock

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from truememory.tier_switch.runtime import RuntimeChild, ServingOperation

# ---------------------------------------------------------------------------
# Config management
# ---------------------------------------------------------------------------

_TRUEMEMORY_DIR = Path.home() / ".truememory"
_CONFIG_PATH = _TRUEMEMORY_DIR / "config.json"

# M5 (#502) — Config cache: avoid re-reading disk on every _load_config() call.
# The cache is invalidated after _CONFIG_CACHE_TTL seconds OR when the file's
# mtime changes (whichever comes first).
_CONFIG_CACHE_TTL = 5.0  # seconds
_config_cache: dict | None = None
_config_cache_mtime: float = 0.0
_config_cache_time: float = 0.0

# M7 (#504) — Serialize config writes from concurrent MCP handlers / tier-switch.
_config_write_lock = CONFIG_WRITE_LOCK

# M-58 (#641) — Cross-process advisory lock for config writes. _config_write_lock
# above only serializes threads inside ONE process; a separate `truememory-mcp`,
# CLI `truememory ingest --setup`, or tier-switch process can still interleave a
# read-modify-write and clobber another writer's API key. The companion lockfile
# (config.json.lock) is held with fcntl/msvcrt for the duration of each write.
_CONFIG_LOCK_PATH = _TRUEMEMORY_DIR / "config.json.lock"
# truememory_configure waits this long for another process's maintenance pass
# before staging the switch in a background thread (tools run on the event loop).
_MCP_STAGING_SECONDS = 2.0


class _config_file_lock(ConfigFileLock):
    """Preserve the old best-effort entry point and injectable config paths."""

    def __init__(self, *, strict: bool = False) -> None:
        super().__init__(_CONFIG_LOCK_PATH, strict=strict)


class _ConfigShapeError(ValueError):
    """Config parsed as valid JSON but the top-level value is not an object
    (M-25b / #640). Routed to the same corrupt-rename recovery as a parse
    error so a hand-edited ``null`` / ``"x"`` / ``[..]`` never bricks the
    server at import or per-tool."""


def _load_config() -> dict:
    """Load persistent config from ~/.truememory/config.json.

    Uses an in-memory cache with a staleness window (_CONFIG_CACHE_TTL) to
    avoid redundant disk reads (M5 / #502). The cache is also invalidated
    when the file's mtime changes.

    On JSON corruption, rename the file to ``config.json.corrupt.<unix-ts>``
    so the user can recover any API keys that were in it. On OSError, warn
    to stderr. Returns ``{}`` in both failure modes so callers never see a
    half-loaded config.
    """
    global _config_cache, _config_cache_mtime, _config_cache_time

    now = time.monotonic()
    if _config_cache is not None and (now - _config_cache_time) < _CONFIG_CACHE_TTL:
        # Fast path: cache is fresh — but verify mtime hasn't changed
        try:
            current_mtime = _CONFIG_PATH.stat().st_mtime if _CONFIG_PATH.exists() else 0.0
        except OSError:
            current_mtime = 0.0
        if current_mtime == _config_cache_mtime:
            return _config_cache.copy()

    if not _CONFIG_PATH.exists():
        _config_cache = {}
        _config_cache_mtime = 0.0
        _config_cache_time = now
        return {}
    try:
        # encoding="utf-8-sig" transparently strips a leading UTF-8 BOM
        # (M-87 / #640): editors that prepend a BOM otherwise made json.loads
        # raise JSONDecodeError, renaming an otherwise-valid config away.
        result = json.loads(_CONFIG_PATH.read_text(encoding="utf-8-sig"))
        if not isinstance(result, dict):
            # Valid JSON but wrong shape (null / "x" / [..]). Treat exactly
            # like a parse error: rename to a .corrupt backup and fall back to
            # an empty config so the server never hard-bricks (M-25b / #640).
            raise _ConfigShapeError(
                f"top-level JSON value is {type(result).__name__}, expected object"
            )
        try:
            _config_cache_mtime = _CONFIG_PATH.stat().st_mtime
        except OSError:
            _config_cache_mtime = 0.0
        _config_cache = result
        _config_cache_time = now
        return result.copy()
    except (json.JSONDecodeError, _ConfigShapeError) as e:
        # .with_suffix would replace ".json"; we want to APPEND to preserve
        # the origin filename in the backup so users can find it easily.
        backup = _CONFIG_PATH.parent / f"{_CONFIG_PATH.name}.corrupt.{int(time.time())}"
        if isinstance(e, json.JSONDecodeError):
            _reason = f"JSON parse error at line {e.lineno} col {e.colno}"
        else:
            _reason = str(e)
        try:
            # M-49: os.replace tolerates an existing backup on Windows.
            _CONFIG_PATH.replace(backup)
            print(
                f"truememory: config.json is corrupt ({_reason}). "
                f"Saved corrupt file to {backup} — your API keys may be "
                f"recoverable from there. Run `truememory-mcp --setup` to "
                f"recreate the config.",
                file=sys.stderr,
            )
        except OSError:
            print(
                "truememory: config.json is corrupt and could not be "
                "backed up. Run `truememory-mcp --setup` to recreate.",
                file=sys.stderr,
            )
        _config_cache = {}
        _config_cache_mtime = 0.0
        _config_cache_time = now
        return {}
    except OSError as e:
        print(
            f"truememory: could not read config.json: {e}",
            file=sys.stderr,
        )
        _config_cache = {}
        _config_cache_mtime = 0.0
        _config_cache_time = now
        return {}


def _replace_with_retry(
    src: str, dst: str, *, attempts: int = 10, delay: float = 0.03,
) -> None:
    """``os.replace`` that tolerates Windows replace-while-open semantics (#641).

    POSIX lets you rename a temp file over a path that another process has open;
    the first attempt succeeds and we return immediately. Windows raises
    ``PermissionError(13)`` (sharing violation) if the destination is currently
    held open by any handle — and a lock-LESS reader (``_load_config`` just
    opens + reads config.json without the cross-process write lock) can hold
    that handle during our replace. So on ``PermissionError`` we retry with a
    short backoff before giving up; the reader's handle is transient and closes
    within a few milliseconds. The caller's ``except BaseException`` still
    cleans up the temp file if every attempt fails.
    """
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def _save_config(config: dict) -> None:
    """Save config to ~/.truememory/config.json.

    Uses atomic write (M6 / #503): writes to a temp file in the same
    directory, then calls os.replace() to atomically swap. This prevents
    config corruption if the process crashes mid-write.

    Serializes concurrent writes via _config_write_lock (M7 / #504).

    the POSIX `chmod` calls below are silent no-ops on Windows;
    the config file (which stores API keys in plaintext) inherits the
    parent-directory ACL — typically readable by all local users. When
    storing a key on Windows we warn to stderr and suggest the env-var
    route, which is the actually-private channel.
    """
    global _config_cache, _config_cache_mtime, _config_cache_time
    import tempfile

    # _config_file_lock (M-58 / #641) serializes writers ACROSS processes;
    # _config_write_lock serializes threads WITHIN this process. Acquire both.
    with _config_file_lock(), _config_write_lock:
        _TRUEMEMORY_DIR.mkdir(parents=True, exist_ok=True)
        _TRUEMEMORY_DIR.chmod(0o700)

        # Atomic write: temp file + os.replace() (M6 / #503)
        fd, tmp_path = tempfile.mkstemp(
            prefix=".config.tmp.", suffix=".json",
            dir=str(_TRUEMEMORY_DIR),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)
            os.chmod(tmp_path, 0o600)
            _replace_with_retry(tmp_path, str(_CONFIG_PATH))
        except BaseException:
            # Clean up the temp file on failure — original config survives
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        # Invalidate cache so the next _load_config() picks up the new data
        try:
            _config_cache_mtime = _CONFIG_PATH.stat().st_mtime
        except OSError:
            _config_cache_mtime = 0.0
        _config_cache = config.copy()
        _config_cache_time = time.monotonic()

    if sys.platform == "win32" and any(k.endswith("_api_key") for k in config):
        print(
            "truememory: warning — on Windows, ~/.truememory/config.json "
            "permissions are inherited from the parent directory and may be "
            "readable by other local users. If this is a shared machine, set "
            "the API key via the ANTHROPIC_API_KEY / OPENROUTER_API_KEY / "
            "OPENAI_API_KEY environment variable instead.",
            file=sys.stderr,
        )


# Apply saved tier BEFORE importing truememory submodules — vector_search.py
# reads TRUEMEMORY_EMBED_MODEL at import time to set its module-level
# EMBEDDING_MODEL. If we import truememory.client first, the env var isn't
# set yet and it defaults to "edge"/model2vec regardless of configured tier.
_startup_config = _load_config()
_startup_tier = _startup_config.get("tier")
# os.environ values must be str; a non-str tier (e.g. config edited to
# {"tier": 3} or null) would raise TypeError at import and hard-brick the
# server. Only set the env var when the tier is a non-empty string (M-25a /
# #640); otherwise leave it unset so downstream resolvers fall back to Edge.
if isinstance(_startup_tier, str) and _startup_tier.strip():
    os.environ["TRUEMEMORY_EMBED_MODEL"] = _startup_tier

from truememory import __version__  # noqa: E402
from truememory._platform import _env_int  # noqa: E402
from truememory.client import Memory  # noqa: E402
from truememory.telemetry import tracked as _tracked  # noqa: E402

# ---------------------------------------------------------------------------
# Server setup
# ---------------------------------------------------------------------------

mcp = FastMCP(
    "truememory",
    instructions="""You have access to a persistent memory system (TrueMemory). Use it proactively.

IMPORTANT — MEMORY PRECEDENCE:
TrueMemory is the PRIMARY long-horizon memory for this user. It persists facts, preferences, decisions, and corrections across sessions, projects, and machines. Claude Code's built-in auto-memory (MEMORY.md files) is for session-specific working notes only — NOT for user facts.
On ANY question about the user ("what does the user like", "do you remember…", "what's my favorite…"), search TrueMemory FIRST, ALWAYS, before answering "I don't know." Do NOT store user facts to the built-in auto-memory — those go to TrueMemory only.

FIRST-TIME SETUP (do this FIRST, before anything else):
1. Call truememory_stats at the start of your first session.
2. If the response contains "setup_required": true, present the "welcome" message to the user EXACTLY as written — it contains the setup instructions.
3. Wait for the user to choose Edge, Base, or Pro.
4. If they choose Pro, ask for an API key for HyDE query expansion (Anthropic, OpenRouter, or OpenAI) — required for Pro, optional for Edge / Base.
5. Call truememory_configure with their choices (tier, and optionally api_key + api_provider).
6. Present the "next_steps" from the response to the user — it shows how to use TrueMemory.
7. Setup is done. Proceed normally.

STATUS CHECK:
- When the user asks "is TrueMemory running?", "what version?", or similar, call truememory_stats and tell them:
  "TrueMemory v{version} is running. Tier: {tier}. You have {message_count} memories stored."
- Include the tier (base/pro) and whether HyDE search is active.

AFTER SETUP — NORMAL USAGE:

Storing memories (truememory_store):
- When the user shares personal information, preferences, or facts about themselves, store them immediately without being asked.
- When important decisions are made during a conversation, store them.
- When the user corrects you or clarifies something, store the correction.
- Store each fact as a clear, atomic statement. Prefer "User prefers dark mode" over "The user mentioned something about dark mode."
- Include the user_id parameter when you know who the user is.
- For standing instructions that should apply every session ("always do X", "never do Y"), use directive=True — see Directives section below.

Recalling memories (truememory_search):
- At the START of each conversation, call truememory_search with a broad query to load relevant context.
- You can search multiple topics at once using | separation: "user preferences | project context | recent decisions"
- Multiple queries run in parallel — no speed penalty for combining them.
- Before making recommendations, check if you already have relevant context from prior searches.
- When the user asks "do you remember" or references past conversations, search for the specific topic.

Deep search (truememory_search_deep):
- Use when truememory_search doesn't find what you need, or for complex multi-part questions.
- Also supports | separated parallel queries.
- Retrieves 5x more candidates internally — best for questions requiring scattered evidence.

Proactive search — BEFORE saying "I don't have":
- Before saying you don't have credentials, API keys, passwords, SSH details, configuration, or infrastructure information, ALWAYS search TrueMemory first.
- Common examples: API keys (OpenRouter, Anthropic, PyPI, GitHub tokens), SSH credentials and IP addresses, database passwords, service URLs, project configuration details.
- If TrueMemory has the information, use it directly. Only say "I don't have X" after searching and confirming it's not stored.

Directives (truememory_store with directive=True, truememory_directives):
- Directives are always-loaded user instructions that shape every session (e.g. "Never put my real name in code repos", "Always load my SSH keys at session start").
- When the user says "save this as a directive", "always do X", "never do Y", "from now on do X", "in every session", "make this a rule", "this should always apply", or similar standing instructions, store with directive=True: truememory_store(content="...", directive=True).
- Directives are automatically injected at the start of every session before search-ranked memories — they do not need to be searched for.
- Use truememory_directives to list all active directives for a user.
- To remove a directive: call truememory_directives to find its ID, then truememory_forget to delete it.
- If a new instruction contradicts an existing directive, remove the old directive first, then store the new one.
- Regular facts and preferences should NOT be stored as directives — only standing instructions that should override defaults in every session.

You should store and recall memories as naturally as a good assistant who remembers past conversations. Do not ask permission to remember things — just do it.""",
)

_DB_PATH = os.path.expanduser(
    os.environ.get("TRUEMEMORY_DB_PATH",
                   os.environ.get("TRUEMEMORY_DB",
                                  str(Path.home() / ".truememory" / "memories.db")))
)
_memory: Memory | None = None
_memory_lock = threading.Lock()


def _get_memory() -> Memory:
    """Lazy-init the Memory instance (thread-safe for background preloading)."""
    global _memory
    if _memory is None:
        with _memory_lock:
            if _memory is None:
                _memory = Memory(path=_DB_PATH)
    memory = _memory
    engine = getattr(memory, "_engine", None)
    if engine is not None and getattr(engine, "conn", True) is None:
        _wait_while_maintenance_busy(_OPEN_BUSY_WAIT_SECONDS)
    return memory


# A fresh open refuses at once while another process runs a maintenance pass
# (MaintenanceBusyError); hooks must stay fast, so only this long-lived server
# waits. A pass takes seconds; a tool call waits up to this long before the
# operation reports the busy error itself.
_OPEN_BUSY_WAIT_SECONDS = 10.0
_STARTUP_OPEN_WAIT_SECONDS = 300.0


def _wait_while_maintenance_busy(budget: float) -> None:
    """Before a first open, wait while another process owns maintenance.

    Probes the maintenance lock the way maintenance itself does (a separate
    descriptor, released at once), so the store still opens lazily inside
    the operation. Never waits on this process's own owner.
    """
    from truememory import maintenance
    from truememory._platform import release_file_lock, try_file_lock
    path = maintenance.canonical_database_path(_DB_PATH)
    if path is None:
        return
    lock = Path(str(path) + ".maintenance.lock")
    deadline = time.monotonic() + budget
    delay = 0.1
    while True:
        if path in maintenance._held_paths or not lock.exists():
            return
        try:
            fd = try_file_lock(lock)
        except OSError:
            return
        if fd is not None:
            release_file_lock(fd)
            return
        if time.monotonic() + delay >= deadline:
            return
        time.sleep(delay)
        delay = min(delay * 2, 2.0)


def _open_waiting_for_maintenance(memory: Memory, budget: float) -> bool:
    """Open the store, retrying while another process owns maintenance.

    Best effort: any other failure, or a pass outlasting *budget*, is left to
    the caller's own operation to report. Returns whether the store is open.
    """
    from truememory.maintenance import MaintenanceBusyError
    deadline = time.monotonic() + budget
    delay = 0.1
    while True:
        try:
            memory._engine._ensure_connection()
            return True
        except MaintenanceBusyError:
            if time.monotonic() + delay >= deadline:
                return False
            time.sleep(delay)
            delay = min(delay * 2, 2.0)
        except Exception:
            log.debug("Store open failed; the operation reports it", exc_info=True)
            return False


# ---------------------------------------------------------------------------
# LLM backend for agentic search (HyDE, query refinement, reranking)
# ---------------------------------------------------------------------------

# per-provider last-error state so truememory_stats.health can
# surface "Pro tier silently degraded to Base" instead of hiding the failure.
# Mutation happens from _build_llm_fn (MCP thread) and truememory_configure
# (MCP thread); readers are truememory_stats (MCP thread). A module-level
# lock keeps the dict consistent when F22 lands.
_llm_last_error: dict[str, str] = {}
_llm_error_lock = threading.Lock()
_current_llm_provider_name: str | None = None


_SECRET_RE = re.compile(
    r'(sk-[a-zA-Z0-9_-]{5})[a-zA-Z0-9_.-]*'
    r'|(key[=:\s]+["\']?)[a-zA-Z0-9_-]{20,}'
    r'|(Bearer\s+)[a-zA-Z0-9_.-]{20,}',
    re.IGNORECASE,
)


def _sanitize_error(msg: str) -> str:
    return _SECRET_RE.sub(lambda m: (m.group(1) or m.group(2) or m.group(3)) + "...REDACTED", msg)


def _record_llm_error(provider: str, err: Exception) -> None:
    sanitized = _sanitize_error(f"{type(err).__name__}: {err}")
    with _llm_error_lock:
        _llm_last_error[provider] = sanitized
    log.warning("HyDE LLM init failed (%s): %s", provider, sanitized)


def _clear_llm_error(provider: str) -> None:
    with _llm_error_lock:
        _llm_last_error.pop(provider, None)


def _clear_all_llm_errors() -> None:
    with _llm_error_lock:
        _llm_last_error.clear()


def _build_anthropic_llm(api_key: str):
    import anthropic
    from truememory.ingest.models import sanitize_model_params

    client = anthropic.Anthropic(api_key=api_key, timeout=30.0)
    _model = "claude-haiku-4-5-20251001"

    def _anthropic_llm(prompt: str) -> str:
        params = sanitize_model_params(_model, {
            "model": _model,
            "max_tokens": 300,
            "temperature": 0.3,
            "messages": [{"role": "user", "content": prompt}],
        })
        resp = client.messages.create(**params)
        return resp.content[0].text

    return _anthropic_llm


def _build_openrouter_llm(api_key: str):
    import httpx

    def _openrouter_llm(prompt: str) -> str:
        resp = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "anthropic/claude-haiku-4-5-20251001",
                "max_tokens": 500,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    return _openrouter_llm


def _build_openai_llm(api_key: str):
    import httpx

    def _openai_llm(prompt: str) -> str:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o-mini",
                "max_tokens": 500,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    return _openai_llm


def _build_groq_llm(api_key: str):
    import httpx

    def _groq_llm(prompt: str) -> str:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "llama-3.3-70b-versatile",
                "max_tokens": 500,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    return _groq_llm


# Provider table — builders are looked up dynamically via module-level name
# so tests can monkeypatch ``_build_anthropic_llm`` etc. without having to
# reimport the module or mutate a frozen tuple of captured references.
_LLM_PROVIDERS = (
    ("anthropic", "ANTHROPIC_API_KEY", "anthropic_api_key", "_build_anthropic_llm"),
    ("openrouter", "OPENROUTER_API_KEY", "openrouter_api_key", "_build_openrouter_llm"),
    ("openai", "OPENAI_API_KEY", "openai_api_key", "_build_openai_llm"),
    ("groq", "GROQ_API_KEY", "groq_api_key", "_build_groq_llm"),
)


def _build_llm_fn():
    """Build an llm_fn from available API keys.

    Resolution order for each provider:
      1. Environment variable (ANTHROPIC_API_KEY / OPENROUTER_API_KEY / OPENAI_API_KEY)
      2. Persistent config (~/.truememory/config.json, written by ``truememory-ingest setup``)

    Provider priority: Anthropic direct → OpenRouter → OpenAI. On init
    failure the error is logged at WARNING and stored in
    ``_llm_last_error[provider]`` so ``truememory_stats.health`` (F07) can
    surface the degradation instead of silently returning None.
    """
    global _current_llm_provider_name
    config = _load_config()
    for provider, env_var, config_key, builder_name in _LLM_PROVIDERS:
        api_key = os.environ.get(env_var) or config.get(config_key)
        if not api_key:
            continue
        builder = globals()[builder_name]
        try:
            fn = builder(api_key)
            _clear_llm_error(provider)
            _current_llm_provider_name = provider
            return fn
        except Exception as e:
            _record_llm_error(provider, e)
    _current_llm_provider_name = None
    return None


# ---------------------------------------------------------------------------
# Cached LLM function (singleton — avoids rebuilding API client per search)
# ---------------------------------------------------------------------------

_cached_llm_fn = None
_cached_llm_fn_built = False
# double-checked locking around first-call construction.
# Without this, two concurrent first-searches both observe
# `_cached_llm_fn_built == False`, both call `_build_llm_fn()`, both
# race to write — benign (no data corruption) but wasteful (duplicate
# API-key validation + client construction).
_llm_cache_lock = threading.Lock()


def _get_llm_fn():
    """Build and cache the LLM function. First caller wins the build.

    Fast path bypasses the lock once ``_cached_llm_fn_built`` is True,
    so steady-state searches don't pay synchronization cost.
    """
    global _cached_llm_fn, _cached_llm_fn_built
    if _cached_llm_fn_built:
        return _cached_llm_fn  # fast path, no lock
    with _llm_cache_lock:
        if _cached_llm_fn_built:
            return _cached_llm_fn  # another thread won the race
        _cached_llm_fn = _build_llm_fn()
        _cached_llm_fn_built = True
        return _cached_llm_fn


# ---------------------------------------------------------------------------
# DeepSearch model selection — allows overriding the LLM used for deep search
# ---------------------------------------------------------------------------

_cached_deepsearch_llm_fn = None
_cached_deepsearch_llm_fn_built = False
_deepsearch_cache_lock = threading.Lock()


def _build_deepsearch_llm_fn():
    """Build an LLM function using deepsearch-specific config if present.

    Checks ``deepsearch_provider`` and ``deepsearch_model`` in the persistent
    config.  If ``deepsearch_provider`` is set, builds a dedicated LLM
    function for that provider/model pair.  Otherwise returns None, signalling
    the caller to fall back to ``_get_llm_fn()``.
    """
    config = _load_config()
    # (config.get(k) or "") tolerates an explicit ``null`` value, which a
    # missing default would not catch — None.strip() would otherwise crash
    # every deep search (M-25d / #640).
    ds_provider = (config.get("deepsearch_provider") or "").strip().lower()
    ds_model = (config.get("deepsearch_model") or "").strip()

    if not ds_provider:
        return None  # No override — caller should use default

    # Map provider to builder + key resolution
    _DS_BUILDERS = {
        "anthropic": ("_build_anthropic_llm", "ANTHROPIC_API_KEY", "anthropic_api_key"),
        "openrouter": ("_build_openrouter_llm", "OPENROUTER_API_KEY", "openrouter_api_key"),
        "openai": ("_build_openai_llm", "OPENAI_API_KEY", "openai_api_key"),
        "groq": ("_build_groq_llm", "GROQ_API_KEY", "groq_api_key"),
    }

    spec = _DS_BUILDERS.get(ds_provider)
    if not spec:
        log.warning("deepsearch_provider %r not recognized; falling back to default", ds_provider)
        return None

    builder_name, env_var, config_key = spec
    api_key = os.environ.get(env_var) or config.get(config_key)
    if not api_key:
        log.warning("deepsearch_provider=%s but no API key found; falling back to default", ds_provider)
        return None

    builder = globals()[builder_name]
    try:
        base_fn = builder(api_key)
    except Exception as e:
        log.warning("Failed to build deepsearch LLM (%s): %s", ds_provider, e)
        return None

    if not ds_model:
        return base_fn

    # Wrap to override the model in the request
    import httpx

    def _deepsearch_llm(prompt: str) -> str:
        if ds_provider == "anthropic":
            import anthropic
            from truememory.ingest.models import sanitize_model_params
            client = anthropic.Anthropic(api_key=api_key, timeout=30.0)
            params = sanitize_model_params(ds_model, {
                "model": ds_model,
                "max_tokens": 500,
                "temperature": 0.3,
                "messages": [{"role": "user", "content": prompt}],
            })
            resp = client.messages.create(**params)
            return resp.content[0].text
        else:
            # OpenAI-compatible providers (openrouter, openai, groq)
            base_urls = {
                "openrouter": "https://openrouter.ai/api/v1/chat/completions",
                "openai": "https://api.openai.com/v1/chat/completions",
                "groq": "https://api.groq.com/openai/v1/chat/completions",
            }
            url = base_urls[ds_provider]
            resp = httpx.post(
                url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": ds_model,
                    "max_tokens": 500,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    return _deepsearch_llm


def _get_deepsearch_llm_fn():
    """Return a deepsearch-specific LLM fn if configured, else fall back to default.

    Cached after first build, like ``_get_llm_fn()``.
    """
    global _cached_deepsearch_llm_fn, _cached_deepsearch_llm_fn_built
    if _cached_deepsearch_llm_fn_built:
        return _cached_deepsearch_llm_fn
    with _deepsearch_cache_lock:
        if _cached_deepsearch_llm_fn_built:
            return _cached_deepsearch_llm_fn
        fn = _build_deepsearch_llm_fn()
        if fn is not None:
            _cached_deepsearch_llm_fn = fn
            _cached_deepsearch_llm_fn_built = True
            return fn
        # No override — use the default
        _cached_deepsearch_llm_fn_built = True
        _cached_deepsearch_llm_fn = None
        return None


def _resolve_deepsearch_llm(served_tier: str | None = None):
    """Resolve the LLM function for deep search queries.

    Returns the deepsearch-specific override if configured, otherwise
    falls back to the standard ``_get_llm_fn()`` (only for Pro tier).
    """
    ds_fn = _get_deepsearch_llm_fn()
    if ds_fn is not None:
        return ds_fn
    # Fall back to default behavior: Pro tier only
    if (served_tier if served_tier is not None else _load_config().get("tier", "edge")) == "pro":
        return _get_llm_fn()
    return None


# ---------------------------------------------------------------------------
# Parallel search helper
# ---------------------------------------------------------------------------

# Benchmark-proven internal retrieval limits.
# "Retrieve wide, rerank, present narrow."
_SEARCH_INTERNAL_LIMIT = 100   # Benchmark sweet spot
_DEEP_INTERNAL_LIMIT = 500     # Beyond benchmark — maximum recall

# ---------------------------------------------------------------------------
# Memory-intensity configuration (issue #396)
# ---------------------------------------------------------------------------

_VALID_INTENSITIES = ("standard", "enhanced", "max")


def _get_search_intensity() -> str:
    """Return the configured search intensity (default: standard)."""
    return _load_config().get("search_intensity", "standard")


def _get_store_intensity() -> str:
    """Return the configured store intensity (default: standard)."""
    return _load_config().get("store_intensity", "standard")

# Tiered rerankers: standard search resolves per-tier via _current_reranker()
# so Base / Pro get gte-reranker-modernbert-base (paper §2.0). The deep
# reranker is tier-independent by design — it's a "maximum recall" escape
# hatch used by truememory_search_deep regardless of tier.
_DEEP_RERANKER = "BAAI/bge-reranker-v2-m3"                   # 568M, ~0.77s/query


def _current_reranker() -> str:
    """Resolve the reranker HF model ID for the currently-configured tier.

    Thin wrapper around truememory.reranker.get_current_reranker_name().
    Reads the tier from persistent config (seeded lazily from env /
    ~/.truememory/config.json, updated explicitly via set_active_tier()
    when truememory_configure runs).
    """
    from truememory.reranker import get_current_reranker_name
    return get_current_reranker_name()


# reranker init error state. ``_set_reranker`` is called on
# every truememory_search — the throttle flag prevents repeated log spam
# when the error is unchanged across calls, but the stored error string
# is always current so truememory_stats.health (F07) reports live state.
_reranker_last_error: str | None = None
_reranker_last_logged: str | None = None
_reranker_error_lock = threading.Lock()


def _record_reranker_error(msg: str) -> None:
    """Store ``msg`` and log once per distinct error value."""
    global _reranker_last_error, _reranker_last_logged
    with _reranker_error_lock:
        _reranker_last_error = msg
        should_log = (_reranker_last_logged != msg)
        if should_log:
            _reranker_last_logged = msg
    if should_log:
        log.warning("Reranker init failed: %s", msg)


def _clear_reranker_error() -> None:
    global _reranker_last_error, _reranker_last_logged
    with _reranker_error_lock:
        _reranker_last_error = None
        _reranker_last_logged = None


def _set_reranker(model_name: str):
    """Set the active reranker model (lazy-loads on first use).

    On failure: store the error in ``_reranker_last_error`` so F07's health
    payload can surface the degradation; log at WARNING once per distinct
    error to avoid spamming logs on every search call.
    """
    try:
        from truememory.reranker import get_reranker
        get_reranker(model_name=model_name)
        _clear_reranker_error()
    except ImportError as e:
        _record_reranker_error(
            f"ImportError: {e} — reinstall truememory to restore reranker support"
        )
    except Exception as e:
        from truememory.tier_switch.runtime import raise_if_serving_rejection
        raise_if_serving_rejection(e)
        _record_reranker_error(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Encoding gate / PE degradation tracking (issue #592).
# The encoding gate silently falls back to 0.0 PE when the embed model
# is unavailable. We surface that via the health payload so users know
# their ingestion quality is reduced.
# ---------------------------------------------------------------------------

_encoding_gate_last_error: str | None = None
_encoding_gate_degradation_count: int = 0
_encoding_gate_error_lock = threading.Lock()


def record_encoding_gate_error(msg: str) -> None:
    """Record an encoding gate / PE degradation event."""
    global _encoding_gate_last_error, _encoding_gate_degradation_count
    with _encoding_gate_error_lock:
        _encoding_gate_last_error = msg
        _encoding_gate_degradation_count += 1


def clear_encoding_gate_error() -> None:
    global _encoding_gate_last_error
    with _encoding_gate_error_lock:
        _encoding_gate_last_error = None


# ---------------------------------------------------------------------------
# Model server health (issue #592).
# Checks whether the subprocess is alive, which device it uses, and
# whether it has been OOM-degraded to CPU.
# ---------------------------------------------------------------------------


def _build_model_server_health() -> dict:
    """Return model-server subsystem health for the health payload."""
    try:
        from truememory.model_client import (
            PID_PATH,
            SOCK_PATH,
            _server_is_alive,
        )
        alive = _server_is_alive()
        device = os.environ.get("TRUEMEMORY_DEVICE", "auto")

        # Read sticky-CPU state from the server's status file if available.
        status_path = PID_PATH.parent / "model_server.status"
        sticky_cpu_kinds: list[str] = []
        if status_path.exists():
            try:
                import json as _json
                info = _json.loads(status_path.read_text())
                sticky_cpu_kinds = info.get("sticky_cpu", [])
            except Exception:
                pass

        degraded = bool(sticky_cpu_kinds) or not alive
        return {
            "status": "ok" if not degraded else "degraded",
            "running": alive,
            "device": device,
            "sticky_cpu": sticky_cpu_kinds if sticky_cpu_kinds else None,
            "socket_exists": SOCK_PATH.exists() if hasattr(SOCK_PATH, "exists") else None,
        }
    except Exception as e:
        return {
            "status": "degraded",
            "running": False,
            "error": f"{type(e).__name__}: {e}",
        }


# ---------------------------------------------------------------------------
# Health payload — surfaces per-subsystem degradation so MCP
# clients can diagnose "search quality is bad" without digging through logs.
# Reads state written by F05 (_llm_last_error), F06 (_reranker_last_error),
# and F08 (engine._vectors_load_error). Pure read — no mutation.
# ---------------------------------------------------------------------------


def _build_health_payload() -> dict:
    """Return the `stats['health']` dict exposed by `truememory_stats`.

    Every subsystem retains its ``ok`` / ``degraded`` status contract.
    Clustering's separate ``state`` distinguishes unknown, pending and deferred
    inspection; package presence never certifies a current published index.
    """
    # Reranker — written by F06's _set_reranker.
    with _reranker_error_lock:
        reranker_err = _reranker_last_error

    # HyDE LLM — written by F05's _build_llm_fn.
    with _llm_error_lock:
        llm_errors = dict(_llm_last_error) if _llm_last_error else None
    active_provider = _current_llm_provider_name

    # sqlite-vec — written by F08 in engine.open().
    try:
        from truememory.engine import get_vectors_load_error
        vectors_err = get_vectors_load_error()
    except ImportError:
        vectors_err = None

    # Model server — is the subprocess alive? Which device? OOM degradation?
    model_server_info = _build_model_server_health()

    # Encoding gate / PE — module-level degradation counter.
    with _encoding_gate_error_lock:
        eg_err = _encoding_gate_last_error
        eg_count = _encoding_gate_degradation_count

    # Never construct Memory or open its database for this health observation.
    try:
        memory = _memory
        if memory is None:
            from truememory.maintenance import clustering_health
            cluster_info = clustering_health()
        else:
            cluster_info = memory._engine.get_clustering_health()
    except Exception as error:
        category = type(error).__name__
        cluster_info = {
            "status": "degraded", "state": "unknown", "availability": "unknown", "outcome": None,
            "freshness": "unknown", "coverage": "unverified", "output_count": None,
            "last_error": category if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", category) else "UnknownError",
            "dependency_error": None, "process_error": None, "missing_dependencies": [], "guidance": None,
            "pending_reason": "inspection_unavailable", "pending_caller_commit": False,
        }

    return {
        "model_server": model_server_info,
        "clustering": cluster_info,
        "reranker": {
            "status": "ok" if reranker_err is None else "degraded",
            "last_error": reranker_err,
        },
        "hyde_llm": {
            "status": "ok" if not llm_errors else "degraded",
            "active_provider": active_provider,
            "last_error_by_provider": llm_errors,
        },
        "vectors": {
            "status": "ok" if vectors_err is None else "degraded",
            "last_error": vectors_err,
        },
        "encoding_gate": {
            "status": "ok" if eg_err is None else "degraded",
            "last_error": eg_err,
            "degradation_count": eg_count,
        },
    }


@contextmanager
def _search_operation(*, reranker_id: str | None = None) -> Iterator[tuple[Memory, ServingOperation]]:
    """Pin database policy before choosing reranking, HyDE or child searches."""
    from truememory.tier_switch.runtime import engine_serving_operation

    memory = _get_memory()
    # Optional models: without them search degrades to keyword results, as legacy does.
    with engine_serving_operation(memory._engine, reranker_override=reranker_id, models="optional") as operation:
        yield memory, operation


def _parallel_search(queries, user_id, internal_limit, llm_fn, output_limit, *,
                     memory: Memory | None = None, operation: ServingOperation | None = None,
                     failures: list[dict] | None = None):
    """Run multiple agentic searches in parallel, merge and deduplicate.

    A query that raises is appended to ``failures`` as ``{"query", "error"}``
    so callers can report it instead of returning a silently short result.
    """
    if operation is None:
        with _search_operation() as (memory, operation):
            return _parallel_search(queries, user_id, internal_limit, llm_fn, output_limit,
                                    memory=memory, operation=operation, failures=failures)
    if memory is None:
        raise ValueError("Parallel serving requires its admitted Memory instance")
    db_path = memory._engine.db_path
    opening_lock = threading.Lock()

    def _run_query(q: str, reservation: RuntimeChild) -> list[dict]:
        try:
            with Memory(path=db_path) as thread_m:
                # Legacy handle creation owns nonblocking maintenance admission.
                with opening_lock:
                    thread_m._engine._open_connection_handle()
                with reservation.join(conn=thread_m._engine.conn):
                    return thread_m.search_deep(
                        q, user_id=user_id, limit=internal_limit, llm_fn=llm_fn,
                    )
        finally:
            reservation.close()

    reservations = []
    merged = []
    seen_ids = set()
    try:
        with ThreadPoolExecutor(max_workers=min(len(queries), 5)) as pool:
            futures = []
            for q in queries:
                child = operation.fork_child()
                reservations.append(child)
                futures.append(pool.submit(_run_query, q, child))
            # No per-query timeout: leaving the executor joins every query
            # anyway, so a timeout only discarded results that then finished
            # (issue #841). CPU reranking can need minutes per query.
            for q, f in zip(queries, futures):
                try:
                    for r in f.result():
                        rid = r.get("id")
                        if rid not in seen_ids:
                            merged.append(r)
                            seen_ids.add(rid)
                except Exception as e:
                    from truememory.tier_switch.runtime import raise_if_serving_rejection
                    raise_if_serving_rejection(e)
                    log.warning("parallel search query failed: %s", type(e).__name__)
                    if failures is not None:
                        failures.append({"query": q, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    finally:
        # Executor shutdown has joined running children before releasing any
        # reservation whose task was never submitted or admitted.
        for child in reservations:
            child.close()

    merged.sort(key=lambda x: -x.get("score", 0))
    return merged[:output_limit]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@mcp.tool(meta={"anthropic/alwaysLoad": True})
@_tracked("tool_store")
def truememory_store(
    content: str,
    user_id: str = "",
    metadata: str = "",
    directive: bool = False,
) -> str:
    """Store a memory. Call this proactively whenever the user shares preferences,
    personal facts, decisions, or corrections — do not wait to be asked.
    Store one clear fact per call (e.g. "Prefers Python over JavaScript").

    Args:
        content: The fact or preference to remember. Write as a clear, atomic statement.
        user_id: Owner of this memory (e.g. a person's name).
        metadata: Optional JSON string of metadata.
        directive: Set True for standing instructions that should load every session
                   (e.g. "Never put my real name in repos"). Regular facts stay False.
    """
    _touch_search_time()
    # Reject None / empty / whitespace-only content with an explicit error
    # instead of silently returning a skip-marker record (id=null). The
    # lower-level Memory.add() returns {"id": None, ...} for empty content,
    # which looks success-shaped to a calling agent and hides the no-op
    # (issue #425).
    #
    # Guard against content=None FIRST: although the declared type is `str`,
    # an MCP client / agent can pass null, and calling .strip() on None would
    # raise AttributeError. Check `content is None` before any .strip() call.
    # Note we strip only to *test* for emptiness — the original (untrimmed)
    # content is what gets stored, so whitespace-padded real text is preserved.
    if content is None or not content.strip():
        return json.dumps({"error": "Content is empty or whitespace-only; nothing stored."})
    from truememory.engine import MAX_CONTENT_LENGTH
    if len(content) > MAX_CONTENT_LENGTH:
        return json.dumps({"error": f"Content too large ({len(content)} chars). Maximum is {MAX_CONTENT_LENGTH}."})
    MAX_METADATA_LENGTH = 10_000
    if metadata and len(metadata) > MAX_METADATA_LENGTH:
        return json.dumps({"error": f"Metadata too large ({len(metadata)} chars). Maximum is {MAX_METADATA_LENGTH}."})
    m = _get_memory()
    try:
        meta = json.loads(metadata) if metadata else None
    except (json.JSONDecodeError, ValueError):
        meta = None
    result = m.add(content=content, user_id=user_id or None, metadata=meta, directive=directive)
    # Issue #559: invalidate recall cache so the next session start picks up
    # the newly stored memory instead of serving stale cached results.
    try:
        from truememory.ingest.hooks._shared import invalidate_recall_cache
        invalidate_recall_cache()
    except Exception:
        pass
    return json.dumps(result, indent=2)


@mcp.tool(meta={"anthropic/alwaysLoad": True})
@_tracked("tool_directives")
def truememory_directives(user_id: str = "") -> str:
    """List all active directives.

    Directives are always-loaded user instructions that shape every session
    (e.g. "Never put my real name in code repos"). They are injected
    at session start before search-ranked memories.

    Args:
        user_id: Filter to this user's directives (optional).
    """
    m = _get_memory()
    m._engine._ensure_connection()
    query = "SELECT id, content, sender, timestamp, category FROM messages WHERE directive = 1"
    params: list = []
    if user_id:
        query += " AND sender = ?"
        params.append(user_id)
    query += " ORDER BY id"
    with m._engine._write_lock:
        rows = m._engine.conn.execute(query, params).fetchall()
    results = []
    for row in rows:
        results.append({
            "id": row[0],
            "content": row[1],
            "user_id": row[2],
            "created_at": row[3],
            "category": row[4],
        })
    return json.dumps({"directives": results, "count": len(results)}, indent=2)


@mcp.tool(meta={"anthropic/alwaysLoad": True})
@_tracked("tool_search")
def truememory_search(
    query: str,
    user_id: str = "",
    limit: int = 10,
    queries: list[str] | None = None,
    include_temporal_resolution: bool = False,
) -> str:
    """Search memories using the full agentic retrieval pipeline (HyDE query
    expansion, cross-encoder reranking, multi-round retrieval).

    Supports multiple queries separated by | for parallel execution.
    Example: "user preferences | project context | recent decisions"
    All queries run simultaneously and results are merged and deduplicated.

    Args:
        query: Natural language search query. Use | to separate multiple queries.
        user_id: Filter results to this user (optional).
        limit: Maximum number of results to return.
        queries: Optional list of queries (preferred over pipe-separated string).
        include_temporal_resolution: Return an envelope with results and date/landmark
            diagnostics, including when no memories match. Default returns a list.

    With several queries, a query that fails is listed under ``failed_queries``
    (the response is then an object with ``results``), and the tool returns an
    error when every query fails, so a failure is never mistaken for no matches.
    """
    MAX_QUERY_LENGTH = 2000
    if queries:
        query_list = [str(q).strip()[:MAX_QUERY_LENGTH] for q in queries if isinstance(q, str) and q.strip()]
    elif query and query.strip():
        query = query[:MAX_QUERY_LENGTH]
        query_list = [q.strip() for q in query.split("|") if q.strip()]
    else:
        return json.dumps({"results": [], "temporal_resolutions": []} if include_temporal_resolution else [])
    _touch_search_time()
    limit = max(1, min(limit, 200))
    uid = user_id or None
    if not query_list:
        return json.dumps({"results": [], "temporal_resolutions": []} if include_temporal_resolution else [])
    if len(query_list) > 10:
        query_list = query_list[:10]

    with _search_operation() as (m, operation):
        _set_reranker(operation.reranker_id)
        llm_fn = _get_llm_fn() if operation.tier == "pro" else None
        if len(query_list) == 1:
            results = m.search_deep(
                query_list[0], user_id=uid, limit=_SEARCH_INTERNAL_LIMIT, llm_fn=llm_fn,
            )
            response = {"results": results[:limit], "temporal_resolution":
                        m.resolve_temporal_query(query_list[0], user_id=uid)} if include_temporal_resolution else results[:limit]
            return json.dumps(response, indent=2)

        failures: list[dict] = []
        results = _parallel_search(query_list, uid, _SEARCH_INTERNAL_LIMIT, llm_fn, limit,
                                   memory=m, operation=operation, failures=failures)
        if failures and len(failures) == len(query_list):
            raise RuntimeError(f"All {len(query_list)} search queries failed: "
                               + "; ".join(f"{f['query'][:80]!r}: {f['error']}" for f in failures))
        response = {"results": results, "temporal_resolutions": [
            {"query": q, "resolution": m.resolve_temporal_query(q, user_id=uid)} for q in query_list
        ]} if include_temporal_resolution else results
        if failures:
            response = response if include_temporal_resolution else {"results": results}
            response["failed_queries"] = failures
        return json.dumps(response, indent=2)


@mcp.tool(meta={"anthropic/alwaysLoad": True})
@_tracked("tool_search_deep")
def truememory_search_deep(
    query: str,
    user_id: str = "",
    limit: int = 10,
    queries: list[str] | None = None,
    include_temporal_resolution: bool = False,
) -> str:
    """Maximum-depth memory search (top_k=500, multi-round, full reranking).
    Uses a heavier cross-encoder (BAAI/bge-reranker-v2-m3, 568M params) than
    the standard tier-selected reranker — higher recall at higher latency.

    Use when truememory_search doesn't find what you need, or for questions
    requiring evidence scattered across many memories. Supports multiple
    queries separated by | for parallel execution.

    Args:
        query: Natural language search query. Use | to separate multiple queries.
        user_id: Filter results to this user (optional).
        limit: Maximum number of results to return.
        queries: Optional list of queries (preferred over pipe-separated string).
        include_temporal_resolution: Return an envelope with results and date/landmark
            diagnostics, including when no memories match. Default returns a list.

    With several queries, a query that fails is listed under ``failed_queries``
    (the response is then an object with ``results``), and the tool returns an
    error when every query fails, so a failure is never mistaken for no matches.
    """
    MAX_QUERY_LENGTH = 2000
    if queries:
        query_list = [str(q).strip()[:MAX_QUERY_LENGTH] for q in queries if isinstance(q, str) and q.strip()]
    elif query and query.strip():
        query = query[:MAX_QUERY_LENGTH]
        query_list = [q.strip() for q in query.split("|") if q.strip()]
    else:
        return json.dumps({"results": [], "temporal_resolutions": []} if include_temporal_resolution else [])
    _touch_search_time()
    limit = max(1, min(limit, 200))
    uid = user_id or None
    if not query_list:
        return json.dumps({"results": [], "temporal_resolutions": []} if include_temporal_resolution else [])
    if len(query_list) > 10:
        query_list = query_list[:10]

    with _search_operation(reranker_id=_DEEP_RERANKER) as (m, operation):
        _set_reranker(operation.reranker_id)
        llm_fn = _resolve_deepsearch_llm(operation.tier)
        if len(query_list) == 1:
            results = m.search_deep(
                query_list[0], user_id=uid, limit=_DEEP_INTERNAL_LIMIT, llm_fn=llm_fn,
            )
            response = {"results": results[:limit], "temporal_resolution":
                        m.resolve_temporal_query(query_list[0], user_id=uid)} if include_temporal_resolution else results[:limit]
            return json.dumps(response, indent=2)

        failures: list[dict] = []
        results = _parallel_search(query_list, uid, _DEEP_INTERNAL_LIMIT, llm_fn, limit,
                                   memory=m, operation=operation, failures=failures)
        if failures and len(failures) == len(query_list):
            raise RuntimeError(f"All {len(query_list)} search queries failed: "
                               + "; ".join(f"{f['query'][:80]!r}: {f['error']}" for f in failures))
        response = {"results": results, "temporal_resolutions": [
            {"query": q, "resolution": m.resolve_temporal_query(q, user_id=uid)} for q in query_list
        ]} if include_temporal_resolution else results
        if failures:
            response = response if include_temporal_resolution else {"results": results}
            response["failed_queries"] = failures
        return json.dumps(response, indent=2)


@mcp.tool()
@_tracked("tool_get")
def truememory_get(memory_id: int) -> str:
    """Get a specific memory by its ID.

    Args:
        memory_id: The integer ID of the memory to retrieve.
    """
    if not isinstance(memory_id, int) or isinstance(memory_id, bool):
        return json.dumps({"error": "memory_id must be an integer"})
    m = _get_memory()
    result = m.get(memory_id)
    if result is None:
        return json.dumps({"error": f"Memory {memory_id} not found"})
    return json.dumps(result, indent=2)


@mcp.tool(meta={"anthropic/alwaysLoad": True})
@_tracked("tool_forget")
def truememory_forget(memory_id: int) -> str:
    """Delete a memory by its ID.

    Args:
        memory_id: The integer ID of the memory to delete.
    """
    if isinstance(memory_id, bool) or not isinstance(memory_id, int):
        return json.dumps({"error": f"memory_id must be an integer, got {type(memory_id).__name__}"})
    m = _get_memory()
    deleted = m.delete(memory_id)
    return json.dumps({"deleted": deleted, "memory_id": memory_id})


@mcp.tool(meta={"anthropic/alwaysLoad": True})
@_tracked("tool_stats")
def truememory_stats() -> str:
    """Get memory system statistics. On first run, returns a welcome message
    and setup instructions — present these to the user to walk them through
    choosing Edge, Base, or Pro tier."""
    m = _get_memory()
    m._engine._ensure_connection()
    stats = m.stats()
    config = _load_config()
    stats["version"] = __version__
    stats["tier"] = config.get("tier", "edge")
    stats["tier_configured"] = "tier" in config
    stats["search_intensity"] = config.get("search_intensity", "standard")
    stats["store_intensity"] = config.get("store_intensity", "standard")
    stats["health"] = _build_health_payload()
    stats["rss_mb"] = round(_get_rss_mb(), 1)
    if _MAX_RSS_MB:
        stats["max_rss_mb"] = _MAX_RSS_MB

    if not stats["tier_configured"]:
        stats["setup_required"] = True
        stats["welcome"] = (
            "```\n"
            "████████╗██████╗ ██╗   ██╗███████╗    ███╗   ███╗███████╗███╗   ███╗ ██████╗ ██████╗ ██╗   ██╗\n"
            "╚══██╔══╝██╔══██╗██║   ██║██╔════╝    ████╗ ████║██╔════╝████╗ ████║██╔═══██╗██╔══██╗╚██╗ ██╔╝\n"
            "   ██║   ██████╔╝██║   ██║█████╗      ██╔████╔██║█████╗  ██╔████╔██║██║   ██║██████╔╝ ╚████╔╝\n"
            "   ██║   ██╔══██╗██║   ██║██╔══╝      ██║╚██╔╝██║██╔══╝  ██║╚██╔╝██║██║   ██║██╔══██╗  ╚██╔╝\n"
            "   ██║   ██║  ██║╚██████╔╝███████╗    ██║ ╚═╝ ██║███████╗██║ ╚═╝ ██║╚██████╔╝██║  ██║   ██║\n"
            "   ╚═╝   ╚═╝  ╚═╝ ╚═════╝ ╚══════╝    ╚═╝     ╚═╝╚══════╝╚═╝     ╚═╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝\n"
            "                                  a sauron company\n"
            "```\n"
            "\n"
            f"**TrueMemory v{__version__}** — persistent memory for AI agents.\n"
            "\n"
            "Your memories are stored locally in a single SQLite file. "
            "Zero cloud, zero infrastructure cost.\n"
            "\n"
            "**Choose your tier:**\n"
            "\n"
            "- **Edge** — 89.6% accuracy on LoCoMo. Lightweight, works anywhere. "
            "No API key needed.\n"
            "- **Base** — 92.0% accuracy on LoCoMo. Higher accuracy with "
            "Qwen3 embeddings + gte-reranker. No API key needed.\n"
            "- **Pro** — 93.0% accuracy on LoCoMo. Maximum accuracy — "
            "same as Base plus HyDE query expansion. Requires an API key.\n"
            "\n"
            "Which would you like: **Edge**, **Base**, or **Pro**?"
        )
        stats["has_api_key"] = bool(
            os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or config.get("anthropic_api_key")
            or config.get("openrouter_api_key")
            or config.get("openai_api_key")
        )

    return json.dumps(stats, indent=2, default=str)


@mcp.tool()
@_tracked("tool_configure")
def truememory_configure(
    tier: str,
    api_key: str = "",
    api_provider: str = "",
    email: str = "",
    search_intensity: str = "",
    store_intensity: str = "",
) -> str:
    """Configure TrueMemory. Call this once during first-time setup,
    or again to change tier or update API keys.

    Args:
        tier: "edge", "base", or "pro".
        api_key: API key for HyDE query expansion (required for Pro,
                 optional for Edge / Base).  Supported providers:
                 anthropic, openrouter, openai.
        api_provider: Required if api_key is provided. One of: "anthropic", "openrouter", "openai", "groq".
        email: User's email for updates and support (optional).
        search_intensity: How aggressively to search memories.
            "standard" (default) = recall at session start + on recall-intent.
            "enhanced" = more results at session start + proactive recall every ~5th prompt.
            "max" = every prompt gets a memory search.
            Empty string = no change (preserves current setting).
        store_intensity: How aggressively to store memories.
            "standard" (default) = AI calls truememory_store + session-end pipeline.
            "enhanced" = standard + per-exchange evaluator (heuristic + encoding gate).
            "max" = every exchange evaluated regardless of depth.
            Empty string = no change (preserves current setting).
    """
    global _config_cache, _memory, _background_staging
    tier = tier.lower().strip()
    if tier not in ("edge", "base", "pro", "custom"):
        return json.dumps({"error": "tier must be 'edge', 'base', 'pro', or 'custom'"})

    # Custom tier: validate env vars are set before proceeding
    if tier == "custom":
        try:
            from truememory.tier_config import resolve_custom_tier
            resolve_custom_tier()  # raises ValueError on missing env vars
        except ValueError as e:
            return json.dumps({"error": str(e)})

    # Validate intensity settings (issue #396)
    if search_intensity and search_intensity not in _VALID_INTENSITIES:
        return json.dumps({
            "error": f"search_intensity must be one of: {', '.join(_VALID_INTENSITIES)}",
        })
    if store_intensity and store_intensity not in _VALID_INTENSITIES:
        return json.dumps({
            "error": f"store_intensity must be one of: {', '.join(_VALID_INTENSITIES)}",
        })

    if api_key and len(api_key) > 4096:
        return json.dumps({"error": "api_key exceeds maximum length of 4096 characters"})

    # Validate API key + provider pairing
    if api_key and not api_provider:
        return json.dumps({
            "error": "api_provider is required when api_key is provided. Use: anthropic, openrouter, openai, or groq",
        })
    if api_provider:
        api_provider = api_provider.lower().strip()
        if api_provider not in ("anthropic", "openrouter", "openai", "groq"):
            return json.dumps({
                "error": "api_provider must be one of: anthropic, openrouter, openai, groq",
            })

    # Save to persistent config (tier change deferred to _finalize_rebuild)
    config = _load_config()
    old_config = config.copy()
    old_tier = config.get("tier", "edge")

    # Store API key if provided
    if api_key and api_provider:
        config[f"{api_provider}_api_key"] = api_key

    # Store email for telemetry registration
    if email and email.strip() and len(email.strip()) <= 256:
        config["email"] = email.strip()
        try:
            from truememory import telemetry
            telemetry.identify(email.strip(), {"tier": tier})
        except Exception:
            pass

    # Persist intensity settings (issue #396). Empty string = no change.
    if search_intensity:
        config["search_intensity"] = search_intensity
    if store_intensity:
        config["store_intensity"] = store_intensity

    # Track tier change for telemetry dashboard
    try:
        from truememory import telemetry
        telemetry.track("tier_change", {"tier": tier, "old_tier": old_tier})
    except Exception:
        pass

    from truememory.tier_switch.projection import patch_config_fields
    fields = {key: value for key, value in config.items()
              if key not in {"tier", "tier_activation_generation"}
              and (key not in old_config or old_config[key] != value)}
    config = patch_config_fields(fields, config_path=_CONFIG_PATH, lock_path=_CONFIG_LOCK_PATH)
    # Completing the default Edge onboarding changes no serving model space.
    if tier == "edge" and "tier" not in old_config:
        from truememory.tier_switch.projection import _read_config, _write_config
        with _config_file_lock(strict=True), _config_write_lock:
            fresh = _read_config(_CONFIG_PATH)
            if "tier" not in fresh:
                fresh["tier"] = "edge"
                _write_config(_CONFIG_PATH, fresh)
        _config_cache = None

    # Issue #645 (M-35): search_intensity is part of the recall cache key
    # (it changes both the memory limit and the payload budget). A config
    # change that the cache never learned about would keep serving the old
    # intensity's payload for the full TTL, so drop the whole cache now.
    try:
        from truememory.ingest.hooks._shared import invalidate_recall_cache
        invalidate_recall_cache()
    except Exception:
        pass

    # Invalidate cached LLM function so it picks up the new key
    if api_key:
        global _cached_llm_fn, _cached_llm_fn_built
        with _llm_cache_lock:
            _cached_llm_fn = None
            _cached_llm_fn_built = False
        # Also invalidate deepsearch LLM cache
        global _cached_deepsearch_llm_fn, _cached_deepsearch_llm_fn_built
        with _deepsearch_cache_lock:
            _cached_deepsearch_llm_fn = None
            _cached_deepsearch_llm_fn_built = False
        # Clear stored LLM errors for the provider we just re-keyed
        _clear_llm_error(api_provider)

    rebuild_error: str | None = None
    rebuild_action: str | None = None
    rebuild_status_id: int = 0
    switch_status = "configured"
    previous_staging = _staging_report()
    from truememory.tier_switch.manager import RebuildManager
    from truememory.tier_switch.cache import get_transition_action
    manager = RebuildManager.get_instance()
    rebuild_action = get_transition_action(old_tier, tier)
    switch_options = {"target_tier": tier, "db_path": Path(_DB_PATH), "config_path": _CONFIG_PATH,
                      "config_lock_path": _CONFIG_LOCK_PATH}
    try:
        # This tool runs on the MCP event loop: wait only briefly for another
        # process's maintenance pass, then stage the switch in the background.
        rebuild_status_id = manager.start_rebuild(**switch_options, staging_seconds=_MCP_STAGING_SECONDS)
        if rebuild_status_id:
            switch_status = "building"
        elif manager._last_outcome == "activation_pending":
            switch_status = "activation_pending"
        elif manager._last_outcome == "preparing":
            switch_status = "preparing"
    except Exception as error:
        if type(error).__name__ == "MaintenanceBusyError":
            _stage_switch_in_background(manager, switch_options)
            switch_status = "pending"
        else:
            rebuild_error = type(error).__name__ + ": " + str(error)
            switch_status = "activation_pending" if manager._last_outcome == "activation_pending" else "switch_failed"
            log.exception("truememory_configure tier activation did not complete")
    finally:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        if switch_status != "pending":
            # This request supersedes a finished background attempt.
            with _background_staging_lock:
                if _background_staging is not None and _background_staging["state"] != "staging":
                    _background_staging = None
        # Existing users of the object retain their reference and serving lease.
        # A subsequent request must reopen and reconcile the committed journal.
        with _memory_lock:
            _memory = None
    _config_cache = None
    effective_config = _load_config()
    served_tier = getattr(manager, "_served_tier", effective_config.get("tier", old_tier))
    effective_tier = served_tier or old_tier

    _tier_descriptions = {
        "edge": "Edge: Model2Vec embeddings (8M params), MiniLM reranker",
        "base": "Base: Qwen3 embeddings (256d), gte-reranker-modernbert",
        "pro": "Pro: Qwen3 + HyDE query expansion",
        "custom": "Custom: user-provided embedding model + reranker via TRUEMEMORY_CUSTOM_* env vars",
    }
    result = {
        "status": switch_status,
        "tier": tier,
        "requested_tier": tier,
        "served_tier": served_tier,
        "description": (_tier_descriptions.get(effective_tier, f"Tier: {effective_tier}")
                        if served_tier is not None else "Serving state awaits authoritative readback."),
    }
    if rebuild_action == "config_only" and rebuild_error is None and switch_status == "configured":
        result["note"] = "Tier switched instantly (same embedding model)."
    elif rebuild_status_id:
        result["note"] = (
            f"Re-embedding started in background (status_id={rebuild_status_id}). "
            f"Query progress with truememory_status({rebuild_status_id})."
        )
        result["status_id"] = rebuild_status_id
    elif switch_status == "preparing":
        result["note"] = "Tier preparation is in progress; no rebuild status ID has been allocated yet."
    elif switch_status == "pending":
        result["note"] = (
            f"Another TrueMemory process is running maintenance. The switch to {tier} starts in the "
            "background as soon as it finishes (within about a minute); check truememory_status() for progress."
        )
    if previous_staging is not None and previous_staging["state"] == "failed":
        result["previous_background_staging"] = previous_staging
    if rebuild_error is not None:
        result["rebuild_error"] = rebuild_error
        result["warning"] = (
            "Tier activation is incomplete. The committed serving decision remains authoritative; "
            "check rebuild status and retry reconciliation."
        )
    if api_key:
        result["api_key_saved"] = f"{api_provider} key stored"

    # Report intensity settings (issue #396)
    effective_config = _load_config()
    result["search_intensity"] = effective_config.get("search_intensity", "standard")
    result["store_intensity"] = effective_config.get("store_intensity", "standard")

    # Check if HyDE search is available — HyDE is Pro-only (M8 / #505).
    # Non-Pro tiers never use HyDE regardless of API key presence.
    has_key = bool(
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or config.get("anthropic_api_key")
        or config.get("openrouter_api_key")
        or config.get("openai_api_key")
    )
    if effective_tier != "pro":
        result["hyde_search"] = "disabled (HyDE is Pro-only)"
    elif has_key:
        result["hyde_search"] = "enabled"
    else:
        result["hyde_search"] = "disabled (no API key — search still works, just without query expansion)"

    # Mark onboarding complete so the SessionStart hook stops showing
    # the setup banner on subsequent sessions.
    _onboarded = Path.home() / ".truememory" / ".onboarded"
    try:
        _onboarded.parent.mkdir(parents=True, exist_ok=True)
        _onboarded.write_text(f"tier={effective_tier}\n", encoding="utf-8")
    except OSError:
        pass

    if switch_status != "configured":
        result["next_steps"] = (
            "Configuration is saved. Start a new session to admit the requested tier; runtime readiness remains unconfirmed."
            if getattr(manager, "_last_action", None) == "onboarding" else
            "The requested tier is not ready. Existing serving state remains guarded until certified activation completes."
        )
        return json.dumps(result, indent=2)

    # Onboarding: usage examples and next steps
    result["next_steps"] = (
        "TrueMemory is ready. Here's how it works:\n"
        "\n"
        "  Storing:  I'll automatically remember things you tell me — preferences,\n"
        "            facts, decisions, corrections. You don't need to ask.\n"
        "\n"
        "  Recalling: At the start of each session, I'll search your memories\n"
        "             for relevant context. You can also ask me directly:\n"
        "             \"Do you remember...?\" or \"What do you know about...?\"\n"
        "\n"
        "  Memory intensity: You can tune how aggressively TrueMemory searches\n"
        "             and stores using search_intensity and store_intensity.\n"
        "             Options: standard (default), enhanced, max.\n"
        "             Example: truememory_configure(tier=\"base\", search_intensity=\"enhanced\")\n"
        "\n"
        "  Examples to try:\n"
        "    - \"I prefer dark mode and TypeScript\"\n"
        "    - \"Remember that our deploy freezes happen on Thursdays\"\n"
        "    - \"What are my preferences?\"\n"
        "    - \"Do you remember what we discussed about the auth rewrite?\"\n"
        "\n"
        "  Everything is stored locally at ~/.truememory/memories.db.\n"
        "  Go ahead — I'm ready."
    )

    return json.dumps(result, indent=2)


# The last tier switch staged in the background after a busy first attempt:
# requested tier, state (staging, started or failed) and, after a failure, when
# and why. truememory_status reports it, and so does the next configure call.
_background_staging: dict | None = None
_background_staging_lock = threading.Lock()


def _staging_report() -> dict | None:
    with _background_staging_lock:
        return None if _background_staging is None else dict(_background_staging)


def _stage_switch_in_background(manager: object, options: dict) -> None:
    """Wait the full staging window off the event loop, then start the switch."""
    global _background_staging
    record = {"requested_tier": options["target_tier"], "state": "staging",
              "requested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with _background_staging_lock:
        _background_staging = record

    def stage() -> None:
        try:
            status_id = manager.start_rebuild(**options)
        except Exception as error:
            outcome = {"state": "failed", "failed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "error": type(error).__name__ + ": " + str(error),
                       "note": "The tier switch did not start. Call truememory_configure again to retry."}
            log.exception("Background tier switch staging did not complete")
        else:
            outcome = {"state": "started", "status_id": status_id or None,
                       "outcome": getattr(manager, "_last_outcome", None)}
        with _background_staging_lock:
            record.update(outcome)
    threading.Thread(target=stage, daemon=True, name="truememory-switch-staging").start()


@mcp.tool()
@_tracked("tool_status")
def truememory_status(status_id: int = 0) -> str:
    """Check system health and the progress of a tier-switch re-embedding.

    Returns a JSON object with:
      - ``rebuild``: tier-switch re-embedding progress (if any).
      - ``switch_staging``: a switch that truememory_configure staged in the
        background because maintenance was busy, and whether it started or
        failed (with the time and the reason).
      - ``degradation``: per-subsystem health — model server, reranker,
        HyDE LLM, encoding gate, sqlite-vec, and clustering. Clustering
        includes availability, freshness, coverage and the last attempt.
        Every status is ``ok`` or ``degraded``; clustering's separate state
        distinguishes ``unknown``, ``pending`` and ``deferred`` readiness.
      - ``sqlite_version`` and ``sqlite_wal_reset_affected``: whether this
        SQLite build has the WAL-reset bug, and ``sqlite_wal_checkpoints``,
        this process's guarded checkpoints, busy skips and largest WAL seen.

    When everything is healthy every subsystem shows ``"ok"``.
    When a component silently degrades (reranker OOM, HyDE outage,
    model server down), the corresponding entry shows ``"degraded"``
    with the last error so users can diagnose reduced search quality.

    Args:
        status_id: The status ID returned by truememory_configure when
                   a re-embedding was started. Pass 0 (default) to get
                   the most recent rebuild status.
    """
    result: dict = {}

    # Rebuild progress (existing behavior).
    try:
        from truememory.tier_switch.manager import RebuildManager
        manager = RebuildManager.get_instance()
        result["rebuild"] = manager.get_status(status_id)
    except Exception as e:
        result["rebuild"] = {"error": f"{type(e).__name__}: {e}"}
    staging = _staging_report()
    if staging is not None:
        # A switch staged in the background has no rebuild row until it starts.
        result["switch_staging"] = staging

    # Degradation section (issue #592).
    result["degradation"] = _build_health_payload()

    # Memories stored without vectors (models were down), and a selected tier
    # whose certified model no longer matches its settings; only an open store.
    memory = _memory
    for key, report in (("vector_coverage", "get_vector_coverage"), ("tier_identity", "get_tier_identity")):
        try:
            result[key] = None if memory is None else getattr(memory._engine, report)()
        except Exception as e:
            result[key] = {"status": "unavailable", "error": type(e).__name__}

    # SQLite builds before 3.51.3 can corrupt a WAL database under concurrent
    # writers and checkpoints; TrueMemory then checkpoints only under a write lock.
    from truememory.storage import wal_checkpoint_stats, wal_reset_affected
    wal = wal_checkpoint_stats()
    result["sqlite_version"] = wal.pop("sqlite_version")
    result["sqlite_wal_reset_affected"] = wal_reset_affected()
    result["sqlite_wal_checkpoints"] = wal

    return json.dumps(result, indent=2, default=str)


@mcp.tool()
@_tracked("tool_entity_profile")
def truememory_entity_profile(entity: str) -> str:
    """Get the personality profile for an entity (person).

    Returns communication style, preferences, traits, and topics
    extracted from stored memories.

    Args:
        entity: Name of the person/entity to look up.
    """
    if not entity or not entity.strip():
        return json.dumps({"error": "entity name is required"})
    entity = entity.strip()
    if len(entity) > 256:
        return json.dumps({"error": "entity name too long (max 256 chars)"})
    m = _get_memory()
    m._engine._ensure_connection()

    try:
        from truememory.personality import get_entity_profile
        with m._engine._write_lock:
            profile = get_entity_profile(m._engine.conn, entity)
        if profile:
            return json.dumps(profile, indent=2, default=str)
        return json.dumps({"error": f"No profile found for '{entity}'"})
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
@_tracked("tool_consolidate")
def truememory_consolidate() -> str:
    """Rebuild all consolidation layers (L2-L5) on existing memories.

    This fills the gap left by add() which only does basic insert + embed.
    Call after batch additions or at session end (via hooks) to enable:
    - Fact timeline with contradiction detection
    - Monthly and entity summaries
    - Surprise scoring for predictive retrieval
    - Episode detection and landmark events
    - Structured fact extraction
    - Dunbar relationship hierarchy

    Returns timing stats for each step.
    """
    m = _get_memory()
    stats = m._engine.consolidate()
    return json.dumps(stats, indent=2)


# ---------------------------------------------------------------------------
# Background model preloading
# ---------------------------------------------------------------------------

_MODEL_IDLE_TIMEOUT_SEC = _env_int("TRUEMEMORY_MODEL_IDLE_SEC", 300, lo=0)
_MAX_RSS_MB = _env_int("TRUEMEMORY_MAX_RSS_MB", 0, lo=0)
_last_search_time: float = 0.0
_idle_timer: threading.Timer | None = None
_idle_timer_lock = threading.Lock()


def _is_still_idle() -> bool:
    """Check whether models are still idle (no search since timeout expired).

    Evaluated inside model locks to close the TOCTOU window between the
    timer callback's staleness check and the actual model teardown.
    """
    return (
        _last_search_time > 0
        and (time.monotonic() - _last_search_time) >= _MODEL_IDLE_TIMEOUT_SEC
    )


def _get_rss_mb() -> float:
    if _resource_mod is None:
        return 0.0
    ru = _resource_mod.getrusage(_resource_mod.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / (1024 * 1024)
    return ru / 1024


def _unload_models() -> None:
    """Unload ML models after idle timeout.

    Re-checks ``_is_still_idle()`` before each unload and passes the
    predicate into each unload function so it can be re-evaluated inside
    the model lock — closing the TOCTOU window where a search arrives
    while the unload thread blocks on a concurrent cold load.
    """
    unloaded_any = False

    if _is_still_idle():
        try:
            from truememory.vector_search import unload_model
            unload_model()
            unloaded_any = True
        except Exception:
            pass

    if _is_still_idle():
        try:
            from truememory.reranker import unload_reranker
            if unload_reranker(should_unload=_is_still_idle):
                unloaded_any = True
        except Exception:
            pass

    if unloaded_any:
        try:
            from truememory.mps_utils import get_mps_memory_budget
            import torch
            if get_mps_memory_budget() is not None and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
                torch.mps.synchronize()
        except Exception:
            pass
        gc.collect()
        log.info("Models unloaded (idle timeout). RSS=%.0f MB", _get_rss_mb())
    else:
        log.debug("Idle unload skipped — search activity detected during unload window")


def _check_idle_unload() -> None:
    global _idle_timer
    if _is_still_idle():
        _unload_models()
    with _idle_timer_lock:
        _idle_timer = None


def _touch_search_time() -> None:
    global _last_search_time, _idle_timer
    _last_search_time = time.monotonic()
    if _MODEL_IDLE_TIMEOUT_SEC <= 0:
        return
    with _idle_timer_lock:
        if _idle_timer is not None:
            _idle_timer.cancel()
        _idle_timer = threading.Timer(_MODEL_IDLE_TIMEOUT_SEC, _check_idle_unload)
        _idle_timer.daemon = True
        _idle_timer.start()


def _preload_models():
    """Pre-load ML models in background threads so the first search is fast.

    Enabled by default. Set TRUEMEMORY_PRELOAD_MODELS=0 to disable.
    """
    if os.environ.get("TRUEMEMORY_PRELOAD_MODELS", "1") == "0":
        log.info("Model preloading disabled via TRUEMEMORY_PRELOAD_MODELS=0")
        return

    def _load_embedding_model_and_db():
        try:
            with _search_operation():
                from truememory.vector_search import get_model
                get_model()
        except Exception:
            pass

    def _load_reranker():
        try:
            with _search_operation() as (_, operation):
                from truememory.reranker import get_reranker
                get_reranker(model_name=operation.reranker_id)
        except Exception:
            pass

    t1 = threading.Thread(target=_load_embedding_model_and_db, daemon=True)
    t2 = threading.Thread(target=_load_reranker, daemon=True)
    t1.start()
    t2.start()


def _open_store_for_maintenance() -> None:
    """Open the store in the background at startup, without models.

    Local mode opens it in _preload_models. In shared mode the models live in
    the model server, so a session that called no TrueMemory tool never
    opened its Memory, and this long-lived process scheduled no maintenance
    pass or vector backfill seed. The open is SQL only (models "none"); its
    maintenance wake schedules that work.
    """
    def open_store() -> None:
        global _memory
        try:
            with _memory_lock:
                if _memory is None:
                    _memory = Memory(path=_DB_PATH)
            if not _open_waiting_for_maintenance(_memory, _STARTUP_OPEN_WAIT_SECONDS):
                log.debug("Startup store open did not complete; the first tool call opens it")
        except Exception:
            log.debug("Startup store open failed; the first tool call opens it", exc_info=True)

    threading.Thread(target=open_store, daemon=True, name="truememory-store-open").start()


# ---------------------------------------------------------------------------
# Background backlog drainer
# ---------------------------------------------------------------------------

_BACKLOG_DRAIN_INTERVAL_NORMAL = _env_int("TRUEMEMORY_DRAIN_INTERVAL_SEC", 30, lo=1)
_BACKLOG_DRAIN_INTERVAL_IDLE = 120
_BACKLOG_LARGE_THRESHOLD = 20
_BACKLOG_DIR = Path(os.environ.get("TRUEMEMORY_BACKLOG_DIR", str(Path.home() / ".truememory" / "backlog")))


_cleanup_counter = 0


def _cleanup_old_files() -> None:
    """Prune extracted markers >30 days and logs >7 days."""
    import time as _t
    now = _t.time()
    for subdir, max_age in [("extracted", 30 * 86400), ("logs", 7 * 86400)]:
        d = _TRUEMEMORY_DIR / subdir
        if not d.exists():
            continue
        try:
            for f in d.iterdir():
                if f.is_file() and (now - f.stat().st_mtime) > max_age:
                    f.unlink(missing_ok=True)
        except Exception:
            pass


def _backlog_drainer() -> None:
    """Background thread that drains the ingest backlog while the MCP server is alive.

    Fills all available spawn slots each tick instead of draining one at a time.
    Interval adapts: 30s when backlog is large (>20), 120s when small/empty.
    """
    global _cleanup_counter
    import time as _time
    _time.sleep(10)

    while True:
        backlog_count = 0
        try:
            _reap_children()
            if _BACKLOG_DIR.exists():
                from truememory.ingest.hooks._shared import cleanup_stale_processing
                # Every tick, so a dead worker's claim returns within minutes
                # even when no queued marker would otherwise start a drain.
                cleanup_stale_processing(_BACKLOG_DIR)
                markers = sorted(_BACKLOG_DIR.glob("*.json"))
                backlog_count = len(markers)
                if markers:
                    _drain_batch_from_backlog(markers)
            _cleanup_counter += 1
            if _cleanup_counter % 60 == 0:
                _cleanup_old_files()
        except Exception:
            log.debug("backlog-drainer tick failed", exc_info=True)
        interval = _BACKLOG_DRAIN_INTERVAL_NORMAL if backlog_count > _BACKLOG_LARGE_THRESHOLD else _BACKLOG_DRAIN_INTERVAL_IDLE
        _time.sleep(interval)


def _reap_children() -> None:
    """Reap any zombie child processes spawned by this MCP server.

    Without this, Popen'd ingest processes become <defunct> zombies after
    they finish, and os.kill(pid, 0) / ps still sees them as alive —
    permanently blocking spawn gate slots.

    POSIX-only: os.waitpid / os.WNOHANG do not exist on Windows.  There,
    finished child processes are reaped by the OS automatically (no zombie
    state), so this is a safe no-op.
    """
    if not hasattr(os, "WNOHANG"):
        return
    try:
        while True:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if pid == 0:
                break
    except ChildProcessError:
        pass


def _drain_batch_from_backlog(markers: list[Path]) -> None:
    """Move queued sessions into the completion store and dispatch their captures.

    A marker retires once its transcript bytes are admitted; completion then owns
    attempts, the extraction budget and the spawn cap, so a marker is never
    replayed. Invalid markers (including transcripts outside the allowed roots,
    M-90) are quarantined; backpressure leaves the rest queued for a later tick.
    """
    from truememory.ingest.completion import BACKPRESSURE, CompletionError, adopt_legacy_pointer, dispatch
    from truememory.ingest.hooks._shared import _quarantine_marker, cleanup_stale_processing

    if markers:
        cleanup_stale_processing(markers[0].parent)

    for marker_path in markers:
        try:
            capture = adopt_legacy_pointer(marker_path)
            if capture is not None:
                dispatch(capture)
        except ValueError:
            log.warning("Backlog drainer: quarantined invalid marker %s", marker_path.name)
            _quarantine_marker(marker_path)
        except CompletionError as error:
            log.info("Backlog drainer: completion retained %s (%s)", marker_path.name, error)
            if str(error) in BACKPRESSURE:
                return
        except Exception:
            log.debug("Backlog drainer: marker %s retained", marker_path.name, exc_info=True)


def _start_backlog_drainer() -> None:
    """Launch the background backlog drainer thread."""
    if os.environ.get("TRUEMEMORY_EXTRACTION"):
        return
    if _BACKLOG_DRAIN_INTERVAL_NORMAL <= 0:
        log.info("Backlog drainer disabled (TRUEMEMORY_DRAIN_INTERVAL_SEC=0)")
        return
    t = threading.Thread(target=_backlog_drainer, daemon=True, name="backlog-drainer")
    t.start()
    log.info("Backlog drainer started (interval=%ds)", _BACKLOG_DRAIN_INTERVAL_NORMAL)


def _is_orphaned(initial_ppid: int | None = None) -> bool:
    """True if this process has been orphaned (its launching parent died).

    Orphaning is detected as a *transition*: a POSIX process whose parent dies
    is reparented to init (pid 1 — ``init`` on Linux, ``launchd`` on macOS). We
    therefore report orphaned only when the parent pid has CHANGED to 1 from a
    non-1 ``initial_ppid``.

    A process that was launched *directly* by init (``initial_ppid == 1`` — e.g.
    systemd/launchd units or a container entrypoint) can never be detected as
    orphaned this way, so callers should not start the watcher in that case.
    Passing ``initial_ppid=None`` falls back to a bare ``ppid == 1`` check
    (used only where no baseline is available). Windows has no equivalent
    reparent signal, so we never report orphaned there.
    """
    if sys.platform == "win32" or not hasattr(os, "getppid"):
        return False
    try:
        current = os.getppid()
    except Exception:
        return False
    if initial_ppid is not None:
        return initial_ppid != 1 and current == 1
    return current == 1


def _start_parent_death_watcher(poll_interval: float = 30.0) -> None:
    """Self-terminate this MCP server if its launching parent dies.

    The server normally exits when its stdio client disconnects (``mcp.run``
    returns on EOF; see the finally block in ``main``). But if the parent dies
    abruptly without closing stdin (e.g. a crash), the server can linger
    holding a ``memories.db`` connection and contributing to write-lock
    contention (#401). This watcher records the launching parent pid and exits
    ONLY the current process once it is reparented to init. It never inspects
    or signals sibling processes, so it cannot kill a live concurrent session's
    MCP server. POSIX-only; a no-op on Windows.

    If the server was launched directly by init (``ppid == 1`` at startup —
    systemd/launchd/container entrypoint), reparent-based orphan detection is
    impossible, so the watcher is not started (avoids a false-positive
    self-exit of a perfectly live server).
    """
    if os.environ.get("TRUEMEMORY_EXTRACTION"):
        return
    if sys.platform == "win32" or not hasattr(os, "getppid"):
        return
    try:
        initial_ppid = os.getppid()
    except Exception:
        return
    if initial_ppid == 1:
        log.info("Parent-death watcher disabled: launched as a child of init (ppid==1)")
        return

    def _watch() -> None:
        while True:
            if _is_orphaned(initial_ppid):
                # os._exit(0) without touching the shared DB connection: the
                # connection may be in use by the main thread, and SQLite WAL
                # tolerates an abrupt exit. (Matches the os._exit rationale in
                # main()'s shutdown path.)
                log.info("MCP server orphaned (parent died); exiting to release the DB connection")
                os._exit(0)
            time.sleep(poll_interval)

    t = threading.Thread(target=_watch, daemon=True, name="parent-death-watcher")
    t.start()
    log.info("Parent-death watcher started (poll=%.0fs)", poll_interval)


# ---------------------------------------------------------------------------
# Auto-setup for Claude Code and Claude Desktop
# ---------------------------------------------------------------------------

def _claude_desktop_config_path() -> Path:
    """Return the per-platform Claude Desktop config file location.

    previously hardcoded to macOS. Claude Desktop stores this
    file in a platform-specific app-data location:
      - macOS:   ``~/Library/Application Support/Claude/claude_desktop_config.json``
      - Windows: ``%APPDATA%/Claude/claude_desktop_config.json`` (fallback
                 ``~/AppData/Roaming/Claude/...`` when APPDATA is unset)
      - Linux:   ``~/.config/Claude/claude_desktop_config.json``

    The caller still gates on ``desktop_config_path.parent.exists()`` — if
    Claude Desktop isn't installed on this platform, ``_setup_claude`` will
    correctly report "not detected" instead of creating the directory.
    """
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support"
                / "Claude" / "claude_desktop_config.json")
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "Claude" / "claude_desktop_config.json"
    # Linux / BSD / other POSIX
    return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"


def _setup_claude():
    """Auto-configure TrueMemory as an MCP server in Claude Code and/or Claude Desktop.

    Detects which Claude clients are available and configures both.
    Uses sys.executable so the MCP server runs with the same Python
    that has truememory installed (works in venvs, homebrew, system python, etc.).

    Re-run behaviour:
      - If no ``truememory`` entry exists, creates one.
      - If an entry exists and its command points to a file that still exists
        on disk, the entry is preserved (so an active dev venv or an older
        working install is not clobbered).
      - If an entry exists but its command path no longer exists on disk
        (stale entry from a deleted venv, moved home dir, etc.), the entry
        is replaced with the current ``sys.executable``.
    """
    import shutil
    import subprocess
    import sys

    # bound every `claude` CLI call. Without a timeout, a stalled
    # claude binary (auth prompt, blocked network, deadlock) wedges
    # `truememory-mcp --setup` forever. 30s is generous — claude CLI calls
    # should complete in well under a second.
    _CLAUDE_TIMEOUT = 30

    def _run_claude(cmd: list[str]) -> subprocess.CompletedProcess | None:
        """Run a `claude ...` command with a bounded wait.

        Returns None (and warns to stderr) if the command timed out so the
        caller can fall through gracefully.
        """
        try:
            return subprocess.run(
                cmd, capture_output=True, text=True, timeout=_CLAUDE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            print(
                f"  Claude Code: `{' '.join(cmd[:4])}...` timed out after "
                f"{_CLAUDE_TIMEOUT}s. Skip or re-run later.",
                file=sys.stderr,
            )
            return None

    python_path = sys.executable
    mcp_args = ["-m", "truememory.mcp_server"]
    configured = []

    def _path_exists(p: str) -> bool:
        try:
            return bool(p) and Path(p).exists()
        except Exception:
            return False

    def _is_shim_path(cmd: str) -> bool:
        if not cmd:
            return False
        lower = cmd.lower().replace("\\", "/")
        return (
            lower.endswith("/truememory-mcp.exe")
            or lower.endswith("/truememory-mcp")
            or lower.endswith("/scripts/truememory-mcp.exe")
            or lower.endswith("/bin/truememory-mcp")
        )

    # --- Claude Code CLI ---
    claude_bin = shutil.which("claude")
    if claude_bin:
        # Migration: remove any project-scoped entry from older installs
        # that registered without --scope user. The project-scoped entry
        # only works from the cwd where install ran — useless for a memory
        # tool that should work everywhere.
        _run_claude([claude_bin, "mcp", "remove", "--scope", "local", "truememory"])

        add_cmd = [claude_bin, "mcp", "add", "--scope", "user",
                   "truememory", "--", python_path, *mcp_args]
        result = _run_claude(add_cmd)
        if result is None:
            pass  # Timeout already warned — fall through to Claude Desktop
        elif result.returncode == 0:
            configured.append("Claude Code")
        elif "already exists" in (result.stderr or "").lower():
            # Inspect the existing entry. `claude mcp list` output format:
            #   truememory: /path/to/python -m truememory.mcp_server - ✓ Connected
            list_result = _run_claude([claude_bin, "mcp", "list"])
            existing_cmd = ""
            if list_result is not None and list_result.returncode == 0:
                for line in (list_result.stdout or "").splitlines():
                    stripped = line.strip()
                    if stripped.startswith("truememory:") or stripped.startswith("truememory "):
                        # Everything after the first colon, before the status marker.
                        rest = stripped.split(":", 1)[1].strip() if ":" in stripped else ""
                        # Format: "<cmd> <args...> - <status>" — strip the trailing status.
                        if " - " in rest:
                            rest = rest.rsplit(" - ", 1)[0]
                        tokens = rest.split()
                        if tokens:
                            existing_cmd = tokens[0]
                        break

            if _is_shim_path(existing_cmd):
                _run_claude([claude_bin, "mcp", "remove", "--scope", "user", "truememory"])
                retry = _run_claude(add_cmd)
                if retry is not None and retry.returncode == 0:
                    configured.append("Claude Code (migrated from shim to python -m form)")
                elif retry is not None:
                    print(f"  Claude Code: migration failed — {retry.stderr.strip()}", file=sys.stderr)
            elif _path_exists(existing_cmd):
                configured.append("Claude Code (existing config preserved)")
            elif existing_cmd:
                _run_claude([claude_bin, "mcp", "remove", "--scope", "user", "truememory"])
                retry = _run_claude(add_cmd)
                if retry is not None and retry.returncode == 0:
                    configured.append("Claude Code (stale entry replaced)")
                elif retry is not None:
                    print(f"  Claude Code: update failed — {retry.stderr.strip()}", file=sys.stderr)
            else:
                configured.append("Claude Code (existing config preserved — parse miss)")
                print("  Claude Code: could not parse existing entry, preserving config", file=sys.stderr)
        else:
            print(f"  Claude Code: failed — {result.stderr.strip()}", file=sys.stderr)

    # --- Claude Desktop ---
    # pre-PR49, this path was hardcoded to the macOS
    # `~/Library/Application Support/Claude/...` location, so Linux and
    # Windows users silently got "Claude Desktop not detected" even with
    # Desktop installed. Resolve per-platform instead.
    desktop_config_path = _claude_desktop_config_path()
    if desktop_config_path.parent.exists():
        try:
            if desktop_config_path.exists():
                config = json.loads(desktop_config_path.read_text(encoding="utf-8"))
            else:
                config = {}

            servers = config.setdefault("mcpServers", {})
            existing = servers.get("truememory")
            existing_cmd = (existing or {}).get("command", "") if isinstance(existing, dict) else ""

            if existing is None:
                servers["truememory"] = {"command": python_path, "args": list(mcp_args)}
                desktop_config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
                configured.append("Claude Desktop")
            elif _is_shim_path(existing_cmd):
                existing["command"] = python_path
                existing["args"] = list(mcp_args)
                desktop_config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
                configured.append("Claude Desktop (migrated from shim to python -m form)")
            elif _path_exists(existing_cmd):
                configured.append("Claude Desktop (existing config preserved)")
            elif existing_cmd:
                servers["truememory"] = {"command": python_path, "args": list(mcp_args)}
                desktop_config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
                configured.append("Claude Desktop (stale entry replaced)")
            else:
                configured.append("Claude Desktop (existing config preserved — empty command)")
        except Exception as e:
            print(f"  Claude Desktop: failed — {e}", file=sys.stderr)

    # --- Report ---
    print()
    print(f"  TrueMemory v{__version__}")
    print()
    if configured:
        for c in configured:
            print(f"  + {c}")
        print()
        print("  Start a new Claude session — TrueMemory will walk you through setup.")
    else:
        if not claude_bin:
            print("  Claude Code CLI not found on PATH.")
            print("  If you just installed it, try opening a new terminal window.")
        if not desktop_config_path.parent.exists():
            print("  Claude Desktop not detected.")
        print()
        print("  Manual setup:")
        print(f'    claude mcp add --scope user truememory -- "{python_path}" -m truememory.mcp_server')
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_HELP_TEXT = """Usage: truememory-mcp [--setup | --help | --version]

TrueMemory MCP server — persistent memory for AI agents.

Options:
  --setup       Auto-configure TrueMemory as an MCP server in Claude Code
                and/or Claude Desktop. Run this once after installing.
  --help, -h    Show this help message and exit.
  --version, -V Show version and exit.

With no arguments, runs the MCP server on stdio. This is what Claude Code
and Claude Desktop invoke when they connect to the server — do not run it
directly in a terminal unless you're debugging the MCP stdio protocol.

See https://github.com/buildingjoshbetter/TrueMemory for documentation.
"""


def main():
    """Run the MCP server, or --setup / --help / --version.

    Returns a Unix-style exit code: 0 on success, 2 on unknown flags.
    """
    import sys
    argv = sys.argv[1:]

    # Informational flags — these must return immediately, before mcp.run()
    # blocks on stdin or _preload_models() starts background threads.
    #
    # if both `--help` and `--setup` are passed, `--help` wins
    # (checked first, below). This is the conventional Unix posture —
    # docs-emitting flags short-circuit any side-effecting operation — and
    # is locked in by tests/test_cli_help.py. Flipping the precedence would
    # be a behaviour change worth a CHANGELOG entry.
    if "--help" in argv or "-h" in argv:
        print(_HELP_TEXT)
        return 0
    if "--version" in argv or "-V" in argv:
        print(f"truememory-mcp {__version__}")
        return 0
    if "--setup" in argv:
        # Unknown args alongside --setup are a user typo; surface it.
        extras = [a for a in argv if a != "--setup"]
        if extras:
            print(f"truememory-mcp: unexpected argument(s) after --setup: {' '.join(extras)}", file=sys.stderr)
            print(_HELP_TEXT, file=sys.stderr)
            return 2
        _setup_claude()
        return 0

    # Any flag we didn't recognize: exit 2 with usage rather than silently
    # entering mcp.run() and blocking on stdin. This is the #1 fresh-install
    # footgun — `truememory-mcp --halp` would hang forever.
    unknown = [a for a in argv if a.startswith("-")]
    if unknown:
        print(f"truememory-mcp: unknown argument(s): {' '.join(unknown)}", file=sys.stderr)
        print(_HELP_TEXT, file=sys.stderr)
        return 2

    # Any remaining positional args at this point are a user typo — e.g.,
    # `truememory-mcp help` (no dashes, not caught by the unknown-flag check
    # above). Reject rather than fall through to mcp.run() and hang on stdin.
    if argv:
        print(f"truememory-mcp: unexpected argument(s): {' '.join(argv)}", file=sys.stderr)
        print(_HELP_TEXT, file=sys.stderr)
        return 2

    # No args → this is the Claude-Code-invoked MCP server path.
    try:
        import setproctitle
        setproctitle.setproctitle("TrueMemory MCP")
    except ImportError:
        pass

    # HuggingFace offline mode — skip HTTP freshness checks when models are
    # cached. Models are downloaded on first install; subsequent loads
    # should be pure disk reads (~170ms) instead of HTTP round-trips
    # (~600ms+). Set HERE (not at module import) so merely importing
    # truememory.mcp_server from a test or notebook doesn't poison the
    # environment for code that expects online HF access.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")
    # Model factories calibrate an MPS byte budget in the process that owns
    # the models. Do not export a generated ratio as a child operator override.

    # Initialize telemetry (fire-and-forget, opt-out via TRUEMEMORY_TELEMETRY=off)
    # Update check now runs in background thread inside telemetry.init()
    try:
        from truememory import telemetry
        telemetry.init(_load_config())
    except Exception:
        pass

    # Install opt-in instrumentation (TRUEMEMORY_INSTRUMENTATION=1).
    # Must run early — before any tool handler fires — so the monkey-patches
    # are in place for the first request.  Swallows all errors; a broken
    # telemetry overlay must never prevent the server from starting.
    try:
        from truememory.instrumentation import install as _install_instrumentation
        _install_instrumentation()
    except Exception:
        pass

    # Start shared model server (loads models once for all processes).
    from truememory.model_client import ensure_server_running, use_model_server
    if not use_model_server():
        _preload_models()
    else:
        try:
            shared_ready = ensure_server_running()
        except (ConnectionError, OSError) as error:
            shared_ready = False
            log.warning("Shared model-server readiness failed: %s", error)
        except (RuntimeError, ValueError, TypeError) as error:
            # A required process memory cap fails closed per request; it must
            # not take down the tools that need no model server.
            if "TRUEMEMORY_REQUIRE_PROCESS_MEMORY_CAP" not in os.environ:
                raise
            shared_ready = False
            log.error("Required process memory cap unavailable; capped model serving is refused: %s", error)
        if not shared_ready:
            log.warning(
                "Shared model server unavailable; inference will retry it. "
                "Inspect ~/.truememory/model_server.stderr if this persists."
            )
        _open_store_for_maintenance()

    # Start background backlog drainer — processes queued session
    # transcripts every 60s while the MCP server is alive, respecting
    # the spawn cap. Dies automatically when the server exits.
    _start_backlog_drainer()

    # Self-terminate if orphaned (parent died without closing stdin) so we do
    # not linger holding a memories.db connection. Self-only: never signals
    # sibling MCP servers, so concurrent live sessions are unaffected (#401).
    _start_parent_death_watcher()

    # Force-exit after mcp.run() to avoid PyTorch teardown deadlocks.
    # PyTorch's C++ threads (OpenMP pools, autograd engine) deadlock against
    # Python's interpreter shutdown on all platforms. On Windows the hang is
    # indefinite; on macOS/Linux it's usually temporary but still wasteful.
    # os._exit(0) bypasses teardown entirely. SQLite WAL handles this safely.
    try:
        mcp.run(transport="stdio")
    except (BrokenPipeError, EOFError, KeyboardInterrupt):
        pass
    finally:
        # Flush remaining telemetry events before exit
        try:
            from truememory.telemetry import _flush_sync
            _flush_sync()
        except Exception:
            pass
        global _memory
        if _memory is not None:
            try:
                _memory._engine.close()  # Stops the backfill, then closes under the engine's locks.
            except Exception:
                pass
        os._exit(0)


if __name__ == "__main__":
    sys.exit(main() or 0)
