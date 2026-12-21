"""
CLI entry point for truememory-ingest.

Usage:
    truememory-ingest /path/to/transcript.json --user alice
    truememory-ingest --install   # Install hooks into Claude Code settings
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

from truememory.ingest import ingest, save_trace, IngestionResult
from truememory.ingest.models import LLMConfig, hydrate_config


def main():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from truememory import __version__ as _tm_version
    parser = argparse.ArgumentParser(
        description="TrueMemory Ingestion — biomimetic memory encoding",
        prog="truememory-ingest",
    )
    parser.add_argument(
        "-V", "--version",
        action="version",
        version=f"truememory-ingest {_tm_version}",
    )
    sub = parser.add_subparsers(dest="command")

    # --- ingest command ---
    p_ingest = sub.add_parser("ingest", help="Ingest a conversation transcript")
    p_ingest.add_argument("transcript", help="Path to transcript file")
    p_ingest.add_argument("--user", default="", help="User ID for memory scoping")
    p_ingest.add_argument("--db", default=None, help="Path to truememory database")
    p_ingest.add_argument("--threshold", type=float, default=0.30, help="Encoding gate threshold (0-1)")
    p_ingest.add_argument("--trace", default=None, help="Save decision trace to file")
    p_ingest.add_argument("--provider", default="auto", help="LLM provider (auto/ollama/claude_cli/openrouter/requesty/anthropic)")
    p_ingest.add_argument("--model", default="", help="LLM model name")
    p_ingest.add_argument("--session", default="", help="Session identifier to tag this ingestion trace with")
    p_ingest.add_argument("--transcript-host", choices=("claude", "codex", "gemini", "cursor"),
                          default="claude", help=argparse.SUPPRESS)
    p_ingest.add_argument("--automatic", action="store_true", help=argparse.SUPPRESS)
    p_ingest.add_argument("--completion-key", default="", help=argparse.SUPPRESS)
    p_ingest.add_argument("--completion-attempt", type=int, default=0, help=argparse.SUPPRESS)
    p_ingest.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    # --- install command ---
    p_install = sub.add_parser("install", help="Install hooks into Claude Code settings")
    p_install.add_argument("--user", default="", help="User ID for memory scoping")
    p_install.add_argument("--db", default=None, help="Path to truememory database")
    p_install.add_argument("--dry-run", action="store_true", help="Print settings without writing")

    # --- stats command ---
    p_stats = sub.add_parser("stats", help="Show ingestion statistics from a trace file")
    p_stats.add_argument("trace_file", help="Path to trace JSON file")

    # --- status command ---
    _p_status = sub.add_parser("status", help="Check whether ingestion is set up correctly")

    # --- uninstall command ---
    p_uninstall = sub.add_parser("uninstall", help="Remove truememory-ingest hooks from Claude Code settings")
    p_uninstall.add_argument("--dry-run", action="store_true", help="Show what would be removed without writing")

    # --- logs command ---
    p_logs = sub.add_parser("logs", help="Tail recent hook log files from ~/.truememory/logs/")
    p_logs.add_argument("--tail", type=int, default=50, help="Number of lines to show from the most recent log")
    p_logs.add_argument("--session", default="", help="Specific session ID to view (default: most recent)")
    p_logs.add_argument("--list", action="store_true", help="List available log files instead of tailing")

    # --- trace command ---
    p_trace = sub.add_parser("trace", help="Show the decision trace for a session")
    p_trace.add_argument("session", nargs="?", default="", help="Session ID (default: most recent)")
    p_trace.add_argument("--raw", action="store_true", help="Print raw JSON instead of formatted output")

    # --- facts command ---
    p_facts = sub.add_parser("facts", help="Show facts stored during a session (per-fact decisions)")
    p_facts.add_argument("session", nargs="?", default="", help="Session ID (default: most recent)")
    p_facts.add_argument("--all", action="store_true", help="Include facts that were skipped by the gate")
    p_facts.add_argument("--category", default="", help="Filter by category (personal/preference/decision/etc.)")

    # --- setup command (first-time onboarding) ---
    p_setup = sub.add_parser("setup", help="Interactive first-time setup wizard")
    p_setup.add_argument("--non-interactive", action="store_true", help="Skip prompts, use defaults + env vars")
    p_setup.add_argument("--cli", default="", help="Comma-separated CLI IDs to configure (e.g. claude,chatgpt,codex)")

    # --- upgrade-tier command ---
    p_upgrade = sub.add_parser("upgrade-tier", help="Switch embedding tier (edge/base/pro)")
    p_upgrade.add_argument("tier", choices=["edge", "base", "pro"], help="Target tier")
    p_upgrade.add_argument("--force", action="store_true", help="Re-embed even if tier is unchanged")

    p_cancel = sub.add_parser(
        "cancel-rebuild", help="Cancel one explicitly identified interrupted tier rebuild",
        description=("Read truememory_status(status_id) for the matching rebuild.id and rebuild.job_id. "
                     "This command cancels only that marker. Retry upgrade-tier explicitly afterward."),
    )
    p_cancel.add_argument("--status-id", required=True, type=_positive_rebuild_status_id,
                          help="Exact positive rebuild.id returned by truememory_status")
    p_cancel.add_argument("--job-id", required=True, type=_rebuild_job_id,
                          help="Exact matching 32-character lowercase hexadecimal rebuild.job_id")
    p_cancel.add_argument("--db", default=None, help="Path to the same truememory database")

    # --- migrate-memory command ---
    p_migrate = sub.add_parser("migrate-memory", help="Migrate MEMORY.md facts into TrueMemory")
    p_migrate.add_argument("--path", default=None, help="Path to MEMORY.md (auto-detected if not specified)")
    p_migrate.add_argument("--db", default=None, help="Path to truememory database")
    p_migrate.add_argument("--dry-run", action="store_true", help="Print facts without storing")
    p_migrate.add_argument("--no-backup", action="store_true", help="Skip backup of original MEMORY.md")
    p_migrate.add_argument("--slim", action="store_true", help="Replace MEMORY.md with slim template after migration")

    args = parser.parse_args()

    if args.command == "ingest":
        _run_ingest(args)
    elif args.command == "install":
        _run_install(args)
    elif args.command == "stats":
        _run_stats(args)
    elif args.command == "status":
        _run_status(args)
    elif args.command == "uninstall":
        _run_uninstall(args)
    elif args.command == "logs":
        _run_logs(args)
    elif args.command == "trace":
        _run_trace(args)
    elif args.command == "facts":
        _run_facts(args)
    elif args.command == "setup":
        _run_setup(args)
    elif args.command == "upgrade-tier":
        _run_upgrade_tier(args)
    elif args.command == "cancel-rebuild":
        _run_cancel_rebuild(args)
    elif args.command == "migrate-memory":
        _run_migrate_memory(args)
    else:
        parser.print_help()


def _positive_rebuild_status_id(value: str) -> int:
    if (type(value) is not str or re.fullmatch(r"[1-9][0-9]{0,18}", value) is None
            or int(value) > 9223372036854775807):
        raise argparse.ArgumentTypeError("status ID must be an exact positive SQLite integer")
    return int(value)


def _rebuild_job_id(value: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise argparse.ArgumentTypeError("job ID must be exactly 32 lowercase hexadecimal characters")
    return value


def _run_cancel_rebuild(args: argparse.Namespace) -> None:
    """Cancel one explicit marker; do not discover, retry, or rebuild anything."""
    try:
        if type(args.status_id) is not int or not 1 <= args.status_id <= 9223372036854775807:
            raise argparse.ArgumentTypeError("status ID must be an exact positive SQLite integer")
        job_id = _rebuild_job_id(args.job_id)
    except argparse.ArgumentTypeError as error:
        print(f"Invalid rebuild identity: {error}", file=sys.stderr)
        raise SystemExit(2) from error

    from truememory.tier_switch.manager import RebuildManager
    manager = RebuildManager()
    try:
        result = manager.cancel(args.status_id, expected_job_id=job_id,
                                db_path=Path(args.db) if args.db is not None else None)
    except Exception as error:
        print(f"Rebuild cancellation refused: {error}", file=sys.stderr)
        print("Read truememory_status(status_id) again and use its matching rebuild.id and rebuild.job_id.", file=sys.stderr)
        raise SystemExit(1) from error
    if result.get("status") != "cancelled" or result.get("job_id") != job_id:
        print("No matching interrupted rebuild was cancelled. Read truememory_status(status_id) again.", file=sys.stderr)
        raise SystemExit(1)
    print(f"Rebuild {args.status_id} cancelled (job_id={job_id}).")
    print("Retry the original upgrade-tier request explicitly to resume the eligible inactive prefix.")


def _run_ingest(args):
    if not getattr(args, "automatic", False):
        return _execute_ingest(args)
    from truememory.ingest.completion import (
        CompletionError, admit_capture, load_capture, reserve_inline_attempt, worker_claim,
    )
    host = getattr(args, "transcript_host", "claude")
    try:
        key = getattr(args, "completion_key", "")
        if key:
            capture = load_capture(key, args.user, args.db, host)
            if (str(Path(args.transcript).expanduser().resolve()) != str(capture.path.resolve())
                    or args.session != capture.metadata["session_id"]):
                raise CompletionError("worker_capture_mismatch")
            attempt = getattr(args, "completion_attempt", 0)
        else:
            capture = admit_capture(args.transcript, args.session, args.user, args.db, host)
            attempt = reserve_inline_attempt(capture)
        try:
            if not attempt:
                return
            args.transcript = str(capture.path)
            with worker_claim(capture, attempt) as allowed:
                if allowed:
                    return _execute_ingest(args, capture)
        finally:
            _finish_backlog_claims(args, host)
    except OSError as error:
        logging.getLogger(__name__).warning("Automatic ingestion retained nonterminal work (%s)", type(error).__name__)
        raise SystemExit(5) from error


def _execute_ingest(args, capture=None):
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")

    try:
        from truememory.model_client import ensure_server_running
        ensure_server_running()
    except Exception as e:
        logging.getLogger(__name__).debug("Model server not available: %s", e)

    # Preflight: verify truememory is importable before we try to
    # construct a pipeline. This catches missing dependencies early with
    # an actionable error instead of a deep ModuleNotFoundError.
    try:
        import truememory  # noqa: F401
    except ImportError:
        print(
            "ERROR: truememory is not installed.\n"
            '       Install with: uv tool install truememory  (or: pip install truememory)\n'
            "       If already installed, ensure ~/.local/bin is on your PATH.\n"
            "       (truememory-ingest depends on truememory>=0.1.3)",
            file=sys.stderr,
        )
        sys.exit(2)

    # Verify the transcript file exists AND is readable before spinning up
    # the pipeline. os.access catches chmod 000 / unreadable cases that
    # Path.exists() would happily let through (see Bug #1).
    import os
    transcript_path = Path(args.transcript)
    if not transcript_path.exists():
        print(f"ERROR: transcript file not found: {args.transcript}", file=sys.stderr)
        sys.exit(2)
    if not os.access(transcript_path, os.R_OK):
        print(
            f"ERROR: transcript file not readable: {args.transcript}",
            file=sys.stderr,
        )
        sys.exit(2)

    # ---- Filesystem preflight (Bug #4) ----
    # Verify that the DB path and trace path are writable BEFORE we spend
    # any LLM calls on extraction. Bug #4 was that the pipeline would crash
    # with "unable to open database file" after the expensive extraction
    # call had already run — that's real money on paid providers. Exit 4 is
    # reserved for preflight filesystem failures so callers can distinguish
    # them from "bad args" (2) and "no LLM backend" (3).
    if not _preflight_writable_target(args.db, kind="db"):
        sys.exit(4)
    if args.trace is not None and not _preflight_writable_target(args.trace, kind="trace"):
        sys.exit(4)

    config = None
    if args.provider != "auto":
        # Hydrate provider defaults (api_key from env, base_url, default
        # model) so `--provider anthropic` works without forcing the user
        # to also pass `--model` and figure out how to inject a key.
        config = hydrate_config(LLMConfig(provider=args.provider, model=args.model))
        if not config.api_key and config.provider in ("anthropic", "openrouter", "requesty", "openai"):
            print(
                f"ERROR: --provider {config.provider} requires an API key.\n"
                f"       Set the corresponding env var "
                f"({config.provider.upper()}_API_KEY) before running.",
                file=sys.stderr,
            )
            sys.exit(3)
        # Improvement A: fail fast (exit 3) when --provider claude_cli is
        # requested but the `claude` binary isn't on PATH. Previously we
        # would proceed, let extract_facts return [] due to LLMError, and
        # exit 0 — which made shell scripts think the ingest succeeded.
        if config.provider == "claude_cli":
            from truememory.ingest.models import _claude_cli_available
            if not _claude_cli_available():
                print(
                    "ERROR: --provider claude_cli requested but `claude` CLI is not on PATH.\n"
                    "       Install Claude Code or choose a different --provider.",
                    file=sys.stderr,
                )
                sys.exit(3)

    # A referenced capture names its append-only source; parse exactly its prefix.
    limit = {"byte_limit": capture.metadata["byte_count"]} if (
        capture is not None and capture.metadata.get("storage") == "source_prefix") else {}
    retry = {}
    if capture is not None:
        # A background worker waits out another process's maintenance, and
        # reuses facts an earlier attempt extracted but could not store.
        from truememory.ingest.completion import load_extraction
        from truememory.ingest.pipeline import MAINTENANCE_WAIT_SECONDS
        retry["maintenance_wait"] = MAINTENANCE_WAIT_SECONDS
        prior = load_extraction(capture)
        if prior is not None:
            retry["extraction"] = prior
    try:
        result = ingest(
            transcript_path=args.transcript,
            user_id=args.user,
            db_path=args.db,
            gate_threshold=args.threshold,
            llm_config=config,
            session_id=args.session,
            require_complete=True,
            **limit,
            **retry,
        )
    except RuntimeError as e:
        from truememory.maintenance import MaintenanceBusyError
        if capture is not None and isinstance(e, MaintenanceBusyError):
            _defer_for_maintenance(args, capture, e)
        # auto_detect raises RuntimeError when no LLM backend is available
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(3)

    _print_result(result)

    if args.trace:
        save_trace(result, args.trace)

    from truememory.ingest.completion import strict_complete, record_receipt, drain
    if not strict_complete(result, capture):
        if capture is not None:
            record_receipt(capture, result)
        logging.getLogger(__name__).warning("Ingestion coverage remains unproven; completion and claims retained")
        raise SystemExit(5)
    if capture is None:
        return
    if not record_receipt(capture, result):
        raise SystemExit(5)
    host = getattr(args, "transcript_host", "claude")
    drain(args.user, args.db, host)
    _cascade_next(host, automatic=True, user_id=args.user, db_path=args.db)


def _defer_for_maintenance(args, capture, error: BaseException) -> None:
    """Keep the extracted facts, then give back the attempt and any backlog claim."""
    from truememory.ingest.completion import defer_attempt, save_extraction
    from truememory.ingest.hooks._shared import release_backlog_processing
    from truememory.ingest.pipeline import MAINTENANCE_WAIT_SECONDS
    log = logging.getLogger(__name__)
    snapshot = getattr(error, "extraction", None)
    kept = deferred = False
    try:
        kept = snapshot is not None and save_extraction(capture, snapshot)
    except OSError as failure:
        log.warning("Extracted facts could not be kept for the next attempt (%s)", type(failure).__name__)
    try:
        # Busy maintenance never spends the attempt; only an attempt that is
        # not this worker's is refused.
        deferred = defer_attempt(capture)
    except OSError as failure:
        log.warning("The attempt could not be given back (%s)", type(failure).__name__)
    backlog = Path(os.environ.get("TRUEMEMORY_BACKLOG_DIR", str(Path.home() / ".truememory" / "backlog")))
    released = release_backlog_processing(args.session, "maintenance_busy", backlog)
    log.warning("Storage deferred: maintenance kept this database busy (waited up to %ds); "
                "extracted facts kept=%s, attempt returned=%s, backlog claim requeued=%s",
                MAINTENANCE_WAIT_SECONDS, kept, deferred, released)
    raise SystemExit(5)


def _finish_backlog_claims(args, host: str) -> None:
    """Leave no dead claim behind, however this worker exits.

    Completion holds this session's bytes once they are admitted, so the
    session's own backlog claim (this worker's, or one whose worker is gone)
    is adopted and retired. A claim already returned to the queue, or held by
    another live worker, stays. Claims whose workers died elsewhere return to
    the queue within minutes.
    """
    from truememory.ingest.completion import adopt_legacy_pointer, dispatch
    from truememory.ingest.hooks._shared import _safe_session_id, cleanup_stale_processing
    log = logging.getLogger(__name__)
    backlog = Path(os.environ.get("TRUEMEMORY_BACKLOG_DIR", str(Path.home() / ".truememory" / "backlog")))
    if not backlog.is_dir():
        return
    safe = _safe_session_id(getattr(args, "session", ""))
    claim = backlog / (safe + ".processing")
    if safe and claim.exists():
        try:
            # A Windows venv launcher is the recorded pid and this interpreter's parent.
            adopted = adopt_legacy_pointer(claim, (args.user, args.db, host), claimants=(os.getpid(), os.getppid()))
            if adopted is not None:
                # Bytes appended after this worker's capture are queued, not lost.
                dispatch(adopted)
        except (OSError, ValueError, TypeError) as error:
            log.warning("Backlog claim retained (%s)", type(error).__name__)
    try:
        cleanup_stale_processing(backlog)
    except OSError as error:
        log.warning("Stale backlog claims retained (%s)", type(error).__name__)


def _clear_legacy_processing(args) -> bool:
    """Explicit legacy utility; automatic completion never uses this path."""
    from truememory.ingest.hooks._shared import clear_backlog_processing
    return clear_backlog_processing(args.session)


def _cascade_next(host: str = "claude", *, automatic: bool = False,
                  user_id: str = "", db_path: str | None = None) -> None:
    """Spawn the next backlog ingest process if work remains and slots are free.

    This creates a self-sustaining chain: each ingest process spawns the
    next one before exiting. The chain terminates naturally when the
    backlog is empty or the spawn cap is reached. SessionStart hooks
    act as a backup kickstarter if the chain breaks.

    Uses atomic rename (.json → .processing) to prevent TOCTOU races where
    multiple drainers read the same marker before either acquires the flock.
    """
    if automatic:
        from truememory.ingest.completion import convert_legacy_pointers
        convert_legacy_pointers(user_id, db_path, host)
        return
    import subprocess as _sp

    backlog_dir = Path.home() / ".truememory" / "backlog"
    if not backlog_dir.exists():
        return

    from truememory.ingest.hooks._shared import (
        cleanup_stale_processing,
        check_extraction_budget,
        refund_extraction_budget,
        record_stale_processing_pid,
        mark_session_extracted,
        _quarantine_marker,
        backlog_transcript_source,
        normalize_transcript_host,
    )
    host = normalize_transcript_host(host)
    if not host:
        return
    cleanup_stale_processing(backlog_dir)

    try:
        markers = sorted(backlog_dir.glob("*.json"))
    except Exception:
        return

    if not markers:
        return

    try:
        from truememory.hooks.core import spawn_gate, register_spawned_pid
    except ImportError:
        return

    for marker_path in markers:
        claimed_path = marker_path.with_suffix(".processing")
        try:
            marker_path.rename(claimed_path)
        except (FileNotFoundError, OSError):
            continue

        import json as _json
        # M-14: quarantine a corrupt marker instead of recycling it forever.
        try:
            raw = claimed_path.read_text(encoding="utf-8")
        except OSError:
            try:
                claimed_path.rename(marker_path)
            except OSError:
                pass
            continue
        try:
            data = _json.loads(raw)
        except _json.JSONDecodeError:
            _quarantine_marker(claimed_path)
            continue

        try:
            if (
                isinstance(data, dict)
                and normalize_transcript_host(data.get("transcript_host", "claude"))
                and data.get("transcript_host", "claude") != host
            ):
                claimed_path.rename(marker_path)
                continue
            source = backlog_transcript_source(data, host=host)
            if source is None:
                _quarantine_marker(claimed_path)
                continue
            transcript, session_id = source
            if not Path(transcript).is_file():
                _quarantine_marker(claimed_path)
                continue

            if not check_extraction_budget():
                try:
                    claimed_path.rename(marker_path)
                except OSError:
                    pass
                return

            with spawn_gate() as allowed:
                if not allowed:
                    # M-71: refund the consumed slot when the gate denies.
                    refund_extraction_budget()
                    try:
                        claimed_path.rename(marker_path)
                    except OSError:
                        pass
                    return

                cmd = [
                    sys.executable, "-m", "truememory.ingest.cli",
                    "ingest", transcript,
                    "--transcript-host", host,
                    "--automatic",
                ]
                if session_id:
                    cmd.extend(["--session", session_id])
                if data.get("user_id"):
                    cmd.extend(["--user", data["user_id"]])
                if data.get("db_path"):
                    cmd.extend(["--db", data["db_path"]])
                from truememory import _platform
                proc = _sp.Popen(
                    cmd,
                    stdout=_sp.DEVNULL,
                    stderr=_sp.DEVNULL,
                    **_platform.spawn_kwargs(),
                )
                register_spawned_pid(proc.pid)
                record_stale_processing_pid(claimed_path, proc.pid)
                # M-34: optimistic EXTRACTED_DIR marker tagged with the worker
                # PID so the Stop hook does not spawn a parallel ingest.
                if session_id:
                    mark_session_extracted(session_id, transcript, spawned_pid=proc.pid)

            # NOTE (issue #422): do NOT unlink the .processing claim on spawn.
            # The claim stays until the spawned worker confirms success (the
            # CLI calls clear_backlog_processing) or the stale watcher restores
            # it after a dead-worker timeout. Unlinking here would silently drop
            # the session if the spawned worker exits non-zero.
            logging.getLogger(__name__).info(
                "Cascade: spawned next ingest for session %s (PID %d)",
                session_id, proc.pid,
            )
            return
        except Exception:
            try:
                claimed_path.rename(marker_path)
            except OSError:
                pass


def _preflight_writable_target(target: str | None, *, kind: str) -> bool:
    """Verify that a file path's parent exists (or can be created) and is writable.

    Returns True on success, prints an ERROR to stderr and returns False
    on failure. Shared between the DB and trace preflight so they have
    identical error semantics.
    """
    if not target:
        # None / empty string → nothing to preflight (library default will
        # be used, e.g. ~/.truememory/memories.db which truememory owns).
        return True

    import os
    path = Path(target).expanduser()
    parent = path.parent if path.parent != Path("") else Path(".")

    # Try to create the parent dir if it's missing.
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except (PermissionError, OSError) as e:
        print(
            f"ERROR: cannot create {kind} directory {parent}: {e}",
            file=sys.stderr,
        )
        return False

    # Verify the parent is writable (catches chmod 555 and similar).
    # Use a temp-file probe for maximum correctness — os.access() lies on
    # some filesystems, but actually creating a file never does.
    probe = parent / f".truememory.ingest_preflight_{os.getpid()}"
    try:
        probe.write_text("x", encoding="utf-8")
    except (PermissionError, OSError) as e:
        print(
            f"ERROR: {kind} directory {parent} is not writable: {e}",
            file=sys.stderr,
        )
        return False
    finally:
        try:
            if probe.exists():
                probe.unlink()
        except OSError:
            pass

    # For DBs, validate an EXISTING file only. M-85: the previous probe called
    # sqlite3.connect(path) unconditionally, which CREATES an empty file as a
    # side effect when the path does not exist (and validated only the header
    # via PRAGMA user_version). Creatability of a missing file is already
    # covered by the parent-dir writability probe above, so here we only open
    # files that already exist, and we run a real integrity check.
    if kind == "db" and path.exists():
        import sqlite3
        try:
            conn = sqlite3.connect(str(path))
            try:
                qc = conn.execute("PRAGMA quick_check(1)").fetchone()
            finally:
                conn.close()
            if qc is not None and qc[0] != "ok":
                print(
                    f"ERROR: {kind} at {path} failed integrity check: {qc[0]}",
                    file=sys.stderr,
                )
                return False
        except sqlite3.DatabaseError as e:
            print(
                f"ERROR: cannot open {kind} at {path}: {e}",
                file=sys.stderr,
            )
            return False

    return True


_SAURON_BANNER = """
\033[1;33m╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║              ◉  T R U E M E M O R Y                          ║
║              Persistent Memory for AI Agents                 ║
║                                                              ║
║              A Sauron Company                                ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝\033[0m
"""

_TRUEMEMORY_CONFIG_PATH = Path.home() / ".truememory" / "config.json"


def _load_truememory_config() -> dict:
    """Load persistent config from ~/.truememory/config.json."""
    if _TRUEMEMORY_CONFIG_PATH.exists():
        try:
            return json.loads(_TRUEMEMORY_CONFIG_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_truememory_config(config: dict) -> None:
    """Save config to ~/.truememory/config.json.

    M-26 (#641): the previous bare ``write_text`` truncated config.json in
    place. A concurrent ``_load_config`` reading the empty window renamed it to
    ``.corrupt.<ts>`` and this writer finished into the orphaned inode -> tier +
    API keys vanished, setup_required again. Route through the shared atomic +
    cross-process-locked ``_save_config`` (mkstemp + os.replace) instead, which
    also emits the Windows plaintext-permissions warning. Imported lazily so the
    CLI's fast paths do not eagerly pull in the MCP server module.
    """
    from truememory.mcp_server import _save_config
    _save_config(config)


def _setup_cli_integrations(args: argparse.Namespace, config: dict) -> list[str]:
    """Configure selected CLIs and return IDs whose setup failed."""
    from truememory.hooks.registry import detect_installed, get_adapter
    from truememory.hooks.cli import install_cli

    cli_arg = getattr(args, "cli", "")
    failures: list[str] = []

    if cli_arg:
        requested_ids = [c.strip() for c in cli_arg.split(",") if c.strip()]
        for cli_id in requested_ids:
            adapter = get_adapter(cli_id)
            if adapter is None:
                print(f"  \033[33m⚠ Unknown CLI: {cli_id}\033[0m")
                failures.append(cli_id)
                continue
            print(f"  Setting up {adapter.name}...")
            if install_cli(cli_id, user_id=config.get("user_id", "")):
                print(f"  \033[32m✓ {adapter.name} — configured\033[0m")
            else:
                print(f"  \033[31m✗ {adapter.name} — failed\033[0m")
                failures.append(cli_id)
        return failures

    installed = detect_installed()

    if not installed:
        print("  No supported CLIs detected. Install hooks manually later with:")
        print("    truememory-ingest setup --cli <name>")
        return failures

    print("  \033[1mCLI Integration\033[0m")
    print("  ──────────────")
    for i, adapter in enumerate(installed, 1):
        status = "\033[32m✓\033[0m" if adapter.is_configured() else " "
        print(f"  [{i}] {status} {adapter.name}")
    print(f"  [a] All detected ({len(installed)})")
    print()

    if args.non_interactive:
        selected = installed
    else:
        choice = input(f"  Which CLIs to set up? [1-{len(installed)}/a] (default: a): ").strip().lower()
        if not choice or choice == "a":
            selected = installed
        else:
            selected = []
            for part in choice.replace(",", " ").split():
                try:
                    idx = int(part) - 1
                    if 0 <= idx < len(installed):
                        selected.append(installed[idx])
                except ValueError:
                    pass
            if not selected:
                selected = installed

    print()
    for adapter in selected:
        print(f"  Setting up {adapter.name}...")
        if install_cli(adapter.cli_id, user_id=config.get("user_id", "")):
            print(f"  \033[32m✓ {adapter.name} — MCP server configured, hooks installed\033[0m")
        else:
            print(f"  \033[31m✗ {adapter.name} — setup failed\033[0m")
            failures.append(adapter.cli_id)

    if len(selected) > 1:
        names = ", ".join(a.name for a in selected)
        print(f"\n  CLI setup attempted for {names}. Check each result above.")
    return failures


def _setup_model_readiness(tier: str, existing_tier: str) -> list[str]:
    """Switch through certification, then exercise the admitted serving identity."""
    from truememory.maintenance import maintenance_owner
    from truememory.tier_switch.manager import RebuildManager, _get_db_path, _open_db
    from truememory.tier_switch.runtime import serving_operation

    failures: list[str] = []
    manager = RebuildManager()
    try:
        if not manager.run_rebuild_sync(tier):
            return ["tier activation"]
    except Exception as error:
        print(f"Tier activation remains incomplete: {error}", file=sys.stderr)
        return ["tier activation"]
    if manager._last_action == "config_only" or {tier, existing_tier} == {"base", "pro"}:
        return failures
    try:
        with maintenance_owner(_get_db_path()):
            conn = _open_db(initialize=True)
            try:
                with serving_operation(conn) as operation:
                    if operation.tier != tier:
                        raise RuntimeError("Requested setup tier is not the admitted serving tier")
                    try:
                        from truememory.vector_search import _encode_with_mps_fallback, get_model
                        _encode_with_mps_fallback(get_model(), ["TrueMemory setup readiness check."], show_progress_bar=False)
                        if tier in ("base", "pro"):
                            print("  \033[32mQwen3-Embedding-0.6B @ 256d Matryoshka ready\033[0m")
                        else:
                            print("  \033[32mpotion-base-8M (256-dim) ready\033[0m")
                    except Exception as error:
                        failures.append("embedding model")
                        print(f"Embedding model readiness check failed: {error}", file=sys.stderr)
                    try:
                        from truememory.reranker import get_reranker
                        get_reranker().predict([("TrueMemory setup readiness check.", "TrueMemory setup readiness check.")],
                                               show_progress_bar=False)
                        print("  \033[32mCross-encoder reranker ready\033[0m")
                    except Exception as error:
                        failures.append("reranker")
                        print(f"Reranker readiness check failed: {error}", file=sys.stderr)
            finally:
                conn.close()
    except Exception as error:
        failures.append("serving admission")
        print(f"Serving readiness admission failed: {error}", file=sys.stderr)
    return failures


def _run_setup(args):
    """Interactive first-time setup wizard for TrueMemory."""
    print(_SAURON_BANNER)
    print("Welcome to TrueMemory setup! Let's get you configured.\n")

    config = _load_truememory_config()

    # ── Step 1: Embedding tier ────────────────────────────────────────
    existing_tier = config.get("tier", "")
    print("  \033[1mEmbedding Tier\033[0m")
    print("  ─────────────")
    print("  [1] Edge — 89.6% LoCoMo, lightweight. Works anywhere.")
    print("  [2] Base — 92.0% LoCoMo, higher accuracy. No API key needed.")
    print("  [3] Pro  — 93.0% LoCoMo, maximum accuracy. Requires LLM API key for HyDE.")
    print()

    _TIER_NUM = {"edge": "1", "base": "2", "pro": "3"}
    if args.non_interactive:
        tier = existing_tier or "edge"
    else:
        default_num = _TIER_NUM.get(existing_tier, "1")
        choice = input(f"  Choose tier [1/2/3] (default: {default_num}): ").strip() or default_num
        tier = {"1": "edge", "2": "base", "3": "pro"}.get(choice)
        if tier is None:
            print(f"  \033[33m⚠ Invalid choice '{choice}', defaulting to Edge tier.\033[0m")
            tier = "edge"

    model_failures = _setup_model_readiness(tier, existing_tier)

    # ── Step 2: API key for HyDE / deep search ───────────────────────
    print()
    print("  \033[1mAPI Key for Deep Search (HyDE)\033[0m")
    print("  ────────────────────────────")
    print("  Deep search uses a small LLM to expand queries for better recall.")
    print("  Without a key, basic search still works — you just skip HyDE.")
    print()
    print("  Supported providers:")
    print("  [1] Anthropic  — Claude Haiku 4.5 (recommended)")
    print("  [2] OpenRouter — one key, many models")
    print("  [3] OpenAI     — GPT-4o-mini")
    print("  [4] Skip       — no API key, basic search only")
    print()

    # Check what's already configured
    has_anthropic = bool(config.get("anthropic_api_key"))
    has_openrouter = bool(config.get("openrouter_api_key"))
    has_openai = bool(config.get("openai_api_key"))

    if args.non_interactive:
        provider_choice = "4"
        if os.environ.get("ANTHROPIC_API_KEY") or has_anthropic:
            provider_choice = "1"
        elif os.environ.get("OPENROUTER_API_KEY") or has_openrouter:
            provider_choice = "2"
        elif os.environ.get("OPENAI_API_KEY") or has_openai:
            provider_choice = "3"
    else:
        default_provider = "4"
        if has_anthropic:
            default_provider = "1"
        elif has_openrouter:
            default_provider = "2"
        elif has_openai:
            default_provider = "3"

        provider_choice = input(f"  Choose provider [1/2/3/4] (default: {default_provider}): ").strip()
        if not provider_choice:
            provider_choice = default_provider

    api_key_field = None
    llm_provider = None
    api_key = ""

    if provider_choice in ("1", "2", "3"):
        _provider_map = {
            "1": ("anthropic", "anthropic_api_key", "ANTHROPIC_API_KEY", "Anthropic API key (sk-ant-...)"),
            "2": ("openrouter", "openrouter_api_key", "OPENROUTER_API_KEY", "OpenRouter API key (sk-or-...)"),
            "3": ("openai", "openai_api_key", "OPENAI_API_KEY", "OpenAI API key (sk-...)"),
        }
        llm_provider, api_key_field, env_var, prompt_text = _provider_map[provider_choice]
        existing_key = config.get(api_key_field, "") or os.environ.get(env_var, "")

        if existing_key and not args.non_interactive:
            masked = existing_key[:8] + "..." + existing_key[-4:]
            print(f"  Found existing key: {masked}")
            use_existing = input("  Use this key? [Y/n]: ").strip().lower()
            if use_existing != "n":
                api_key = existing_key
            else:
                # getpass: don't echo the key to the terminal or shell history.
                from getpass import getpass as _getpass
                api_key = _getpass(f"  {prompt_text}: ").strip()
        elif existing_key:
            api_key = existing_key
        elif not args.non_interactive:
            from getpass import getpass as _getpass
            api_key = _getpass(f"  {prompt_text}: ").strip()

    # Independent settings cannot publish a requested tier before certification.
    from truememory.tier_switch.projection import (
        CONFIG_WRITE_LOCK, ConfigFileLock, _read_config, _write_config, patch_config_fields,
    )
    fields = {}
    if llm_provider:
        fields["llm_provider"] = llm_provider
    if api_key_field and api_key:
        fields[api_key_field] = api_key
    config = patch_config_fields(fields, config_path=_TRUEMEMORY_CONFIG_PATH)
    if tier == "edge" and not existing_tier:
        with ConfigFileLock(_TRUEMEMORY_CONFIG_PATH.with_name("config.json.lock"), strict=True), CONFIG_WRITE_LOCK:
            config = _read_config(_TRUEMEMORY_CONFIG_PATH)
            if "tier" not in config:
                config["tier"] = "edge"
                _write_config(_TRUEMEMORY_CONFIG_PATH, config)
    print()
    print(f"  \033[32m✓ Config saved to {_TRUEMEMORY_CONFIG_PATH}\033[0m")

    # ── Step 3: CLI integration ─────────────────────────────────────────
    print()
    integration_failures = _setup_cli_integrations(args, config)

    # ���─ Done ──────────────────────────────────────────────────────────
    print()
    print("  \033[1;33m══════════════════════════════════════════════\033[0m")
    if model_failures or integration_failures:
        print("  Setup saved; readiness is incomplete.")
        if model_failures:
            print("  Selected-tier model readiness is incomplete.")
            print(f"  Failed model checks: {', '.join(model_failures)}")
            print("  Restore model-download access or fix the model error above, then retry:")
            print("    truememory-ingest setup --non-interactive")
        if integration_failures:
            print(f"  Failed CLI integrations: {', '.join(integration_failures)}")
            print("  Resolve the CLI setup errors above, then retry using a supported CLI name:")
            print("    truememory-ingest setup --non-interactive --cli <name>")
        print("  Existing installation and saved configuration were retained.")
    else:
        print("  \033[1mSetup complete!\033[0m")
    print(f"  Tier:     {tier}")
    print(f"  Provider: {llm_provider or 'none (basic search only)'}")
    print()
    print("  Run \033[1mtruememory-ingest status\033[0m to verify everything.")
    print()
    print("  \033[2mThanks for using TrueMemory, a Sauron company.\033[0m")
    print()
    if model_failures or integration_failures:
        raise SystemExit(1)


def _run_upgrade_tier(args):
    """Switch embedding tier and re-embed all memories with the new model."""
    tier = args.tier.lower().strip()
    config = _load_truememory_config()
    from truememory.tier_switch.manager import RebuildManager

    def progress_callback(processed, total, metrics):
        pct = 100.0 * processed / max(1, total)
        print(f"\r  Re-embedding: {pct:.0f}% ({processed}/{total})", end="", flush=True)

    manager = RebuildManager()
    try:
        success = manager.run_rebuild_sync(target_tier=tier, force=args.force, progress_callback=progress_callback)
    except Exception as error:
        state = "activation pending" if manager._last_outcome == "activation_pending" else "switch incomplete"
        print(f"Tier {state}: {error}", file=sys.stderr)
        print("Read truememory_status() for rebuild.id and its matching rebuild.job_id. "
              "For interrupted work, use truememory-ingest cancel-rebuild --status-id ID --job-id JOB_ID, "
              "then retry the original request explicitly.", file=sys.stderr)
        raise SystemExit(1) from error
    if not success:
        print("Tier activation is incomplete. Read truememory_status() before retrying. "
              "Use its matching rebuild.id and rebuild.job_id with cancel-rebuild only for interrupted work.", file=sys.stderr)
        raise SystemExit(1)
    config = _load_truememory_config()

    _tier_descriptions = {
        "edge": "Edge — 89.6% LoCoMo, Model2Vec + MiniLM",
        "base": "Base — 92.0% LoCoMo, Qwen3 + gte-modernbert",
        "pro": "Pro  — 93.0% LoCoMo, Qwen3 + gte-modernbert + HyDE",
    }
    print()
    print(f"\033[32m✓ Tier switched: {_tier_descriptions.get(tier, tier)}\033[0m")
    print()
    print("\033[1mIMPORTANT:\033[0m If Claude is currently running, start a new session")
    print("for the tier change to take effect.")
    if tier == "pro":
        has_key = bool(
            config.get("anthropic_api_key")
            or config.get("openrouter_api_key")
            or config.get("openai_api_key")
        )
        if not has_key:
            print()
            print("\033[33mPro tier works without an API key, but HyDE search is disabled.")
            print("Run truememory-ingest setup to add one, or set ANTHROPIC_API_KEY.\033[0m")


def _run_migrate_memory(args):
    """Migrate MEMORY.md facts into TrueMemory."""
    from truememory.ingest.migrate_memory_md import migrate, auto_detect_memory_md

    if args.path:
        memory_md_path = Path(args.path)
    else:
        memory_md_path = auto_detect_memory_md()
        if memory_md_path is None:
            print("ERROR: Could not auto-detect MEMORY.md path.", file=sys.stderr)
            print("Specify --path explicitly.", file=sys.stderr)
            sys.exit(1)

    if not memory_md_path.exists():
        print(f"ERROR: MEMORY.md not found at {memory_md_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Migrating facts from: {memory_md_path}")

    result = migrate(
        memory_md_path=memory_md_path,
        db_path=args.db,
        dry_run=args.dry_run,
        backup=not args.no_backup,
        write_slim_template=args.slim,
    )

    if args.dry_run:
        print(f"\nDry run complete. Would migrate {result.get('migrated', 0)} facts.")
    else:
        print("\nMigration complete:")
        print(f"  Migrated:   {result.get('migrated', 0)}")
        print(f"  Skipped:    {result.get('skipped', 0)}")
        print(f"  Duplicates: {result.get('duplicates', 0)}")
        print(f"  Errors:     {result.get('errors', 0)}")
        if result.get('backup_path'):
            print(f"  Backup:     {result['backup_path']}")


def _run_install(args):
    """Install TrueMemory hooks and MCP servers for all detected CLIs."""
    py = sys.executable

    if args.dry_run:
        from truememory.hooks.adapters.claude import claude_hook_settings
        settings = claude_hook_settings(py, args.user, args.db or "")
        print("Add the following to your Claude Code settings.json:\n")
        print(json.dumps(settings, indent=2))
        return

    from truememory.hooks.registry import detect_installed
    from truememory.hooks.cli import install_cli

    installed = detect_installed()
    if not installed:
        print("No supported CLIs detected on this system.")
        return

    any_success = False
    for adapter in installed:
        print(f"Installing TrueMemory for {adapter.name}...")
        try:
            success = install_cli(
                adapter.cli_id,
                python_path=py,
                user_id=args.user,
                db_path=args.db or ""
            )
        except Exception as e:
            print(f"  ✗ {adapter.name} — setup failed: {e}")
            continue

        if success:
            any_success = True
            print(f"  ✓ {adapter.name} — hooks configured")

            prompt_path = adapter.get_system_prompt_path()
            if prompt_path:
                prompt_content = adapter.get_system_prompt_content()
                if prompt_content:
                    print(f"  Writing instructions to {prompt_path}...")
                    _merge_system_prompt(prompt_path, prompt_content)
        else:
            print(f"  ✗ {adapter.name} — setup failed")

    if any_success:
        print("\nTo verify: truememory-ingest status")
    else:
        print("\nAll integrations failed. Run with --dry-run to preview config.")
        sys.exit(1)


_CLAUDE_MD_MARKER_START = "<!-- BEGIN truememory-ingest managed section -->"
_CLAUDE_MD_MARKER_END = "<!-- END truememory-ingest managed section -->"


def _merge_system_prompt(target_path: Path, prompt_content: str) -> None:
    """Merge the system prompt content into the user's project settings or markdown file.

    Uses marker comments to delimit the managed section so it can be
    safely updated or removed later. The user's existing content outside
    the markers is preserved untouched.
    """
    managed_block = (
        f"\n{_CLAUDE_MD_MARKER_START}\n"
        f"{prompt_content.strip()}\n"
        f"{_CLAUDE_MD_MARKER_END}\n"
    )

    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"  [WARN] Cannot create {target_path.parent}: {e}")
        return

    # Read existing content if present
    existing = ""
    if target_path.exists():
        try:
            existing = target_path.read_text(encoding="utf-8")
        except OSError as e:
            print(f"  [WARN] Cannot read existing prompt file: {e}")
            return

    # Back up the existing file before mutating it
    if existing and target_path.exists():
        import time as _time
        backup_path = target_path.with_name(f"CLAUDE.md.bak.{int(_time.time())}")
        try:
            backup_path.write_text(existing, encoding="utf-8")
        except OSError:
            pass  # Non-fatal

    # If a managed block already exists, replace it; otherwise append
    if _CLAUDE_MD_MARKER_START in existing and _CLAUDE_MD_MARKER_END in existing:
        before, _, rest = existing.partition(_CLAUDE_MD_MARKER_START)
        _, _, after = rest.partition(_CLAUDE_MD_MARKER_END)
        new_content = before.rstrip() + managed_block + after.lstrip()
    else:
        new_content = existing.rstrip() + "\n" + managed_block if existing else managed_block

    try:
        target_path.write_text(new_content, encoding="utf-8")
        print(f"  [OK] Merged truememory instructions into {target_path}")
    except OSError as e:
        print(f"  [WARN] Cannot write CLAUDE.md: {e}")


def _run_status(args):
    """Print a health summary: hooks installed, LLM backend available, memory count."""
    print("TrueMemory Ingestion — Status Check")
    print("=" * 40)

    # 1. truememory availability
    try:
        import truememory
        version = getattr(truememory, "__version__", "unknown")
        print(f"  [OK] truememory {version} importable")
    except ImportError as e:
        print(f"  [FAIL] truememory not importable: {e}")
        print('         Install with: uv tool install truememory  (or: pip install truememory)')
        print("         If already installed, ensure ~/.local/bin is on your PATH.")
        return

    # 2. LLM backend
    try:
        from truememory.ingest.models import auto_detect
        cfg = auto_detect()
        print(f"  [OK] LLM backend: {cfg.provider} / {cfg.model}")
    except RuntimeError as e:
        print(f"  [WARN] No LLM backend: {e}")
        print("         Without an LLM, extraction falls back to regex heuristics.")

    # 3. Hooks installed?
    settings_path = Path.home() / ".claude" / "settings.json"
    if settings_path.exists():
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
            hooks = settings.get("hooks", {})
            expected = ["SessionStart", "UserPromptSubmit", "SessionEnd", "PreCompact"]
            installed = []
            missing = []
            for event in expected:
                event_hooks = hooks.get(event, [])
                has_truememory = any(
                    "truememory" in str(h.get("command", "")).lower()
                    or any(
                        "truememory" in str(ih.get("command", "")).lower()
                        for ih in (h.get("hooks") or [])
                        if isinstance(ih, dict)
                    )
                    for h in event_hooks
                    if isinstance(h, dict)
                )
                if has_truememory:
                    installed.append(event)
                else:
                    missing.append(event)
            if installed:
                print(f"  [OK] Hooks installed: {', '.join(installed)}")
            if missing:
                print(f"  [WARN] Hooks missing: {', '.join(missing)}")
                print("         Run: truememory-ingest install")
        except json.JSONDecodeError:
            print(f"  [FAIL] settings.json at {settings_path} is invalid JSON")
    else:
        print(f"  [WARN] No Claude Code settings.json at {settings_path}")
        print("         Run: truememory-ingest install")

    # 4. Database + memory count
    #
    # truememory.Memory exposes stats() which returns a dict including
    # ``message_count``. Previously this block looked for ``get_count`` /
    # ``count`` attributes that don't exist on the Memory class, so the
    # "N memories stored" annotation in the README sample output never
    # actually printed.
    try:
        from truememory import Memory
        memory = Memory()
        try:
            stats = memory.stats() if hasattr(memory, "stats") else {}
            count = None
            if isinstance(stats, dict):
                for key in ("message_count", "total_memories", "count", "messages"):
                    if key in stats and isinstance(stats[key], int):
                        count = stats[key]
                        break
            if count is not None:
                print(f"  [OK] Memory database accessible — {count} memories stored")
            else:
                print("  [OK] Memory database accessible (count unavailable)")
        except Exception:
            print("  [OK] Memory database accessible (stats unavailable)")
    except Exception as e:
        print(f"  [WARN] Cannot access memory database: {e}")

    # 5. Captures waiting out busy maintenance keep their extracted facts.
    try:
        from truememory.ingest.completion import deferred_captures
        count, age = deferred_captures()
        if count:
            oldest = f", oldest for {int(age // 3600)}h {int(age % 3600 // 60)}m" if age is not None else ""
            print(f"  [WARN] Deferred captures: {count} waiting on busy maintenance{oldest}")
        else:
            print("  [OK] Deferred captures: none")
    except OSError as e:
        print(f"  [WARN] Cannot read deferred captures: {e}")

    # 6. Trace and log directories
    trace_dir = Path.home() / ".truememory" / "traces"
    log_dir = Path.home() / ".truememory" / "logs"
    if trace_dir.exists():
        traces = list(trace_dir.glob("*.json"))
        print(f"  [INFO] Traces: {len(traces)} files in {trace_dir}")
    if log_dir.exists():
        logs = list(log_dir.glob("*.log"))
        print(f"  [INFO] Logs:   {len(logs)} files in {log_dir}")
        if logs:
            latest = max(logs, key=lambda p: p.stat().st_mtime)
            print(f"         Most recent: {latest.name}")


def _run_uninstall(args):
    """Remove truememory hooks from Claude Code settings."""
    settings_path = Path.home() / ".claude" / "settings.json"
    if not settings_path.exists():
        print(f"No settings file at {settings_path} — nothing to uninstall")
        return

    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"ERROR: settings.json is invalid JSON: {e}", file=sys.stderr)
        sys.exit(1)

    hooks = settings.get("hooks", {})
    removed = []

    for event in list(hooks.keys()):
        event_hooks = hooks[event]
        if not isinstance(event_hooks, list):
            continue
        kept = []
        for h in event_hooks:
            if isinstance(h, dict) and "truememory" in str(h.get("command", "")).lower():
                removed.append(f"{event}: {h.get('command', '')[:80]}")
            else:
                kept.append(h)
        if kept:
            hooks[event] = kept
        else:
            del hooks[event]

    if not removed:
        print("No truememory hooks found in settings.json")
        return

    if args.dry_run:
        print("Would remove:")
        for r in removed:
            print(f"  - {r}")
        return

    settings["hooks"] = hooks
    settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Removed {len(removed)} truememory hooks from {settings_path}")
    for r in removed:
        print(f"  - {r}")

    # Also remove the managed CLAUDE.md block if present
    claude_md_path = Path.home() / ".claude" / "CLAUDE.md"
    if claude_md_path.exists():
        try:
            content = claude_md_path.read_text(encoding="utf-8")
            if _CLAUDE_MD_MARKER_START in content and _CLAUDE_MD_MARKER_END in content:
                before, _, rest = content.partition(_CLAUDE_MD_MARKER_START)
                _, _, after = rest.partition(_CLAUDE_MD_MARKER_END)
                new_content = (before.rstrip() + "\n" + after.lstrip()).strip() + "\n"
                claude_md_path.write_text(new_content, encoding="utf-8")
                print(f"Removed truememory-managed section from {claude_md_path}")
        except OSError:
            pass


def _run_stats(args):
    data = json.loads(Path(args.trace_file).read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    trace = data.get("trace", [])

    print(f"Facts extracted:    {summary.get('facts_extracted', 0)}")
    print(f"Passed gate:        {summary.get('facts_encoded', 0)}")
    print(f"Stored (new):       {summary.get('facts_stored', 0)}")
    print(f"Updated (existing): {summary.get('facts_updated', 0)}")
    print(f"Skipped (gate):     {summary.get('facts_skipped_gate', 0)}")
    print(f"Skipped (dedup):    {summary.get('facts_skipped_dedup', 0)}")
    print(f"Time:               {summary.get('elapsed_seconds', 0):.1f}s")

    print(f"\n--- Decision Trace ({len(trace)} facts) ---\n")
    for entry in trace:
        action = entry.get("action", "?")
        fact = entry.get("fact", "")[:70]
        gate = entry.get("gate", {})
        print(f"  [{action:>13}] {fact}")
        if gate:
            print(f"               novelty={gate.get('novelty',0):.2f} "
                  f"salience={gate.get('salience',0):.2f} "
                  f"pred_error={gate.get('prediction_error',0):.2f} "
                  f"score={gate.get('score',0):.2f}")


# ---------------------------------------------------------------------------
# logs / trace / facts commands — visibility into background ingestion
# ---------------------------------------------------------------------------

_TRACE_DIR = Path.home() / ".truememory" / "traces"
_LOG_DIR = Path.home() / ".truememory" / "logs"


def _most_recent(directory: Path, pattern: str = "*") -> Path | None:
    """Return the most recently modified file in a directory, or None."""
    if not directory.exists():
        return None
    files = [p for p in directory.glob(pattern) if p.is_file()]
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime)


def _sanitize_session(session: str) -> str:
    """Sanitize a user-supplied session string for safe filesystem lookup.

    Session IDs passed on the command line are used to look up files inside
    ``~/.truememory/traces`` and ``~/.truememory/logs``. A value like
    ``../../../etc/passwd`` would traverse out of those directories on an
    unsanitized glob. We restrict to alphanumeric + dash/underscore and cap
    at 64 chars — the same rule UserPromptSubmit already applies when it
    writes session-scoped buffer files (see hooks/user_prompt_submit.py).
    """
    return "".join(c for c in session if c.isalnum() or c in "-_")[:64]


def _find_session_file(directory: Path, session: str, suffix: str) -> Path | None:
    """Find a specific session file, or fall back to the most recent.

    The ``session`` argument is sanitized to prevent path traversal — if the
    caller passes a string containing shell metacharacters or ``..`` we
    silently drop those characters and look up the cleaned string.
    """
    if session:
        safe = _sanitize_session(session)
        if not safe:
            return None
        # Try exact match first, then prefix match
        exact = directory / f"{safe}{suffix}"
        if exact.exists():
            return exact
        matches = list(directory.glob(f"{safe}*{suffix}"))
        if matches:
            return matches[0]
        return None
    return _most_recent(directory, f"*{suffix}")


def _run_logs(args):
    """Tail recent hook log output from ~/.truememory/logs/."""
    if not _LOG_DIR.exists():
        print(f"No logs directory at {_LOG_DIR}")
        print("(Logs are created when the SessionEnd hook fires in Claude Code.)")
        return

    if args.list:
        files = sorted(_LOG_DIR.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            print(f"No log files in {_LOG_DIR}")
            return
        print(f"Log files in {_LOG_DIR}:")
        for f in files[:20]:
            size = f.stat().st_size
            mtime = f.stat().st_mtime
            from datetime import datetime
            when = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
            size_kb = size / 1024
            print(f"  {when}  {size_kb:>7.1f} KB  {f.name}")
        return

    log_path = _find_session_file(_LOG_DIR, args.session, ".log")
    if log_path is None:
        if args.session:
            print(f"No log file found for session '{args.session}' in {_LOG_DIR}")
        else:
            print(f"No log files yet in {_LOG_DIR}")
        return

    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        print(f"ERROR reading {log_path}: {e}", file=sys.stderr)
        return

    print(f"--- {log_path.name} (last {args.tail} of {len(lines)} lines) ---")
    for line in lines[-args.tail:]:
        print(line)


def _run_trace(args):
    """Show the per-fact decision trace for a session."""
    trace_path = _find_session_file(_TRACE_DIR, args.session, ".json")
    if trace_path is None:
        if args.session:
            print(f"No trace file found for session '{args.session}' in {_TRACE_DIR}")
        else:
            print(f"No trace files yet in {_TRACE_DIR}")
            print("(Traces are created when the Stop hook processes a conversation.)")
        return

    try:
        data = json.loads(trace_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"ERROR reading {trace_path}: {e}", file=sys.stderr)
        return

    if args.raw:
        print(json.dumps(data, indent=2))
        return

    # Pretty-print (same as stats command, but auto-resolves the file)
    summary = data.get("summary", {})
    trace = data.get("trace", [])

    print(f"Trace: {trace_path.name}")
    print(f"{'=' * 60}")
    print(f"  Extracted:   {summary.get('facts_extracted', 0)}")
    print(f"  Encoded:     {summary.get('facts_encoded', 0)}")
    print(f"  Stored:      {summary.get('facts_stored', 0)}")
    print(f"  Updated:     {summary.get('facts_updated', 0)}")
    print(f"  Skip (gate): {summary.get('facts_skipped_gate', 0)}")
    print(f"  Skip (dedup):{summary.get('facts_skipped_dedup', 0)}")
    print(f"  Elapsed:     {summary.get('elapsed_seconds', 0):.1f}s")

    print(f"\n--- Per-fact decisions ({len(trace)} facts) ---\n")
    for entry in trace:
        action = entry.get("action", "?")
        fact = entry.get("fact", "")[:80]
        category = entry.get("category", "")
        gate = entry.get("gate", {})

        icon = {
            "stored": "+",
            "updated": "~",
            "skipped_gate": "×",
            "skipped_dedup": "=",
        }.get(action, "?")

        print(f"  [{icon}] {fact}")
        if category:
            print(f"      category={category}", end="")
            if gate:
                print(f"  score={gate.get('score', 0):.2f}  "
                      f"(n={gate.get('novelty', 0):.2f}, "
                      f"s={gate.get('salience', 0):.2f}, "
                      f"p={gate.get('prediction_error', 0):.2f})")
            else:
                print()


def _run_facts(args):
    """Show the facts stored during a session, optionally filtered.

    This is the "visible memory encoding" differentiator — users can see
    exactly which facts made it through the encoding gate and why.
    """
    trace_path = _find_session_file(_TRACE_DIR, args.session, ".json")
    if trace_path is None:
        if args.session:
            print(f"No trace file found for session '{args.session}'")
        else:
            print(f"No trace files yet in {_TRACE_DIR}")
        return

    try:
        data = json.loads(trace_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"ERROR reading {trace_path}: {e}", file=sys.stderr)
        return

    trace = data.get("trace", [])

    # Filter based on flags
    shown_actions = {"stored", "updated"}
    if args.all:
        shown_actions |= {"skipped_gate", "skipped_dedup"}

    filtered = [
        e for e in trace
        if e.get("action", "") in shown_actions
        and (not args.category or e.get("category", "") == args.category)
    ]

    if not filtered:
        if args.category:
            print(f"No facts matched category={args.category}")
        elif not args.all:
            print("No facts were stored in this session.")
            print("(Use --all to also show facts skipped by the encoding gate.)")
        else:
            print("No facts in this trace.")
        return

    # Group by category for readable output
    by_category: dict[str, list] = {}
    for entry in filtered:
        cat = entry.get("category", "general")
        by_category.setdefault(cat, []).append(entry)

    print(f"Session: {trace_path.stem}")
    print(f"{'=' * 60}")
    total_stored = sum(1 for e in filtered if e.get("action") == "stored")
    total_updated = sum(1 for e in filtered if e.get("action") == "updated")
    total_skipped = sum(1 for e in filtered if e.get("action", "").startswith("skipped"))
    print(f"Stored: {total_stored}  Updated: {total_updated}"
          + (f"  Skipped: {total_skipped}" if args.all else ""))

    for category in sorted(by_category.keys()):
        print(f"\n## {category} ({len(by_category[category])})")
        for entry in by_category[category]:
            action = entry.get("action", "?")
            icon = {
                "stored": "+",
                "updated": "~",
                "skipped_gate": "×",
                "skipped_dedup": "=",
            }.get(action, "?")
            fact = entry.get("fact", "")
            gate = entry.get("gate", {})
            print(f"  [{icon}] {fact}")
            if args.all and gate:
                print(f"        score={gate.get('score', 0):.2f}  "
                      f"reason={gate.get('reason', '')[:60]}")


def _print_result(result: IngestionResult):
    print(f"\nIngestion complete in {result.elapsed_seconds:.1f}s:")
    print(f"  Extracted:  {result.facts_extracted} facts")
    print(f"  Stored:     {result.facts_stored} new memories")
    print(f"  Updated:    {result.facts_updated} existing memories")
    print(f"  Skipped:    {result.facts_skipped_gate} (gate) + {result.facts_skipped_dedup} (dedup)")
    total_kept = result.facts_stored + result.facts_updated
    if result.facts_extracted > 0:
        rate = total_kept / result.facts_extracted * 100
        print(f"  Retention:  {rate:.0f}% ({total_kept}/{result.facts_extracted})")


if __name__ == "__main__":
    main()
