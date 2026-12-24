import argparse
import asyncio
import json
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from arena_authoring.config import settings
from arena_authoring.database import async_session, init_db
from arena_authoring.schemas import AuthoringBatchStartRequest
from arena_authoring.services import (
    authoring_batch,
    authoring_execution,
    authoring_lanes,
    authoring_results,
)


TERMINAL_BATCH_STATES = {"completed", "partial", "failed", "cancelled"}


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arena-batch",
        description="Run a folder of multi-round benchmark tasks without starting the web server.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    adapters = commands.add_parser("adapters", help="Probe registered local Harness adapters.")
    adapters.add_argument("--refresh", action="store_true", help="Ignore the adapter probe cache.")
    adapters.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    scan = commands.add_parser("scan", help="Inspect a prompt collection without importing it.")
    scan.add_argument("root_path", help="Directory containing one folder per game.")
    scan.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    import_command = commands.add_parser(
        "import",
        help="Import games, run missing Harness rounds, and wait for completion.",
    )
    import_command.add_argument("root_path", help="Directory containing one folder per game.")
    import_command.add_argument(
        "--harness",
        dest="harnesses",
        nargs="+",
        required=True,
        metavar="ADAPTER",
        help="One or more target adapter ids, for example geminicli+default.",
    )
    import_command.add_argument(
        "--parser",
        metavar="ADAPTER",
        help=(
            "Optional parser for classifying round types. Default: import ordered Markdown prompts directly."
        ),
    )
    import_command.add_argument(
        "--game",
        dest="games",
        action="append",
        default=[],
        metavar="GAME_FOLDER",
        help="Limit the run to a game folder; repeat to select several. Omit for all games.",
    )
    import_command.add_argument(
        "--concurrency",
        type=_positive_int,
        default=8,
        metavar="N",
        help="Number of Harness targets to run concurrently (default: 8).",
    )
    import_command.add_argument(
        "--through-round",
        type=_positive_int,
        metavar="N",
        help="Stop each selected game after round N; omit to run all rounds.",
    )

    status = commands.add_parser("status", help="Read a persisted batch status.")
    status.add_argument("batch_id")
    status.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    cancel = commands.add_parser("cancel", help="Request cancellation of a running batch.")
    cancel.add_argument("batch_id")
    cancel.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    return parser


def _json_default(value: object) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(payload: object, stream: TextIO) -> None:
    print(json.dumps(payload, ensure_ascii=False, default=_json_default), file=stream, flush=True)


def _use_utf8(stream: TextIO) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8")


def _batch_signature(batch: dict) -> tuple:
    targets = batch["targets"]
    return (
        batch["status"],
        batch["cancel_requested"],
        tuple((target["id"], target["status"], target["current_round"], target["error_code"]) for target in targets),
    )


def _print_batch(batch: dict, stream: TextIO) -> None:
    targets = batch["targets"]
    statuses = Counter(target["status"] for target in targets)
    completed = statuses.get("completed", 0)
    completed_rounds = sum(target["current_round"] for target in targets)
    total_rounds = sum(target["total_rounds"] for target in targets)
    status_text = ", ".join(f"{status}={count}" for status, count in sorted(statuses.items()))
    print(
        f"[{batch['status']}] targets {completed}/{len(targets)}, "
        f"rounds {completed_rounds}/{total_rounds} ({status_text})",
        file=stream,
        flush=True,
    )
    if batch["status"] in TERMINAL_BATCH_STATES:
        for target in targets:
            if target["status"] != "completed":
                reason = target["error_code"] or target["status"]
                print(f"  {target['game_key']} / {target['adapter_id']}: {reason}", file=stream)


async def _wait_for_terminal(batch_id: str, *, stream: TextIO, quiet: bool) -> dict:
    previous = None
    while True:
        async with async_session() as db:
            batch = await authoring_batch.get_batch(db, batch_id)
        signature = _batch_signature(batch)
        if not quiet and signature != previous:
            _print_batch(batch, stream)
        if batch["status"] in TERMINAL_BATCH_STATES:
            return batch
        previous = signature
        await asyncio.sleep(1)


async def _command_adapters(args: argparse.Namespace, stream: TextIO) -> int:
    result = await authoring_lanes.list_global_authoring_adapter_statuses(force_refresh=args.refresh)
    if args.json:
        _write_json(result, stream)
        return 0
    for adapter in result["adapters"]:
        availability = "eligible" if adapter["eligible"] else adapter["reason"] or "unavailable"
        version = f" ({adapter['version']})" if adapter["version"] else ""
        print(f"{adapter['id']}: {availability}{version}", file=stream)
    return 0


async def _command_scan(args: argparse.Namespace, stream: TextIO) -> int:
    async with async_session() as db:
        result = await authoring_batch.scan_batch_sources(db, args.root_path)
    if args.json:
        _write_json(result, stream)
        return 0
    print(f"Source: {result['root_path']}", file=stream)
    print(f"Games: {result['game_count']}; rounds: {result['round_count']}", file=stream)
    for game in result["games"]:
        suffix = f"; warnings: {', '.join(game['warnings'])}" if game["warnings"] else ""
        print(f"  {game['game_key']}: {game['round_count']} rounds{suffix}", file=stream)
    return 0


async def _command_import(args: argparse.Namespace, stream: TextIO) -> int:
    request = AuthoringBatchStartRequest(
        root_path=args.root_path,
        parser_adapter_id=args.parser or authoring_batch.PASSTHROUGH_PARSER_ID,
        target_adapter_ids=args.harnesses,
        game_keys=args.games,
        concurrency=args.concurrency,
        through_round=args.through_round,
    )
    async with async_session() as db:
        batch = await authoring_batch.start_batch(db, request)
    print(f"Batch {batch['id']} started with {len(batch['targets'])} targets.", file=stream, flush=True)
    try:
        batch = await _wait_for_terminal(batch["id"], stream=stream, quiet=False)
    except asyncio.CancelledError:
        async with async_session() as db:
            await authoring_batch.cancel_batch(db, batch["id"])
        await authoring_batch.shutdown_batches()
        await authoring_execution.shutdown_authoring_execution()
        async with async_session() as db:
            await authoring_batch.finalize_batch_cancellation(db, batch["id"])
            await authoring_results.materialize_batch_results(db, batch["id"])
        raise
    async with async_session() as db:
        results = await authoring_results.materialize_batch_results(db, batch["id"])
    for result in results:
        print(f"Result: {result}", file=stream)
    return 0 if batch["status"] == "completed" else 1


async def _command_status(args: argparse.Namespace, stream: TextIO) -> int:
    async with async_session() as db:
        batch = await authoring_batch.get_batch(db, args.batch_id)
    if args.json:
        _write_json(batch, stream)
    else:
        print(f"Batch {batch['id']}", file=stream)
        _print_batch(batch, stream)
    return 0


async def _command_cancel(args: argparse.Namespace, stream: TextIO) -> int:
    async with async_session() as db:
        batch = await authoring_batch.cancel_batch(db, args.batch_id)
    if args.json:
        _write_json(batch, stream)
    else:
        print(f"Cancellation requested for batch {batch['id']}.", file=stream)
        _print_batch(batch, stream)
    return 0


async def _run(args: argparse.Namespace, stream: TextIO) -> int:
    settings.sandbox_dir.mkdir(parents=True, exist_ok=True)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    await init_db()
    commands = {
        "adapters": _command_adapters,
        "scan": _command_scan,
        "import": _command_import,
        "status": _command_status,
        "cancel": _command_cancel,
    }
    try:
        return await commands[args.command](args, stream)
    finally:
        if args.command == "import":
            await authoring_batch.shutdown_batches()
            await authoring_execution.shutdown_authoring_execution()


def main(argv: list[str] | None = None) -> int:
    _use_utf8(sys.stdout)
    _use_utf8(sys.stderr)
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run(args, sys.stdout))
    except authoring_batch.AuthoringBatchError as error:
        if getattr(args, "json", False):
            _write_json({"error": error.code}, sys.stderr)
        else:
            print(f"arena-batch: {error.code}", file=sys.stderr)
        return 2
    except ValidationError as error:
        if getattr(args, "json", False):
            _write_json({"error": "invalid_request", "details": error.errors()}, sys.stderr)
        else:
            print(f"arena-batch: invalid request: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("arena-batch: interrupted; cancellation requested", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
