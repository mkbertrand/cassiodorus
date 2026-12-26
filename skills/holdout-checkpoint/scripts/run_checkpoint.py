"""Run scheduled or milestone checkpoints on sealed holdout books outside the repository.

Reuses `cassiodorus run`, `cassiodorus typeset`, and `cassiodorus review` via subprocesses.
Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

LEDGER_COLUMNS = ("id", "status", "public_domain", "pdf_path", "last_sha", "last_run", "last_result", "notes")
TRUTHY_VALUES = {"1", "true", "yes", "y"}
LAST_CHECKPOINT_FILE = "last_checkpoint_sha.txt"
ALLOWLISTED_HOSTS = (
    "archive.org",
    "gallica.bnf.fr",
    "e-rara.ch",
    "digitale-sammlungen.de",
    "biodiversitylibrary.org",
    "wikisource.org",
    "wikimedia.org",
)
MAX_DOWNLOAD_BYTES = 150 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 180
DOWNLOAD_CHUNK_BYTES = 256 * 1024
USER_AGENT = "cassiodorus-holdout-checkpoint/1.0 (public-domain holdout fetch)"
SCAN_URL_PATTERN = re.compile(r"(?:^|;\s*)scan_url=(https?://[^;\s]+)")

CommandRunner = Callable[[list[str], Path], int]
FileDownloader = Callable[[str, Path], str | None]


@dataclass
class CheckpointConfig:
    repo_dir: Path
    holdout_dir: Path
    books: int = 2
    min_commits: int = 1
    force: bool = False
    use_llm: bool = False
    pages: int = 20
    random_pages: int = 4
    max_dollars: float = 1.0
    workers: int = 4
    dry_run: bool = False
    handoff_dir: Path | None = None
    retire_on_handoff: bool = True
    launch_claude: bool = False


@dataclass
class CheckpointSummary:
    status: str  # "ran", "dry-run", "skipped", or "error"
    reason: str = ""
    head_sha: str = ""
    selected_ids: list[str] = field(default_factory=list)
    results: dict[str, str] = field(default_factory=dict)
    output_dir: Path | None = None


def run_checkpoint(
    config: CheckpointConfig,
    *,
    runner: CommandRunner | None = None,
    downloader: FileDownloader | None = None,
    head_sha_override: str | None = None,
    commit_count_fn: Callable[[Path, str, str], int] | None = None,
    today: str | None = None,
) -> CheckpointSummary:
    """Select eligible active holdout books, download on demand, run cassiodorus + review, and update the ledger."""
    ledger_path = config.holdout_dir / "ledger.csv"
    if not ledger_path.is_file():
        return CheckpointSummary("error", f"ledger not found: {ledger_path}")

    if config.holdout_dir.resolve().is_relative_to(config.repo_dir.resolve()):
        return CheckpointSummary("error", f"holdout_dir must live outside repo_dir: {config.holdout_dir}")

    if config.handoff_dir is not None:
        resolved_handoff = config.handoff_dir.resolve()
        if resolved_handoff.is_relative_to(config.repo_dir.resolve()):
            return CheckpointSummary("error", f"handoff_dir must live outside repo_dir: {config.handoff_dir}")
        if resolved_handoff.is_relative_to(config.holdout_dir.resolve()):
            return CheckpointSummary("error", f"handoff_dir must live outside holdout_dir: {config.handoff_dir}")

    if config.use_llm and not config.dry_run and not os.environ.get("GEMINI_API_KEY"):
        return CheckpointSummary("error", "GEMINI_API_KEY is not set in environment for --llm review")

    head_sha = head_sha_override or _git_head_sha(config.repo_dir)
    short_sha = head_sha[:10]
    last_sha = _read_last_checkpoint_sha(config.holdout_dir)

    if not config.force and last_sha:
        if last_sha == head_sha:
            return CheckpointSummary("skipped", f"HEAD unchanged at {short_sha}", head_sha=head_sha)
        count_commits = commit_count_fn or _git_commit_count
        new_commits = count_commits(config.repo_dir, last_sha, head_sha)
        if new_commits < config.min_commits:
            return CheckpointSummary(
                "skipped",
                f"only {new_commits} commit(s) since {last_sha[:10]} (need {config.min_commits})",
                head_sha=head_sha,
            )

    rows = _read_ledger(ledger_path)
    selected = select_books(rows, config.holdout_dir, config.books, config.use_llm)
    if not selected:
        return CheckpointSummary("skipped", "no eligible active holdout books found", head_sha=head_sha)

    run_date = today or dt.date.today().isoformat()
    output_dir = config.holdout_dir / "checkpoints" / f"{run_date}-{short_sha}"
    execute = runner or _run_subprocess
    fetch = downloader or download_scan
    results: dict[str, str] = {}

    for row in selected:
        book_id = row["id"]
        pdf_path = _resolve_pdf_path(row["pdf_path"], config.holdout_dir)
        scan_url = extract_scan_url(row.get("notes", ""))
        work_dir = output_dir / "work" / book_id
        review_dir = output_dir / "review" / book_id
        commands = build_book_commands(pdf_path, work_dir, review_dir, config)

        if config.dry_run:
            results[book_id] = "dry-run"
            if not pdf_path.is_file() and scan_url:
                print(f"DRY-RUN: download {scan_url} -> {pdf_path}")
            for cmd in commands:
                print("DRY-RUN:", " ".join(cmd))
            continue

        if not pdf_path.is_file():
            error = fetch(scan_url, pdf_path) if scan_url else "missing_scan_url"
            if error:
                outcome = f"failed:download({error})"
                results[book_id] = outcome
                row["last_sha"] = short_sha
                row["last_run"] = run_date
                row["last_result"] = outcome
                continue

        outcome = _run_book_commands(commands, config.repo_dir, review_dir, config.use_llm, execute)
        results[book_id] = outcome
        row["last_sha"] = short_sha
        row["last_run"] = run_date
        row["last_result"] = outcome

        if config.handoff_dir is not None and outcome.startswith("ok:"):
            handoff_book_dir = stage_handoff(
                book_id=book_id,
                run_date=run_date,
                short_sha=short_sha,
                pdf_path=pdf_path,
                work_dir=work_dir,
                review_dir=review_dir,
                handoff_dir=config.handoff_dir,
                scan_url=scan_url,
            )
            if config.retire_on_handoff:
                row["status"] = "retired"
            if config.launch_claude:
                _launch_claude_triage(config.repo_dir, handoff_book_dir, execute)

    if config.dry_run:
        return CheckpointSummary(
            "dry-run",
            f"would run {len(selected)} book(s) at {short_sha}",
            head_sha=head_sha,
            selected_ids=[row["id"] for row in selected],
            results=results,
            output_dir=output_dir,
        )

    _write_ledger(ledger_path, rows)
    _write_last_checkpoint_sha(config.holdout_dir, head_sha)
    _write_summary(output_dir, run_date, short_sha, config.use_llm, selected, results)
    return CheckpointSummary(
        "ran",
        f"completed {len(selected)} book(s) at {short_sha}",
        head_sha=head_sha,
        selected_ids=[row["id"] for row in selected],
        results=results,
        output_dir=output_dir,
    )


def select_books(
    rows: list[dict[str, str]],
    holdout_dir: Path,
    limit: int,
    use_llm: bool,
) -> list[dict[str, str]]:
    """Return up to `limit` least-recently-tested active rows with a local PDF or allowlisted `scan_url`."""
    eligible: list[dict[str, str]] = []
    for row in rows:
        if row.get("status", "").strip().lower() != "active":
            continue
        if use_llm and row.get("public_domain", "").strip().lower() not in TRUTHY_VALUES:
            continue
        pdf_path = _resolve_pdf_path(row.get("pdf_path", ""), holdout_dir)
        scan_url = extract_scan_url(row.get("notes", ""))
        has_fetchable_url = bool(scan_url and _is_allowlisted_host(scan_url))
        if not pdf_path.is_file() and not has_fetchable_url:
            continue
        eligible.append(row)

    eligible.sort(key=lambda row: (row.get("last_run", "").strip(), row.get("id", "").strip()))
    return eligible[:max(0, limit)]


def extract_scan_url(notes: str) -> str:
    """Extract `scan_url=<url>` from a ledger row's notes field, or return an empty string."""
    match = SCAN_URL_PATTERN.search(notes)
    return match.group(1) if match else ""


def download_scan(scan_url: str, dest_path: Path, max_bytes: int = MAX_DOWNLOAD_BYTES) -> str | None:
    """Download an allowlisted public-domain scan atomically; returns None on success or an error string."""
    if not _is_allowlisted_host(scan_url):
        return f"host_not_allowlisted:{(urlparse(scan_url).hostname or '').lower()}"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    request = urllib.request.Request(scan_url, headers={"User-Agent": USER_AGENT})
    downloaded = 0
    first_chunk = b""

    try:
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            content_length = response.headers.get("Content-Length")
            if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                return f"oversized:{content_length}"
            with temp_path.open("wb") as handle:
                while True:
                    chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    if not first_chunk:
                        first_chunk = chunk[:8]
                    downloaded += len(chunk)
                    if downloaded > max_bytes:
                        temp_path.unlink(missing_ok=True)
                        return f"oversized:>{max_bytes}"
                    handle.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        temp_path.unlink(missing_ok=True)
        return f"http_error:{type(exc).__name__}"

    if downloaded == 0:
        temp_path.unlink(missing_ok=True)
        return "empty_download"
    if dest_path.suffix.lower() == ".pdf" and not first_chunk.startswith(b"%PDF"):
        temp_path.unlink(missing_ok=True)
        return "not_a_pdf"

    temp_path.replace(dest_path)
    return None


def build_book_commands(
    pdf_path: Path,
    work_dir: Path,
    review_dir: Path,
    config: CheckpointConfig,
) -> list[list[str]]:
    """Construct the `run`, `typeset`, and `review` CLI commands for one holdout book."""
    run_cmd = [
        "uv", "run", "cassiodorus", "run", str(pdf_path),
        "--work", str(work_dir),
        "--workers", str(config.workers),
    ]
    typeset_cmd = [
        "uv", "run", "cassiodorus", "typeset", str(work_dir),
        "--workers", str(config.workers),
    ]
    review_cmd = [
        "uv", "run", "cassiodorus", "review", str(work_dir),
        "--out", str(review_dir),
        "--pages", str(config.pages),
        "--random-pages", str(config.random_pages),
        "--workers", str(config.workers),
    ]
    if config.use_llm:
        review_cmd.extend(["--public-domain", "--max-dollars", str(config.max_dollars)])
    else:
        review_cmd.append("--rank-only")
    return [run_cmd, typeset_cmd, review_cmd]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run sealed holdout checkpoints outside the cassiodorus repo.")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Path to cassiodorus repository")
    parser.add_argument("--holdout-dir", type=Path, default=Path.home() / "cassiodorus-holdout",
                        help="Sealed directory holding ledger.csv, books/, and checkpoints/")
    parser.add_argument("--books", type=int, default=2, help="Max active books to run per checkpoint")
    parser.add_argument("--min-commits", type=int, default=1,
                        help="Minimum new commits on HEAD since last checkpoint before running")
    parser.add_argument("--force", action="store_true", help="Run even if HEAD has not moved enough")
    parser.add_argument("--llm", action="store_true",
                        help="Enable Gemini vision review (requires GEMINI_API_KEY; PD rows only)")
    parser.add_argument("--pages", type=int, default=20, help="Pages to review per book")
    parser.add_argument("--random-pages", type=int, default=4, help="Random pages included in review")
    parser.add_argument("--max-dollars", type=float, default=1.0, help="Gemini budget cap per book")
    parser.add_argument("--workers", type=int, default=4, help="Worker count passed to cassiodorus")
    parser.add_argument("--dry-run", action="store_true", help="Print selected books and commands without running")
    parser.add_argument("--handoff-dir", type=Path, default=None,
                        help="Separate sibling inbox directory (e.g. ~/cassiodorus-inbox) for retired book handoffs")
    parser.add_argument("--keep-active", action="store_true",
                        help="Do not retire a book in ledger.csv after copying it to --handoff-dir")
    parser.add_argument("--launch-claude", action="store_true",
                        help="Start a fresh `claude --bg` triage session scoped to each --handoff-dir book folder")
    args = parser.parse_args(argv)

    config = CheckpointConfig(
        repo_dir=args.repo,
        holdout_dir=args.holdout_dir,
        books=args.books,
        min_commits=args.min_commits,
        force=args.force,
        use_llm=args.llm,
        pages=args.pages,
        random_pages=args.random_pages,
        max_dollars=args.max_dollars,
        workers=args.workers,
        dry_run=args.dry_run,
        handoff_dir=args.handoff_dir,
        retire_on_handoff=not args.keep_active,
        launch_claude=args.launch_claude,
    )
    summary = run_checkpoint(config)
    print(f"{summary.status.upper()}: {summary.reason}")
    for book_id, result in summary.results.items():
        print(f"  {book_id}: {result}")
    if summary.output_dir and summary.status == "ran":
        print(f"  summary: {summary.output_dir / 'summary.md'}")
    return 1 if summary.status == "error" else 0


def stage_handoff(
    *,
    book_id: str,
    run_date: str,
    short_sha: str,
    pdf_path: Path,
    work_dir: Path,
    review_dir: Path,
    handoff_dir: Path,
    scan_url: str = "",
) -> Path:
    """Copy a single finished book's artifacts into the separate inbox folder without referencing holdout_dir."""
    dest = handoff_dir / f"{run_date}-{book_id}"
    dest.mkdir(parents=True, exist_ok=True)
    if pdf_path.is_file():
        shutil.copy2(pdf_path, dest / "source.pdf")
    finished_pdf = work_dir / "out" / "latex" / "book.pdf"
    if finished_pdf.is_file():
        shutil.copy2(finished_pdf, dest / "book.pdf")
    report_dir = work_dir / "out" / "report"
    if report_dir.is_dir():
        shutil.copytree(report_dir, dest / "report", dirs_exist_ok=True)
    if review_dir.is_dir():
        for name in ("pages.json", "findings.json", "pictures", "issues"):
            source = review_dir / name
            target = dest / "review" / name
            if source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            elif source.is_dir():
                shutil.copytree(source, target, dirs_exist_ok=True)

    lines = [
        f"# Holdout Handoff — {book_id} ({run_date}, commit `{short_sha}`)",
        "",
        "This book has been retired from the blind holdout pool for debugging.",
        f"- Original scan URL: {scan_url}" if scan_url else "- Original scan URL: (see source.pdf)",
        "- `source.pdf` — original scanned book",
        "- `book.pdf` — Cassiodorus LuaLaTeX output",
        "- `report/` — `report.json` and `finished-pages.json`",
        "- `review/` — `pages.json`, `findings.json` (if reviewed), `pictures/`, and draft `issues/`",
        "",
        "Verify suspected faults visually before changing code; propose generalized fixes rather than book-specific hacks.",
    ]
    handoff_note = "\n".join(lines) + "\n"
    (dest / "HANDOFF.md").write_text(handoff_note, encoding="utf-8")
    (handoff_dir / "latest.md").write_text(f"Latest handoff: `{dest}`\n\n" + handoff_note, encoding="utf-8")
    return dest


def _launch_claude_triage(repo_dir: Path, handoff_book_dir: Path, execute: CommandRunner) -> int:
    prompt = (
        f"Triage the retired holdout handoff in {handoff_book_dir} "
        "(read HANDOFF.md, review/issues/, review/pictures/, and report/). "
        "Confirm real bugs vs. false positives and propose generalized fixes. "
        "Do not push to master or commit without approval."
    )
    return execute(["claude", "--bg", "--add-dir", str(handoff_book_dir), prompt], repo_dir)


def _run_book_commands(
    commands: list[list[str]],
    repo_dir: Path,
    review_dir: Path,
    use_llm: bool,
    execute: CommandRunner,
) -> str:
    step_names = ("run", "typeset", "review")
    soft_ok = {"run": {0, 3}, "typeset": {0, 3}, "review": {0}}  # exit 3 = ink_check warning, output complete
    warnings: list[str] = []
    for step_name, cmd in zip(step_names, commands):
        exit_code = execute(cmd, repo_dir)
        if exit_code not in soft_ok[step_name]:
            return f"failed:{step_name}(exit={exit_code})"
        if exit_code == 3:
            warnings.append(f"{step_name}:ink_missing")
    summary = _summarize_review_output(review_dir, use_llm)
    return f"{summary}[{','.join(warnings)}]" if warnings else summary


def _summarize_review_output(review_dir: Path, use_llm: bool) -> str:
    if use_llm:
        findings_path = review_dir / "findings.json"
        if findings_path.is_file():
            try:
                findings = json.loads(findings_path.read_text(encoding="utf-8"))
                return f"ok:findings={len(findings)}"
            except (OSError, json.JSONDecodeError):
                return "ok:findings=unreadable"
        return "ok:reviewed"
    pages_path = review_dir / "pages.json"
    if pages_path.is_file():
        try:
            ranked = json.loads(pages_path.read_text(encoding="utf-8"))
            return f"ok:anomalous_pages={len(ranked)}"
        except (OSError, json.JSONDecodeError):
            return "ok:ranked"
    return "ok:ranked"


def _write_summary(
    output_dir: Path,
    run_date: str,
    short_sha: str,
    use_llm: bool,
    selected: list[dict[str, str]],
    results: dict[str, str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    mode = "Gemini visual review (PD only)" if use_llm else "rank-only (no LLM)"
    lines = [
        f"# Holdout Checkpoint — {run_date} ({short_sha})",
        "",
        f"- **Mode:** {mode}",
        f"- **Books run:** {len(selected)}",
        "",
        "| Book ID | Result | Review folder |",
        "|---|---|---|",
    ]
    for row in selected:
        book_id = row["id"]
        lines.append(f"| `{book_id}` | {results.get(book_id, '')} | `review/{book_id}/` |")
    lines.append("")
    lines.append("Keep this report sealed outside the `cassiodorus` repository.")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _is_allowlisted_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == allowed or host.endswith("." + allowed) for allowed in ALLOWLISTED_HOSTS)


def _resolve_pdf_path(raw_path: str, holdout_dir: Path) -> Path:
    path = Path(raw_path.strip()).expanduser()
    return path if path.is_absolute() else holdout_dir / path


def _read_ledger(ledger_path: Path) -> list[dict[str, str]]:
    with ledger_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != LEDGER_COLUMNS:
            raise ValueError(f"ledger header mismatch: expected {list(LEDGER_COLUMNS)}, got {reader.fieldnames}")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def _write_ledger(ledger_path: Path, rows: list[dict[str, str]]) -> None:
    temp_path = ledger_path.with_suffix(".csv.tmp")
    with temp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in LEDGER_COLUMNS})
    temp_path.replace(ledger_path)


def _read_last_checkpoint_sha(holdout_dir: Path) -> str:
    marker = holdout_dir / LAST_CHECKPOINT_FILE
    if not marker.is_file():
        return ""
    return marker.read_text(encoding="utf-8").strip()


def _write_last_checkpoint_sha(holdout_dir: Path, sha: str) -> None:
    holdout_dir.mkdir(parents=True, exist_ok=True)
    (holdout_dir / LAST_CHECKPOINT_FILE).write_text(sha + "\n", encoding="utf-8")


def _git_head_sha(repo_dir: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


def _git_commit_count(repo_dir: Path, old_sha: str, new_sha: str) -> int:
    output = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-list", "--count", f"{old_sha}..{new_sha}"],
        text=True,
    ).strip()
    return int(output)


def _run_subprocess(cmd: list[str], cwd: Path) -> int:
    return subprocess.run(cmd, cwd=cwd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
