"""Append validated holdout candidates directly to holdout-checkpoint's ledger.csv.

Metadata only: never downloads scans. Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

LEDGER_COLUMNS = ("id", "status", "public_domain", "pdf_path", "last_sha", "last_run", "last_result", "notes")
ALLOWLISTED_HOSTS = (
    "archive.org",
    "gallica.bnf.fr",
    "e-rara.ch",
    "digitale-sammlungen.de",
    "biodiversitylibrary.org",
    "wikisource.org",
    "wikimedia.org",
)
MAX_AUTO_ACTIVE_BYTES = 150 * 1024 * 1024
MAX_PUBLIC_DOMAIN_YEAR = 1930


def append_candidates_to_ledger(candidates_path: Path, ledger_path: Path, dry_run: bool = False) -> tuple[int, int, int]:
    """Append candidate rows to `ledger_path`, returning (active_added, paused_added, skipped_existing)."""
    existing_rows = _read_ledger(ledger_path) if ledger_path.is_file() else []
    existing_ids = {row["id"] for row in existing_rows}
    new_rows: list[dict[str, str]] = []
    active_added = paused_added = skipped = 0

    with candidates_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            book_id = _make_book_id(row)
            if book_id in existing_ids:
                skipped += 1
                continue
            status, public_domain, reason = _classify_candidate(row)
            scan_url = (row.get("scan_url") or "").strip()
            note_parts = [part for part in (
                f"scan_url={scan_url}" if scan_url else "",
                f"url={(row.get('url') or '').strip()}",
                f"guardrail={reason}" if reason else "",
                (row.get("notes") or "").strip(),
            ) if part]
            new_rows.append({
                "id": book_id,
                "status": status,
                "public_domain": public_domain,
                "pdf_path": f"books/{book_id}.pdf",
                "last_sha": "",
                "last_run": "",
                "last_result": "",
                "notes": "; ".join(note_parts),
            })
            existing_ids.add(book_id)
            if status == "active":
                active_added += 1
            else:
                paused_added += 1

    if not dry_run and new_rows:
        _write_ledger(ledger_path, existing_rows + new_rows)
    return active_added, paused_added, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Append validated holdout candidates directly to ledger.csv.")
    parser.add_argument("candidates", type=Path, help="Path to validated candidates-YYYY-MM-DD.csv")
    parser.add_argument("--ledger", type=Path, default=Path.home() / "cassiodorus-holdout" / "ledger.csv",
                        help="Destination ledger.csv outside the repository")
    parser.add_argument("--dry-run", action="store_true", help="Report counts without modifying ledger.csv")
    args = parser.parse_args(argv)

    if not args.candidates.is_file():
        print(f"ERROR: candidate file not found: {args.candidates}", file=sys.stderr)
        return 2

    active_added, paused_added, skipped = append_candidates_to_ledger(
        args.candidates, args.ledger, dry_run=args.dry_run
    )
    prefix = "DRY-RUN" if args.dry_run else "UPDATED"
    print(f"{prefix}: active={active_added}, paused={paused_added}, skipped_existing={skipped} -> {args.ledger}")
    return 0


def _classify_candidate(row: dict[str, str]) -> tuple[str, str, str]:
    year_text = (row.get("year") or "").strip()
    if not year_text.isdigit() or int(year_text) > MAX_PUBLIC_DOMAIN_YEAR:
        return "paused", "false", f"year>{MAX_PUBLIC_DOMAIN_YEAR}_or_invalid"

    scan_url = (row.get("scan_url") or "").strip()
    if not scan_url:
        return "paused", "true", "missing_direct_scan_url"

    host = (urlparse(scan_url).hostname or "").lower()
    if not any(host == allowed or host.endswith("." + allowed) for allowed in ALLOWLISTED_HOSTS):
        return "paused", "true", f"host_not_allowlisted:{host}"

    bytes_text = (row.get("bytes") or "").strip()
    if bytes_text.isdigit() and int(bytes_text) > MAX_AUTO_ACTIVE_BYTES:
        return "paused", "true", f"oversized:{int(bytes_text)}"

    return "active", "true", ""


def _make_book_id(row: dict[str, str]) -> str:
    language = (row.get("language") or "unk").strip().lower()
    year = (row.get("year") or "0000").strip()
    title = re.sub(r"[^a-z0-9]+", "-", (row.get("title") or "book").casefold()).strip("-")
    return f"{language}-{year}-{title[:36].strip('-')}"


def _read_ledger(ledger_path: Path) -> list[dict[str, str]]:
    with ledger_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != LEDGER_COLUMNS:
            raise ValueError(f"ledger header mismatch: expected {list(LEDGER_COLUMNS)}, got {reader.fieldnames}")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def _write_ledger(ledger_path: Path, rows: list[dict[str, str]]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = ledger_path.with_suffix(".csv.tmp")
    with temp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in LEDGER_COLUMNS})
    temp_path.replace(ledger_path)


if __name__ == "__main__":
    raise SystemExit(main())
