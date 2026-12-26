"""Tests for skills/holdout-checkpoint/scripts/run_checkpoint.py."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "skills" / "holdout-checkpoint" / "scripts" / "run_checkpoint.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_checkpoint", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


runner_mod = _load_runner()


def _write_ledger(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=runner_mod.LEDGER_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in runner_mod.LEDGER_COLUMNS})


class HoldoutCheckpointTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.holdout = self.root / "holdout"
        (self.holdout / "books").mkdir(parents=True)
        for name in ("alpha.pdf", "beta.pdf", "private.pdf", "retired.pdf"):
            (self.holdout / "books" / name).write_bytes(b"%PDF-1.4")
        _write_ledger(
            self.holdout / "ledger.csv",
            [
                {"id": "alpha", "status": "active", "public_domain": "true", "pdf_path": "books/alpha.pdf",
                 "last_run": "2026-12-20"},
                {"id": "beta", "status": "active", "public_domain": "true", "pdf_path": "books/beta.pdf",
                 "last_run": ""},
                {"id": "private", "status": "active", "public_domain": "false", "pdf_path": "books/private.pdf",
                 "last_run": ""},
                {"id": "retired", "status": "retired", "public_domain": "true", "pdf_path": "books/retired.pdf",
                 "last_run": ""},
            ],
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_selects_least_recently_run_and_skips_non_pd_with_llm(self) -> None:
        rows = runner_mod._read_ledger(self.holdout / "ledger.csv")
        picked = runner_mod.select_books(rows, self.holdout, limit=2, use_llm=True)
        self.assertEqual([row["id"] for row in picked], ["beta", "alpha"])

    def test_refuses_holdout_dir_inside_repo(self) -> None:
        inside = self.repo / "holdout"
        inside.mkdir()
        _write_ledger(inside / "ledger.csv", [])
        config = runner_mod.CheckpointConfig(repo_dir=self.repo, holdout_dir=inside)
        summary = runner_mod.run_checkpoint(config, head_sha_override="abcdef123456")
        self.assertEqual(summary.status, "error")

    def test_skips_when_head_unchanged_or_too_few_commits(self) -> None:
        (self.holdout / runner_mod.LAST_CHECKPOINT_FILE).write_text("aaa111111111\n", encoding="utf-8")
        config = runner_mod.CheckpointConfig(repo_dir=self.repo, holdout_dir=self.holdout, min_commits=5)
        same = runner_mod.run_checkpoint(config, head_sha_override="aaa111111111")
        self.assertEqual(same.status, "skipped")
        few = runner_mod.run_checkpoint(
            config,
            head_sha_override="bbb222222222",
            commit_count_fn=lambda _r, _a, _b: 2,
        )
        self.assertEqual(few.status, "skipped")
        self.assertIn("only 2 commit(s)", few.reason)

    def test_dry_run_does_not_update_ledger_or_call_runner(self) -> None:
        calls: list[list[str]] = []
        config = runner_mod.CheckpointConfig(repo_dir=self.repo, holdout_dir=self.holdout, books=1, dry_run=True)
        summary = runner_mod.run_checkpoint(
            config,
            runner=lambda cmd, _cwd: calls.append(cmd) or 0,
            head_sha_override="1234567890abcdef",
            today="2026-12-24",
        )
        self.assertEqual(summary.status, "dry-run")
        self.assertEqual(calls, [])
        self.assertFalse((self.holdout / runner_mod.LAST_CHECKPOINT_FILE).exists())

    def test_full_run_updates_ledger_and_writes_summary(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd: list[str], _cwd: Path) -> int:
            calls.append(cmd)
            if "review" in cmd:
                out_dir = Path(cmd[cmd.index("--out") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "pages.json").write_text(json.dumps([{"page": 3}]), encoding="utf-8")
            return 0

        config = runner_mod.CheckpointConfig(repo_dir=self.repo, holdout_dir=self.holdout, books=1, use_llm=False)
        summary = runner_mod.run_checkpoint(
            config,
            runner=fake_runner,
            head_sha_override="deadbeef12345678",
            today="2026-12-24",
        )
        self.assertEqual(summary.status, "ran")
        self.assertEqual(summary.selected_ids, ["beta"])
        self.assertEqual(summary.results["beta"], "ok:anomalous_pages=1")
        self.assertEqual(len(calls), 3)
        self.assertIn("--rank-only", calls[2])
        self.assertTrue((summary.output_dir / "summary.md").is_file())
        rows = {row["id"]: row for row in runner_mod._read_ledger(self.holdout / "ledger.csv")}
        self.assertEqual(rows["beta"]["last_sha"], "deadbeef12")
        self.assertEqual(rows["beta"]["last_run"], "2026-12-24")
        self.assertEqual(rows["beta"]["last_result"], "ok:anomalous_pages=1")

    def test_selects_and_downloads_missing_pdf_from_allowlisted_url(self) -> None:
        _write_ledger(
            self.holdout / "ledger.csv",
            [
                {
                    "id": "fetchable",
                    "status": "active",
                    "public_domain": "true",
                    "pdf_path": "books/fetchable.pdf",
                    "notes": "scan_url=https://archive.org/download/example/example.pdf; US PD",
                },
                {
                    "id": "blocked-host",
                    "status": "active",
                    "public_domain": "true",
                    "pdf_path": "books/blocked.pdf",
                    "notes": "scan_url=https://example.invalid/book.pdf; not allowlisted",
                },
            ],
        )
        downloads: list[tuple[str, Path]] = []
        commands: list[list[str]] = []

        def fake_download(url: str, dest: Path) -> str | None:
            downloads.append((url, dest))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"%PDF-1.4")
            return None

        config = runner_mod.CheckpointConfig(repo_dir=self.repo, holdout_dir=self.holdout, books=2)
        summary = runner_mod.run_checkpoint(
            config,
            runner=lambda cmd, _cwd: commands.append(cmd) or 0,
            downloader=fake_download,
            head_sha_override="cafebabe12345678",
            today="2026-12-24",
        )
        self.assertEqual(summary.status, "ran")
        self.assertEqual(summary.selected_ids, ["fetchable"])
        self.assertEqual(len(downloads), 1)
        self.assertEqual(downloads[0][0], "https://archive.org/download/example/example.pdf")
        self.assertEqual(len(commands), 3)

    def test_download_failure_skips_book_commands(self) -> None:
        _write_ledger(
            self.holdout / "ledger.csv",
            [
                {
                    "id": "broken",
                    "status": "active",
                    "public_domain": "true",
                    "pdf_path": "books/broken.pdf",
                    "notes": "scan_url=https://archive.org/download/broken/broken.pdf",
                },
            ],
        )
        commands: list[list[str]] = []
        config = runner_mod.CheckpointConfig(repo_dir=self.repo, holdout_dir=self.holdout, books=1)
        summary = runner_mod.run_checkpoint(
            config,
            runner=lambda cmd, _cwd: commands.append(cmd) or 0,
            downloader=lambda _u, _d: "oversized:999999999",
            head_sha_override="cafebabe12345678",
            today="2026-12-24",
        )
        self.assertEqual(summary.results["broken"], "failed:download(oversized:999999999)")
        self.assertEqual(commands, [])

    def test_llm_fails_fast_without_gemini_api_key(self) -> None:
        config = runner_mod.CheckpointConfig(repo_dir=self.repo, holdout_dir=self.holdout, books=1, use_llm=True)
        with mock.patch.dict(os.environ, {}, clear=True):
            summary = runner_mod.run_checkpoint(config, head_sha_override="1234567890abcdef")
        self.assertEqual(summary.status, "error")
        self.assertIn("GEMINI_API_KEY", summary.reason)

    def test_refuses_handoff_dir_inside_holdout_dir(self) -> None:
        nested = self.holdout / "inbox"
        nested.mkdir()
        config = runner_mod.CheckpointConfig(repo_dir=self.repo, holdout_dir=self.holdout, handoff_dir=nested)
        summary = runner_mod.run_checkpoint(config, head_sha_override="abcdef123456")
        self.assertEqual(summary.status, "error")
        self.assertIn("holdout_dir", summary.reason)

    def test_handoff_copies_artifacts_retires_book_and_launches_claude(self) -> None:
        inbox = self.root / "inbox"
        calls: list[list[str]] = []

        def fake_runner(cmd: list[str], _cwd: Path) -> int:
            calls.append(cmd)
            if len(cmd) > 3 and cmd[3] == "run":
                work_dir = Path(cmd[cmd.index("--work") + 1])
                (work_dir / "out" / "report").mkdir(parents=True, exist_ok=True)
                (work_dir / "out" / "report" / "report.json").write_text("{}", encoding="utf-8")
                return 3  # soft ink_check warning must not abort
            if len(cmd) > 3 and cmd[3] == "typeset":
                work_dir = Path(cmd[cmd.index("typeset") + 1])
                (work_dir / "out" / "latex").mkdir(parents=True, exist_ok=True)
                (work_dir / "out" / "latex" / "book.pdf").write_bytes(b"%PDF-1.4")
                return 0
            if len(cmd) > 3 and cmd[3] == "review":
                out_dir = Path(cmd[cmd.index("--out") + 1])
                (out_dir / "issues").mkdir(parents=True, exist_ok=True)
                (out_dir / "pages.json").write_text(json.dumps([{"page": 1}]), encoding="utf-8")
                (out_dir / "issues" / "text_missing.md").write_text("# missing", encoding="utf-8")
                return 0
            return 0

        config = runner_mod.CheckpointConfig(
            repo_dir=self.repo,
            holdout_dir=self.holdout,
            books=1,
            handoff_dir=inbox,
            retire_on_handoff=True,
            launch_claude=True,
        )
        summary = runner_mod.run_checkpoint(
            config,
            runner=fake_runner,
            head_sha_override="fedcba9876543210",
            today="2026-12-25",
        )
        self.assertEqual(summary.status, "ran")
        self.assertEqual(summary.results["beta"], "ok:anomalous_pages=1[run:ink_missing]")
        dest = inbox / "2026-12-25-beta"
        self.assertTrue((dest / "source.pdf").is_file())
        self.assertTrue((dest / "book.pdf").is_file())
        self.assertTrue((dest / "report" / "report.json").is_file())
        self.assertTrue((dest / "review" / "issues" / "text_missing.md").is_file())
        handoff_text = (dest / "HANDOFF.md").read_text(encoding="utf-8")
        self.assertNotIn(str(self.holdout), handoff_text)
        self.assertTrue((inbox / "latest.md").is_file())
        rows = {row["id"]: row for row in runner_mod._read_ledger(self.holdout / "ledger.csv")}
        self.assertEqual(rows["beta"]["status"], "retired")
        self.assertEqual(calls[-1][:3], ["claude", "--bg", "--add-dir"])
        self.assertEqual(calls[-1][3], str(dest))


if __name__ == "__main__":
    unittest.main()
