---
name: holdout-checkpoint
description: Use when running sealed holdout checkpoints on cassiodorus.
---

# Holdout Checkpoint Runner

Automatically run, typeset, and review sealed holdout books on `cassiodorus` — reusing `cassiodorus run`, `cassiodorus typeset`, and `cassiodorus review` while keeping all books and outputs **outside** the repository.

## Layout (always outside the repo)

Default sealed folder: `~/cassiodorus-holdout/`
- `ledger.csv` — initialized from `templates/ledger-header.csv`
- `books/` — your downloaded public-domain PDFs/DjVus
- `checkpoints/<YYYY-MM-DD>-<sha>/` — generated `summary.md` plus per-book `work/` and `review/` directories

Never commit holdout ledgers, PDFs, or checkpoint reports into `cassiodorus`, and never pass `--publish` automatically (keep specific holdout failures sealed from coding agents until you decide to retire the book and share them).

## Ledger statuses

- `active` — eligible for automatic checkpoint rotation (uses local `pdf_path` if present, otherwise downloads `scan_url` on demand from an allowlisted public-domain host)
- `retired` — skipped forever (use once a book's failures are shared with a coding agent or moved to `dev`)
- `paused` — temporarily skipped

## Usage

Always preview first with `--dry-run`:

```bash
python3 skills/holdout-checkpoint/scripts/run_checkpoint.py \
  --repo /home/miles/Documents/cassiodorus \
  --holdout-dir ~/cassiodorus-holdout \
  --books 2 \
  --min-commits 10 \
  --dry-run
```

Run a free deterministic ranking checkpoint (`--rank-only`, no Gemini call):

```bash
nice -n 19 ionice -c3 python3 skills/holdout-checkpoint/scripts/run_checkpoint.py \
  --repo /home/miles/Documents/cassiodorus \
  --holdout-dir ~/cassiodorus-holdout \
  --books 2 \
  --min-commits 10
```

Run a Gemini vision review checkpoint (requires `GEMINI_API_KEY`; skips any row not marked `public_domain=true`; API calls happen inside `cassiodorus review`, specifically `offline/page_review/visual_reviewer.py`, not inside `run_checkpoint.py`):

```bash
nice -n 19 ionice -c3 python3 skills/holdout-checkpoint/scripts/run_checkpoint.py \
  --repo /home/miles/Documents/cassiodorus \
  --holdout-dir ~/cassiodorus-holdout \
  --books 2 \
  --llm \
  --pages 20 \
  --max-dollars 1.0
```

## Scheduling pattern

- **Nightly / regular check:** `--min-commits 10 --books 2` (free `--rank-only`, exits immediately if `HEAD` has fewer than 10 new commits since the last checkpoint).
- **Default (no `--llm`):** runs `cassiodorus run` → `typeset` → `review --rank-only`. If a selected `active` row's PDF is not on disk yet, `run_checkpoint.py` downloads its `scan_url` on demand from an allowlisted public-domain host (capped at `150 MB`, verified `%PDF`, written atomically).
- **Weekly / milestone review:** `--books 2 --llm --pages 20 --max-dollars 1.0` (only on rows with `public_domain=true`; fails fast if `GEMINI_API_KEY` is unset).

## Hard rules

- Never run on in-copyright books with `--llm`.
- Never write checkpoint outputs inside `cassiodorus/`.
- Never auto-publish issues or forward holdout failure pages directly to coding agents.
- Treat exit code `3` from `cassiodorus run` and `cassiodorus typeset` as a soft `ink_check` warning (missing ink on one or more pages after all stages finished), not a fatal crash — record the warning and continue to `review`.
