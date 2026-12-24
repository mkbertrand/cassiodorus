---
name: holdout-research
description: Use when finding sealed holdout books for cassiodorus.
---

# Holdout Book Research

Find **15–20 diverse, US public-domain (`year <= 1930`) books** to test `cassiodorus` against overfitting and to identify further room for pipeline improvement.

## Output location (always outside the repo)

Write outputs to a sealed folder **outside** the `cassiodorus` repository (default: `~/cassiodorus-holdout/`):
- `candidates-YYYY-MM-DD.csv` — exact 17-column schema from `templates/candidates-header.csv`
- `notes-YYYY-MM-DD.md` — short human-review table copied from `templates/notes-template.md`
- `ledger.csv` — append newly validated rows directly (still metadata only; never download PDFs during research)

Never modify `corpus/*.csv`, never commit holdout candidate lists, ledgers, or scans into `cassiodorus`, and never send the chosen holdout books to a coding agent.

## Workflow

1. **Read current coverage (read-only):** Scan `corpus/milestone1.csv`, `corpus/variety.csv`, `corpus/samples-latin.csv`, and `corpus/excluded.csv` only to avoid duplicates and spot underrepresented sources, languages, and formats.
2. **Pick blind spots:** Read `references/blind-spots.md` and aim for breadth across **at least 4–5 distinct failure modes** and **multiple scan pipelines** (not just more clean Wikisource/DTA novels). If the maintainer gave a one-off focus note, prioritize that.
3. **Search politely (metadata only):**
   - Query catalogs/APIs/search results only — **never** bulk-download PDFs or DjVus during research.
   - Respect site rate limits and back-off (Wikisource returns HTTP 429 often). Use a generic User-Agent with no personal details.
   - Prefer entries with proofread transcriptions (`gold` or `gold-B`), and still include a few unannotated liturgical/hard-layout scans (`tier` empty, noted in `notes`) for visual QA and ink-conservation checks.
4. **Verify every candidate:**
   - Publication year (including the **end** of any multi-year range) is **1930 or earlier** (US public domain) and source/license is recorded in `notes`. Verify item metadata via catalog APIs (e.g. Archive.org `/metadata/<id>`) to confirm a downloadable PDF exists and get exact byte size — search indexes can list only a start year or omit missing PDFs.
   - `url` (and `scan_url` when separate) are direct, working `http(s)://` links.
   - `split` is `test`.
   - `notes` states the printer/origin, layout features, PDF structure if known (e.g., MRC layered PDF vs. single-image scan), and **what blind spot it tests**.
5. **Validate deterministically:** Run the validator script before appending to `ledger.csv`:
   ```bash
   python3 skills/holdout-research/scripts/validate_candidates.py \
     ~/cassiodorus-holdout/candidates-YYYY-MM-DD.csv \
     --corpus corpus
   ```
   Fix any errors it reports until exit code is `0`.
6. **Append directly to `ledger.csv` (guarded auto-approval):**
   ```bash
   python3 skills/holdout-research/scripts/append_to_ledger.py \
     ~/cassiodorus-holdout/candidates-YYYY-MM-DD.csv \
     --ledger ~/cassiodorus-holdout/ledger.csv
   ```
   Guardrails enforced automatically:
   - Rows with `year <= 1930`, a direct `scan_url` on an allowlisted PD host (`archive.org`, `gallica.bnf.fr`, `e-rara.ch`, `digitale-sammlungen.de`, `biodiversitylibrary.org`, `wikisource.org`, `wikimedia.org`), and known size `<= 150 MB` are appended as `status=active`, `public_domain=true`.
   - Rows missing a direct `scan_url`, exceeding `150 MB`, or outside the allowlisted hosts are appended as `status=paused` for manual review (never auto-activated).
   - Existing IDs in `ledger.csv` are skipped so reruns are idempotent.
7. **Hand off summary:** Present the summary table from `notes-YYYY-MM-DD.md` and report how many rows were added as `active` vs. `paused`. Do **not** download PDFs or run `corpus/download.py` automatically.

## Hard rules

- Never include books published after 1930 or in-copyright scans.
- Never download or execute files from candidate sources during discovery.
- Never leak specific holdout titles, URLs, or page-level test results into `cassiodorus` issues, PRs, or coding-agent prompts.
