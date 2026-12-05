# AI usage log

Logging began 2026-12-04. AI use before this date was not logged; this file makes no claims about earlier work. Disclosures for pre-2026-12-04 work must be written separately and confirmed by the author.

Rules for this log are in the repo's agent file (AGENTS.md / CLAUDE.md), section "AI usage and research integrity".

Entry format: date | model(s) / tool(s) | task | scope (files, sections, results touched) | commit(s)

## Entries
2026-12-05 | Grok Bot (agent session; the underlying models it used were not recorded) | Preprint preparation: related-work context and citations, wording fixes in the manuscript, README and CITATION.cff, `scripts/gate.sh`, `SHA256SUMS`, re-run of the certificate scripts | `paper/` text and Figure 2(b), `README.md`, `CITATION.cff`, `scripts/`, `SHA256SUMS`, `reviews/` | commits after `3e19ecc` on branch `preprint-prep`
2026-12-05 | OpenAI Codex CLI 0.174.0 | Independent read-through of the frozen manuscript and code, written up in `reviews/ai-assisted-internal-review-2026-12-05.md` | Read-only; no files changed by the tool | reviewed state `817fa75`
