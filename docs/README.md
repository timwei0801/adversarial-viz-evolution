# docs/ Guide

📖 **Language / 語言:** **English** · [繁體中文](README.zh-TW.md)

This folder holds all documentation produced during the research. To get up to speed quickly, read in this order:

1. **The thesis itself** → [thesis-latex/main.pdf](../thesis-latex/main.pdf) (the most complete account)
2. **The original research proposal** → [thesis/新研究方向企劃書_對抗式自進化視覺化系統.md](thesis/新研究方向企劃書_對抗式自進化視覺化系統.md)
3. **Experiment analysis memos** → [analysis/](analysis/) (dated, each records hypothesis → result → conclusion)
4. **Technical decision records** → [decisions/](decisions/) (why a design was chosen)

## Subfolders

| Folder | Contents |
|--------|----------|
| [analysis/](analysis/) | 90+ dated experiment analysis and synthesis memos (`YYYY-MM-DD-topic.md`) — the main timeline of the research |
| [decisions/](decisions/) | Architecture Decision Records (ADRs): library choices, data-structure designs, trade-off rationale |
| [dev-logs/](dev-logs/) | Development logs: changesets and refactors per version (v10–v14 etc.) |
| [handoff/](handoff/) | Handoff documents: GPU-server execution prompts, defense slides, progress reports, figure-generation prompts (**many files — start from its [README index](handoff/README.md)**) |
| [research/](research/) | Literature notes: benchmark datasets, GRPO-related papers, venue survey |
| [reviews/](reviews/) | Code review and QA review records |
| [test-reports/](test-reports/) | Acceptance test reports per GitHub issue |
| [bug_reports/](bug_reports/) | Deep-dives on major bugs (e.g. TRL GRPO silent greedy sampling) |
| [audit/](audit/) | System audit reports |
| [thesis/](thesis/) | Chinese chapter drafts, research proposal, revision checklist, acknowledgements |

## Top-level files

- [SETUP_GPU_SERVER.md](SETUP_GPU_SERVER.md) — GPU training-server environment setup guide
- [known-issues.md](known-issues.md) — known-issue tracker
- [prompts_template.md](prompts_template.md) — Claude Code role-prompt templates used during development
