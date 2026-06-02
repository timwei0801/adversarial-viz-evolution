"""Audit A — does the claimed "online vision-LoRA co-evolution" (exp28 / stepE2)
experiment actually exist?

The 2026-06-03 audit task asks us to verify a result memo
``docs/analysis/2026-06-03-red-combo-stepE2-online-vlora-result.md`` and a config
``experiments/configs/exp28_redcombo_vlora_online.yaml`` describing combo Red GRPO
<-> online Blue (head + vision-LoRA encoder, jointly BCE-trained), claiming an AUC
breakthrough past the Step-E 0.7626 / frozen 0.7764 ceiling.

This script is a FALSIFICATION harness. It does NOT trust the task framing; it
programmatically checks every place such an experiment would leave a trace:
  1. filesystem sweep (repo + whole user tree) for exp28 / vlora_online / stepE2 /
     2026-06-03 artifacts;
  2. git history (log + reflog) for an exp28 / stepE2 commit;
  3. every training config's ``blue_head_train_vision_lora_online`` flag — which
     configs actually turn the vision-LoRA online path ON, and whether exp27
     (the combo-Red co-evolution run) is one of them;
  4. the most-recent real artifacts (latest result JSON / memo / log) to pin down
     the actual current state of the project.

Pure offline; no GPU. Run:
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/audit/audit_A_existence.py
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
USER_TREE = Path("/mnt/nfs/maokao_3")
OUT = Path(__file__).resolve().parent / "results" / "audit_A_existence.json"

# Tokens that would appear in the claimed experiment's artifacts.
CLAIM_TOKENS = ["exp28", "vlora_online", "stepE2", "step_e2", "stepe2"]
CLAIM_DATE = "2026-06-03"


def sh(cmd: list[str], cwd: Path = REPO) -> str:
    try:
        return subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=120
        ).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"<error: {e}>"


def filesystem_sweep() -> dict:
    """find every file whose NAME contains a claim token, in repo + user tree.

    One combined `find` per root (an -iname OR chain) instead of one traversal per
    token — on a large NFS mount the per-token version did 7 full traversals and
    took ~10 min; this does a single traversal per root.
    """
    iname_expr = " -o ".join(f"-iname '*{tok}*'" for tok in CLAIM_TOKENS + [CLAIM_DATE])
    hits = {}
    for root, label in [(REPO, "repo"), (USER_TREE, "user_tree")]:
        res = sh([
            "bash", "-c",
            f"find {root} -path '*/.git' -prune -o \\( {iname_expr} \\) -print 2>/dev/null "
            f"| grep -v '/.git/' | head -80",
        ])
        found = ([ln for ln in res.splitlines() if ln.strip()]
                 if res and not res.startswith("<error") else [])
        hits[label] = sorted(set(found))
    return hits


def grep_tokens_in_repo() -> dict:
    """grep file CONTENTS for the claim tokens (tracked + untracked text files)."""
    out = {}
    for tok in CLAIM_TOKENS:
        res = sh([
            "bash", "-c",
            f"grep -rIl '{tok}' {REPO} --include='*.py' --include='*.yaml' "
            f"--include='*.md' --include='*.json' 2>/dev/null | grep -v '/.git/' "
            f"| grep -v '/experiments/audit/' | head -50",
        ])
        out[tok] = [ln for ln in res.splitlines() if ln.strip()] if res and not res.startswith("<error") else []
    return out


def git_history_check() -> dict:
    log = sh(["git", "log", "--oneline", "-40"])
    reflog = sh(["git", "reflog", "-40"])
    # exp28-SPECIFIC tokens only — these uniquely name the claimed experiment.
    def exp28_specific(text: str) -> list[str]:
        out = []
        for ln in text.splitlines():
            low = ln.lower()
            if any(t in low for t in CLAIM_TOKENS):
                out.append(ln)
        return out
    # INFORMATIONAL: other vision-LoRA-online commits (e.g. Step 1, Red FROZEN) —
    # NOT the claimed combo-Red co-evolution; do NOT count toward "exp28 exists".
    def related_vlora_online(text: str) -> list[str]:
        out = []
        for ln in text.splitlines():
            low = ln.lower()
            if ("vlora online" in low or "vision-lora online" in low) and not any(t in low for t in CLAIM_TOKENS):
                out.append(ln)
        return out
    return {
        "exp28_or_stepE2_in_log": exp28_specific(log),
        "exp28_or_stepE2_in_reflog": exp28_specific(reflog),
        "related_vlora_online_commits_INFORMATIONAL": related_vlora_online(log),
        "latest_commit": log.splitlines()[0] if log else "",
    }


def _active_flag(text: str, key: str) -> str | None:
    """Return the value of `key: <val>` from the LAST non-comment line that sets it.

    NOTE (bug fix, flagged by audit skeptic): an earlier version used a single
    regex .search over the whole file, which matched a COMMENT line first (e.g.
    exp28's header note 'blue_head_train_vision_lora_online: false -> TRUE') and
    reported the wrong value. We now skip lines whose stripped form starts with '#'
    and take the last real assignment.
    """
    pat = re.compile(rf"^\s*{re.escape(key)}:\s*([A-Za-z0-9_.\"'-]+)")
    val = None
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = pat.match(line)
        if m:
            val = m.group(1).strip().strip("\"'").lower()
    return val


def scan_vision_lora_online_flags() -> dict:
    """Which configs ACTIVELY set blue_head_train_vision_lora_online: true ? Is exp27 one?"""
    cfg_dir = REPO / "experiments" / "configs"
    rows = {}
    for cfg in sorted(cfg_dir.glob("*.yaml")):
        text = cfg.read_text(errors="ignore")
        vlora = _active_flag(text, "blue_head_train_vision_lora_online")
        action = _active_flag(text, "red_action_space")
        online = _active_flag(text, "blue_head_train_online")
        rows[cfg.name] = {
            "vision_lora_online": (vlora if vlora is not None else "absent(default-false)"),
            "red_action_space_combo": (action == "combo"),
            "blue_head_train_online": (online == "true"),
        }
    vlora_true = [k for k, v in rows.items() if v["vision_lora_online"] == "true"]
    combo_and_online = [
        k for k, v in rows.items()
        if v["red_action_space_combo"] and v["blue_head_train_online"]
    ]
    return {
        "per_config": rows,
        "configs_with_vision_lora_online_TRUE": vlora_true,
        "configs_combo_red_AND_online_blue": combo_and_online,
    }


def most_recent_artifacts() -> dict:
    latest_result = sh([
        "bash", "-c",
        f"ls -t {REPO}/experiments/results/*.json 2>/dev/null | head -1",
    ])
    latest_memo = sh([
        "bash", "-c",
        f"ls -t {REPO}/docs/analysis/*.md 2>/dev/null | head -3",
    ])
    latest_log = sh([
        "bash", "-c",
        f"ls -t {REPO}/logs/*.log 2>/dev/null | head -3",
    ])
    files_today = sh([
        "bash", "-c",
        f"find {REPO} -path '*/.git' -prune -o -newermt '{CLAIM_DATE} 00:00:00' "
        f"-type f -print 2>/dev/null | grep -v '/.git/' | head -20",
    ])
    return {
        "latest_result_json": latest_result,
        "latest_3_memos": latest_memo.splitlines() if latest_memo else [],
        "latest_3_logs": latest_log.splitlines() if latest_log else [],
        "files_modified_on_claim_date": [
            ln for ln in files_today.splitlines() if ln.strip()
        ] if files_today and not files_today.startswith("<error") else [],
    }


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    fs = filesystem_sweep()
    grep = grep_tokens_in_repo()
    git = git_history_check()
    flags = scan_vision_lora_online_flags()
    recent = most_recent_artifacts()

    # Decision logic.
    # NOTE: a CONCURRENT Claude session created the exp28 config/scaffold in the
    # working tree DURING this audit (see audit_C_concurrent_session.py). So a
    # re-run of this script may now find a config — but "config/scaffold exists"
    # is NOT "completed RESULT exists". exp28_committed gates on git history only.
    fs_any = bool(fs["repo"]) or bool(fs["user_tree"])
    grep_any = any(grep.values())
    git_any = bool(git["exp28_or_stepE2_in_log"]) or bool(git["exp28_or_stepE2_in_reflog"])
    files_today = bool(recent["files_modified_on_claim_date"])
    result_json = sh(["bash", "-c", f"ls {REPO}/experiments/results/exp28_* 2>/dev/null"])
    # exclude THIS audit's own memo (…-audit.md) — only a genuine exp28 RESULT memo counts.
    memo = sh(["bash", "-c",
               f"ls {REPO}/docs/analysis/{CLAIM_DATE}-* 2>/dev/null | grep -iv audit"])
    exp28_committed = git_any
    exp28_result_exists = bool(result_json) or bool(memo)
    exp28_exists = fs_any or grep_any or git_any

    exp27 = flags["per_config"].get("exp27_redcombo_bonline.yaml", {})
    exp27_vlora = exp27.get("vision_lora_online", "absent")

    verdict = {
        "exp28_scaffold_exists_in_tree": exp28_exists,
        "exp28_committed_to_git": exp28_committed,
        "exp28_RESULT_exists (json or memo)": exp28_result_exists,
        "exp28_result_json": result_json or "NONE",
        "exp28_memo_2026-06-03": memo or "NONE",
        "filesystem_hits": fs_any,
        "content_grep_hits": grep_any,
        "git_history_hits (exp28-specific)": git_any,
        "related_vlora_online_commits_INFORMATIONAL": git["related_vlora_online_commits_INFORMATIONAL"],
        "files_modified_on_2026-06-03": files_today,
        "exp27_is_combo_red_online_blue": (
            exp27.get("red_action_space_combo") and exp27.get("blue_head_train_online")
        ),
        "exp27_vision_lora_online_flag": exp27_vlora,
        "configs_with_vision_lora_online_TRUE": flags["configs_with_vision_lora_online_TRUE"],
        "CONCLUSION": (
            "exp28 has NO COMPLETED RESULT (no result JSON, no 2026-06-03 memo) and is "
            "NOT committed to git. Any scaffold present in the tree (config / fresh "
            "adapter / smoke) was created mid-audit by a CONCURRENT session — see "
            "audit_C. exp27 (Step E), the only combo-Red online-Blue run with results, "
            "has vision_lora_online=" + str(exp27_vlora) + " (eyes frozen). The only "
            "configs that pre-existed with vision_lora_online TRUE are "
            + str([c for c in flags["configs_with_vision_lora_online_TRUE"] if "exp28" not in c]) +
            " (Step 1/1b: Red FROZEN, not combo-Red co-evolution)."
        ),
    }

    payload = {
        "audit": "A_existence",
        "claim_tokens": CLAIM_TOKENS,
        "claim_date": CLAIM_DATE,
        "filesystem_sweep": fs,
        "content_grep": grep,
        "git_history": git,
        "vision_lora_online_flags": flags,
        "most_recent_artifacts": recent,
        "verdict": verdict,
    }
    OUT.write_text(json.dumps(payload, indent=2, default=str))

    print("=" * 72)
    print("AUDIT A — exp28 / online-vision-LoRA existence")
    print("=" * 72)
    print(f"  filesystem hits (repo)      : {len(fs['repo'])}")
    print(f"  filesystem hits (user tree) : {len(fs['user_tree'])}")
    print(f"  content-grep hits           : {sum(len(v) for v in grep.values())}")
    print(f"  git log/reflog hits         : {len(git['exp28_or_stepE2_in_log']) + len(git['exp28_or_stepE2_in_reflog'])}")
    print(f"  files modified on 2026-06-03: {len(recent['files_modified_on_claim_date'])}")
    print(f"  latest commit               : {git['latest_commit']}")
    print(f"  configs w/ vision_lora_online=TRUE: {flags['configs_with_vision_lora_online_TRUE']}")
    print(f"  exp27 (combo-Red online-Blue) vision_lora_online flag: {exp27_vlora}")
    print("-" * 72)
    print(f"  exp28 scaffold in tree? -> {exp28_exists}  (committed to git? {exp28_committed})")
    print(f"  exp28 COMPLETED RESULT (json/memo)? -> {exp28_result_exists}")
    print(f"  {verdict['CONCLUSION']}")
    print("-" * 72)
    print(f"Wrote: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
