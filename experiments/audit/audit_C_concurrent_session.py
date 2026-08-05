"""Audit C — the audit target does not exist YET: a CONCURRENT session is mid-build.

This is the decisive finding of the 2026-06-03 audit. The task asked us to verify a
COMPLETED "online vision-LoRA co-evolution" result (exp28 / Step E2, AUC breakthrough
past 0.7626/0.7764). While auditing we discovered that:

  * At this audit session's START, NO exp28 artifact existed (Audit A repo-sweep, run
    ~01:13-01:16 local, found 0 filesystem + 0 content hits).
  * Then exp28 scaffold files appeared in the working tree IN REAL TIME during the
    audit (config 01:17:30 -> make_fresh + fresh adapter 01:18-01:19 -> wiring assert
    01:19:56 -> 1-epoch smoke launched 01:21:21), created NOT by this audit but by a
    SEPARATE, concurrently-running Claude Code session sharing the same repo.
  * As of this snapshot there is STILL no exp28 result JSON, no 2026-06-03 result
    memo, no completed epoch, no AUC — only a prepared-and-just-started experiment.

So the audited "result" is PREMATURE / NOT-YET-PRODUCED. This script snapshots the
live evidence (processes, smoke log, real-time mtime timeline, absence of results)
into a JSON so the finding is reproducible after the live processes are gone.

Read-only; no GPU; does NOT touch the concurrent session's files. Run:
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/audit/audit_C_concurrent_session.py
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
OUT = Path(__file__).resolve().parent / "results" / "audit_C_concurrent_session.json"
SESS_DIR = Path("/mnt/nfs/maokao_3/.claude/projects/-mnt-nfs-maokao-3-adversarial-viz-evolution")


def sh(cmd: str) -> str:
    try:
        return subprocess.run(["bash", "-c", cmd], cwd=REPO, capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"<error: {e}>"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    snap_time = sh("date '+%Y-%m-%d %H:%M:%S %z'")

    # 1) live exp28 processes (training / smoke / coldstart subprocess / cleanup)
    procs = sh(
        "ps -u maokao_3 -o pid,etimes,stat,cmd 2>/dev/null | "
        "grep -iE 'exp28|exp7_vl7b_adversarial|lora_subprocess_worker|make_fresh' | "
        "grep -v grep | head -20"
    )

    # 2) real-time mtime timeline of every exp28 artifact
    timeline = sh(
        "find . -path ./.git -prune -o -iname '*exp28*' -print 2>/dev/null | "
        "grep -v '/.git/' | grep -v '/experiments/audit/' | "
        "xargs -r stat -c '%y  %n' 2>/dev/null | sort"
    )

    # 3) the smoke log (the only exp28 'run' so far) — line count + tail
    smoke = REPO / "logs" / "exp28_smoke" / "smoke.log"
    smoke_lines = sh(f"wc -l {smoke} 2>/dev/null") if smoke.exists() else "NO smoke.log"
    smoke_tail = sh(f"tail -8 {smoke} 2>/dev/null") if smoke.exists() else ""
    smoke_has_epoch = bool(sh(
        f"grep -iE 'epoch 0|epoch 1 |lora_gn|head.*BCE|critique|AUC|BalAcc|eval' "
        f"{smoke} 2>/dev/null | head"
    )) if smoke.exists() else False

    # 4) absence of the actual deliverables
    result_json = sh("ls experiments/results/exp28_* 2>/dev/null") or "NONE"
    memo = sh("ls docs/analysis/2026-06-03-* 2>/dev/null") or "NONE"
    run_dirs = sh(
        "for d in outputs/exp28_redcombo_vlora_online outputs/exp28_redcombo_vlora_online_seed42 "
        "checkpoints/exp28_redcombo_vlora_online_seed42; do "
        "echo \"$d: $(find $d -type f 2>/dev/null | wc -l) files\"; done"
    )
    git_tracked = sh("git ls-files 2>/dev/null | grep -i exp28") or "NONE (all exp28 paths untracked)"

    # 5) evidence of a SEPARATE concurrent session (other than this one)
    other_sessions = sh(
        f"ls -t {SESS_DIR}/*.jsonl 2>/dev/null | head -6 | xargs -r stat -c '%y  %n' 2>/dev/null"
    )

    smoke_alive = bool(sh(
        "ps -u maokao_3 -o cmd 2>/dev/null | grep -E 'exp7_vl7b_adversarial.*exp28' | grep -v grep"
    ))

    payload = {
        "audit": "C_concurrent_session",
        "snapshot_time": snap_time,
        "live_exp28_processes": procs.splitlines() if procs else [],
        "smoke_test_still_running": smoke_alive,
        "exp28_artifact_timeline": timeline.splitlines() if timeline else [],
        "smoke_log": {
            "line_count": smoke_lines,
            "tail": smoke_tail.splitlines() if smoke_tail else [],
            "reached_any_epoch_or_eval_or_AUC": smoke_has_epoch,
        },
        "deliverables_present": {
            "exp28_result_json": result_json,
            "memo_2026_06_03": memo,
            "run_dir_file_counts": run_dirs.splitlines() if run_dirs else [],
            "git_tracked_exp28": git_tracked,
        },
        "concurrent_session_evidence": {
            "session_jsonl_recently_modified": other_sessions.splitlines() if other_sessions else [],
            "note": ("This audit's own session jsonl is 1fbd1aaf...; a DIFFERENT jsonl "
                     "(e.g. 76a9fdab...) modified at the same minute = a separate live "
                     "session is the author of the exp28 scaffold."),
        },
        "verdict": {
            "audit_target_exists_as_completed_result": False,
            "what_actually_exists": ("a config (both signatures present), a pre-flight "
                                     "fresh zero-init vision-LoRA, a wiring-assert script, "
                                     "and a 1-epoch smoke in/just-past Red coldstart — "
                                     "authored by a concurrent session minutes ago"),
            "result_json": result_json == "NONE",
            "memo": memo == "NONE",
            "CONCLUSION": ("PREMATURE / NOT-YET-RUN: the 'online vision-LoRA co-evolution "
                           "RESULT' the task asks us to verify has not been produced. No "
                           "completed run, no AUC, no memo exist. Any 'AUC 0.78+ "
                           "breakthrough' claim is unsupported because the run has not "
                           "happened. Re-audit once the concurrent session produces a "
                           "real result JSON + memo."),
        },
    }
    OUT.write_text(json.dumps(payload, indent=2, default=str))

    print("=" * 76)
    print("AUDIT C — concurrent session is mid-build; exp28 RESULT does not exist yet")
    print("=" * 76)
    print(f"snapshot: {snap_time}")
    print(f"smoke test still running? {smoke_alive}")
    print(f"\nlive exp28 processes ({len(payload['live_exp28_processes'])}):")
    for p in payload["live_exp28_processes"]:
        print(f"  {p[:140]}")
    print("\nexp28 artifact timeline (real-time creation during audit):")
    for t in payload["exp28_artifact_timeline"]:
        print(f"  {t}")
    print(f"\nsmoke.log: {smoke_lines} | reached epoch/eval/AUC? {smoke_has_epoch}")
    print("\nDELIVERABLES:")
    print(f"  exp28 result JSON : {result_json}")
    print(f"  2026-06-03 memo   : {memo}")
    print(f"  git-tracked exp28 : {git_tracked}")
    for r in payload["deliverables_present"]["run_dir_file_counts"]:
        print(f"  {r}")
    print("\nVERDICT:")
    print(f"  {payload['verdict']['CONCLUSION']}")
    print(f"\nWrote: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
