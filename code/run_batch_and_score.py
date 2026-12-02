import os
import sys
import subprocess
import time
import json
import pandas as pd
from pathlib import Path

# Setup workspace paths
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR  = Path(__file__).resolve().parent
LOGS_DIR   = CLEAN_DIR / "logs"
OUTPUT_DIR = CLEAN_DIR / "outputs"
DATA_ROOT  = WORKSPACE_ROOT / "ras_release_v2.1" / "datasets"
SCORING_ROOT = WORKSPACE_ROOT / "ras_release_v2.1" / "scoring"

def prepare_clean_environment():
    print("=" * 80)
    print("[INIT] Preparing Aloha Pipeline Directory...")
    print("=" * 80)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  --> Working directory : {CLEAN_DIR}")
    print(f"  --> Logs              : {LOGS_DIR}")
    print(f"  --> Outputs           : {OUTPUT_DIR}")

def launch_simultaneous_runs(threads=16):
    print("\n" + "=" * 80)
    print(f"[PARALLEL EXECUTION] Launching all 9 competition cases simultaneously...")
    print(f"  --> Configured solver threads: {threads}")
    print(f"  --> Execution logs saved to  : {LOGS_DIR}")
    print("=" * 80)

    cases = [
        (0, "l1", 0.5, "05"),
        (1, "l1", 1.0, "10"),
        (2, "l1", 2.0, "20"),
        (3, "l2", 0.5, "05"),
        (4, "l2", 1.0, "10"),
        (5, "l2", 2.0, "20"),
        (6, "l3", 0.5, "05"),
        (7, "l3", 1.0, "10"),
        (8, "l3", 2.0, "20"),
    ]

    processes = {}
    start_time = time.time()

    for cid, layer, mult, tag in cases:
        log_file_path = LOGS_DIR / f"case_{cid}_{layer}_{tag}.log"
        script_to_run = "run_zbb_pipeline.py"
        # Solve budget: 4200s (L1/L2), 7500s (L3). The three x0.5 cases and l3 x1.0 run to
        # this limit (Status: 9, gaps 0.76%/0.47%/1.61%/0.12%); the other five cases
        # (l1/l2 x1.0, l1/l2/l3 x2.0) converge to Optimal before the limit.
        solve_budget = "7500" if layer == "l3" else "4200"
        cmd = [
            sys.executable, "-u", script_to_run,
            str(layer), str(mult),
            "--data-root",    str(DATA_ROOT),
            "--out-dir",      str(OUTPUT_DIR),
            "--scoring-root", str(SCORING_ROOT),
            "--time-limit", solve_budget,
            "--threads", str(threads)
        ]
        log_f = open(log_file_path, "w", encoding="utf-8")
        p = subprocess.Popen(cmd, cwd=str(CLEAN_DIR), stdout=log_f, stderr=subprocess.STDOUT)
        processes[cid] = (p, log_f, f"case_{cid}_{layer}_{tag}", f"solution_result_{layer}_{tag}.json")
        print(f"  [Spawned Case {cid}] {layer} x {mult:<3} --> Log: logs/{log_file_path.name}")

    print("\n  [Waiting] All 9 processes running concurrently... Monitoring progress...")

    all_done = False
    while not all_done:
        time.sleep(5)
        all_done = True
        running_count = 0
        for cid, (p, _, name, _) in processes.items():
            if p.poll() is None:
                all_done = False
                running_count += 1
        elapsed = time.time() - start_time
        if not all_done:
            print(f"    --> [{elapsed:.1f}s elapsed] {running_count}/9 cases still running...")

    for cid, (p, log_f, name, json_name) in processes.items():
        log_f.close()
        rc = p.returncode
        status_str = "SUCCESS" if rc == 0 and (OUTPUT_DIR / json_name).exists() else f"ERROR (RC={rc})"
        print(f"  [Finished] {name:<18} : {status_str}")

    print(f"\n[COMPLETE] All 9 simultaneous runs finished in {time.time() - start_time:.2f} seconds.")

def create_submission_and_score():
    print("\n" + "=" * 80)
    print("[POST-PROCESSING] Converting 9 Solution JSONs into submission.csv...")
    print("=" * 80)

    id_to_json = {
        0: "solution_result_l1_05.json",
        1: "solution_result_l1_10.json",
        2: "solution_result_l1_20.json",
        3: "solution_result_l2_05.json",
        4: "solution_result_l2_10.json",
        5: "solution_result_l2_20.json",
        6: "solution_result_l3_05.json",
        7: "solution_result_l3_10.json",
        8: "solution_result_l3_20.json",
    }

    rows = []
    for case_id in range(9):
        json_path = OUTPUT_DIR / id_to_json[case_id]
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data_str = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            status = "LOADED OK"
        else:
            data_str = json.dumps({}, ensure_ascii=False)
            status = "MISSING"
        rows.append({"ID": case_id, "data": data_str})
        print(f"  Case ID {case_id}: {status:<10} | {id_to_json[case_id]} | Length: {len(data_str):,} chars")

    # Save submission.csv directly into SCORING_ROOT so eval_notebook_metric.py
    # reads it automatically (it looks for submission.csv in its own directory).
    sub_path = SCORING_ROOT / "submission.csv"
    df_sub = pd.DataFrame(rows, columns=["ID", "data"])
    df_sub.to_csv(sub_path, index=False, encoding="utf-8")
    print(f"\n  --> Submission saved to : {sub_path}")
    print(f"  --> File size           : {sub_path.stat().st_size / 1e6:.1f} MB")

    print("\n" + "=" * 80)
    print("[OFFICIAL METRIC TEMPLATE SCORING] Running eval_notebook_metric.py as script...")
    print("=" * 80)

    # Run eval_notebook_metric.py as a subprocess from the scoring directory.
    # This ensures it reads the fresh submission.csv we just wrote there.
    # Output is streamed to console AND saved to aloha/logs/eval_score.log.
    eval_log_path = LOGS_DIR / "eval_score.log"
    cmd = [sys.executable, "-u", "eval_notebook_metric.py"]

    print(f"  --> Eval log : {eval_log_path}\n")
    t_eval = time.time()
    with open(eval_log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(SCORING_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )
        for line in proc.stdout:
            print(line, end="")   # stream to console
            log_f.write(line)     # save to aloha/logs/eval_score.log
        proc.wait()

    print(f"\n[SCORING COMPLETE] Eval finished in {time.time() - t_eval:.1f}s | RC={proc.returncode}")
    print(f"[SCORING COMPLETE] Full eval log: {eval_log_path}")

if __name__ == "__main__":
    prepare_clean_environment()
    # All 9 cases launch as separate HiGHS processes at the same time, and
    # each one gets this many threads. threads=32 here means 9x32=288
    # threads requested on top of each other -- on a 64-core box that's a
    # 4.5x oversubscription that pegs every core and, combined with 9
    # concurrent large-MIP memory footprints, can get the whole batch
    # killed by the OS/host resource limits partway through a run. Split
    # the machine's cores across the 9 concurrent cases instead, leaving a
    # little headroom for the OS.
    per_case_threads = max(2, (os.cpu_count() or 16) // 9)
    launch_simultaneous_runs(threads=per_case_threads)
    create_submission_and_score()
