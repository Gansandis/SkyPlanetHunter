#!/usr/bin/env python3
"""
kaggle_tno_all_in_one.py
------------------------
Single-command / Single-cell Kaggle T4x2 end-to-end runner:
  1) Auto-loads TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID from Kaggle Secrets (fallback HQ -1006075645389)
  2) Auto-detects dual T4 GPUs (launches 2 parallel workers on cuda:0 & cuda:1, or 1 worker if 1 GPU)
  3) Runs run_tno_gpu.py V15 across all fields -> /kaggle/working/tno_hits_w*.jsonl
  4) Runs tno_postvet.py (DISCOVER, never silently skip: keeps ALL rows Tier A/B/C/TAGGED in CSV + DR10 Top 8)
  5) Uploads tno_postvet_all.csv (.zip if large) + sends final TG DONE summary to Telegram Topic TNO=5
"""
from __future__ import annotations

import csv
import glob
import os
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp")
TNO_TOPIC_ID = os.environ.get("TG_TOPIC_TNO", "5").strip() or "5"
DEFAULT_HQ_CHAT_ID = "-1006075645389"


def _load_kaggle_secrets() -> None:
    try:
        from kaggle_secrets import UserSecretsClient
        sc = UserSecretsClient()
        for key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
            if not os.environ.get(key):
                try:
                    val = sc.get_secret(key)
                    if val:
                        os.environ[key] = val.strip()
                except Exception:
                    pass
    except Exception:
        pass
    if not os.environ.get("TELEGRAM_CHAT_ID"):
        os.environ["TELEGRAM_CHAT_ID"] = DEFAULT_HQ_CHAT_ID


def _detect_num_workers() -> int:
    explicit = os.environ.get("SPH_NUM_WORKERS", "").strip()
    if explicit.isdigit() and int(explicit) >= 1:
        return int(explicit)
    try:
        import torch
        n_gpu = torch.cuda.device_count()
        return 2 if n_gpu >= 2 else 1
    except Exception:
        return 1


def _send_tg_message(text: str) -> None:
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", DEFAULT_HQ_CHAT_ID).strip() or DEFAULT_HQ_CHAT_ID
    if not tok:
        print("[TG DONE SKIP] TELEGRAM_BOT_TOKEN not set:\n" + text, flush=True)
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{tok}/sendMessage",
            json={
                "chat_id": chat,
                "message_thread_id": int(TNO_TOPIC_ID),
                "text": text[:4000],
            },
            timeout=25,
        )
        print(f"[TG DONE] sendMessage HTTP {r.status_code}", flush=True)
    except Exception as e:
        print(f"[TG DONE ERR] sendMessage: {e}", flush=True)


def _send_tg_document(file_path: Path, caption: str) -> None:
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", DEFAULT_HQ_CHAT_ID).strip() or DEFAULT_HQ_CHAT_ID
    if not tok or not file_path.is_file():
        return
    send_path = file_path
    # Zip if larger than 40 MB so it always fits Telegram Bot API 50 MB limit
    if file_path.stat().st_size > 40 * 1024 * 1024:
        zip_path = file_path.with_suffix(file_path.suffix + ".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(file_path, arcname=file_path.name)
        send_path = zip_path
    try:
        with send_path.open("rb") as f:
            r = requests.post(
                f"https://api.telegram.org/bot{tok}/sendDocument",
                data={
                    "chat_id": chat,
                    "message_thread_id": TNO_TOPIC_ID,
                    "caption": caption[:1000],
                },
                files={"document": (send_path.name, f)},
                timeout=60,
            )
        print(f"[TG DONE] sendDocument ({send_path.name}) HTTP {r.status_code}", flush=True)
    except Exception as e:
        print(f"[TG DONE ERR] sendDocument: {e}", flush=True)


def _stream_output(proc: subprocess.Popen, prefix: str) -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"[{prefix}] {line}", end="", flush=True)


def main() -> None:
    _load_kaggle_secrets()
    t0 = time.time()
    num_workers = _detect_num_workers()
    start_field = os.environ.get("SPH_START_FIELD", "1").strip() or "1"
    snr_thresh = os.environ.get("SPH_TNO_SNR", "5.5").strip() or "5.5"

    print(
        f"🚀 [Kaggle All-in-One TNO] workers={num_workers} | start_field={start_field} | "
        f"snr={snr_thresh} | work_dir={WORK_DIR}",
        flush=True,
    )
    _send_tg_message(
        f"🚀 [TNO All-in-One Started]\n"
        f"• GPU Workers: {num_workers} | Start Field: #{start_field} | Stack SNR >= {snr_thresh}"
    )

    # Step 1: Launch run_tno_gpu.py across 1 or 2 GPU workers
    procs = []
    threads = []
    for wid in range(num_workers):
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["SPH_WORKER_ID"] = str(wid)
        env["SPH_NUM_WORKERS"] = str(num_workers)
        env["SPH_START_FIELD"] = start_field
        env["SPH_TNO_SNR"] = snr_thresh
        if num_workers > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(wid)
        p = subprocess.Popen(
            [sys.executable, str(BASE_DIR / "run_tno_gpu.py")],
            cwd=str(BASE_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        t = threading.Thread(target=_stream_output, args=(p, f"W{wid}"), daemon=True)
        t.start()
        procs.append((wid, p))
        threads.append(t)

    exit_codes = {}
    for wid, p in procs:
        exit_codes[wid] = p.wait()
    for t in threads:
        t.join(timeout=5.0)

    sweep_min = (time.time() - t0) / 60.0
    print(f"\n✅ [Step 1 Complete] TNO GPU sweep finished in {sweep_min:.1f} min | codes={exit_codes}", flush=True)

    # Step 2: Run tno_postvet.py on all generated JSONL files
    jsonl_files = sorted(glob.glob(str(WORK_DIR / "tno_hits_w*.jsonl")))
    print(f"\n🔬 [Step 2] Running tno_postvet.py on {jsonl_files} ...", flush=True)
    postvet_cmd = [sys.executable, str(BASE_DIR / "tno_postvet.py"), *jsonl_files]
    pv_rc = subprocess.call(postvet_cmd, cwd=str(BASE_DIR))

    # Step 3: Summarize CSV & send TG DONE + backup CSV to TNO=5
    csv_path = WORK_DIR / "tno_postvet_all.csv"
    tier_counts: Counter[str] = Counter()
    total_rows = 0
    sb_none_top = 0
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_rows += 1
                t_val = row.get("tier", "?")
                tier_counts[t_val] += 1
                if t_val == "A" and row.get("skybot") == "NONE":
                    sb_none_top += 1
        _send_tg_document(
            csv_path,
            f"📦 TNO Full Ledger ({total_rows:,} rows | Tier A={tier_counts['A']}, B={tier_counts['B']}, C={tier_counts['C']}, TAGGED={tier_counts['TAGGED']})",
        )
    mpc_path = WORK_DIR / "tno_tier_a_mpc80.txt"
    if mpc_path.is_file() and mpc_path.stat().st_size > 0:
        _send_tg_document(mpc_path, "☄️ IAU MPC 80-Column Report (W84 DECam Tier A Candidates)")

    # V15: ledger ของฟิลด์ที่ข้าม (เหตุผลครบ ไม่ข้ามเงียบๆ)
    n_skip_rows = 0
    skip_files = sorted(glob.glob(str(WORK_DIR / "tno_skips_w*.jsonl")))
    for sf in skip_files:
        with open(sf, "r", encoding="utf-8", errors="ignore") as f_sk:
            n_skip_rows += sum(1 for _ in f_sk)
        _send_tg_document(Path(sf), f"📝 TNO V15 skipped-fields ledger ({Path(sf).name})")

    total_min = (time.time() - t0) / 60.0
    done_msg = (
        f"✅ [TG DONE] TNO V15 + Post-Vet จบครบทุกขั้นตอน!\n"
        f"• เวลารวม: {total_min:.1f} นาที ({total_min / 60.0:.2f} ชม.) | Workers: {num_workers}\n"
        f"• Exit codes: sweep={exit_codes} | postvet={pv_rc}\n"
        f"• บันทึกครบทุกแถว: {total_rows:,} รายการ (ไม่ตัดทิ้ง) | ฟิลด์ที่ข้าม (มีเหตุผลใน ledger): {n_skip_rows:,}\n"
        f"• Tiers: A={tier_counts['A']} (implausible-dist={tier_counts['A_IMPLAUSIBLE']}) | B={tier_counts['B']} | C={tier_counts['C']} | TAGGED={tier_counts['TAGGED']}\n"
        f"• Top Tier A ที่ไม่พบใน SkyBoT (NONE): {sb_none_top} รายการ"
    )
    print("\n" + done_msg, flush=True)
    _send_tg_message(done_msg)


if __name__ == "__main__":
    main()
