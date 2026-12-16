"""How much does to_query() cost per message? Target: p50 <= 50 µs for ~200 chars.

Messages are synthetic chat turns (Thai and English base questions wrapped in medium-level
noise by the benchmark noiser), padded to about 200 characters. No network, no datasets.

Usage:
    python benchmarks/perf_bench.py [--n 10000]
"""

from __future__ import annotations

import argparse
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from noiser import noise  # noqa: E402

from nrag import to_query  # noqa: E402

BASE = {
    "en": [
        "how do refunds work for orders paid by credit card",
        "what is the annual fee for the gold card and can it be waived",
        "reset password on the mobile app when the verification email never arrives",
        "does the premium plan include priority support and an uptime SLA",
        "API rate limit per minute for the free tier and how to request more",
    ],
    "th": [
        "ค่าธรรมเนียมรายปีบัตรเครดิตเท่าไหร่ และยกเว้นได้ไหมถ้าใช้จ่ายครบตามเงื่อนไข",
        "วิธีขอคืนเงินกรณีสินค้าชำรุดต้องส่งเอกสารอะไรบ้าง",
        "ลืมรหัสผ่านแอปธนาคารทำยังไง ไม่ได้รับ SMS OTP",
        "ดอกเบี้ยเงินกู้กยศ ปี 2567 คิดยังไง ผ่อนชำระได้กี่งวด",
        "สมัครประกันสังคมมาตรา 40 ออนไลน์ได้ไหม ต้องใช้บัตรประชาชน",
    ],
}


def messages(n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        lang = "th" if i % 2 else "en"
        msg = noise(rng.choice(BASE[lang]), "medium", lang, rng)
        while len(msg) < 180:
            msg += " " + noise(rng.choice(BASE[lang]), "light", lang, rng)
        out.append(msg[:220])
    return out


def import_time() -> float:
    code = "import time; t = time.perf_counter(); import nrag.cleaner; print(time.perf_counter() - t)"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=HERE.parent, check=True)
    return float(res.stdout.strip())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=10_000)
    args = ap.parse_args()

    msgs = messages(args.n)
    for m in msgs[:500]:  # warm up
        to_query(m)
    times = []
    for m in msgs:
        t = time.perf_counter_ns()
        to_query(m)
        times.append((time.perf_counter_ns() - t) / 1000)
    times.sort()
    p50 = statistics.median(times)
    p99 = times[int(len(times) * 0.99) - 1]
    avg_len = sum(map(len, msgs)) / len(msgs)
    print(f"messages: {len(msgs)}  avg length: {avg_len:.0f} chars")
    print(f"to_query() p50: {p50:.1f} µs   p99: {p99:.1f} µs   target: p50 <= 50 µs "
          f"-> {'OK' if p50 <= 50 else 'OVER'}")
    print(f"import nrag.cleaner: {import_time() * 1000:.1f} ms (cold, includes the nrag package)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
