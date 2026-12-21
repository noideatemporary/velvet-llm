#!/usr/bin/env python3
"""Live usage & persistent Merkle WAL metrics inspector for velvet-llm."""
import argparse, os, struct, sys, time, urllib.request
from collections import defaultdict

def read_wal(db_dir: str):
    wal_path = os.path.join(db_dir, "audit.wal")
    l2_path = os.path.join(db_dir, "l2_kv.bin")
    if not os.path.exists(wal_path):
        print(f"[WAL] No audit.wal yet at {wal_path}")
        return
    data = open(wal_path, "rb").read()
    n_frames = len(data) // 64
    per_tenant = defaultdict(lambda: {"reqs": 0, "prompt": 0, "gen": 0, "prefix_hits": 0})
    tot_p = tot_g = tot_h = 0
    last_merkle = 0
    rows = []
    for i in range(n_frames):
        w0, seq, ts, tid, packed, prev_m, next_m, csum = struct.unpack_from("<8Q", data, i * 64)
        if (w0 & 0xFFFFFFFF) != 0x4C415756:
            print(f"[WAL] WARN frame {i}: bad magic {w0:#x}")
            break
        pt = packed & 0xFFFFFFFF
        gt = (packed >> 32) & 0xFFFF
        ph = (packed >> 48) & 0xFFFF
        t = per_tenant[tid]
        t["reqs"] += 1; t["prompt"] += pt; t["gen"] += gt; t["prefix_hits"] += ph
        tot_p += pt; tot_g += gt; tot_h += ph; last_merkle = next_m
        rows.append((seq, ts, tid, pt, gt, ph, next_m))

    l2_mb = os.path.getsize(l2_path) / (1024 * 1024) if os.path.exists(l2_path) else 0.0
    print(f"=== Velvet-LLM Persistent Merkle WAL ({wal_path}) ===")
    print(f"Committed requests : {n_frames}")
    print(f"Total tokens       : prompt={tot_p}  generated={tot_g}  prefix_blocks_hit={tot_h}")
    print(f"Merkle chain head  : 0x{last_merkle:016x}  |  L2 KV disk cache: {l2_mb:.2f} MB")
    if per_tenant:
        print("\nPer-Tenant Usage:")
        for tid, s in sorted(per_tenant.items()):
            print(f"  tenant={tid:<8} reqs={s['reqs']:<5} prompt_toks={s['prompt']:<7} gen_toks={s['gen']:<7} prefix_hits={s['prefix_hits']}")
    if rows:
        print("\nLast 5 Requests:")
        for seq, ts, tid, pt, gt, ph, mh in rows[-5:]:
            tstr = time.strftime("%H:%M:%S", time.localtime(ts)) if ts < 2**35 else str(ts)
            print(f"  #{seq:<4} [{tstr}] tenant={tid:<6} prompt={pt:<5} gen={gt:<4} pfx_hits={ph:<4} merkle=0x{mh:016x}")

def read_http_metrics(url: str):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=2) as r:
            body = r.read().decode("utf-8", errors="replace")
        print(f"=== Live Prometheus Metrics ({url}/metrics) ===")
        for line in body.splitlines():
            if line and not line.startswith("#"):
                print(" ", line)
    except Exception as e:
        print(f"[HTTP] Could not reach {url}/metrics ({e})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--db-dir", default="/tmp/velvet_usage_db")
    args = ap.parse_args()
    read_http_metrics(args.url)
    print()
    read_wal(args.db_dir)

if __name__ == "__main__":
    main()
