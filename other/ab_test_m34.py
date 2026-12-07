import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program


def encode_block(pz):
    pid = pz["id"]
    s = ["P", pid, str(len(pz["starts"]))] + [str(x) for x in pz["starts"]]
    s += [str(len(pz["targets"]))] + [str(x) for x in pz["targets"]]
    s += [str(pz["limit"]), str(pz["regs"]), str(len(pz["prog"]))]
    lines = [" ".join(s)] + [f"{op} {i} {j} {d}" for op, i, j, d in pz["prog"]]
    for ap in pz["alts"][:8]:
        lines.append(f"A {pid} {len(ap)}")
        lines.extend(f"{op} {i} {j} {d}" for op, i, j, d in ap)
    return "\n".join(lines) + "\n"


def parse_results(text):
    res = {}
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        ln = lines[k].split()
        if ln and ln[0] in ("R", "V"):
            tag, pid, n = ln[0], ln[1], int(ln[3])
            prog = []
            for t in range(n):
                op, i, j, d = lines[k + 1 + t].split()
                prog.append([op, int(i), int(j), int(d)])
            res[pid] = (tag, prog)
            k += n + 1
        else:
            k += 1
    return res


def run_one(bin_path, pz, flags, timeout=120):
    inp = encode_block(pz)
    cmd = [bin_path] + flags
    r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=timeout)
    parsed = parse_results(r.stdout)
    status = "SAME"
    new_len = pz["len"]
    ok = True
    if pz["id"] in parsed:
        tag, prog = parsed[pz["id"]]
        ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], prog)
        if not ok:
            status = f"INVALID({info})"
        else:
            new_len = info
            status = f"{tag}({info})"
    return {
        "id": pz["id"],
        "fam": pz["family"],
        "old": pz["len"],
        "new": new_len,
        "rc": r.returncode,
        "ok": ok and r.returncode == 0,
        "status": status,
        "stderr": " | ".join(ln.strip() for ln in r.stderr.splitlines() if ln.strip()),
    }


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    best_df = pd.read_csv("Model/model33/submission.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    alts_map = {}
    if Path("Other/lineage_bank.jsonl").exists():
        for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            alts_map[obj["id"]] = [lin["program"] for lin in obj["lineages"]]

    puzzles = {}
    by_fam = {"independent": [], "multiplicative": [], "mixed": []}
    for pid, row in puz_df.iterrows():
        fam = fams.get(pid, "unknown")
        prog = json.loads(best_df.loc[pid, "program"])
        alts = [ap for ap in alts_map.get(pid, []) if ap != prog and len(ap) <= len(prog) + 12]
        pz = {
            "id": pid,
            "family": fam,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "prog": prog,
            "len": len(prog),
            "alts": alts,
        }
        puzzles[pid] = pz
        if fam in by_fam:
            by_fam[fam].append(pz)

    for fam in by_fam:
        by_fam[fam].sort(key=lambda x: (-x["len"], x["id"]))

    print("=== TEST 1: triwalk_v5 --sched-only on 10 hardest independent puzzles ===", flush=True)
    hard10 = by_fam["independent"][:10]
    with ThreadPoolExecutor(max_workers=6) as ex:
        r_sched = list(ex.map(lambda pz: run_one("Other/bin/triwalk_v5", pz, ["--sched-only", "--seed", "42"]), hard10))
    valid_sched = sum(1 for x in r_sched if x["ok"] and x["status"].startswith("R("))
    for x in r_sched:
        print(f"  {x['id']}: len={x['old']}->{x['new']} rc={x['rc']} ok={x['ok']} status={x['status']} err={x['stderr']}", flush=True)
    print(f"TEST 1 SUMMARY: {valid_sched}/{len(hard10)} valid scheduled programs", flush=True)

    print("\n=== TEST 2: A/B 20s/puz (6 mult + 6 indep) triwalk_v5 (--spare 32) vs triwalk_v3 ===", flush=True)
    m6 = sorted(by_fam["multiplicative"], key=lambda x: (-x["len"], x["id"]))[:6]
    i6 = by_fam["independent"][:6]
    ab_jobs = m6 + i6
    flags_v3 = ["--time", "20", "--seed", "777", "--pu0", "0.02", "--pu1", "0.00005", "--cycles", "2", "--max-up", "18", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35", "--verbose"]
    flags_v5 = ["--time", "20", "--seed", "777", "--spare", "32", "--shrink-every", "64", "--shrink-trials", "3", "--cycles", "2", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35", "--verbose"]

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        res_v3 = list(ex.map(lambda pz: run_one("Other/bin/triwalk_v3", pz, flags_v3), ab_jobs))
    t1 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        res_v5 = list(ex.map(lambda pz: run_one("Other/bin/triwalk_v5", pz, flags_v5), ab_jobs))
    t2 = time.time()

    print(f"  -- triwalk_v3 ({t1-t0:.1f}s) --", flush=True)
    for x in res_v3:
        print(f"  {x['id']} ({x['fam'][:4]}): {x['old']}->{x['new']} ok={x['ok']} | {x['stderr']}", flush=True)
    print(f"  -- triwalk_v5 spare=32 ({t2-t1:.1f}s) --", flush=True)
    for x in res_v5:
        print(f"  {x['id']} ({x['fam'][:4]}): {x['old']}->{x['new']} ok={x['ok']} | {x['stderr']}", flush=True)

    print("\n=== TEST 3: lns_p34 10s/puz (3 mult + 2 mixed + 1 indep) ===", flush=True)
    lns_jobs = m6[:3] + sorted(by_fam["mixed"], key=lambda x: (-x["len"], x["id"]))[:2] + i6[:1]
    flags_lns = ["--time", "10", "--seed", "123", "--slack", "2", "--pup", "0.02", "--verbose"]
    t3 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        res_lns = list(ex.map(lambda pz: run_one("Other/bin/lns_p34", pz, flags_lns), lns_jobs))
    t4 = time.time()
    print(f"  -- lns_p34 ({t4-t3:.1f}s) --", flush=True)
    for x in res_lns:
        print(f"  {x['id']} ({x['fam'][:4]}): {x['old']}->{x['new']} rc={x['rc']} ok={x['ok']} st={x['status']} | {x['stderr']}", flush=True)


if __name__ == "__main__":
    main()
