import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program

BIN_BILIN = "Other/bin/bilin_lns"
BIN_TRIWALK = "Other/bin/triwalk_v3"

PILOT_A_IDS = [
    # 4 independent 60b
    ("scored_0051", "indep_60b"),
    ("scored_0183", "indep_60b"),
    ("scored_0992", "indep_60b"),
    ("scored_0655", "indep_60b"),
    # 4 independent 50b
    ("scored_0647", "indep_50b"),
    ("scored_0001", "indep_50b"),
    ("scored_0004", "indep_50b"),
    ("scored_0352", "indep_50b"),
    # 4 mixed 60b
    ("scored_0369", "mixed_60b"),
    ("scored_0424", "mixed_60b"),
    ("scored_0251", "mixed_60b"),
    ("scored_0932", "mixed_60b"),
    # 2 shared 60b
    ("scored_0864", "shared_60b"),
    ("scored_0160", "shared_60b"),
    # 2 multiplicative
    ("scored_0433", "mult"),
    ("scored_0757", "mult"),
]

PILOT_B_IDS = [
    ("scored_0647", "indep_50b"),
    ("scored_0001", "indep_50b"),
    ("scored_0051", "indep_60b"),
    ("scored_0183", "indep_60b"),
    ("scored_0932", "mixed_60b"),
    ("scored_0369", "mixed_60b"),
]


def encode_bilin(pid, starts, targets, limit, regs, prog=None):
    lines = [
        f"P {pid} {limit} {regs} {len(starts)} " + " ".join(str(x) for x in starts),
        f"{len(targets)} " + " ".join(str(x) for x in targets),
    ]
    if prog is None:
        lines.append("G 0")
    else:
        lines.append(f"G {len(prog)}")
        lines.extend(f"{op} {i} {j} {d}" for op, i, j, d in prog)
    return "\n".join(lines) + "\n"


def encode_triwalk(pid, starts, targets, limit, regs, prog):
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    lines = [" ".join(s)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    return "\n".join(lines) + "\n"


def parse_triwalk_results(text):
    res = {}
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        ln = lines[k].split()
        if ln and ln[0] in ("R", "V"):
            pid, n = ln[1], int(ln[3])
            prog = []
            for t in range(n):
                op, i, j, d = lines[k + 1 + t].split()
                prog.append([op, int(i), int(j), int(d)])
            res[pid] = prog
            k += n + 1
        else:
            k += 1
    return res


def run_verify_sanity(puz_df, sub_df):
    test_ids = [pid for pid, _ in PILOT_A_IDS[:10]]
    inp = ""
    expected = {}
    for pid in test_ids:
        row = puz_df.loc[pid]
        starts = json.loads(row["starting_values"])
        targets = json.loads(row["targets"])
        limit = int(row["value_limit"])
        regs = int(row["registers"])
        prog = json.loads(sub_df.loc[pid, "program"])
        ok, info = validate_program(starts, targets, limit, regs, prog)
        assert ok, f"Python validator failed baseline {pid}: {info}"
        expected[pid] = info
        inp += encode_bilin(pid, starts, targets, limit, regs, prog)

    r = subprocess.run([BIN_BILIN, "--verify-only"], input=inp, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, f"verify-only failed: {r.stderr}"
    checked = 0
    for ln in r.stdout.splitlines():
        if not ln.startswith("VERIFY "):
            continue
        parts = ln.split()
        pid = parts[1]
        kv = dict(x.split("=", 1) for x in parts[2:])
        assert kv["ok"] == "1" and int(kv["len"]) == expected[pid], f"Mismatch on {pid}: {ln}"
        checked += 1
    assert checked == len(test_ids), f"Expected {len(test_ids)} verified, got {checked}"
    print(f"[Sanity] Verified {checked}/{len(test_ids)} puzzles cleanly (0 errors, exact match with validator.py).", flush=True)


def run_pilot_a(puz_df, sub_df):
    print("\n=== Pilot A: bilin_lns --mode lns (18s/puzzle, 2 workers) ===", flush=True)
    jobs = []
    for pid, grp in PILOT_A_IDS:
        row = puz_df.loc[pid]
        jobs.append({
            "id": pid,
            "grp": grp,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "prog": json.loads(sub_df.loc[pid, "program"]),
        })

    def one(pz):
        inp = encode_bilin(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], pz["prog"])
        r = subprocess.run(
            [BIN_BILIN, "--mode", "lns", "--time", "18", "--width", "8", "--max-r2", "500000", "--seed", "3301"],
            input=inp, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"bilin_lns error on {pz['id']}: {r.stderr}"
        res_line = None
        new_prog = None
        for ln in r.stdout.splitlines():
            if ln.startswith("RES "):
                res_line = ln.split()
            elif ln.startswith("PROG "):
                parts = ln.split(" ", 3)
                new_prog = json.loads(parts[3])
        assert res_line is not None, f"No RES output for {pz['id']}: {r.stdout}\n{r.stderr}"
        old_len = int(res_line[2])
        new_len = int(res_line[3])
        dag_w, reg_w, reg_rej = int(res_line[4]), int(res_line[5]), int(res_line[6])
        h0, h1, h2, h3, h4 = int(res_line[7]), int(res_line[8]), int(res_line[9]), int(res_line[10]), int(res_line[11])
        hub23 = int(res_line[12])
        dt = float(res_line[13])
        if new_prog is not None:
            ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], new_prog)
            assert ok and info == new_len, f"Invalid Pilot A win on {pz['id']}: ok={ok}, info={info}"
        return {
            "id": pz["id"], "grp": pz["grp"], "old": old_len, "new": new_len, "gain": old_len - new_len,
            "dag_w": dag_w, "reg_w": reg_w, "reg_rej": reg_rej,
            "lin": h0, "B1": h1, "B2": h2, "B3": h3, "B4": h4, "hub23": hub23, "dt": dt,
            "prog": new_prog,
        }

    with ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(one, jobs))

    wins = []
    tot_dag, tot_reg, tot_rej, tot_gain = 0, 0, 0, 0
    for r in rows:
        tot_dag += r["dag_w"]
        tot_reg += r["reg_w"]
        tot_rej += r["reg_rej"]
        tot_gain += r["gain"]
        print(
            f"  {r['id']} ({r['grp']:10s}): {r['old']:3d}->{r['new']:3d} (gain={r['gain']:+d}) "
            f"dag={r['dag_w']} reg={r['reg_w']} rej={r['reg_rej']} "
            f"[lin={r['lin']} B1={r['B1']} B2={r['B2']} B3={r['B3']} B4={r['B4']} hub23={r['hub23']}] ({r['dt']:.1f}s)",
            flush=True,
        )
        if r["gain"] > 0 and r["prog"] is not None:
            wins.append({"id": r["id"], "old_len": r["old"], "len": r["new"], "gain": r["gain"], "program": r["prog"]})

    Path("Other/pilot_m33_lns_wins.jsonl").write_text(
        "\n".join(json.dumps(w, separators=(",", ":")) for w in wins) + ("\n" if wins else ""),
        encoding="utf-8",
    )
    print(f"Pilot A Totals: gain={tot_gain:+d} across {len(wins)}/{len(rows)} puzzles | dag_wins={tot_dag}, reg_wins={tot_reg}, reg_rejects={tot_rej}", flush=True)


def run_pilot_b(puz_df, sub_df):
    print("\n=== Pilot B: bilin_lns --mode fresh (3 configs) + 30s triwalk_v3 polish (2 workers) ===", flush=True)
    jobs = []
    for pid, grp in PILOT_B_IDS:
        row = puz_df.loc[pid]
        jobs.append({
            "id": pid,
            "grp": grp,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "m32_len": len(json.loads(sub_df.loc[pid, "program"])),
        })

    configs = [
        ("ord3_k52", ["--width", "8", "--max-r2", "450000", "--order", "3", "--k0", "52"]),
        ("ord2_k56", ["--width", "8", "--max-r2", "450000", "--order", "2", "--k0", "56"]),
        ("ord1_k56", ["--width", "8", "--max-r2", "450000", "--order", "1", "--k0", "56"]),
    ]

    def one(pz):
        inp = encode_bilin(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], None)
        best_fresh = None
        best_cfg = None
        t0 = time.time()
        for cname, flags in configs:
            r = subprocess.run(
                [BIN_BILIN, "--mode", "fresh", "--seed", "3309"] + flags,
                input=inp, capture_output=True, text=True, timeout=60,
            )
            for ln in r.stdout.splitlines():
                if ln.startswith("PROG "):
                    parts = ln.split(" ", 3)
                    prog = json.loads(parts[3])
                    ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], prog)
                    if ok and (best_fresh is None or info < len(best_fresh)):
                        best_fresh = prog
                        best_cfg = cname
        fresh_dt = time.time() - t0
        fresh_len = len(best_fresh) if best_fresh is not None else -1

        polish_len = fresh_len
        polish_prog = best_fresh
        if best_fresh is not None:
            tinp = encode_triwalk(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], best_fresh)
            tr = subprocess.run(
                [BIN_TRIWALK, "--time", "30", "--seed", "777", "--pu0", "0.015", "--pu1", "0.0001", "--cycles", "4", "--xover-every", "12", "--max-up", "16", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"],
                input=tinp, capture_output=True, text=True, timeout=90,
            )
            parsed = parse_triwalk_results(tr.stdout)
            if pz["id"] in parsed:
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], parsed[pz["id"]])
                if ok and info < polish_len:
                    polish_len = info
                    polish_prog = parsed[pz["id"]]

        return {
            "id": pz["id"], "grp": pz["grp"], "m32": pz["m32_len"],
            "fresh": fresh_len, "cfg": best_cfg, "polish": polish_len,
            "ratio": (fresh_len / pz["m32_len"]) if fresh_len > 0 else 9.99,
            "p_ratio": (polish_len / pz["m32_len"]) if polish_len > 0 else 9.99,
            "dt": fresh_dt, "prog": polish_prog,
        }

    with ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(one, jobs))

    fresh_wins = []
    for r in rows:
        print(
            f"  {r['id']} ({r['grp']:10s}): fresh={r['fresh']:3d} ({r['ratio']:.3f}x, {r['cfg']}, {r['dt']:.1f}s) "
            f"-> +triwalk30s={r['polish']:3d} ({r['p_ratio']:.3f}x) vs m32={r['m32']:3d}",
            flush=True,
        )
        if 0 < r["polish"] < r["m32"] and r["prog"] is not None:
            fresh_wins.append({"id": r["id"], "old_len": r["m32"], "len": r["polish"], "gain": r["m32"] - r["polish"], "program": r["prog"]})

    Path("Other/pilot_m33_fresh_wins.jsonl").write_text(
        "\n".join(json.dumps(w, separators=(",", ":")) for w in fresh_wins) + ("\n" if fresh_wins else ""),
        encoding="utf-8",
    )


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    sub_df = pd.read_csv("Model/model32/submission.csv").set_index("id")
    run_verify_sanity(puz_df, sub_df)
    run_pilot_a(puz_df, sub_df)
    run_pilot_b(puz_df, sub_df)


if __name__ == "__main__":
    main()
