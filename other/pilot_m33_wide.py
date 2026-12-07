import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program

BIN_WIDE = "Other/bin/bilin_wide"
BIN_TRIWALK = "Other/bin/triwalk_v3"

TEST8_IDS = [
    ("scored_0647", "indep_50b"),
    ("scored_0001", "indep_50b"),
    ("scored_0051", "indep_60b"),
    ("scored_0183", "indep_60b"),
    ("scored_0932", "mixed_60b"),
    ("scored_0369", "mixed_60b"),
    ("scored_0864", "shared_60b"),
    ("scored_0433", "mult"),
]

FRESH4_IDS = [
    ("scored_0647", "indep_50b"),
    ("scored_0001", "indep_50b"),
    ("scored_0051", "indep_60b"),
    ("scored_0932", "mixed_60b"),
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


def run_sanity(puz_df, sub_df):
    test_ids = [pid for pid, _ in TEST8_IDS[:5]]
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
        assert ok, f"validator.py failed baseline {pid}: {info}"
        expected[pid] = info
        inp += encode_bilin(pid, starts, targets, limit, regs, prog)

    r = subprocess.run([BIN_WIDE, "--verify-only", "--test-remat"], input=inp, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"verify-only failed: {r.stderr}"
    checked = 0
    for ln in r.stdout.splitlines():
        if not ln.startswith("VERIFY "):
            continue
        parts = ln.split()
        pid = parts[1]
        kv = dict(x.split("=", 1) for x in parts[2:])
        assert kv["ok"] == "1" and int(kv["len"]) == expected[pid], f"Mismatch on {pid}: {ln}"
        assert kv["remat_ok"] == "1", f"belady_remat_compile failed on {pid}: {ln}"
        checked += 1
    assert checked == len(test_ids), f"Expected {len(test_ids)}, got {checked}"
    print(f"[Sanity] Verified {checked}/{len(test_ids)} puzzles cleanly (ok=1, remat_ok=1).", flush=True)


def run_test1_lns(puz_df, sub_df, wins_list):
    print("\n=== Test 1: bilin_wide --mode lns (max_r0=180, max_r2=4M, 30s/puz, 2 workers) ===", flush=True)
    jobs = []
    for pid, grp in TEST8_IDS:
        row = puz_df.loc[pid]
        jobs.append({
            "id": pid, "grp": grp,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "prog": json.loads(sub_df.loc[pid, "program"]),
        })

    def one(pz):
        inp = encode_bilin(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], pz["prog"])
        r = subprocess.run(
            [BIN_WIDE, "--mode", "lns", "--time", "30", "--width", "10", "--max-r0", "180", "--max-r2", "4000000", "--seed", "3401"],
            input=inp, capture_output=True, text=True, timeout=120,
        )
        assert r.returncode == 0, f"Test1 failed {pz['id']}: {r.stderr}"
        res_line, new_prog = None, None
        for ln in r.stdout.splitlines():
            if ln.startswith("RES "):
                res_line = ln.split()
            elif ln.startswith("PROG "):
                new_prog = json.loads(ln.split(" ", 3)[3])
        assert res_line is not None, f"Missing RES on {pz['id']}: {r.stdout}"
        old_l, new_l = int(res_line[2]), int(res_line[3])
        dag_w, reg_w, reg_rej = int(res_line[4]), int(res_line[5]), int(res_line[6])
        h0, h1, h2, h3, h4, hub23 = [int(res_line[k]) for k in range(7, 13)]
        dt = float(res_line[13])
        if new_prog is not None:
            ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], new_prog)
            assert ok and info == new_l, f"Invalid Test1 win on {pz['id']}: ok={ok} info={info}"
        return {
            "id": pz["id"], "grp": pz["grp"], "old": old_l, "new": new_l, "gain": old_l - new_l,
            "dag_w": dag_w, "reg_w": reg_w, "reg_rej": reg_rej,
            "lin": h0, "B1": h1, "B2": h2, "B3": h3, "B4": h4, "hub23": hub23, "dt": dt, "prog": new_prog,
        }

    with ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(one, jobs))

    tot_dag, tot_reg, tot_rej, tot_gain = 0, 0, 0, 0
    for r in rows:
        tot_dag += r["dag_w"]; tot_reg += r["reg_w"]; tot_rej += r["reg_rej"]; tot_gain += r["gain"]
        print(
            f"  {r['id']} ({r['grp']:10s}): {r['old']:3d}->{r['new']:3d} (gain={r['gain']:+d}) "
            f"dag={r['dag_w']} reg={r['reg_w']} rej={r['reg_rej']} "
            f"[lin={r['lin']} B1={r['B1']} B2={r['B2']} B3={r['B3']} B4={r['B4']} hub23={r['hub23']}] ({r['dt']:.1f}s)",
            flush=True,
        )
        if r["gain"] > 0 and r["prog"] is not None:
            wins_list.append({"id": r["id"], "src": "test1_lns", "old_len": r["old"], "len": r["new"], "gain": r["gain"], "program": r["prog"]})
    print(f"Test 1 Totals: gain={tot_gain:+d} | dag_wins={tot_dag}, reg_wins={tot_reg}, reg_rejects={tot_rej}", flush=True)


def run_test2_suffix(puz_df, sub_df, wins_list):
    print("\n=== Test 2: bilin_wide --mode suffix (cuts 0.45,0.60,0.75, max_r0=180, max_r2=4M, +30s triwalk if <=old+4, 2 workers) ===", flush=True)
    jobs = []
    for pid, grp in TEST8_IDS:
        row = puz_df.loc[pid]
        jobs.append({
            "id": pid, "grp": grp,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "prog": json.loads(sub_df.loc[pid, "program"]),
        })

    def one(pz):
        inp = encode_bilin(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], pz["prog"])
        r = subprocess.run(
            [BIN_WIDE, "--mode", "suffix", "--cuts", "0.45,0.60,0.75", "--width", "12", "--max-r0", "180", "--max-r2", "4000000", "--seed", "3402"],
            input=inp, capture_output=True, text=True, timeout=180,
        )
        assert r.returncode == 0, f"Test2 failed {pz['id']}: {r.stderr}"
        res_line, suf_prog = None, None
        for ln in r.stdout.splitlines():
            if ln.startswith("RES "):
                res_line = ln.split()
            elif ln.startswith("PROG "):
                suf_prog = json.loads(ln.split(" ", 3)[3])
        assert res_line is not None, f"Missing RES on {pz['id']}: {r.stdout}"
        old_l, suf_l = int(res_line[2]), int(res_line[3])
        cut_pct, remat_u = int(res_line[4]), int(res_line[5])
        h0, h1, h2, h3, h4 = [int(res_line[k]) for k in range(6, 11)]
        dt = float(res_line[11])

        pol_l, pol_prog = suf_l, suf_prog
        if suf_prog is not None:
            ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], suf_prog)
            assert ok and info == suf_l, f"Invalid Test2 suffix on {pz['id']}: ok={ok} info={info}"
            if suf_l <= old_l + 4:
                tinp = encode_triwalk(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], suf_prog)
                tr = subprocess.run(
                    [BIN_TRIWALK, "--time", "30", "--seed", "778", "--pu0", "0.015", "--pu1", "0.0001", "--cycles", "4", "--xover-every", "12", "--max-up", "16", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"],
                    input=tinp, capture_output=True, text=True, timeout=90,
                )
                parsed = parse_triwalk_results(tr.stdout)
                if pz["id"] in parsed:
                    ok2, info2 = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], parsed[pz["id"]])
                    if ok2 and info2 < pol_l:
                        pol_l, pol_prog = info2, parsed[pz["id"]]
        return {
            "id": pz["id"], "grp": pz["grp"], "old": old_l, "suf": suf_l, "pol": pol_l,
            "cut": cut_pct, "remat": remat_u,
            "lin": h0, "B1": h1, "B2": h2, "B3": h3, "B4": h4, "dt": dt, "prog": pol_prog,
        }

    with ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(one, jobs))

    for r in rows:
        extra = f" -> +triwalk30s={r['pol']}" if r["pol"] != r["suf"] else ""
        print(
            f"  {r['id']} ({r['grp']:10s}): m32={r['old']:3d} | suffix={r['suf']:3d} (cut={r['cut']}%, remat={r['remat']}){extra} "
            f"[lin={r['lin']} B1={r['B1']} B2={r['B2']} B3={r['B3']} B4={r['B4']}] ({r['dt']:.1f}s)",
            flush=True,
        )
        if 0 < r["pol"] < r["old"] and r["prog"] is not None:
            wins_list.append({"id": r["id"], "src": "test2_suffix", "old_len": r["old"], "len": r["pol"], "gain": r["old"] - r["pol"], "program": r["prog"]})


def run_test3_fresh(puz_df, sub_df, wins_list):
    print("\n=== Test 3: bilin_wide --mode fresh (max_r0=140, max_r2=4M, width=12, cheapest-next, 2 workers) ===", flush=True)
    jobs = []
    for pid, grp in FRESH4_IDS:
        row = puz_df.loc[pid]
        jobs.append({
            "id": pid, "grp": grp,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "m32": len(json.loads(sub_df.loc[pid, "program"])),
        })

    def one(pz):
        inp = encode_bilin(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], None)
        r = subprocess.run(
            [BIN_WIDE, "--mode", "fresh", "--width", "12", "--max-r0", "140", "--max-r2", "4000000", "--seed", "3403"],
            input=inp, capture_output=True, text=True, timeout=180,
        )
        assert r.returncode == 0, f"Test3 failed {pz['id']}: {r.stderr}"
        res_line, f_prog = None, None
        for ln in r.stdout.splitlines():
            if ln.startswith("RES "):
                res_line = ln.split()
            elif ln.startswith("PROG "):
                f_prog = json.loads(ln.split(" ", 3)[3])
        assert res_line is not None, f"Missing RES on {pz['id']}: {r.stdout}"
        f_len, remat_u = int(res_line[3]), int(res_line[4])
        h0, h1, h2, h3, h4 = [int(res_line[k]) for k in range(5, 10)]
        dt = float(res_line[10])
        if f_prog is not None:
            ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], f_prog)
            assert ok and info == f_len, f"Invalid Test3 fresh on {pz['id']}: ok={ok} info={info}"
        return {
            "id": pz["id"], "grp": pz["grp"], "m32": pz["m32"], "fresh": f_len, "remat": remat_u,
            "lin": h0, "B1": h1, "B2": h2, "B3": h3, "B4": h4, "dt": dt, "prog": f_prog,
        }

    with ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(one, jobs))

    for r in rows:
        ratio = (r["fresh"] / r["m32"]) if r["fresh"] > 0 else 9.99
        print(
            f"  {r['id']} ({r['grp']:10s}): fresh={r['fresh']:3d} ({ratio:.3f}x, remat={r['remat']}) vs m32={r['m32']:3d} "
            f"[lin={r['lin']} B1={r['B1']} B2={r['B2']} B3={r['B3']} B4={r['B4']}] ({r['dt']:.1f}s)",
            flush=True,
        )
        if 0 < r["fresh"] < r["m32"] and r["prog"] is not None:
            wins_list.append({"id": r["id"], "src": "test3_fresh", "old_len": r["m32"], "len": r["fresh"], "gain": r["m32"] - r["fresh"], "program": r["prog"]})


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    sub_df = pd.read_csv("Model/model32/submission.csv").set_index("id")
    wins_list = []
    run_sanity(puz_df, sub_df)
    run_test1_lns(puz_df, sub_df, wins_list)
    run_test2_suffix(puz_df, sub_df, wins_list)
    run_test3_fresh(puz_df, sub_df, wins_list)
    Path("Other/pilot_m33_wide_wins.jsonl").write_text(
        "\n".join(json.dumps(w, separators=(",", ":")) for w in wins_list) + ("\n" if wins_list else ""),
        encoding="utf-8",
    )
    print(f"\nSaved {len(wins_list)} total strict wins -> Other/pilot_m33_wide_wins.jsonl", flush=True)


if __name__ == "__main__":
    main()
