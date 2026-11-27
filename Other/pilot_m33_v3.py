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

P6_IDS = [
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


def encode_triwalk(pid, starts, targets, limit, regs, prog, alts=None):
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    lines = [" ".join(s)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    if alts:
        for ap in alts:
            lines.append(f"A {pid} {len(ap)}")
            lines.extend(f"{op} {i} {j} {d}" for op, i, j, d in ap)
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


def run_part1_fresh(puz_df, sub_df, wins_list):
    print("\n=== Part 1: bilin_wide --mode fresh (3 configs, max_r2=5M) + 60s triwalk_v3 Direct & Hybrid XO (2 workers) ===", flush=True)
    jobs = []
    for pid, grp in P6_IDS:
        row = puz_df.loc[pid]
        jobs.append({
            "id": pid, "grp": grp,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "m32_prog": json.loads(sub_df.loc[pid, "program"]),
            "m32": len(json.loads(sub_df.loc[pid, "program"])),
        })

    configs = [
        ("r110_a16_chp", ["--width", "12", "--max-r0", "110", "--max-r2", "5000000", "--alpha", "0.16", "--order-mode", "cheapest"]),
        ("r140_a18_chp", ["--width", "12", "--max-r0", "140", "--max-r2", "5000000", "--alpha", "0.18", "--order-mode", "cheapest"]),
        ("r160_a15_eff", ["--width", "12", "--max-r0", "160", "--max-r2", "5000000", "--alpha", "0.15", "--order-mode", "eff"]),
    ]

    def one(pz):
        inp = encode_bilin(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], None)
        best_fresh = None
        best_dag = -1
        best_remat = 0
        best_cfg = None
        cfg_summary = []
        t0 = time.time()
        for cname, flags in configs:
            r = subprocess.run(
                [BIN_WIDE, "--mode", "fresh", "--seed", "3501"] + flags,
                input=inp, capture_output=True, text=True, timeout=240,
            )
            assert r.returncode == 0, f"fresh crashed on {pz['id']} ({cname}): {r.stderr}"
            res_line, f_prog = None, None
            for ln in r.stdout.splitlines():
                if ln.startswith("RES "):
                    res_line = ln.split()
                elif ln.startswith("PROG "):
                    f_prog = json.loads(ln.split(" ", 3)[3])
            assert res_line is not None, f"Missing RES on {pz['id']} ({cname})"
            f_len = int(res_line[3])
            dag_n = int(res_line[4])
            remat_u = int(res_line[5])
            if f_prog is not None:
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], f_prog)
                assert ok and info == f_len, f"Invalid fresh on {pz['id']}: ok={ok}, info={info}"
                cfg_summary.append(f"{cname}={f_len}(d{dag_n})")
                if best_fresh is None or f_len < len(best_fresh):
                    best_fresh, best_dag, best_remat, best_cfg = f_prog, dag_n, remat_u, cname
            else:
                cfg_summary.append(f"{cname}=-1(d{dag_n})")
        fresh_dt = time.time() - t0
        fresh_len = len(best_fresh) if best_fresh is not None else -1

        dir_len, dir_prog = fresh_len, best_fresh
        xo_len, xo_prog = pz["m32"], None
        if best_fresh is not None:
            # 1) Direct fresh -> triwalk_v3 60s polish
            tinp1 = encode_triwalk(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], best_fresh)
            tr1 = subprocess.run(
                [BIN_TRIWALK, "--time", "60", "--seed", "801", "--pu0", "0.015", "--pu1", "0.0001", "--cycles", "4", "--xover-every", "12", "--max-up", "16", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"],
                input=tinp1, capture_output=True, text=True, timeout=120,
            )
            p1 = parse_triwalk_results(tr1.stdout)
            if pz["id"] in p1:
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], p1[pz["id"]])
                if ok and info < dir_len:
                    dir_len, dir_prog = info, p1[pz["id"]]

            # 2) Hybrid crossover: m32 primary + fresh as A lineage alt
            tinp2 = encode_triwalk(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], pz["m32_prog"], [best_fresh])
            tr2 = subprocess.run(
                [BIN_TRIWALK, "--time", "60", "--seed", "802", "--pu0", "0.015", "--pu1", "0.0001", "--cycles", "4", "--xover-every", "10", "--max-up", "16", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"],
                input=tinp2, capture_output=True, text=True, timeout=120,
            )
            p2 = parse_triwalk_results(tr2.stdout)
            if pz["id"] in p2:
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], p2[pz["id"]])
                if ok and info < xo_len:
                    xo_len, xo_prog = info, p2[pz["id"]]

        return {
            "id": pz["id"], "grp": pz["grp"], "m32": pz["m32"],
            "fresh": fresh_len, "dag": best_dag, "remat": best_remat, "cfg": best_cfg,
            "dir": dir_len, "xo": xo_len, "dt": fresh_dt,
            "cfgs": ", ".join(cfg_summary), "dir_prog": dir_prog, "xo_prog": xo_prog,
        }

    with ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(one, jobs))

    for r in rows:
        print(
            f"  {r['id']} ({r['grp']:10s}): m32={r['m32']:3d} | fresh={r['fresh']:3d} (dag={r['dag']}, remat={r['remat']}, {r['cfg']}, {r['dt']:.1f}s) "
            f"| fresh+tri60={r['dir']:3d} | m32+fresh_xo60={r['xo']:3d} | [{r['cfgs']}]",
            flush=True,
        )
        if 0 < r["dir"] < r["m32"] and r["dir_prog"] is not None:
            wins_list.append({"id": r["id"], "src": "fresh_direct", "old_len": r["m32"], "len": r["dir"], "gain": r["m32"] - r["dir"], "program": r["dir_prog"]})
        if 0 < r["xo"] < r["m32"] and r["xo_prog"] is not None:
            wins_list.append({"id": r["id"], "src": "fresh_xo", "old_len": r["m32"], "len": r["xo"], "gain": r["m32"] - r["xo"], "program": r["xo_prog"]})


def run_part2_suffix(puz_df, sub_df, wins_list):
    print("\n=== Part 2: bilin_wide --mode suffix (cuts 0.45,0.60,0.75,0.85, max_r0=180, max_r2=5M) ===", flush=True)
    jobs = []
    for pid, grp in P6_IDS:
        row = puz_df.loc[pid]
        jobs.append({
            "id": pid, "grp": grp,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "prog": json.loads(sub_df.loc[pid, "program"]),
            "m32": len(json.loads(sub_df.loc[pid, "program"])),
        })

    def one(pz):
        inp = encode_bilin(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], pz["prog"])
        r = subprocess.run(
            [BIN_WIDE, "--mode", "suffix", "--cuts", "0.45,0.60,0.75,0.85", "--width", "12", "--max-r0", "180", "--max-r2", "5000000", "--alpha", "0.18", "--order-mode", "cheapest", "--seed", "3502", "--emit-always"],
            input=inp, capture_output=True, text=True, timeout=300,
        )
        assert r.returncode == 0, f"suffix failed on {pz['id']}: {r.stderr}"
        res_line, suf_prog = None, None
        for ln in r.stdout.splitlines():
            if ln.startswith("RES "):
                res_line = ln.split()
            elif ln.startswith("PROG "):
                suf_prog = json.loads(ln.split(" ", 3)[3])
        assert res_line is not None, f"Missing RES on {pz['id']}"
        old_l, suf_l = int(res_line[2]), int(res_line[3])
        dag_n, cut_pct, remat_u = int(res_line[4]), int(res_line[5]), int(res_line[6])
        h0, h1, h2, h3, h4 = [int(res_line[k]) for k in range(7, 12)]
        dt = float(res_line[12])

        pol_l, pol_prog = suf_l, suf_prog
        if suf_prog is not None:
            ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], suf_prog)
            assert ok and info == suf_l, f"Invalid suffix on {pz['id']}: ok={ok}, info={info}"
            if suf_l <= old_l + 6:
                tinp = encode_triwalk(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], suf_prog)
                tr = subprocess.run(
                    [BIN_TRIWALK, "--time", "30", "--seed", "803", "--pu0", "0.015", "--pu1", "0.0001", "--cycles", "4", "--xover-every", "12", "--max-up", "16", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"],
                    input=tinp, capture_output=True, text=True, timeout=90,
                )
                parsed = parse_triwalk_results(tr.stdout)
                if pz["id"] in parsed:
                    ok2, info2 = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], parsed[pz["id"]])
                    if ok2 and info2 < pol_l:
                        pol_l, pol_prog = info2, parsed[pz["id"]]
        return {
            "id": pz["id"], "grp": pz["grp"], "m32": old_l, "suf": suf_l, "dag": dag_n,
            "cut": cut_pct, "remat": remat_u, "pol": pol_l,
            "lin": h0, "B1": h1, "B2": h2, "B3": h3, "B4": h4, "dt": dt, "prog": pol_prog,
        }

    with ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(one, jobs))

    for r in rows:
        extra = f" -> +tri30={r['pol']}" if r["pol"] != r["suf"] else ""
        print(
            f"  {r['id']} ({r['grp']:10s}): m32={r['m32']:3d} | suffix={r['suf']:3d} (dag={r['dag']}, cut={r['cut']}%, remat={r['remat']}){extra} "
            f"[lin={r['lin']} B1={r['B1']} B2={r['B2']} B3={r['B3']} B4={r['B4']}] ({r['dt']:.1f}s)",
            flush=True,
        )
        if 0 < r["pol"] < r["m32"] and r["prog"] is not None:
            wins_list.append({"id": r["id"], "src": "suffix_polish", "old_len": r["m32"], "len": r["pol"], "gain": r["m32"] - r["pol"], "program": r["prog"]})


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    sub_df = pd.read_csv("Model/model32/submission.csv").set_index("id")
    wins_list = []
    run_part1_fresh(puz_df, sub_df, wins_list)
    run_part2_suffix(puz_df, sub_df, wins_list)
    Path("Other/pilot_m33_v3_wins.jsonl").write_text(
        "\n".join(json.dumps(w, separators=(",", ":")) for w in wins_list) + ("\n" if wins_list else ""),
        encoding="utf-8",
    )
    print(f"\nSaved {len(wins_list)} strict wins -> Other/pilot_m33_v3_wins.jsonl", flush=True)


if __name__ == "__main__":
    main()
