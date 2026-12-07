import collections
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "other")
from env_loader import load_env
from validator import validate_program

KBIN = "/home/ai3/.venv_santa/bin/kaggle"
DS_SLUG = "santa-2026-m49-cpu-bundle"

ACCOUNTS = [
    {
        "env_key": "KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org",
        "user": "krittanutsomtuas",
        "group": "wja",
        "desc": "Seeded WJ Cycle (anneal/inc/rot/quartet, ops>=85)",
        "seed_base": 4910000,
    },
    {
        "env_key": "KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org",
        "user": "actuarialtutor",
        "group": "wjb",
        "desc": "Deep Seeded WJ Sniper (top 360 high-excess & multi-lineage)",
        "seed_base": 4920000,
    },
    {
        "env_key": "KAGGLE_API_KEY_aikayui@actuarialtutor.org",
        "user": "aikayui",
        "group": "hyp",
        "desc": "Hybrid/Low-Jaccard HYPERWALK + triwalk_v8 (top 300)",
        "seed_base": 4930000,
    },
    {
        "env_key": "KAGGLE_API_KEY_anthonysean@actuarialtutor.org",
        "user": "anthonysean",
        "group": "rbw",
        "desc": "RB-WRS (time=45s, maxk=10, beam=28) + WJ polish (top 450)",
        "seed_base": 4940000,
    },
]

RUNNER_TMPL = r'''import collections
import json
import os
import random
import shutil
import subprocess
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SHARD_ID = {shard_id}
N_SHARDS = 3
GROUP_MODE = {group!r}
SEED_BASE = {seed_base}
WALL_BUDGET = 8400.0  # 2.33 hours

WORK = Path("/kaggle/working")
BIN = Path("/tmp/m49_cpu_bin")
BIN.mkdir(parents=True, exist_ok=True)
SRC = Path("/tmp/m49_cpu_src")
SRC.mkdir(parents=True, exist_ok=True)


def find_file(name):
    for root in (Path("/tmp/m49_cpu_bundle"), Path("/kaggle/input")):
        if root.exists():
            hits = sorted(root.rglob(name))
            if hits:
                return hits[0]
    raise FileNotFoundError(name)


def validate_program(starts, targets, limit, regs_cnt, prog):
    if not isinstance(prog, list) or len(prog) > 4096:
        return False, "len"
    regs = [None] * regs_cnt
    for i, v in enumerate(starts):
        regs[i] = int(v)
    seen = set(int(v) for v in starts)
    tset = set(int(t) for t in targets)
    for ins in prog:
        if not (isinstance(ins, list) and len(ins) == 4):
            return False, "fmt"
        op, i, j, d = ins
        if not (0 <= i < regs_cnt and 0 <= j < regs_cnt and 0 <= d < regs_cnt):
            return False, "oob"
        a, b = regs[i], regs[j]
        if a is None or b is None:
            return False, "uninit"
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            if b == 0 or a % b != 0:
                return False, "div"
            v = a // b
        else:
            return False, "op"
        if v < 1 or v > limit:
            return False, "range"
        regs[d] = v
        seen.add(v)
    if not tset.issubset(seen):
        return False, "missing"
    return True, len(prog)


def compile_sources():
    tgz_hits = sorted(Path("/kaggle/input").rglob("bundle.tar.gz"))
    if tgz_hits:
        b_ext = Path("/tmp/m49_cpu_bundle")
        b_ext.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz_hits[0], "r:gz") as tf:
            tf.extractall(b_ext)
    wj_dir = SRC / "wj"
    wj_dir.mkdir(exist_ok=True)
    for fn in (
        "common.inc", "compact.inc", "cross.inc", "neutral.inc", "states.inc",
        "cache_lookup.inc", "cache_perturb.inc", "fast_perturb.inc",
        "recipe_lookup.inc", "main.inc",
        "anneal_seeded.cpp", "incremental_seeded.cpp", "compact_rotate.cpp", "quartet.cpp",
    ):
        shutil.copyfile(find_file(fn), wj_dir / fn)

    for cpp, outn in (
        ("anneal_seeded.cpp", "wj_anneal_seeded"),
        ("incremental_seeded.cpp", "wj_incremental_seeded"),
        ("compact_rotate.cpp", "wj_compact_rotate"),
        ("quartet.cpp", "wj_quartet"),
    ):
        subprocess.run(["g++", "-O3", "-std=c++20", "-I", str(wj_dir), str(wj_dir / cpp), "-o", str(BIN / outn)], check=True)

    shutil.copyfile(find_file("gpjw_engine_ts.hpp"), SRC / "gpjw_engine_ts.hpp")
    for fn in ("hyperwalk.cpp", "rb_wrs.cpp", "triwalk_v8.cpp"):
        shutil.copyfile(find_file(fn), SRC / fn)
    for cpp, outn in (
        ("hyperwalk.cpp", "hyperwalk"),
        ("rb_wrs.cpp", "rb_wrs"),
        ("triwalk_v8.cpp", "triwalk_v8"),
    ):
        subprocess.run(["g++", "-O3", "-std=c++20", "-I", str(SRC), str(SRC / cpp), "-o", str(BIN / outn)], check=True)


def encode_p_block(pid, starts, targets, limit, regs, prog, alts=None):
    lines = [" ".join(["P", pid, str(len(starts))] + [str(x) for x in starts] + [str(len(targets))] + [str(x) for x in targets] + [str(limit), str(regs), str(len(prog))])]
    lines.extend(f"{{op}} {{i}} {{j}} {{d}}" for op, i, j, d in prog)
    if alts:
        for ap in alts:
            lines.append(f"A {{pid}} {{len(ap)}}")
            lines.extend(f"{{op}} {{i}} {{j}} {{d}}" for op, i, j, d in ap)
    return "\n".join(lines) + "\n"


def parse_r_blocks(txt):
    out = []
    lines = txt.splitlines()
    k = 0
    while k < len(lines):
        toks = lines[k].split()
        if len(toks) >= 4 and toks[0] in ("R", "V"):
            pid = toks[1]
            n = int(toks[3])
            pr = []
            for ln in lines[k + 1 : k + 1 + n]:
                sp = ln.split()
                if len(sp) == 4:
                    pr.append([sp[0], int(sp[1]), int(sp[2]), int(sp[3])])
            if len(pr) == n:
                out.append((toks[0], pid, pr))
            k += n + 1
        else:
            k += 1
    return out


def extract_vset(starts, prog, regs_cnt):
    regs = list(starts) + [0] * (regs_cnt - len(starts))
    seen = set(starts)
    out = []
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = v
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def main():
    t0 = time.time()
    deadline = t0 + WALL_BUDGET
    print(f"=== S26 M49 CPU FLEET group={{GROUP_MODE}} shard={{SHARD_ID}}/{{N_SHARDS}} cpus={{os.cpu_count()}} ===", flush=True)
    compile_sources()
    print(f"Compiled all 7 C++20 solvers in {{time.time()-t0:.1f}}s", flush=True)

    puz_df = pd.read_csv(find_file("puzzles.csv")).set_index("id")
    best_df = pd.read_csv(find_file("best.csv")).set_index("id")
    fams = json.loads(find_file("families.json").read_text())

    pinfo = {{}}
    progs = {{}}
    for pid in puz_df.index:
        r = puz_df.loc[pid]
        pinfo[pid] = {{
            "starts": json.loads(r["starting_values"]),
            "targets": json.loads(r["targets"]),
            "limit": int(r["value_limit"]),
            "regs": int(r["registers"]),
            "fam": fams[pid],
        }}
        progs[pid] = json.loads(best_df.loc[pid, "program"])

    seeds_pool = collections.defaultdict(list)
    seen_str = collections.defaultdict(set)
    hyb_pids = set()
    for pid, pr in progs.items():
        seen_str[pid].add(json.dumps(pr, separators=(",", ":")))

    for ln in open(find_file("seeds_bank.jsonl"), "r", encoding="utf-8"):
        if not ln.strip():
            continue
        d = json.loads(ln)
        pid = d["id"]
        pr = d["program"]
        if pid not in pinfo or len(pr) > len(progs[pid]) + 3:
            continue
        ok, _ = validate_program(pinfo[pid]["starts"], pinfo[pid]["targets"], pinfo[pid]["limit"], pinfo[pid]["regs"], pr)
        if not ok:
            continue
        ks = json.dumps(pr, separators=(",", ":"))
        if ks not in seen_str[pid]:
            seen_str[pid].add(ks)
            seeds_pool[pid].append(pr)
        if d.get("hybrid"):
            hyb_pids.add(pid)

    # Priority ordering matching strategy
    rows = []
    for pid, inf in pinfo.items():
        ops = len(progs[pid])
        nt = max(1, len(inf["targets"]))
        med_b = float(np.median([int(t).bit_length() for t in inf["targets"]]))
        rows.append({{"pid": pid, "fam": inf["fam"], "ops": ops, "nt": nt, "opt": ops / nt, "b_bin": (med_b // 6) * 6}})
    df = pd.DataFrame(rows)
    df["med_opt"] = df.groupby(["fam", "b_bin"])["opt"].transform("median")
    df["excess"] = (df["opt"] - df["med_opt"]) * df["nt"]
    df["prio"] = df["excess"] + 0.05 * df["ops"] + np.where(df["fam"].isin(["independent", "mixed", "shared"]), 4.0, 0.0)
    df = df.sort_values("prio", ascending=False)

    if GROUP_MODE == "wja":
        cand_pids = list(df[df["ops"] >= 85]["pid"])
    elif GROUP_MODE == "wjb":
        cand_pids = [pid for pid in df["pid"] if len(seeds_pool[pid]) >= 1 or len(progs[pid]) >= 120][:360]
    elif GROUP_MODE == "hyp":
        hyp_first = [pid for pid in df["pid"] if pid in hyb_pids]
        rest = [pid for pid in df["pid"] if pid not in hyb_pids and len(seeds_pool[pid]) >= 1]
        cand_pids = (hyp_first + rest)[:300]
    else:  # rbw
        cand_pids = [pid for pid in df["pid"] if len(progs[pid]) >= 95][:450]

    my_pids = [pid for i, pid in enumerate(cand_pids) if i % N_SHARDS == SHARD_ID]
    print(f"Assigned {{len(my_pids)}} puzzles to this shard (from {{len(cand_pids)}} total)", flush=True)

    lock = threading.Lock()
    wins_f = open(WORK / "wins.jsonl", "a", encoding="utf-8")
    alts_f = open(WORK / "alts.jsonl", "a", encoding="utf-8")
    stats = collections.Counter()

    def record_win(pid, pr, tag):
        inf = pinfo[pid]
        ok, info = validate_program(inf["starts"], inf["targets"], inf["limit"], inf["regs"], pr)
        if not ok:
            stats["invalid"] += 1
            return
        with lock:
            old_n = len(progs[pid])
            if info >= old_n:
                return
            progs[pid] = pr
            stats["wins"] += 1
            stats["gain"] += (old_n - info)
            ks = json.dumps(pr, separators=(",", ":"))
            if ks not in seen_str[pid]:
                seen_str[pid].add(ks)
                seeds_pool[pid].insert(0, pr)
            wins_f.write(json.dumps({{"id": pid, "old": old_n, "len": info, "tag": f"{{GROUP_MODE}}_{{tag}}", "program": pr}}, separators=(",", ":")) + "\n")
            wins_f.flush()
            print(f"  [WIN -{{old_n-info}}] {{pid}}: {{old_n}}->{{info}} ({{tag}}) | tot_gain={{stats['gain']}} dt={{time.time()-t0:.0f}}s", flush=True)

    def record_alt(pid, pr):
        inf = pinfo[pid]
        ok, info = validate_program(inf["starts"], inf["targets"], inf["limit"], inf["regs"], pr)
        if not ok:
            return
        with lock:
            if info > len(progs[pid]) + 2:
                return
            ks = json.dumps(pr, separators=(",", ":"))
            if ks in seen_str[pid]:
                return
            seen_str[pid].add(ks)
            if len(seeds_pool[pid]) < 12:
                seeds_pool[pid].append(pr)
            stats["alts"] += 1
            alts_f.write(json.dumps({{"id": pid, "len": info, "program": pr}}, separators=(",", ":")) + "\n")
            alts_f.flush()

    def run_wj_batch(exe_name, rounds, batch, start_var, cyc):
        if time.time() >= deadline:
            return
        lines = [str(len(batch))]
        for idx, pid in enumerate(batch):
            inf = pinfo[pid]
            best_p = progs[pid]
            alts = [ap for ap in seeds_pool.get(pid, []) if ap != best_p and len(ap) <= len(best_p) + 3][:6]
            tapes = [best_p] + alts
            if start_var and alts:
                alt = alts[(cyc + idx) % len(alts)]
                tapes = [alt, best_p] + [t for t in alts if t is not alt]
            uniq_t = sorted(set(inf["targets"]))
            sd = (SEED_BASE + SHARD_ID * 10007 + cyc * 99991 + int(pid.split("_")[1]) + idx * 37) % (2**31)
            lines.append(f"{{inf['limit']}} {{inf['regs']}} {{rounds}} 0 {{sd}}")
            lines.append(" ".join(map(str, [len(inf["starts"])] + inf["starts"])))
            lines.append(" ".join(map(str, [len(uniq_t)] + uniq_t)))
            lines.append(str(len(tapes)))
            for t in tapes:
                lines.append(str(len(t)))
                for op, a, b, d in t:
                    lines.append(f"{{op}} {{a}} {{b}} {{d}}")
        inp = "\n".join(lines) + "\n"
        try:
            cp = subprocess.run([str(BIN / exe_name)], input=inp, capture_output=True, text=True, timeout=360)
        except Exception:
            stats["err"] += 1
            return
        for pid, ln in zip(batch, cp.stdout.splitlines()):
            tok = ln.split()
            if not tok:
                continue
            try:
                n_ops = int(tok[0])
                pr = [[tok[i], int(tok[i + 1]), int(tok[i + 2]), int(tok[i + 3])] for i in range(1, 1 + 4 * n_ops, 4)]
            except Exception:
                continue
            inf = pinfo[pid]
            ok, info = validate_program(inf["starts"], inf["targets"], inf["limit"], inf["regs"], pr)
            if not ok:
                continue
            if info < len(progs[pid]):
                record_win(pid, pr, f"{{exe_name}}_r{{rounds}}_c{{cyc}}")
            elif info <= len(progs[pid]) + 2:
                record_alt(pid, pr)

    workers = os.cpu_count() or 4

    if GROUP_MODE in ("wja", "wjb"):
        specs = (
            [
                ("wj_anneal_seeded", 900, False),
                ("wj_anneal_seeded", 900, True),
                ("wj_incremental_seeded", 900, True),
                ("wj_compact_rotate", 150, True),
                ("wj_quartet", 500, True),
            ]
            if GROUP_MODE == "wja"
            else [
                ("wj_anneal_seeded", 1800, True),
                ("wj_incremental_seeded", 1800, True),
                ("wj_compact_rotate", 150, True),
                ("wj_quartet", 650, True),
            ]
        )
        cyc = 0
        while time.time() < deadline:
            cyc += 1
            for exe_name, rnds, svar in specs:
                if time.time() >= deadline:
                    break
                batches = [my_pids[i : i + 2] for i in range(0, len(my_pids), 2)]
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    list(ex.map(lambda b: run_wj_batch(exe_name, rnds, b, svar, cyc), batches))
                print(f"[{{time.time()-t0:6.1f}}s] c{{cyc}} {{exe_name}} r={{rnds}} wins={{stats['wins']}} gain={{stats['gain']}} alts={{stats['alts']}}", flush=True)

    elif GROUP_MODE == "hyp":
        def run_hyp_one(item):
            idx, pid = item
            if time.time() >= deadline:
                return
            inf = pinfo[pid]
            best_p = progs[pid]
            Lb = len(best_p)
            alts = [ap for ap in seeds_pool.get(pid, []) if ap != best_p and len(ap) <= Lb + 2][:4]
            if not alts:
                return
            # Pass 1: HYPERWALK seeded from verified excess<=2 alternative lineages (85s)
            sf = Path(f"/tmp/hyp_seeds_{{pid}}_{{threading.get_ident()}}.txt")
            try:
                vlines = []
                for ap in alts:
                    vs = extract_vset(inf["starts"], ap, inf["regs"])
                    vlines.append(f"V {{pid}} {{Lb}} {{len(vs)}} {{len(vs)-Lb}} 1 " + " ".join(map(str, vs)))
                sf.write_text("\n".join(vlines) + "\n")
                sd = (SEED_BASE + SHARD_ID * 10007 + int(pid.split("_")[1]) + idx * 17) % (2**31)
                cp = subprocess.run(
                    [
                        str(BIN / "hyperwalk"),
                        "--time", "85",
                        "--seed", str(sd),
                        "--pu0", "0.045", "--pu1", "0.0001", "--cycles", "4",
                        "--rb", "0.70", "--deep", "0.55",
                        "--seed-sets", str(sf),
                    ],
                    input=encode_p_block(pid, inf["starts"], inf["targets"], inf["limit"], inf["regs"], best_p),
                    capture_output=True, text=True, timeout=130,
                )
                for tag, rpid, pr in parse_r_blocks(cp.stdout):
                    if tag == "R":
                        record_win(rpid, pr, "hyperwalk_seed")
            except Exception:
                stats["err"] += 1
            finally:
                sf.unlink(missing_ok=True)

            if time.time() >= deadline:
                return
            # Pass 2: triwalk_v8 on best + A-blocks (75s)
            try:
                sd2 = (SEED_BASE + 77777 + SHARD_ID * 10007 + int(pid.split("_")[1]) + idx * 29) % (2**31)
                cp2 = subprocess.run(
                    [str(BIN / "triwalk_v8"), "--time", "75", "--seed", str(sd2)],
                    input=encode_p_block(pid, inf["starts"], inf["targets"], inf["limit"], inf["regs"], progs[pid], alts),
                    capture_output=True, text=True, timeout=130,
                )
                for tag, rpid, pr in parse_r_blocks(cp2.stdout):
                    if tag == "R":
                        record_win(rpid, pr, "triwalk_v8")
            except Exception:
                stats["err"] += 1

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(run_hyp_one, enumerate(my_pids)))

    else:  # rbw
        def run_rbw_one(item):
            idx, pid = item
            if time.time() >= deadline:
                return
            inf = pinfo[pid]
            sd = (SEED_BASE + SHARD_ID * 10007 + int(pid.split("_")[1]) + idx * 19) % (2**31)
            try:
                cp = subprocess.run(
                    [str(BIN / "rb_wrs"), "--time", "45", "--seed", str(sd), "--maxk", "10", "--beam", "28"],
                    input=encode_p_block(pid, inf["starts"], inf["targets"], inf["limit"], inf["regs"], progs[pid]),
                    capture_output=True, text=True, timeout=120,
                )
                for tag, rpid, pr in parse_r_blocks(cp.stdout):
                    if tag == "R":
                        record_win(rpid, pr, "rb_wrs")
                    elif tag == "V":
                        record_alt(rpid, pr)
            except Exception:
                stats["err"] += 1

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(run_rbw_one, enumerate(my_pids)))

        # Remaining budget: WJ polish on newly discovered alternatives & assigned puzzles
        cyc = 0
        while time.time() < deadline:
            cyc += 1
            for exe_name, rnds, svar in (("wj_anneal_seeded", 900, True), ("wj_incremental_seeded", 900, True), ("wj_compact_rotate", 150, True)):
                if time.time() >= deadline:
                    break
                batches = [my_pids[i : i + 2] for i in range(0, len(my_pids), 2)]
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    list(ex.map(lambda b: run_wj_batch(exe_name, rnds, b, svar, cyc), batches))
                print(f"[{{time.time()-t0:6.1f}}s] rbw_polish c{{cyc}} {{exe_name}} wins={{stats['wins']}} gain={{stats['gain']}} alts={{stats['alts']}}", flush=True)

    wins_f.close()
    alts_f.close()
    print(f"DONE {{GROUP_MODE}} Shard {{SHARD_ID}} elapsed={{time.time()-t0:.1f}}s stats={{dict(stats)}}", flush=True)


if __name__ == "__main__":
    main()
'''


def krun(args, env, timeout=180):
    for att in range(4):
        try:
            cp = subprocess.run(args, env=env, capture_output=True, text=True, timeout=timeout)
            if cp.returncode == 0:
                return cp
            msg = (cp.stdout or "") + (cp.stderr or "")
            if att < 3 and any(s in msg for s in ("ConnectTimeout", "timed out", "ReadTimeout", "502", "503")):
                time.sleep(8)
                continue
            return cp
        except subprocess.TimeoutExpired:
            if att == 3:
                return subprocess.CompletedProcess(args, 1, "", "TimeoutExpired")
            time.sleep(5)


def build_best_and_seeds(tmp_dir: Path):
    puz = pd.read_csv("data/competition/puzzles.csv").set_index("id")
    m49 = pd.read_csv("model/model_49/submission.csv").set_index("id")
    progs = {pid: json.loads(m49.loc[pid, "program"]) for pid in puz.index}
    for jpath in ("other/m49_local_wins.jsonl", "other/m49_gpud2_wave1_wins.jsonl", "other/m49_gpud2_wave2_wins.jsonl"):
        if Path(jpath).exists():
            for ln in open(jpath, "r", encoding="utf-8"):
                if not ln.strip():
                    continue
                d = json.loads(ln)
                pid, pr = d["id"], d.get("program")
                if pid in puz.index and pr:
                    r = puz.loc[pid]
                    ok, info = validate_program(json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]), pr)
                    if ok and info < len(progs[pid]):
                        progs[pid] = pr

    best_df = m49.copy()
    for pid, pr in progs.items():
        best_df.loc[pid, "program"] = json.dumps(pr, separators=(",", ":"))
    best_csv_out = tmp_dir / "best.csv"
    best_df.reset_index().to_csv(best_csv_out, index=False)

    # Compact seeds_bank.jsonl: hybrids first + up to 8 lowest-Jaccard excess<=3 lineages per puzzle
    def vset(pid, pr):
        r = puz.loc[pid]
        starts = json.loads(r["starting_values"])
        regs = list(starts) + [0] * (int(r["registers"]) - len(starts))
        s = set(starts)
        for op, i, j, d in pr:
            a, b = regs[i], regs[j]
            v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
            regs[d] = v
            s.add(v)
        return frozenset(s - set(starts))

    base_v = {pid: vset(pid, progs[pid]) for pid in puz.index}
    cand = collections.defaultdict(list)
    seen = {pid: {json.dumps(progs[pid], separators=(",", ":"))} for pid in puz.index}

    if Path("other/m49_hybrids.jsonl").exists():
        for ln in open("other/m49_hybrids.jsonl", "r", encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            pid, pr = d["id"], d["program"]
            ks = json.dumps(pr, separators=(",", ":"))
            if ks not in seen[pid] and len(pr) <= len(progs[pid]) + 3:
                seen[pid].add(ks)
                vs = vset(pid, pr)
                ov = len(vs & base_v[pid]) / max(1, len(vs | base_v[pid]))
                cand[pid].append((len(pr) - len(progs[pid]) - 2, ov, True, pr))

    for ln in open("other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        pid = obj["id"]
        Lb = len(progs[pid])
        for lin in obj["lineages"]:
            pr = lin["program"]
            if len(pr) > Lb + 3:
                continue
            ks = json.dumps(pr, separators=(",", ":"))
            if ks in seen[pid]:
                continue
            seen[pid].add(ks)
            vs = vset(pid, pr)
            ov = len(vs & base_v[pid]) / max(1, len(vs | base_v[pid]))
            cand[pid].append((len(pr) - Lb, ov, False, pr))

    seeds_out = tmp_dir / "seeds_bank.jsonl"
    cnt_written = 0
    with open(seeds_out, "w", encoding="utf-8") as sf:
        for pid in puz.index:
            cand[pid].sort(key=lambda x: (x[0], x[1]))
            for _, _, is_hyb, pr in cand[pid][:8]:
                sf.write(json.dumps({"id": pid, "hybrid": is_hyb, "program": pr}, separators=(",", ":")) + "\n")
                cnt_written += 1
    print(f"Built best.csv (sum={sum(len(v) for v in progs.values()):,}) + seeds_bank.jsonl ({cnt_written} lineages, {seeds_out.stat().st_size/1e6:.2f} MB)", flush=True)


def main():
    keys = load_env(".env")
    pushed = []
    with tempfile.TemporaryDirectory(prefix="s26_m49_cpubundle_") as bundle_tmp:
        btp = Path(bundle_tmp)
        build_best_and_seeds(btp)
        shutil.copyfile("data/competition/puzzles.csv", btp / "puzzles.csv")
        shutil.copyfile("data/external/rosswade/families.json", btp / "families.json")
        shutil.copyfile("data/external/datasets_dec6/sefacicek46_hyperwalk/hyperwalk.cpp", btp / "hyperwalk.cpp")
        shutil.copyfile("data/external/datasets_dec6/sefacicek46_hyperwalk/rb_wrs.cpp", btp / "rb_wrs.cpp")
        shutil.copyfile("other/solvers/triwalk_v8.cpp", btp / "triwalk_v8.cpp")
        shutil.copyfile("other/solvers/gpjw_engine_ts.hpp", btp / "gpjw_engine_ts.hpp")
        for fn in Path("data/external/datasets_dec6/goodpjw2008_dag_lns/wangjakie_strategies").iterdir():
            if fn.suffix in (".cpp", ".inc"):
                shutil.copyfile(fn, btp / fn.name)

        up_dir = btp / "_upload"
        up_dir.mkdir()
        tgz = up_dir / "bundle.tar.gz"
        with tarfile.open(tgz, "w:gz") as tf:
            for fp in sorted(btp.iterdir()):
                if fp.is_file():
                    tf.add(fp, arcname=fp.name)
        print(f"Packed single CPU bundle.tar.gz ({tgz.stat().st_size/1e6:.2f} MB)", flush=True)

        for acct in ACCOUNTS:
            user = acct["user"]
            grp = acct["group"]
            env = os.environ.copy()
            env["KAGGLE_API_TOKEN"] = keys[acct["env_key"]]
            print(f"\n=== Deploying CPU Fleet Group {grp} ({user}): {acct['desc']} ===", flush=True)

            (up_dir / "dataset-metadata.json").write_text(
                json.dumps({
                    "title": f"Santa 2026 M49 CPU Bundle ({user})"[:50],
                    "id": f"{user}/{DS_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                }, indent=2)
            )
            chk = krun([KBIN, "datasets", "files", f"{user}/{DS_SLUG}"], env, timeout=60)
            if chk.returncode == 0:
                rd = krun([KBIN, "datasets", "version", "-p", str(up_dir), "-m", f"m50 cpu bundle ({grp})", "--dir-mode", "zip"], env, timeout=240)
            else:
                rd = krun([KBIN, "datasets", "create", "-p", str(up_dir), "--dir-mode", "zip"], env, timeout=240)
            print(f"  dataset rc={rd.returncode}: {(rd.stdout or rd.stderr).strip()[:180]}", flush=True)
            if rd.returncode != 0:
                continue

            time.sleep(20)
            for k in range(3):
                kdir = btp / f"k_{grp}_{k}"
                kdir.mkdir(exist_ok=True)
                slug = f"s26-m49-{grp}-shard-{k}"
                title = f"S26 M49 {grp.upper()} Shard {k}"
                code_fn = f"run_{grp}_s{k}.py"
                (kdir / code_fn).write_text(
                    RUNNER_TMPL.format(shard_id=k, group=grp, seed_base=acct["seed_base"]),
                    encoding="utf-8",
                )
                (kdir / "kernel-metadata.json").write_text(
                    json.dumps({
                        "id": f"{user}/{slug}",
                        "title": title,
                        "code_file": code_fn,
                        "language": "python",
                        "kernel_type": "script",
                        "is_private": True,
                        "enable_gpu": False,
                        "enable_tpu": False,
                        "enable_internet": False,
                        "dataset_sources": [f"{user}/{DS_SLUG}"],
                        "competition_sources": [],
                        "kernel_sources": [],
                    }, indent=2)
                )
                rp = krun([KBIN, "kernels", "push", "-p", str(kdir)], env, timeout=90)
                out_txt = (rp.stdout or "") + " " + (rp.stderr or "")
                print(f"  push {user}/{slug}: rc={rp.returncode} {out_txt.strip()[:200]}", flush=True)
                if rp.returncode == 0 and "Kernel push error" not in out_txt:
                    pushed.append((acct["env_key"], f"{user}/{slug}"))

    print("\n=== Checking M50 CPU fleet status after 50s (past compile!) ===", flush=True)
    time.sleep(50)
    for env_key, kref in pushed:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        rs = krun([KBIN, "kernels", "status", kref], env, timeout=60)
        print(f"  {kref}: {(rs.stdout or rs.stderr).strip()}", flush=True)


if __name__ == "__main__":
    main()
