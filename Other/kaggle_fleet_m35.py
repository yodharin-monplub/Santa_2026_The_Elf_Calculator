import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "Other")
from env_loader import load_env

KBIN = "/home/agy2/venv/bin/kaggle"
DS_SLUG = "santa-2026-m35-bundle"

ACCOUNTS = [
    {
        "env_key": "KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org",
        "user": "krittanutsomtuas",
        "group": "A",
        "desc": "triwalk_v6 two-phase spare=28->cold (fresh + mult/mixed/indep)",
        "mode": "v6_two",
        "secs": 240,
        "seed_base": 3510000,
    },
    {
        "env_key": "KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org",
        "user": "actuarialtutor",
        "group": "B",
        "desc": "triwalk_v6 pure high-speed exp pu0=0.022 + 48/320 beam",
        "mode": "v6_exp",
        "secs": 240,
        "seed_base": 3520000,
    },
    {
        "env_key": "KAGGLE_API_KEY_aikayui@actuarialtutor.org",
        "user": "aikayui",
        "group": "C",
        "desc": "lns_p34 multi-root plateau LNS (fresh + 60..273)",
        "mode": "lns_p34",
        "secs": 180,
        "seed_base": 3530000,
    },
    {
        "env_key": "KAGGLE_API_KEY_anthonysean@actuarialtutor.org",
        "user": "anthonysean",
        "group": "D",
        "desc": "triwalk_v6 <70%-overlap non-best lineage polishing",
        "mode": "v6_lineage",
        "secs": 150,
        "seed_base": 3540000,
    },
]

KERNEL_SCRIPT_TMPL = '''import collections
import json
import os
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

SHARD_ID = {shard_id}
N_SHARDS = 4
GROUP_MODE = {mode!r}
SECS_PER_PUZ = {secs}
SEED_BASE = {seed_base}
WALL_BUDGET = 12600.0  # 3.5 hours

def find_file(name):
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]

def validate_program(starts, targets, value_limit, num_registers, program):
    if not isinstance(program, list) or len(program) > 4096:
        return False, "too long"
    regs = [None] * num_registers
    for i, v in enumerate(starts):
        regs[i] = int(v)
    seen = set(int(v) for v in starts)
    target_set = set(int(t) for t in targets)
    for instr in program:
        if not (isinstance(instr, list) and len(instr) == 4):
            return False, "bad"
        op, s1, s2, dst = instr
        a, b = regs[s1], regs[s2]
        if a is None or b is None:
            return False, "uninit"
        if op == "+": res = a + b
        elif op == "-": res = a - b
        elif op == "*": res = a * b
        elif op == "/":
            if b == 0 or a % b != 0: return False, "div"
            res = a // b
        else:
            return False, "op"
        if not (1 <= res <= value_limit): return False, "range"
        regs[dst] = res
        seen.add(res)
    if not target_set.issubset(seen): return False, "missing"
    if len(json.dumps(program, separators=(",", ":")).encode("utf-8")) > 131072: return False, "bytes"
    return True, len(program)

def encode_block(pid, starts, targets, limit, regs, prog, alts=None):
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    lines = [" ".join(s)] + [f"{{op}} {{i}} {{j}} {{d}}" for op, i, j, d in prog]
    if alts:
        for ap in alts[:8]:
            lines.append(f"A {{pid}} {{len(ap)}}")
            lines.extend(f"{{op}} {{i}} {{j}} {{d}}" for op, i, j, d in ap)
    return "\\n".join(lines) + "\\n"

def parse_results(text):
    res = {{}}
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
            res[pid] = (ln[0], prog)
            k += n + 1
        else:
            k += 1
    return res

def main():
    t0 = time.time()
    is_lns = (GROUP_MODE == "lns_p34")
    src_name = "lns_p34.cpp" if is_lns else "triwalk_v6.cpp"
    exe_path = "/tmp/solver_m35"
    subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", str(find_file(src_name)), "-o", exe_path], check=True)
    print(f"Group {{GROUP_MODE}} Shard {{SHARD_ID}}: compiled {{src_name}}, cpus={{os.cpu_count()}}", flush=True)

    puz_df = pd.read_csv(find_file("puzzles.csv"))
    best_df = pd.read_csv(find_file("best.csv"))
    families = json.loads(find_file("families.json").read_text())
    fresh_ids = json.loads(find_file("m35_fresh_ids.json").read_text())["ids"]
    fresh_rank = {{pid: idx for idx, pid in enumerate(fresh_ids)}}

    best_map = {{row.id: json.loads(row.program) for row in best_df.itertuples()}}
    puz_map = {{}}
    for row in puz_df.itertuples():
        puz_map[row.id] = {{
            "id": row.id,
            "family": families.get(row.id, "unknown"),
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
        }}

    alts = collections.defaultdict(list)
    for line in open(find_file("lineages_m35_diverse.jsonl"), "r", encoding="utf-8"):
        if not line.strip(): continue
        obj = json.loads(line)
        pid = obj["id"]
        for lin in obj["lineages"]:
            if lin["program"] != best_map[pid]:
                alts[pid].append(lin["program"])

    wins_path = Path(f"/kaggle/working/wins_shard{{SHARD_ID}}.jsonl")
    vars_path = Path(f"/kaggle/working/variants_shard{{SHARD_ID}}.jsonl")
    lock = threading.Lock()
    stats = collections.Counter()

    jobs = []
    if GROUP_MODE in ("v6_two", "v6_exp"):
        elig = [pid for pid in puz_map if len(best_map[pid]) >= 30]
        elig.sort(key=lambda k: (0 if k in fresh_rank else 1, fresh_rank.get(k, 9999), puz_map[k]["family"], len(best_map[k]), k))
        shard_ids = [pid for i, pid in enumerate(elig) if i % N_SHARDS == SHARD_ID]
        for pid in shard_ids:
            if GROUP_MODE == "v6_two":
                cfg = "--spare 28 --spare-frac 0.40 --pu0 0.018 --pu1 0.00004 --xover-every 0 --cycles 2 --shrink-every 256 --shrink-trials 2 --rb 0.85 --deep 0.45 --hot 0.35"
            else:
                cfg = "--spare 0 --pu0 0.022 --pu1 0.00004 --max-up 20 --xover-every 0 --cycles 2 --rb 0.85 --deep 0.45 --hot 0.35"
            jobs.append((pid, best_map[pid], SECS_PER_PUZ, cfg))
        random.Random(SEED_BASE + SHARD_ID * 10 + 1).shuffle(jobs[:len(jobs)//3])
    elif GROUP_MODE == "lns_p34":
        elig = [pid for pid in puz_map if 60 <= len(best_map[pid]) <= 273]
        elig.sort(key=lambda k: (0 if k in fresh_rank else 1, puz_map[k]["family"] not in ("multiplicative", "mixed", "shared"), len(best_map[k]), k))
        shard_ids = [pid for i, pid in enumerate(elig) if i % N_SHARDS == SHARD_ID]
        for pid in shard_ids:
            jobs.append((pid, best_map[pid], SECS_PER_PUZ, "--slack 2 --pup 0.02"))
    elif GROUP_MODE == "v6_lineage":
        cands = []
        for pid, ap_list in alts.items():
            if len(best_map[pid]) < 35: continue
            for ap in ap_list[:4]:
                cands.append((0 if pid in fresh_rank else 1, len(ap) - len(best_map[pid]), pid, ap))
        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        for idx, (_, _, pid, ap) in enumerate(cands):
            if idx % N_SHARDS == SHARD_ID:
                jobs.append((pid, ap, SECS_PER_PUZ, "--spare 20 --spare-frac 0.35 --pu0 0.018 --pu1 0.00005 --xover-every 0 --cycles 2 --shrink-every 256 --shrink-trials 2 --rb 0.85 --deep 0.45 --hot 0.35"))

    print(f"Shard {{SHARD_ID}}/{{N_SHARDS}} jobs={{len(jobs)}}", flush=True)

    def run_job(job_idx, job):
        pid, start_prog, secs, cfg_str = job
        if time.time() - t0 > WALL_BUDGET:
            return
        pz = puz_map[pid]
        with lock:
            cur_alts = list(alts[pid])
        seed = SEED_BASE + SHARD_ID * 10000 + job_idx
        inp = encode_block(pid, pz["starts"], pz["targets"], pz["limit"], pz["regs"], start_prog, cur_alts)
        cmd = [exe_path, "--time", str(secs), "--seed", str(seed)] + cfg_str.split()
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=secs * 3 + 90)
        except Exception:
            with lock: stats["err"] += 1
            return
        parsed = parse_results(r.stdout)
        with lock:
            stats["runs"] += 1
            if pid in parsed:
                tag, prog = parsed[pid]
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], prog)
                if ok:
                    if info < len(best_map[pid]):
                        gain = len(best_map[pid]) - info
                        best_map[pid] = prog
                        stats["wins"] += 1
                        stats["gain"] += gain
                        with open(wins_path, "a", encoding="utf-8") as fw:
                            fw.write(json.dumps({{"id": pid, "len": info, "gain": gain, "program": prog}}, separators=(",", ":")) + "\\n")
                        print(f"[{{time.time()-t0:7.1f}}s] WIN {{pid}} ({{pz['family']}}): -{{gain}} -> {{info}} | tot_gain={{stats['gain']}}", flush=True)
                    elif info == len(best_map[pid]) and prog != best_map[pid]:
                        alts[pid].append(prog)
                        if len(alts[pid]) > 12: alts[pid] = alts[pid][-12:]
                        with open(vars_path, "a", encoding="utf-8") as fv:
                            fv.write(json.dumps({{"id": pid, "len": info, "program": prog}}, separators=(",", ":")) + "\\n")
                else:
                    stats["invalid"] += 1
            if stats["runs"] % 20 == 0:
                print(f"[{{time.time()-t0:7.1f}}s] runs={{stats['runs']}}/{{len(jobs)}} wins={{stats['wins']}} gain={{stats['gain']}} err={{stats['err']}}", flush=True)

    workers = os.cpu_count() or 4
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda p: run_job(p[0], p[1]), enumerate(jobs)))

    print(f"DONE {{GROUP_MODE}} Shard {{SHARD_ID}} in {{time.time()-t0:.1f}}s: {{dict(stats)}}", flush=True)

if __name__ == "__main__":
    main()
'''


def main():
    keys = load_env("Other/.env")
    best_csv = Path("Model/model35/submission.csv")
    assert best_csv.exists(), "Model/model35/submission.csv missing"

    pushed = []
    for acct in ACCOUNTS:
        user = acct["user"]
        grp = acct["group"]
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[acct["env_key"]]
        print(f"\n=== Deploying Group {grp} ({user}): {acct['desc']} ===", flush=True)

        with tempfile.TemporaryDirectory(prefix=f"s26_m35_{grp}_") as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "ds"
            ds_dir.mkdir()
            shutil.copyfile("Model/model35/triwalk_v6.cpp", ds_dir / "triwalk_v6.cpp")
            shutil.copyfile("Model/model34/lns_p34.cpp", ds_dir / "lns_p34.cpp")
            shutil.copyfile("Data/competition/puzzles.csv", ds_dir / "puzzles.csv")
            shutil.copyfile(str(best_csv), ds_dir / "best.csv")
            shutil.copyfile("Other/lineages_m35_diverse.jsonl", ds_dir / "lineages_m35_diverse.jsonl")
            shutil.copyfile("Other/m35_fresh_ids.json", ds_dir / "m35_fresh_ids.json")
            shutil.copyfile("Data/external/rosswade/families.json", ds_dir / "families.json")
            (ds_dir / "dataset-metadata.json").write_text(
                json.dumps({
                    "title": f"Santa 2026 M35 Bundle ({user})",
                    "id": f"{user}/{DS_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                }, indent=2)
            )

            chk = subprocess.run([KBIN, "datasets", "files", f"{user}/{DS_SLUG}"], env=env, capture_output=True, text=True)
            if chk.returncode == 0:
                rd = subprocess.run([KBIN, "datasets", "version", "-p", str(ds_dir), "-m", f"m35 bundle ({grp})", "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            else:
                rd = subprocess.run([KBIN, "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            print(f"  dataset rc={rd.returncode}: {(rd.stdout or rd.stderr).strip()[:200]}", flush=True)
            if rd.returncode != 0:
                continue

            time.sleep(15)
            for k in range(4):
                kdir = tmp_path / f"k_{k}"
                kdir.mkdir()
                slug = f"s26-m35-{grp.lower()}-shard-{k}"
                (kdir / f"run_{grp}_s{k}.py").write_text(
                    KERNEL_SCRIPT_TMPL.format(
                        shard_id=k,
                        mode=acct["mode"],
                        secs=acct["secs"],
                        seed_base=acct["seed_base"],
                    )
                )
                (kdir / "kernel-metadata.json").write_text(
                    json.dumps({
                        "id": f"{user}/{slug}",
                        "title": f"S26 M35 {grp} Shard {k}",
                        "code_file": f"run_{grp}_s{k}.py",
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
                rp = subprocess.run([KBIN, "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
                print(f"  push {user}/{slug}: rc={rp.returncode} {(rp.stdout or rp.stderr).strip()[:160]}", flush=True)
                if rp.returncode == 0:
                    pushed.append((acct["env_key"], f"{user}/{slug}"))

    print("\n=== Waiting 15s and checking status of pushed kernels ===", flush=True)
    time.sleep(15)
    for env_key, kref in pushed:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        rs = subprocess.run([KBIN, "kernels", "status", kref], env=env, capture_output=True, text=True)
        print(f"  {kref}: {(rs.stdout or rs.stderr).strip()}", flush=True)


if __name__ == "__main__":
    main()
