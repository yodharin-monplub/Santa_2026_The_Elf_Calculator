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

KAGGLE_BIN = str(Path(sys.executable).parent / "kaggle")

env = os.environ.copy()
env["KAGGLE_API_TOKEN"] = load_env("Other/.env")["KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org"]
USER = "krittanutsomtuas"
DS_SLUG = "santa-2026-m20-bundle"

KERNEL_SCRIPT_TMPL = '''import collections
import csv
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
    for step_idx, instr in enumerate(program):
        if not (isinstance(instr, list) and len(instr) == 4):
            return False, "bad format"
        op, s1, s2, dst = instr
        if not (0 <= s1 < num_registers and 0 <= s2 < num_registers and 0 <= dst < num_registers):
            return False, "reg out of range"
        a, b = regs[s1], regs[s2]
        if a is None or b is None:
            return False, "uninit"
        if op == "+": res = a + b
        elif op == "-": res = a - b
        elif op == "*": res = a * b
        elif op == "/":
            if b == 0 or a % b != 0: return False, "bad div"
            res = a // b
        else: return False, "bad op"
        if not (1 <= res <= value_limit): return False, "limit"
        regs[dst] = res
        seen.add(res)
    if not target_set.issubset(seen):
        return False, "missing"
    return True, len(program)

def encode_block(pid, starts, targets, limit, regs, prog, alts):
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    lines = [" ".join(s)] + [f"{{op}} {{i}} {{j}} {{d}}" for op, i, j, d in prog]
    for ap in alts:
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
    cpp_path = find_file("triwalk_pp.cpp")
    puz_path = find_file("puzzles.csv")
    sub_path = find_file("best.csv")
    bank_path = find_file("lineage_bank.jsonl")
    fam_path = find_file("families.json")

    bin_path = "/tmp/triwalk_v2"
    subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", str(cpp_path), "-o", bin_path], check=True)
    print(f"Shard {{SHARD_ID}} compiled {{bin_path}} in {{time.time()-t0:.1f}}s", flush=True)

    puz_df = pd.read_csv(puz_path)
    sub_df = pd.read_csv(sub_path).set_index("id")
    families = json.loads(fam_path.read_text())

    puzzles = {{}}
    best_map = {{}}
    for row in puz_df.itertuples():
        pid = row.id
        puzzles[pid] = {{
            "id": pid,
            "family": families.get(pid, "unknown"),
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
        }}
        best_map[pid] = json.loads(sub_df.loc[pid, "program"])

    alts = collections.defaultdict(list)
    with open(bank_path, "r", encoding="utf-8") as fb:
        for ln in fb:
            rec = json.loads(ln)
            pid = rec["id"]
            b = len(best_map[pid])
            for lin in rec.get("lineages", []):
                p = lin["program"]
                if p != best_map[pid] and len(p) <= b + 8:
                    alts[pid].append(p)

    # Prioritize independent, mixed, shared, and all puzzles strided deterministically by shard
    prio_rank = {{"independent": 0, "mixed": 1, "shared": 2, "multiplicative": 3, "small": 4}}
    all_ids = sorted(puzzles.keys(), key=lambda pid: (prio_rank.get(puzzles[pid]["family"], 5), -len(best_map[pid]), pid))
    shard_ids = [pid for idx, pid in enumerate(all_ids) if idx % N_SHARDS == SHARD_ID]
    print(f"Shard {{SHARD_ID}} owns {{len(shard_ids)}} puzzles | init sum={{sum(len(best_map[p]) for p in shard_ids)}}", flush=True)

    lock = threading.Lock()
    wins_path = f"/kaggle/working/wins_shard{{SHARD_ID}}.jsonl"
    vars_path = f"/kaggle/working/variants_shard{{SHARD_ID}}.jsonl"
    stats = {{"runs": 0, "wins": 0, "gain": 0, "invalid": 0, "err": 0}}

    def run_job(pid, seed_prog, secs, flags):
        if time.time() - t0 > WALL_BUDGET:
            return
        pz = puzzles[pid]
        with lock:
            cur_alts = [a for a in alts[pid] if a != seed_prog][:4]
        inp = encode_block(pid, pz["starts"], pz["targets"], pz["limit"], pz["regs"], seed_prog, cur_alts)
        seed = random.randrange(1, 2**31)
        cmd = [bin_path, "--time", str(secs), "--seed", str(seed)] + flags.split()
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=secs + 60)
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
                        if len(alts[pid]) > 8: alts[pid] = alts[pid][-8:]
                        with open(vars_path, "a", encoding="utf-8") as fv:
                            fw_line = json.dumps({{"id": pid, "len": info, "program": prog}}, separators=(",", ":")) + "\\n"
                            fv.write(fw_line)
                else:
                    stats["invalid"] += 1
            if stats["runs"] % 20 == 0:
                print(f"[{{time.time()-t0:7.1f}}s] runs={{stats['runs']}} wins={{stats['wins']}} gain={{stats['gain']}} err={{stats['err']}}", flush=True)

    workers = os.cpu_count() or 4
    # Pass 1: 180s deep melt-and-cool across shard (--max-up 14)
    jobs1 = [(pid, best_map[pid], 180, "--pu0 0.015 --pu1 0.0001 --cycles 1 --max-up 14 --rb 0.85 --deep 0.45 --hot 0.35") for pid in shard_ids]
    random.Random(1000 + SHARD_ID).shuffle(jobs1)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda j: run_job(*j), jobs1))

    # Pass 2: 90s alternative-lineage polish
    jobs2 = []
    for pid in shard_ids:
        for ap in alts[pid][:2]:
            jobs2.append((pid, ap, 90, "--cap 2 --T 0.20 --rb 0.85 --deep 0.40 --hot 0.35"))
    random.Random(2000 + SHARD_ID).shuffle(jobs2)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda j: run_job(*j), jobs2))

    # Pass 3: 60s low-slack polish on remaining time
    for rnd in range(3):
        if time.time() - t0 > WALL_BUDGET:
            break
        jobs3 = [(pid, best_map[pid], 60, "--cap 2 --T 0.20 --rb 0.85 --deep 0.40 --hot 0.35") for pid in shard_ids]
        random.Random(3000 + rnd * 10 + SHARD_ID).shuffle(jobs3)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(lambda j: run_job(*j), jobs3))

    print(f"DONE Shard {{SHARD_ID}} in {{time.time()-t0:.1f}}s: {{dict(stats)}}", flush=True)

if __name__ == "__main__":
    main()
'''


def main():
    with tempfile.TemporaryDirectory(prefix="m26_fleet_") as tmp:
        tmp_path = Path(tmp)
        ds_dir = tmp_path / "ds"
        ds_dir.mkdir()
        shutil.copyfile("Model/model20/triwalk_pp.cpp", ds_dir / "triwalk_pp.cpp")
        shutil.copyfile("Data/competition/puzzles.csv", ds_dir / "puzzles.csv")
        shutil.copyfile("Model/model26/submission.csv", ds_dir / "best.csv")
        shutil.copyfile("Other/lineage_bank.jsonl", ds_dir / "lineage_bank.jsonl")
        shutil.copyfile("Data/external/rosswade/families.json", ds_dir / "families.json")
        (ds_dir / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": "Santa 2026 M20 Bundle",
                    "id": f"{USER}/{DS_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                },
                indent=2,
            )
        )
        print("Updating private dataset bundle with Model/model26 (127,994)...")
        r = subprocess.run([KAGGLE_BIN, "datasets", "version", "-p", str(ds_dir), "-m", "update bundle to model26 (127994)", "--dir-mode", "zip"], env=env, capture_output=True, text=True)
        print("  version rc=", r.returncode, r.stdout.strip(), r.stderr.strip()[:300])
        if r.returncode != 0:
            sys.exit(1)

        print("Waiting 15s for dataset indexing...")
        time.sleep(15)

        slugs = []
        for k in range(4):
            kdir = tmp_path / f"k_{k}"
            kdir.mkdir()
            slug = f"s26-m20-shard-{k}"
            slugs.append(f"{USER}/{slug}")
            (kdir / f"run_shard{k}.py").write_text(KERNEL_SCRIPT_TMPL.format(shard_id=k))
            (kdir / "kernel-metadata.json").write_text(
                json.dumps(
                    {
                        "id": f"{USER}/{slug}",
                        "title": f"S26 M20 Shard {k}",
                        "code_file": f"run_shard{k}.py",
                        "language": "python",
                        "kernel_type": "script",
                        "is_private": True,
                        "enable_gpu": False,
                        "enable_tpu": False,
                        "enable_internet": False,
                        "dataset_sources": [f"{USER}/{DS_SLUG}"],
                        "competition_sources": [],
                        "kernel_sources": [],
                    },
                    indent=2,
                )
            )
            rp = subprocess.run([KAGGLE_BIN, "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
            print(f"Pushed {USER}/{slug}: rc={rp.returncode}", rp.stdout.strip(), rp.stderr.strip()[:300])

        print("Waiting 20s to verify kernel statuses...")
        time.sleep(20)
        for kref in slugs:
            rs = subprocess.run([KAGGLE_BIN, "kernels", "status", kref], env=env, capture_output=True, text=True)
            print(" ", kref, "->", rs.stdout.strip())


if __name__ == "__main__":
    main()
