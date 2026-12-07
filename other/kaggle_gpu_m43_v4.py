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
DS_SLUG = "santa-2026-m43-gpu-v4-bundle"

ACCOUNTS = [
    ("KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org", "krittanutsomtuas", 0),
    ("KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org", "actuarialtutor", 1),
    ("KAGGLE_API_KEY_aikayui@actuarialtutor.org", "aikayui", 2),
    ("KAGGLE_API_KEY_anthonysean@actuarialtutor.org", "anthonysean", 3),
]


def build_v4_script(base_v2_script: str, shard_id: int) -> str:
    # Extract BEAM_CPP from lns_gpu_v2.py
    start_tok = 'BEAM_CPP = r"""\n'
    end_tok = '"""\n'
    i0 = base_v2_script.index(start_tok) + len(start_tok)
    i1 = base_v2_script.index(end_tok, i0)
    beam_cpp = base_v2_script[i0:i1]

    return f'''import collections
import json
import os
import random
import subprocess
import threading
import time
from pathlib import Path

import pandas as pd

SHARD_ID = {shard_id}
WALL_BUDGET = 14400.0  # 4 hours

BEAM_CPP = r"""
{beam_cpp}"""


def find_file(name):
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def lns_v4_iteration(P, nodes, solver, rng, cur_len, best_len, to_nodes, cones, compile_nodes, maxc=6):
    tn, cs = cones(P, nodes)
    nt = len(tn)
    if nt < 1:
        return None, 0
    use = {{}}
    for c in cs:
        for k in c:
            use[k] = use.get(k, 0) + 1

    # Compute private cost of each target cone to bias toward GPUMITM6 sweet spot (4..7 ops)
    priv = [sum(1 for k in cs[t] if use[k] == 1) for t in range(nt)]
    weights = [4.0 if 4 <= pr <= 7 else (2.0 if 2 <= pr <= 3 else 1.0) for pr in priv]
    t1 = rng.choices(range(nt), weights=weights, k=1)[0]
    D = {{t1}}

    # 35% chance: destroy 2 INDEPENDENT targets to let GPUMITM6 invent a NEW shared intermediate!
    # 65% chance: destroy 1..4 targets sharing ancestors (classic cone cluster)
    r_mode = rng.random()
    if r_mode < 0.35 and nt >= 2:
        cands = [t for t in range(nt) if t != t1 and priv[t] <= 6]
        if cands:
            D.add(rng.choice(cands))
    else:
        want = 1 + rng.randrange(4)
        c1 = {{k for k in cs[t1] if use[k] <= 12}}
        cand = [t for t in range(nt) if t != t1 and (c1 & cs[t])]
        rng.shuffle(cand)
        for t in cand[:want - 1]:
            D.add(t)

    keep = set(k for k, x in enumerate(nodes) if x[1] is None)
    for t in range(nt):
        if t not in D:
            keep |= cs[t]
    kept_len = sum(1 for k in keep if nodes[k][1] is not None)
    removed = cur_len - kept_len
    if removed <= 1 or removed > 16:
        return None, 0

    todo = [nodes[tn[t]][0] for t in D if tn[t] not in keep]
    if not todo:
        return None, 0

    order = sorted(keep)
    pos = {{k: i for i, k in enumerate(order)}}
    newn = []
    for k in order:
        v, op, a, b = nodes[k]
        newn.append((v, op, pos[a], pos[b]) if op is not None else (v, op, -1, -1))
    vidx = {{x[0]: i for i, x in enumerate(newn)}}

    # Simulated Annealing acceptance:
    # - Always accept strict improvements
    # - 50% plateau moves (allowed == removed)
    # - 8% uphill moves (allowed == removed + 1) when cur_len <= best_len + 2 to escape local minima!
    u = rng.random()
    if u < 0.08 and cur_len <= best_len + 2:
        allowed = removed + 1
    elif u < 0.58:
        allowed = removed
    else:
        allowed = removed - 1

    added = 0
    while todo:
        solver.build([x[0] for x in newn], P["limit"])
        best = None
        rng.shuffle(todo)
        budget = min(maxc, allowed - added - (len(todo) - 1))
        if budget < 1:
            return None, 0
        for T in todo:
            c, steps = solver.solve(T, maxc=budget)
            if c is not None and (best is None or c < best[0]):
                best = (c, T, steps)
                if c <= 1:
                    break
        if best is None:
            return None, 0
        c, T, steps = best
        for v, op, a, b in steps:
            if v in vidx:
                continue
            newn.append((v, op, vidx[a], vidx[b]))
            vidx[v] = len(newn) - 1
            added += 1
        todo = [t for t in todo if t not in vidx]
        if added > allowed:
            return None, 0

    if added > allowed:
        return None, 0
    prog = compile_nodes(P, newn)
    if prog is None:
        return None, 0
    return to_nodes(P, prog), removed - added


def main():
    t0 = time.time()
    Path("/tmp/beam_sched.cpp").write_text(BEAM_CPP, encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", "/tmp/beam_sched.cpp", "-o", "/tmp/beam_sched"], check=True)
    print(f"GPU MITM6-SA v4 Shard {{SHARD_ID}}: compiled /tmp/beam_sched", flush=True)

    _g, _l = {{}}, {{}}
    exec(find_file("gpu_mitm2.py").read_text(encoding="utf-8"), _g)
    exec(find_file("gpu_mitm6.py").read_text(encoding="utf-8"), _g)
    exec(find_file("lns_gpu.py").read_text(encoding="utf-8"), _l)
    GPUMITM6 = _g["GPUMITM6"]
    to_nodes = _l["to_nodes"]
    schedule = _l["schedule"]
    allocate = _l["allocate"]
    replay = _l["replay"]
    cones = _l["cones"]

    import cupy as cp
    ngpu = cp.cuda.runtime.getDeviceCount()
    print(f"Detected {{ngpu}} GPU(s)", flush=True)

    beam_lock = threading.Lock()

    def beam_compile_nodes(P, nodes):
        prog = allocate(P, nodes)
        if prog is None:
            prog = allocate(P, schedule(nodes))
        if prog is not None:
            try:
                replay(P, prog)
                return prog
            except ValueError:
                prog = None
        starts = [x for x in nodes if x[1] is None]
        comps = [x for x in nodes if x[1] is not None]
        ns = len(starts)
        lines = [f"{{ns}} {{len(comps)}} {{P['regs']}}"]
        for _, op, a, b in comps:
            lines.append(f"{{op}} {{a}} {{b}}")
        with beam_lock:
            r = subprocess.run(["/tmp/beam_sched"], input="\\n".join(lines) + "\\n", capture_output=True, text=True, timeout=30)
        toks = r.stdout.strip().split()
        if not toks or toks[0] != "OK":
            return None
        order = [int(x) for x in toks[1:]]
        pos = {{i: i for i in range(ns)}}
        for i, orig in enumerate(order):
            pos[orig] = ns + i
        reordered = [(nodes[i][0], None, -1, -1) for i in range(ns)]
        for orig in order:
            v, op, a, b = nodes[orig]
            reordered.append((v, op, pos[a], pos[b]))
        prog = allocate(P, reordered)
        if prog is None:
            return None
        try:
            replay(P, prog)
            return prog
        except ValueError:
            return None

    puz_df = pd.read_csv(find_file("puzzles.csv"))
    best_df = pd.read_csv(find_file("best.csv")).set_index("id")
    families = json.loads(find_file("families.json").read_text())

    PUZ = {{}}
    BEST = {{}}
    for row in puz_df.itertuples():
        pid = row.id
        PUZ[pid] = {{
            "id": pid,
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
        }}
        BEST[pid] = json.loads(best_df.loc[pid, "program"])

    ALTS = collections.defaultdict(list)
    for ln in open(find_file("lineage_bank.jsonl"), "r", encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        pid = obj["id"]
        for lin in obj["lineages"]:
            if lin["program"] != BEST[pid] and len(lin["program"]) <= len(BEST[pid]) + 2:
                ALTS[pid].append(lin["program"])

    # Prioritize independent & mixed >= 80 ops, then shared/multiplicative >= 60 ops
    targets_order = [pid for pid in PUZ if len(BEST[pid]) >= 60]
    fam_prio = {{"independent": 0, "mixed": 1, "shared": 2, "multiplicative": 3, "small": 4}}
    targets_order.sort(key=lambda k: (fam_prio.get(families.get(k), 5), -len(BEST[k]) / max(1, len(PUZ[k]["targets"])), -len(BEST[k]), k))
    targets_order = targets_order[SHARD_ID::4]
    print(f"GPU MITM6-SA v4 targeting {{len(targets_order)}} puzzles on shard {{SHARD_ID}}", flush=True)

    wins_path = Path("/kaggle/working/gpu_v4_wins.jsonl")
    lock = threading.Lock()
    stats = collections.Counter()

    def worker(dev, pids):
        eng = GPUMITM6(dev)
        rng = random.Random(43000 + SHARD_ID * 100 + dev)
        for pid in pids:
            if time.time() - t0 > WALL_BUDGET:
                break
            p = PUZ[pid]
            starts_progs = [BEST[pid]] + ALTS[pid][:1]
            best_len = len(BEST[pid])
            best_nodes = None

            for sp in starts_progs:
                if time.time() - t0 > WALL_BUDGET:
                    break
                nodes = to_nodes(p, sp)
                cur_len = sum(1 for x in nodes if x[1] is not None)
                t_slice = time.time() + (180.0 if sp == BEST[pid] else 90.0)
                while time.time() < t_slice and time.time() - t0 < WALL_BUDGET:
                    nn, d = lns_v4_iteration(p, nodes, eng, rng, cur_len, best_len, to_nodes, cones, beam_compile_nodes, maxc=6)
                    if nn is not None:
                        nodes = nn
                        cur_len = sum(1 for x in nodes if x[1] is not None)
                        if cur_len < best_len:
                            best_len = cur_len
                            best_nodes = nodes
            with lock:
                stats["runs"] += 1
                if best_nodes is not None and best_len < len(BEST[pid]):
                    prog = beam_compile_nodes(p, best_nodes)
                    if prog is not None and len(prog) < len(BEST[pid]):
                        gain = len(BEST[pid]) - len(prog)
                        BEST[pid] = prog
                        stats["wins"] += 1
                        stats["gain"] += gain
                        rec = {{"id": pid, "family": families.get(pid), "len": len(prog), "gain": gain, "program": prog}}
                        with open(wins_path, "a", encoding="utf-8") as fw:
                            fw.write(json.dumps(rec, separators=(",", ":")) + "\\n")
                        print(f"[{{time.time()-t0:6.1f}}s] GPU_V4_WIN {{pid}} ({{families.get(pid)}}): -{{gain}} -> {{len(prog)}} | d6_hits={{eng.d6_hits}}", flush=True)
                if stats["runs"] % 6 == 0:
                    print(f"[{{time.time()-t0:6.1f}}s] GPU_V4 runs={{stats['runs']}}/{{len(targets_order)}} wins={{stats['wins']}} gain={{stats['gain']}} d6_hits={{eng.d6_hits}}", flush=True)

    th = [threading.Thread(target=worker, args=(d, targets_order[d::ngpu])) for d in range(ngpu)]
    for x in th: x.start()
    for x in th: x.join()
    print(f"GPU_V4_DONE elapsed={{time.time()-t0:.1f}}s {{dict(stats)}}", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    keys = load_env("Other/.env")
    best_csv = Path("Model/model43/submission.csv") if Path("Model/model43/submission.csv").exists() else Path("Model/model42/submission.csv")
    base_v2_script = Path("Model/model35/lns_gpu_v2.py").read_text(encoding="utf-8")

    Path("Model/model43").mkdir(parents=True, exist_ok=True)
    Path("Model/model43/lns_gpu_v4_sa.py").write_text(build_v4_script(base_v2_script, 0), encoding="utf-8")

    pushed = []
    for env_key, user, shard_id in ACCOUNTS:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        slug = f"s26-m43-gpu-v4-shard-{shard_id}"
        title = f"S26 M43 GPU V4 Shard {shard_id}"
        print(f"\n=== Deploying GPU MITM6-SA v4 Shard {shard_id} on {user} from {best_csv} ===", flush=True)

        with tempfile.TemporaryDirectory(prefix=f"s26_m43_gpu4_{shard_id}_") as tmp:
            tp = Path(tmp)
            ds_dir = tp / "ds"
            ds_dir.mkdir()
            shutil.copyfile("Data/competition/puzzles.csv", ds_dir / "puzzles.csv")
            shutil.copyfile(str(best_csv), ds_dir / "best.csv")
            shutil.copyfile("Other/lineage_bank.jsonl", ds_dir / "lineage_bank.jsonl")
            shutil.copyfile("Data/external/rosswade/families.json", ds_dir / "families.json")
            shutil.copyfile("Data/external/rosswade/gpu_mitm2.py", ds_dir / "gpu_mitm2.py")
            shutil.copyfile("Model/model36/gpu_mitm6.py", ds_dir / "gpu_mitm6.py")
            shutil.copyfile("Data/external/rosswade/lns_gpu.py", ds_dir / "lns_gpu.py")
            (ds_dir / "dataset-metadata.json").write_text(
                json.dumps({
                    "title": f"Santa 2026 M43 GPU V4 Bundle ({user})",
                    "id": f"{user}/{DS_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                }, indent=2)
            )
            chk = subprocess.run([KBIN, "datasets", "files", f"{user}/{DS_SLUG}"], env=env, capture_output=True, text=True)
            if chk.returncode == 0:
                rd = subprocess.run([KBIN, "datasets", "version", "-p", str(ds_dir), "-m", "m43 gpu v4 bundle", "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            else:
                rd = subprocess.run([KBIN, "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            print(f"  dataset rc={rd.returncode}: {(rd.stdout or rd.stderr).strip()[:180]}", flush=True)
            if rd.returncode != 0:
                continue

            time.sleep(15)
            kdir = tp / "k"
            kdir.mkdir()
            (kdir / f"lns_gpu_v4_s{shard_id}.py").write_text(build_v4_script(base_v2_script, shard_id), encoding="utf-8")
            (kdir / "kernel-metadata.json").write_text(
                json.dumps({
                    "id": f"{user}/{slug}",
                    "title": title,
                    "code_file": f"lns_gpu_v4_s{shard_id}.py",
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_tpu": False,
                    "enable_internet": False,
                    "dataset_sources": [f"{user}/{DS_SLUG}"],
                    "competition_sources": [],
                    "kernel_sources": [],
                }, indent=2)
            )
            rp = subprocess.run([KBIN, "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
            out_txt = (rp.stdout or "") + " " + (rp.stderr or "")
            print(f"  push {user}/{slug}: rc={rp.returncode} {out_txt.strip()[:200]}", flush=True)
            if rp.returncode == 0 and "Kernel push error" not in out_txt:
                pushed.append((env_key, f"{user}/{slug}"))

    print("\n=== Checking GPU v4 shard status after 15s ===", flush=True)
    time.sleep(15)
    for env_key, kref in pushed:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        rs = subprocess.run([KBIN, "kernels", "status", kref], env=env, capture_output=True, text=True)
        print(f"  {kref}: {(rs.stdout or rs.stderr).strip()}", flush=True)


if __name__ == "__main__":
    main()
