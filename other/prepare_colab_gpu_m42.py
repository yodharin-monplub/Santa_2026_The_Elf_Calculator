import base64
import json
import zlib
from pathlib import Path

import pandas as pd

ROOT = Path("/mnt/drive_2/Santa 2026 - The Elf Calculator")


def main():
    puz_df = pd.read_csv(ROOT / "Data/competition/puzzles.csv")
    m41_df = pd.read_csv(ROOT / "Model/model41/submission.csv").set_index("id")
    fams = json.loads((ROOT / "Data/external/rosswade/families.json").read_text())

    gpu_mitm2_src = (ROOT / "Data/external/rosswade/gpu_mitm2.py").read_text(encoding="utf-8")
    gpu_mitm6_src = (ROOT / "Model/model36/gpu_mitm6.py").read_text(encoding="utf-8")
    lns_gpu_src = (ROOT / "Data/external/rosswade/lns_gpu.py").read_text(encoding="utf-8")
    lns_v2_src = (ROOT / "Model/model35/lns_gpu_v2.py").read_text(encoding="utf-8")

    start_tok = 'BEAM_CPP = r"""\n'
    end_tok = '"""\n'
    i0 = lns_v2_src.index(start_tok) + len(start_tok)
    i1 = lns_v2_src.index(end_tok, i0)
    beam_cpp = lns_v2_src[i0:i1]

    cands = []
    puzzles = {}
    for row in puz_df.itertuples():
        pid = row.id
        fam = fams.get(pid, "unknown")
        prog = json.loads(m41_df.loc[pid, "program"])
        tgts = json.loads(row.targets)
        if fam in ("independent", "mixed") and len(prog) >= 120:
            cands.append((-len(prog) / max(1, len(tgts)), -len(prog), pid))
            puzzles[pid] = {
                "id": pid,
                "starts": json.loads(row.starting_values),
                "targets": tgts,
                "limit": int(row.value_limit),
                "regs": int(row.registers),
                "family": fam,
                "prog": prog,
            }
    cands.sort()
    target_ids = [x[2] for x in cands[:120]]
    puzzles = {pid: puzzles[pid] for pid in target_ids}

    payload = {
        "gpu_mitm2": gpu_mitm2_src,
        "gpu_mitm6": gpu_mitm6_src,
        "lns_gpu": lns_gpu_src,
        "beam_cpp": beam_cpp,
        "puzzles": puzzles,
        "target_ids": target_ids,
    }
    comp = base64.b64encode(zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")

    runner = f'''import base64, collections, json, os, random, subprocess, sys, time, zlib
from pathlib import Path

WALL_BUDGET = 5400.0  # 90 min
PAYLOAD_B64 = {comp!r}

def main():
    t0 = time.time()
    try:
        import cupy as cp
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cupy-cuda12x"], check=True)
        import cupy as cp

    data = json.loads(zlib.decompress(base64.b64decode(PAYLOAD_B64)).decode("utf-8"))
    Path("/tmp/beam_sched.cpp").write_text(data["beam_cpp"], encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", "/tmp/beam_sched.cpp", "-o", "/tmp/beam_sched"], check=True)

    _g, _l = {{}}, {{}}
    exec(data["gpu_mitm2"], _g)
    exec(data["gpu_mitm6"], _g)
    exec(data["lns_gpu"], _l)
    GPUMITM6 = _g["GPUMITM6"]
    to_nodes = _l["to_nodes"]
    schedule = _l["schedule"]
    allocate = _l["allocate"]
    replay = _l["replay"]
    lns_iteration = _l["lns_iteration"]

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

    _l["compile_nodes"] = beam_compile_nodes
    eng = GPUMITM6(0)
    rng = random.Random(42777)
    puzzles = data["puzzles"]
    tids = data["target_ids"]
    print(f"Colab GPU MITM-6 ready on {{len(tids)}} indep/mixed puzzles, budget={{WALL_BUDGET}}s", flush=True)

    wins, gain, runs = 0, 0, 0
    for pid in tids:
        if time.time() - t0 > WALL_BUDGET:
            break
        p = puzzles[pid]
        start_prog = p["prog"]
        nodes = to_nodes(p, start_prog)
        best_len = sum(1 for x in nodes if x[1] is not None)
        best_nodes = nodes
        t_slice = time.time() + 180.0
        while time.time() < t_slice and time.time() - t0 < WALL_BUDGET:
            nn, d = lns_iteration(p, nodes, eng, rng, kmax=5, maxshare=12, p_plateau=0.45, maxc=6)
            if nn is not None:
                nodes = nn
                L_ = sum(1 for x in nodes if x[1] is not None)
                if L_ < best_len:
                    best_len = L_
                    best_nodes = nodes
        runs += 1
        if best_len < len(start_prog):
            prog = beam_compile_nodes(p, best_nodes)
            if prog is not None and len(prog) < len(start_prog):
                g = len(start_prog) - len(prog)
                wins += 1
                gain += g
                rec = {{"id": pid, "family": p["family"], "old_len": len(start_prog), "len": len(prog), "gain": g, "program": prog}}
                print(f"M42_GPU_WIN:{{json.dumps(rec, separators=(',', ':'))}}", flush=True)
        if runs % 2 == 0:
            print(f"[ColabGPU6 {{time.time()-t0:6.1f}}s] runs={{runs}}/{{len(tids)}} wins={{wins}} gain={{gain}} d6_hits={{eng.d6_hits}}", flush=True)

    print(f"COLAB_GPU6_DONE elapsed={{time.time()-t0:.1f}}s runs={{runs}} wins={{wins}} gain={{gain}} d6_hits={{eng.d6_hits}}", flush=True)

if __name__ == "__main__":
    main()
'''
    Path("/tmp/run_colab_gpu_m42.py").write_text(runner, encoding="utf-8")
    print(f"Prepared /tmp/run_colab_gpu_m42.py ({len(target_ids)} indep/mixed puzzles, GPUMITM6)", flush=True)


if __name__ == "__main__":
    main()
