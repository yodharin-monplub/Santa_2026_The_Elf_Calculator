import base64
import json
import zlib
from pathlib import Path

import pandas as pd

ROOT = Path("/mnt/drive_2/Santa 2026 - The Elf Calculator")


def main():
    puz_df = pd.read_csv(ROOT / "Data/competition/puzzles.csv")
    m35_df = pd.read_csv(ROOT / "Model/model35/submission.csv").set_index("id")
    triage_df = pd.read_csv(
        ROOT / "Data/external/kernels_p17/b05204047elias__santa-2026-where-3-000-steps-hide-127-345/triage_priorities.csv"
    )

    gpu_mitm2_src = (ROOT / "Data/external/rosswade/gpu_mitm2.py").read_text(encoding="utf-8")
    gpu_mitm6_src = (ROOT / "Model/model36/gpu_mitm6.py").read_text(encoding="utf-8")
    lns_gpu_src = (ROOT / "Data/external/rosswade/lns_gpu.py").read_text(encoding="utf-8")
    lns_v2_src = (ROOT / "Model/model35/lns_gpu_v2.py").read_text(encoding="utf-8")

    start_tok = 'BEAM_CPP = r"""\n'
    end_tok = '"""\n'
    i0 = lns_v2_src.index(start_tok) + len(start_tok)
    i1 = lns_v2_src.index(end_tok, i0)
    beam_cpp = lns_v2_src[i0:i1]

    fam_map = dict(zip(triage_df["id"], triage_df["pred_family"]))
    puzzles = {}
    for row in puz_df.itertuples():
        pid = row.id
        puzzles[pid] = {
            "id": pid,
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
            "family": fam_map.get(pid, "unknown"),
            "prog": json.loads(m35_df.loc[pid, "program"]),
        }

    # Overlay any strictly shorter valid programs from kernels_p20 if present
    k20_dir = ROOT / "Data/external/kernels_p20"
    k20_gains = 0
    if k20_dir.exists():
        for csv_path in sorted(k20_dir.rglob("*.csv")):
            try:
                df = pd.read_csv(csv_path)
                if "id" not in df.columns or "program" not in df.columns:
                    continue
                for r in df.itertuples():
                    pid = r.id
                    if pid not in puzzles:
                        continue
                    prog = json.loads(r.program)
                    if len(prog) < len(puzzles[pid]["prog"]):
                        puzzles[pid]["prog"] = prog
                        k20_gains += 1
            except Exception:
                pass
    print(f"Overlayed {k20_gains} shorter programs from kernels_p20")

    triage_mixed = [
        r.id for r in triage_df.itertuples()
        if r.pred_family in ("mixed", "shared")
    ][:15]
    indep_top = sorted(
        [pid for pid, p in puzzles.items() if p["family"] == "independent" and len(p["prog"]) >= 150],
        key=lambda k: (-len(puzzles[k]["prog"]), k),
    )[:15]

    target_ids = []
    for a, b in zip(triage_mixed, indep_top):
        target_ids.append(a)
        target_ids.append(b)
    seen = set()
    target_ids = [x for x in target_ids if not (x in seen or seen.add(x))][:25]

    payload = {
        "gpu_mitm2": gpu_mitm2_src,
        "gpu_mitm6": gpu_mitm6_src,
        "lns_gpu": lns_gpu_src,
        "beam_cpp": beam_cpp,
        "puzzles": puzzles,
        "target_ids": target_ids,
    }
    comp = base64.b64encode(
        zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), 9)
    ).decode("ascii")

    runner = f'''import base64, json, random, subprocess, sys, time, zlib
from pathlib import Path

WALL_BUDGET = 1500.0  # 25 minutes
PAYLOAD_B64 = "{comp}"

def ensure_cupy():
    try:
        import cupy as cp
        _ = cp.cuda.runtime.getDeviceCount()
        return cp
    except Exception as e:
        print(f"CuPy import/init failed ({{e}}), installing cupy-cuda12x...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cupy-cuda12x"], check=True)
        import cupy as cp
        return cp

def main():
    t0 = time.time()
    print("=== COLAB GPU V3 (DEPTH-6 MITM) START ===", flush=True)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    print("GPU:", smi.stdout.strip(), flush=True)

    cp = ensure_cupy()
    print(f"Detected {{cp.cuda.runtime.getDeviceCount()}} GPU(s)", flush=True)

    data = json.loads(zlib.decompress(base64.b64decode(PAYLOAD_B64)).decode("utf-8"))
    Path("/tmp/beam_sched.cpp").write_text(data["beam_cpp"], encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", "/tmp/beam_sched.cpp", "-o", "/tmp/beam_sched"], check=True)
    print("Compiled /tmp/beam_sched", flush=True)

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
    PUZ = data["puzzles"]
    eng = GPUMITM6(0)
    rng = random.Random(36006)

    # 10-second self-test on scored_0283 and scored_0815
    t_st = time.time()
    st_iters = 0
    st_acc = 0
    for pid in ("scored_0283", "scored_0815"):
        p = PUZ[pid]
        nodes = to_nodes(p, p["prog"])
        t_end = min(t_st + 10.0, time.time() + 5.0)
        while time.time() < t_end:
            nn, d = lns_iteration(p, nodes, eng, rng, kmax=3, maxshare=10, p_plateau=0.35, maxc=6)
            st_iters += 1
            if nn is not None:
                st_acc += 1
                nodes = nn
    print(f"SELF_TEST_OK elapsed={{time.time()-t_st:.1f}}s iters={{st_iters}} acc={{st_acc}} d6_hits={{eng.d6_hits}}", flush=True)

    # 25-minute pilot on 25 targets (60s/puzzle)
    wins = 0
    gain_total = 0
    for idx, pid in enumerate(data["target_ids"]):
        if time.time() - t0 > WALL_BUDGET:
            break
        p = PUZ[pid]
        start_prog = p["prog"]
        nodes = to_nodes(p, start_prog)
        best_len = sum(1 for x in nodes if x[1] is not None)
        best_nodes = nodes
        t_slice = min(time.time() + 60.0, t0 + WALL_BUDGET)
        iters = 0
        acc = 0
        d6_before = eng.d6_hits
        while time.time() < t_slice:
            nn, d = lns_iteration(p, nodes, eng, rng, kmax=3, maxshare=10, p_plateau=0.35, maxc=6)
            iters += 1
            if nn is not None:
                acc += 1
                nodes = nn
                L_ = sum(1 for x in nodes if x[1] is not None)
                if L_ < best_len:
                    best_len = L_
                    best_nodes = nodes
        d6_delta = eng.d6_hits - d6_before
        if best_len < len(start_prog):
            prog = beam_compile_nodes(p, best_nodes)
            if prog is not None and len(prog) < len(start_prog):
                gain = len(start_prog) - len(prog)
                wins += 1
                gain_total += gain
                p["prog"] = prog
                rec = {{"id": pid, "family": p["family"], "len": len(prog), "gain": gain, "program": prog}}
                print("GPU_WIN_JSON:" + json.dumps(rec, separators=(",", ":")), flush=True)
        print(f"[V3 {{time.time()-t0:6.1f}}s] {{idx+1}}/{{len(data['target_ids'])}} {{pid}} ({{p['family']}}) start={{len(start_prog)}} best={{best_len}} iters={{iters}} acc={{acc}} d6={{d6_delta}} wins={{wins}}(-{{gain_total}})", flush=True)

    print(f"=== COLAB GPU V3 DONE elapsed={{time.time()-t0:.1f}}s wins={{wins}}(-{{gain_total}}) total_d6={{eng.d6_hits}} ===", flush=True)

if __name__ == "__main__":
    main()
'''
    out = Path("/tmp/run_colab_gpu_v3.py")
    out.write_text(runner, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size} bytes), targets={len(target_ids)}")


if __name__ == "__main__":
    main()
