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

    gpu_mitm_src = (ROOT / "Data/external/rosswade/gpu_mitm2.py").read_text(encoding="utf-8")
    lns_gpu_src = (ROOT / "Data/external/rosswade/lns_gpu.py").read_text(encoding="utf-8")
    lns_v2_src = (ROOT / "Model/model35/lns_gpu_v2.py").read_text(encoding="utf-8")

    # Extract BEAM_CPP from Model/model35/lns_gpu_v2.py
    start_tok = 'BEAM_CPP = r"""\n'
    end_tok = '"""\n'
    i0 = lns_v2_src.index(start_tok) + len(start_tok)
    i1 = lns_v2_src.index(end_tok, i0)
    beam_cpp = lns_v2_src[i0:i1]

    fam_map = dict(zip(triage_df["id"], triage_df["pred_family"]))
    triage_mixed = [
        r.id for r in triage_df.itertuples()
        if r.pred_family in ("mixed", "shared")
    ][:30]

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

    indep_top = sorted(
        [pid for pid, p in puzzles.items() if p["family"] == "independent" and len(p["prog"]) >= 150],
        key=lambda k: (-len(puzzles[k]["prog"]), k),
    )[:30]

    # Interleave top 30 triage mixed/shared with top 30 independent
    part_a_ids = []
    for a, b in zip(triage_mixed, indep_top):
        part_a_ids.append(a)
        part_a_ids.append(b)
    # Deduplicate preserving order
    seen = set()
    part_a_ids = [x for x in part_a_ids if not (x in seen or seen.add(x))]

    part_b_ids = [
        # 5 independent
        "scored_0283", "scored_0647", "scored_0729", "scored_0051", "scored_0007",
        # 5 top triage mixed
        "scored_0815", "scored_0820", "scored_0725", "scored_0939", "scored_0802",
    ]

    payload = {
        "gpu_mitm2": gpu_mitm_src,
        "lns_gpu": lns_gpu_src,
        "beam_cpp": beam_cpp,
        "puzzles": puzzles,
        "part_a_ids": part_a_ids,
        "part_b_ids": part_b_ids,
    }
    comp = base64.b64encode(
        zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), 9)
    ).decode("ascii")

    runner = f'''import base64, collections, json, math, os, random, subprocess, sys, time, zlib
from pathlib import Path

WALL_PART_A = 1800.0
WALL_PART_B = 900.0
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
    print("=== COLAB GPU M36 PILOT START ===", flush=True)
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
        print("GPU:", smi.stdout.strip(), flush=True)
    except Exception as e:
        print("nvidia-smi err:", e, flush=True)

    cp = ensure_cupy()
    ngpu = cp.cuda.runtime.getDeviceCount()
    print(f"Detected {{ngpu}} GPU(s)", flush=True)

    data = json.loads(zlib.decompress(base64.b64decode(PAYLOAD_B64)).decode("utf-8"))
    Path("/tmp/beam_sched.cpp").write_text(data["beam_cpp"], encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", "/tmp/beam_sched.cpp", "-o", "/tmp/beam_sched"], check=True)
    print("Compiled /tmp/beam_sched", flush=True)

    _g, _l = {{}}, {{}}
    exec(data["gpu_mitm2"], _g)
    exec(data["lns_gpu"], _l)
    GPUMITM2 = _g["GPUMITM2"]
    verify_chain = _g["verify_chain"]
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
    eng = GPUMITM2(0)
    rng = random.Random(36001)

    # ---------------- PART A: Targeted lns_gpu_v2 ----------------
    print(f"\\n--- PART A: GPU LNS v2 on {{len(data['part_a_ids'])}} targets (budget={{WALL_PART_A:.0f}}s) ---", flush=True)
    wins_a = 0
    gain_a = 0
    for idx, pid in enumerate(data["part_a_ids"]):
        if time.time() - t0 > WALL_PART_A:
            break
        p = PUZ[pid]
        start_prog = p["prog"]
        nodes = to_nodes(p, start_prog)
        best_len = sum(1 for x in nodes if x[1] is not None)
        best_nodes = nodes
        t_slice = min(time.time() + 60.0, t0 + WALL_PART_A)
        iters = 0
        acc = 0
        while time.time() < t_slice:
            nn, d = lns_iteration(p, nodes, eng, rng, kmax=4, maxshare=12, p_plateau=0.35, maxc=5)
            iters += 1
            if nn is not None:
                acc += 1
                nodes = nn
                L_ = sum(1 for x in nodes if x[1] is not None)
                if L_ < best_len:
                    best_len = L_
                    best_nodes = nodes
        if best_len < len(start_prog):
            prog = beam_compile_nodes(p, best_nodes)
            if prog is not None and len(prog) < len(start_prog):
                gain = len(start_prog) - len(prog)
                wins_a += 1
                gain_a += gain
                p["prog"] = prog
                rec = {{"id": pid, "family": p["family"], "len": len(prog), "gain": gain, "program": prog}}
                print("GPU_WIN_JSON:" + json.dumps(rec, separators=(",", ":")), flush=True)
        if (idx + 1) % 5 == 0 or best_len < len(start_prog):
            print(f"[A {{time.time()-t0:6.1f}}s] {{idx+1}}/{{len(data['part_a_ids'])}} {{pid}} ({{p['family']}}) start={{len(start_prog)}} best={{best_len}} iters={{iters}} acc={{acc}} wins={{wins_a}}(-{{gain_a}})", flush=True)

    # ---------------- PART B: Fresh MST + MITM Structural Benchmark ----------------
    t_b0 = time.time()
    print(f"\\n--- PART B: Fresh MST+MITM Benchmark on {{len(data['part_b_ids'])}} puzzles (budget={{WALL_PART_B:.0f}}s) ---", flush=True)

    def build_toolkit(p, max_k0=32):
        L = p["limit"]
        nodes = []
        vidx = {{}}
        for s in p["starts"]:
            if s not in vidx:
                vidx[s] = len(nodes)
                nodes.append((s, None, -1, -1))
        def add_op(op, a, b):
            if a not in vidx or b not in vidx:
                return None
            if op == "+": v = a + b
            elif op == "-": v = a - b
            elif op == "*": v = a * b
            else:
                if b == 0 or a % b: return None
                v = a // b
            if not (1 <= v <= L) or v in vidx:
                return v if (1 <= v <= L and v in vidx) else None
            if len(nodes) >= max_k0:
                return None
            vidx[v] = len(nodes)
            nodes.append((v, op, vidx[a], vidx[b]))
            return v
        # Seed 1 and small integers
        s0 = p["starts"][0]
        add_op("/", s0, s0)  # 1
        for x in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 20, 25, 32, 64, 100):
            if len(nodes) >= max_k0: break
            if x in vidx: continue
            # try simple build from existing
            vals = list(vidx.keys())
            found = False
            for a in vals:
                for b in vals:
                    for op, r in (("+", a+b), ("*", a*b), ("-", a-b)):
                        if r == x and add_op(op, a, b) is not None:
                            found = True; break
                    if found: break
                if found: break
        # Add a few pairwise diffs/products of starts
        for i, a in enumerate(p["starts"]):
            for b in p["starts"][i:]:
                if len(nodes) >= max_k0: break
                add_op("+", a, b)
                if a > b: add_op("-", a, b)
                elif b > a: add_op("-", b, a)
        return nodes, vidx

    def mst_order(targets):
        rem = list(dict.fromkeys(targets))
        rem.sort()
        ordered = [rem.pop(0)]
        while rem:
            best_i = 0
            best_w = 10**9
            for i, ti in enumerate(rem):
                for tj in ordered:
                    for q in (1, 2, 3, 4):
                        d = abs(ti - q * tj)
                        w = d.bit_length() + (1 if q > 1 else 0)
                        if w < best_w:
                            best_w = w
                            best_i = i
            ordered.append(rem.pop(best_i))
        return ordered

    for pid in data["part_b_ids"]:
        if time.time() - t_b0 > WALL_PART_B:
            break
        p = PUZ[pid]
        L = p["limit"]
        nodes, vidx = build_toolkit(p, max_k0=28)
        tset = set(p["targets"])
        order = mst_order(p["targets"])
        built_targets = []
        ok = True
        for T in order:
            if T in vidx:
                built_targets.append(T)
                continue
            # Active pool capped at 75: starts + built targets + recent intermediates
            pool = list(dict.fromkeys(p["starts"] + built_targets))
            for x in reversed(nodes):
                if len(pool) >= 75: break
                if x[0] not in pool:
                    pool.append(x[0])
            eng.build(pool, L)
            c, steps = eng.solve(T, maxc=5)
            if c is None:
                # Try 1-step q*T_j + MITM on remainder
                best_bridge = None
                for tj in built_targets[-12:]:
                    for q in (1, 2, 3, 4):
                        qval = q * tj
                        if qval > L: continue
                        diff = abs(T - qval)
                        if diff == 0: continue
                        c2, st2 = eng.solve(diff, maxc=4)
                        if c2 is not None:
                            cost_b = c2 + (1 if q == 1 else 2) + 1
                            if best_bridge is None or cost_b < best_bridge[0]:
                                best_bridge = (cost_b, tj, q, qval, st2)
                if best_bridge is not None:
                    _, tj, q, qval, st2 = best_bridge
                    steps = []
                    if q == 2 and qval not in vidx:
                        steps.append((qval, "+", tj, tj))
                    elif q == 3 and qval not in vidx:
                        if 2 * tj not in vidx: steps.append((2 * tj, "+", tj, tj))
                        steps.append((qval, "+", 2 * tj, tj))
                    elif q == 4 and qval not in vidx:
                        if 2 * tj not in vidx: steps.append((2 * tj, "+", tj, tj))
                        steps.append((qval, "+", 2 * tj, 2 * tj))
                    steps.extend(st2)
                    diff = abs(T - qval)
                    if T > qval: steps.append((T, "+", qval, diff))
                    else: steps.append((T, "-", qval, diff))
                    c = len(steps)
            if c is None:
                ok = False
                print(f"MST_BENCH {{pid}} FAILED on target {{T}}", flush=True)
                break
            for v, op, a, b in steps:
                if v not in vidx:
                    vidx[v] = len(nodes)
                    nodes.append((v, op, vidx[a], vidx[b]))
            built_targets.append(T)
        if not ok:
            continue
        # Prune dead intermediates via to_nodes-like DCE and schedule
        keep = [False] * len(nodes)
        st = [k for k, x in enumerate(nodes) if x[0] in tset]
        while st:
            k = st.pop()
            if keep[k]: continue
            keep[k] = True
            if nodes[k][1] is not None: st += [nodes[k][2], nodes[k][3]]
        remap = {{}}
        pruned = []
        for k, x in enumerate(nodes):
            if x[1] is None or keep[k]:
                v, op, a, b = x
                if op is not None: a, b = remap[a], remap[b]
                remap[k] = len(pruned); pruned.append((v, op, a, b))
        prog = beam_compile_nodes(p, pruned)
        if prog is None:
            print(f"MST_BENCH {{pid}} REG_FAIL nodes={{len(pruned)}}", flush=True)
            continue
        m35_len = len(p["prog"])
        fresh_len = len(prog)
        diff = fresh_len - m35_len
        print(f"MST_BENCH {{pid}} ({{p['family']}}) m35={{m35_len}} fresh={{fresh_len}} diff={{diff:+d}}", flush=True)
        if fresh_len < m35_len:
            rec = {{"id": pid, "family": p["family"], "len": fresh_len, "gain": m35_len - fresh_len, "program": prog}}
            print("GPU_WIN_JSON:" + json.dumps(rec, separators=(",", ":")), flush=True)

    print(f"=== COLAB GPU M36 PILOT DONE elapsed={{time.time()-t0:.1f}}s wins_a={{wins_a}}(-{{gain_a}}) ===", flush=True)

if __name__ == "__main__":
    main()
'''
    out = Path("/tmp/run_colab_gpu_m36.py")
    out.write_text(runner, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size} bytes), part_a={len(part_a_ids)}, part_b={len(part_b_ids)}")


if __name__ == "__main__":
    main()
