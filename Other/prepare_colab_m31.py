import base64
import collections
import json
import zlib
from pathlib import Path

import pandas as pd


def make_runner(cpp_src, picked_ids, bundle, secs, seed_base, flags, wave_tag):
    payload = {"cpp": cpp_src, "order": picked_ids, "puzzles": bundle}
    comp = base64.b64encode(zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")
    flag_str = json.dumps(flags)

    return f'''import base64, collections, json, os, subprocess, threading, time, zlib
from concurrent.futures import ThreadPoolExecutor

WALL_BUDGET = 3600.0  # 60 minutes

def validate_program(starts, targets, value_limit, num_registers, program):
    if not isinstance(program, list) or len(program) > 4096: return False, "too long"
    regs = [None] * num_registers
    for i, v in enumerate(starts): regs[i] = int(v)
    seen = set(int(v) for v in starts)
    target_set = set(int(t) for t in targets)
    for instr in program:
        if not (isinstance(instr, list) and len(instr) == 4): return False, "bad"
        op, s1, s2, dst = instr
        a, b = regs[s1], regs[s2]
        if a is None or b is None: return False, "uninit"
        if op == "+": res = a + b
        elif op == "-": res = a - b
        elif op == "*": res = a * b
        elif op == "/":
            if b == 0 or a % b != 0: return False, "div"
            res = a // b
        else: return False, "op"
        if not (1 <= res <= value_limit): return False, "range"
        regs[dst] = res; seen.add(res)
    if not target_set.issubset(seen): return False, "missing"
    if len(json.dumps(program, separators=(",", ":")).encode("utf-8")) > 131072: return False, "bytes"
    return True, len(program)

def encode_block(pz):
    pid = pz["id"]
    s = ["P", pid, str(len(pz["starts"]))] + [str(x) for x in pz["starts"]]
    s += [str(len(pz["targets"]))] + [str(x) for x in pz["targets"]]
    s += [str(pz["limit"]), str(pz["regs"]), str(len(pz["prog"]))]
    lines = [" ".join(s)] + [f"{{op}} {{i}} {{j}} {{d}}" for op, i, j, d in pz["prog"]]
    for ap in pz["alts"][:8]:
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
            res[pid] = prog
            k += n + 1
        else:
            k += 1
    return res

def main():
    t0 = time.time()
    data = json.loads(zlib.decompress(base64.b64decode({comp!r})).decode("utf-8"))
    with open("/tmp/triwalk_v3.cpp", "w", encoding="utf-8") as f:
        f.write(data["cpp"])
    exe = "/tmp/triwalk_v3"
    subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", "/tmp/triwalk_v3.cpp", "-o", exe], check=True)
    workers = os.cpu_count() or 8
    puzzles = data["puzzles"]
    order = data["order"]
    print(f"Colab triwalk_v3 {wave_tag} ready: {{workers}} CPU workers, {{len(order)}} puzzles, {secs}s/puz, budget={{WALL_BUDGET}}s", flush=True)

    lock = threading.Lock()
    stats = collections.Counter()
    base_flags = {flag_str}

    def run_one(idx_pid):
        idx, pid = idx_pid
        if time.time() - t0 > WALL_BUDGET:
            return
        with lock:
            pz = dict(puzzles[pid])
        inp = encode_block(pz)
        seed = {seed_base} + idx
        cmd = [exe, "--time", "{secs}", "--seed", str(seed)] + base_flags
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout={secs * 3 + 90})
        except Exception:
            with lock: stats["err"] += 1
            return
        parsed = parse_results(r.stdout)
        with lock:
            stats["runs"] += 1
            if pid in parsed:
                prog = parsed[pid]
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], prog)
                if ok:
                    old_len = len(puzzles[pid]["prog"])
                    if info < old_len:
                        gain = old_len - info
                        puzzles[pid]["prog"] = prog
                        stats["wins"] += 1
                        stats["gain"] += gain
                        rec = {{"id": pid, "family": pz["family"], "old_len": old_len, "len": info, "gain": gain, "program": prog}}
                        print(f"M31_WIN:{{json.dumps(rec, separators=(',', ':'))}}", flush=True)
                    elif info == old_len and prog != puzzles[pid]["prog"]:
                        rec = {{"id": pid, "len": info, "program": prog}}
                        print(f"M31_VAR:{{json.dumps(rec, separators=(',', ':'))}}", flush=True)
            if stats["runs"] % 8 == 0:
                print(f"[{wave_tag} {{time.time()-t0:6.1f}}s] done={{stats['runs']}}/{{len(order)}} wins={{stats['wins']}} gain={{stats['gain']}} err={{stats['err']}}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run_one, enumerate(order)))

    print(f"WAVE_DONE {wave_tag} elapsed={{time.time()-t0:.1f}}s runs={{stats['runs']}} wins={{stats['wins']}} gain={{stats['gain']}}", flush=True)

if __name__ == "__main__":
    main()
'''


def main():
    cpp_src = Path("Model/model30/triwalk_v3.cpp").read_text(encoding="utf-8")
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    m30_df = pd.read_csv("Model/model30/submission.csv").set_index("id")
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())

    best_map = {pid: json.loads(m30_df.loc[pid, "program"]) for pid in m30_df.index}
    alts_map = collections.defaultdict(list)
    for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        pid = obj["id"]
        bl = len(best_map[pid])
        for lin in obj["lineages"]:
            if lin["program"] != best_map[pid] and len(lin["program"]) <= bl + 8:
                alts_map[pid].append(lin["program"])

    puz_info = {}
    wave_a, wave_b = [], []
    for row in puz_df.itertuples():
        pid = row.id
        fam = families.get(pid, "unknown")
        bl = len(best_map[pid])
        puz_info[pid] = {
            "id": pid,
            "family": fam,
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
            "prog": best_map[pid],
            "alts": alts_map[pid][:8],
        }
        if fam == "multiplicative" and 62 <= bl <= 126:
            wave_a.append((0, bl, pid))
        elif fam == "shared" and 87 <= bl <= 145:
            wave_a.append((1, bl, pid))
        if fam == "mixed" and 95 <= bl <= 195:
            wave_b.append((0, -(len(alts_map[pid]) > 0), bl, pid))
        elif fam == "independent" and 149 <= bl <= 195:
            wave_b.append((1, -(len(alts_map[pid]) > 0), bl, pid))

    wave_a.sort()
    ids_a = [x[2] for x in wave_a[:339]]
    wave_b.sort()
    ids_b = [x[3] for x in wave_b[:260]]

    flags_a = ["--cycles", "2", "--xover-every", "0", "--max-up", "18", "--pu0", "0.02", "--pu1", "0.00005", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"]
    flags_b = ["--cycles", "2", "--xover-every", "0", "--max-up", "16", "--pu0", "0.015", "--pu1", "0.00008", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"]

    src_a = make_runner(cpp_src, ids_a, {k: puz_info[k] for k in ids_a}, 180, 1100000, flags_a, "WaveA")
    src_b = make_runner(cpp_src, ids_b, {k: puz_info[k] for k in ids_b}, 240, 1200000, flags_b, "WaveB")

    Path("/tmp/run_colab_m31_a.py").write_text(src_a, encoding="utf-8")
    Path("/tmp/run_colab_m31_b.py").write_text(src_b, encoding="utf-8")
    print(f"Prepared /tmp/run_colab_m31_a.py ({len(ids_a)} puz, {len(src_a):,} bytes) & /tmp/run_colab_m31_b.py ({len(ids_b)} puz, {len(src_b):,} bytes)", flush=True)


if __name__ == "__main__":
    main()
