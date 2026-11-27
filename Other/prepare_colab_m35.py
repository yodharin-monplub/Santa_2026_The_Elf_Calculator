import base64
import collections
import json
import zlib
from pathlib import Path

import pandas as pd


def make_runner(cpp_src, jobs_list, bundle, secs, seed_base, flags, wave_tag):
    # jobs_list entries: [pid, use_alt_idx] where use_alt_idx = -1 (best prog) or 0..k (alts[idx])
    payload = {"cpp": cpp_src, "jobs": jobs_list, "puzzles": bundle}
    comp = base64.b64encode(zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")
    flag_str = json.dumps(flags)

    return f'''import base64, collections, json, os, subprocess, threading, time, zlib
from concurrent.futures import ThreadPoolExecutor

WALL_BUDGET = 5400.0  # 90 minutes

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

def encode_block(pz, start_prog):
    pid = pz["id"]
    s = ["P", pid, str(len(pz["starts"]))] + [str(x) for x in pz["starts"]]
    s += [str(len(pz["targets"]))] + [str(x) for x in pz["targets"]]
    s += [str(pz["limit"]), str(pz["regs"]), str(len(start_prog))]
    lines = [" ".join(s)] + [f"{{op}} {{i}} {{j}} {{d}}" for op, i, j, d in start_prog]
    all_alts = [pz["prog"]] + pz["alts"]
    added = 0
    for ap in all_alts:
        if ap != start_prog and len(ap) <= len(pz["prog"]) + 12:
            lines.append(f"A {{pid}} {{len(ap)}}")
            lines.extend(f"{{op}} {{i}} {{j}} {{d}}" for op, i, j, d in ap)
            added += 1
            if added >= 8: break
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
    with open("/tmp/triwalk_v6.cpp", "w", encoding="utf-8") as f:
        f.write(data["cpp"])
    exe = "/tmp/triwalk_v6"
    subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", "/tmp/triwalk_v6.cpp", "-o", exe], check=True)
    workers = os.cpu_count() or 8
    puzzles = data["puzzles"]
    jobs = data["jobs"]
    print(f"Colab triwalk_v6 {wave_tag} ready: {{workers}} CPU workers, {{len(jobs)}} jobs, {secs}s/job, budget={{WALL_BUDGET}}s", flush=True)

    lock = threading.Lock()
    stats = collections.Counter()
    base_flags = {flag_str}

    def run_one(idx_job):
        idx, (pid, alt_idx) = idx_job
        if time.time() - t0 > WALL_BUDGET:
            return
        with lock:
            pz = dict(puzzles[pid])
        start_prog = pz["prog"] if alt_idx < 0 or alt_idx >= len(pz["alts"]) else pz["alts"][alt_idx]
        inp = encode_block(pz, start_prog)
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
                        print(f"M35_WIN:{{json.dumps(rec, separators=(',', ':'))}}", flush=True)
                    elif info == old_len and prog != puzzles[pid]["prog"]:
                        rec = {{"id": pid, "len": info, "program": prog}}
                        print(f"M35_VAR:{{json.dumps(rec, separators=(',', ':'))}}", flush=True)
            if stats["runs"] % 4 == 0:
                print(f"[{wave_tag} {{time.time()-t0:6.1f}}s] done={{stats['runs']}}/{{len(jobs)}} wins={{stats['wins']}} gain={{stats['gain']}} err={{stats['err']}}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run_one, enumerate(jobs)))

    print(f"WAVE_DONE {wave_tag} elapsed={{time.time()-t0:.1f}}s runs={{stats['runs']}} wins={{stats['wins']}} gain={{stats['gain']}}", flush=True)

if __name__ == "__main__":
    main()
'''


def main():
    cpp_src = Path("Model/model35/triwalk_v6.cpp").read_text(encoding="utf-8")
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    best_df = pd.read_csv("Model/model35/submission.csv").set_index("id")
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())
    fresh_obj = json.loads(Path("Other/m35_fresh_ids.json").read_text())
    m34_n = fresh_obj.get("m35_changed_count", fresh_obj.get("m34_changed_count", 0))
    fresh_rank = {pid: i for i, pid in enumerate(fresh_obj["ids"])}

    best_map = {pid: json.loads(best_df.loc[pid, "program"]) for pid in best_df.index}
    alts_map = collections.defaultdict(list)
    for ln in open("Other/lineages_m35_diverse.jsonl", "r", encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        pid = obj["id"]
        for lin in obj["lineages"]:
            if lin["program"] != best_map[pid]:
                alts_map[pid].append(lin["program"])

    puz_info = {}
    wave_g_best, wave_h_cands = [], []
    for row in puz_df.itertuples():
        pid = row.id
        fam = families.get(pid, "unknown")
        bl = len(best_map[pid])
        frank = fresh_rank.get(pid, 9999)
        is_m34_new = 0 if frank < m34_n else 1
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
        # Wave G: 20 newly improved m34 puzzles first + all mult (61..125) + shared (87..155)
        if is_m34_new == 0 and bl >= 30:
            wave_g_best.append((0, frank, bl, pid))
        elif fam == "multiplicative" and 61 <= bl <= 125:
            wave_g_best.append((1 if frank < 9999 else 2, -bl, bl, pid))
        elif fam == "shared" and 87 <= bl <= 155:
            wave_g_best.append((3, bl, bl, pid))

        # Wave H: mixed (95..216) + independent (149..273), plus <70%-overlap alt-lineage seeds
        if fam in ("mixed", "independent") and bl >= 95:
            prio = 0 if is_m34_new == 0 else (1 if fam == "mixed" else 2)
            wave_h_cands.append((prio, frank, -(len(alts_map[pid]) > 0), bl, pid))

    wave_g_best.sort()
    jobs_g = [[x[3], -1] for x in wave_g_best[:300]]
    used_g_pids = {j[0] for j in jobs_g}

    wave_h_cands.sort()
    jobs_h = []
    for _, _, _, _, pid in wave_h_cands[:120]:
        jobs_h.append([pid, -1])
        if alts_map[pid]:
            jobs_h.append([pid, 0])
        if len(jobs_h) >= 200:
            break
    used_h_pids = {j[0] for j in jobs_h}

    flags_g = ["--spare", "28", "--spare-frac", "0.40", "--shrink-every", "256", "--shrink-trials", "2",
               "--pu0", "0.018", "--pu1", "0.00004", "--xover-every", "0", "--cycles", "2", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"]
    flags_h = ["--spare", "22", "--spare-frac", "0.35", "--shrink-every", "128", "--shrink-trials", "2",
               "--pu0", "0.015", "--pu1", "0.00005", "--xover-every", "0", "--cycles", "2", "--rb", "0.85", "--deep", "0.40", "--hot", "0.35"]

    src_g = make_runner(cpp_src, jobs_g, {k: puz_info[k] for k in used_g_pids}, 180, 3550000, flags_g, "WaveG")
    src_h = make_runner(cpp_src, jobs_h, {k: puz_info[k] for k in used_h_pids}, 300, 3560000, flags_h, "WaveH")

    Path("/tmp/run_colab_m35_g.py").write_text(src_g, encoding="utf-8")
    Path("/tmp/run_colab_m35_h.py").write_text(src_h, encoding="utf-8")
    print(f"Prepared /tmp/run_colab_m35_g.py ({len(jobs_g)} jobs, {len(src_g):,} bytes) & /tmp/run_colab_m35_h.py ({len(jobs_h)} jobs, {len(src_h):,} bytes)", flush=True)


if __name__ == "__main__":
    main()
