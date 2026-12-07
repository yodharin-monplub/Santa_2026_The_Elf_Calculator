import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "other")
from colab_bridge import load_live_best
from kaggle_gpu_m49_w2 import encode_p_block
from push_gpu_shard4 import select_80_shard4_puzzles
from validator import validate_program

COLAB_BIN = "/home/ai3/.local/bin/colab"
SRC_DIR = Path("other/solvers")
HARVEST_DIR = Path("other/kaggle_runs/colab_cli")
LOCAL_TMP = Path("/tmp/colab_cli_harvest")


def run_colab(args, timeout=180, check=False):
    cmd = [COLAB_BIN] + args
    cp = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and cp.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed rc={cp.returncode}:\n{cp.stdout}\n{cp.stderr}")
    return cp


def colab_ssh(session: str, remote_cmd: str, timeout=3600, check=True):
    # Wrap remote_cmd cleanly without relying on interactive TTY
    cp = run_colab(["ssh", "-s", session, "--", remote_cmd], timeout=timeout, check=False)
    if check and cp.returncode != 0:
        raise RuntimeError(f"colab ssh ({session}) failed rc={cp.returncode}:\n{cp.stdout}\n{cp.stderr}")
    return cp


def check_auth():
    print("=== Checking colab sessions & compute-unit balance ===", flush=True)
    cp_s = run_colab(["sessions"], timeout=25)
    print(f"[sessions rc={cp_s.returncode}]\n{(cp_s.stdout or cp_s.stderr).strip()}", flush=True)
    if cp_s.returncode != 0:
        return False
    cp_u = run_colab(["usage"], timeout=25)
    print(f"[usage rc={cp_u.returncode}]\n{(cp_u.stdout or cp_u.stderr).strip()}", flush=True)
    return True


def ensure_session(session: str, gpu_prefs=("A100", "L4", "H100", "T4")):
    cp_s = run_colab(["sessions"], timeout=25)
    out = (cp_s.stdout or "") + (cp_s.stderr or "")
    if session in out:
        print(f"Reusing existing Colab session: {session}", flush=True)
        return
    last_err = ""
    for gpu in gpu_prefs:
        print(f"Provisioning Colab session '{session}' with --gpu {gpu}...", flush=True)
        cp = run_colab(["new", "-s", session, "--gpu", gpu], timeout=120)
        msg = ((cp.stdout or "") + (cp.stderr or "")).strip()
        if cp.returncode == 0:
            print(f"Provisioned {session} (--gpu {gpu}):\n{msg}", flush=True)
            return
        last_err = msg
        print(f"  --gpu {gpu} unavailable/declined: {msg[:240]}", flush=True)
    raise RuntimeError(f"Failed to provision Colab GPU session {session}: {last_err}")


def setup_remote_solver(session: str):
    gpu_info = colab_ssh(
        session,
        "nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader && nproc",
        timeout=60,
    ).stdout.strip().splitlines()
    parts = [x.strip() for x in gpu_info[0].split(",")]
    gpu_name = parts[0]
    vram_mib = int(parts[1].split()[0])
    cap = parts[2].replace(".", "")
    ncpu = int(gpu_info[-1].strip()) if len(gpu_info) >= 2 else 8

    bloom_log2 = 34 if vram_mib >= 22000 else 32
    max_shifts = 48 if vram_mib >= 22000 else 32
    if vram_mib >= 38000:
        chains = 8
    elif vram_mib >= 22000:
        chains = 6
    else:
        chains = 4

    print(
        f"[{session}] Remote HW: {gpu_name} ({vram_mib} MiB, sm_{cap}), {ncpu} CPUs -> "
        f"BLOOM_LOG2={bloom_log2} MAX_SHIFTS={max_shifts} chains={chains}",
        flush=True,
    )

    colab_ssh(session, "mkdir -p /content/s26_build /content/s26_out", timeout=30)
    run_colab(["upload", "-s", session, str(SRC_DIR / "gpjw_engine_ts.hpp"), "/content/s26_build/gpjw_engine_ts.hpp"], timeout=120, check=True)
    run_colab(["upload", "-s", session, str(SRC_DIR / "gpu_d2_triwalk_v3.cu"), "/content/s26_build/gpu_d2_triwalk_v3.cu"], timeout=120, check=True)

    compile_cmd = (
        f"nvcc -O3 -arch=sm_{cap} -std=c++20 "
        f"-DBLOOM_LOG2={bloom_log2} -DMAX_SHIFTS_CFG={max_shifts} "
        f"-Xcompiler -fopenmp -I/content/s26_build "
        f"/content/s26_build/gpu_d2_triwalk_v3.cu -o /content/s26_build/gpu_d2_triwalk_v3"
    )
    print(f"[{session}] Compiling remote CUDA binary...", flush=True)
    colab_ssh(session, compile_cmd, timeout=300)
    return {"gpu_name": gpu_name, "vram_mib": vram_mib, "cap": cap, "ncpu": ncpu, "chains": chains}


def build_priority_queue(puz_df, best_prog, fams, max_puzzles=320):
    ordered = []
    seen = set()

    def add(pid):
        if pid in puz_df.index and pid not in seen:
            seen.add(pid)
            ordered.append(pid)

    w2_mf = Path("other/solvers/shard_manifest_w2.json")
    w2_entries = json.loads(w2_mf.read_text()) if w2_mf.exists() else []
    # Untouched Shard 1 -> Shard 4 -> Shard 0 -> Shard 2 -> highest independent/mixed/shared
    for m in w2_entries:
        if m.get("shard") == 1:
            add(m["pid"])
    for pid in select_80_shard4_puzzles(puz_df, best_prog):
        add(pid)
    for m in w2_entries:
        if m.get("shard") in (0, 2):
            add(m["pid"])
    for pid in sorted(
        [p for p in puz_df.index if p not in seen and fams.get(p) in ("independent", "mixed", "shared")],
        key=lambda p: -len(best_prog[p]),
    ):
        add(pid)
        if len(ordered) >= max_puzzles:
            break
    return ordered[:max_puzzles]


def load_alts_map(puz_df, best_prog, limit_per_pid=4):
    pinfo = {
        pid: (
            json.loads(r["starting_values"]),
            json.loads(r["targets"]),
            int(r["value_limit"]),
            int(r["registers"]),
        )
        for pid, r in puz_df.iterrows()
    }
    alts = collections.defaultdict(list)
    seen = {pid: {json.dumps(best_prog[pid], separators=(",", ":"))} for pid in puz_df.index}
    for jp in ("other/m49_hybrids.jsonl", "other/m49_local_alts.jsonl", "other/lineage_bank.jsonl"):
        p = Path(jp)
        if not p.exists():
            continue
        for ln in open(p, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            pid, pr = d.get("id"), d.get("program")
            if pid not in pinfo or not pr or len(alts[pid]) >= limit_per_pid:
                continue
            if len(pr) > len(best_prog[pid]) + 1:
                continue
            ks = json.dumps(pr, separators=(",", ":"))
            if ks in seen[pid]:
                continue
            ok, _ = validate_program(*pinfo[pid], pr)
            if ok:
                seen[pid].add(ks)
                alts[pid].append(pr)
    return alts


def parse_and_harvest(wins_path: Path, vsets_path: Path, puz_df, best_prog, tag_prefix: str):
    pinfo = {
        pid: (
            json.loads(r["starting_values"]),
            json.loads(r["targets"]),
            int(r["value_limit"]),
            int(r["registers"]),
        )
        for pid, r in puz_df.iterrows()
    }
    new_wins = []
    if wins_path.exists():
        lines = wins_path.read_text(encoding="utf-8", errors="replace").splitlines()
        i = 0
        while i < len(lines):
            toks = lines[i].split()
            i += 1
            if not toks or toks[0] != "R" or len(toks) < 4:
                continue
            pid = toks[1]
            new_len = int(toks[3])
            prog = []
            for _ in range(new_len):
                if i >= len(lines):
                    break
                ot, a, b, d = lines[i].split()
                i += 1
                prog.append([ot, int(a), int(b), int(d)])
            if pid in pinfo and len(prog) == new_len:
                ok, n = validate_program(*pinfo[pid], prog)
                if ok and n < len(best_prog[pid]):
                    old_n = len(best_prog[pid])
                    best_prog[pid] = prog
                    new_wins.append({"id": pid, "old": old_n, "len": n, "tag": tag_prefix, "program": prog})

    # Schedule any strictly shorter V ValueSets locally via other/bin/sched_v2
    v_cnt, a_cnt = 0, 0
    if vsets_path.exists():
        vlines = vsets_path.read_text(encoding="utf-8", errors="replace").splitlines()
        new_alts = []
        v_blocks = []
        i = 0
        while i < len(vlines):
            toks = vlines[i].split()
            i += 1
            if not toks:
                continue
            if toks[0] == "V" and len(toks) >= 5:
                v_cnt += 1
                pid = toks[1]
                vals = [int(x) for x in toks[4:]]
                if pid in pinfo and len(vals) < len(best_prog[pid]):
                    v_blocks.append((pid, vals))
            elif toks[0] == "A" and len(toks) >= 3:
                pid = toks[1]
                alen = int(toks[2])
                prog = []
                for _ in range(alen):
                    if i >= len(vlines):
                        break
                    ot, a, b, d = vlines[i].split()
                    i += 1
                    prog.append([ot, int(a), int(b), int(d)])
                if pid in pinfo and len(prog) == alen:
                    ok, n = validate_program(*pinfo[pid], prog)
                    if ok and n <= len(best_prog[pid]) + 1:
                        a_cnt += 1
                        new_alts.append({"id": pid, "len": n, "tag": tag_prefix, "program": prog})
        if new_alts:
            with open("other/m49_local_alts.jsonl", "a", encoding="utf-8") as af:
                for al in new_alts:
                    af.write(json.dumps(al, separators=(",", ":")) + "\n")

        sched_bin = Path("other/bin/sched_v2")
        if v_blocks and sched_bin.exists():
            # Keep only strictly shorter unscheduled V ValueSets
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
                in_vp = Path(tf.name)
                for pid, vals in v_blocks:
                    st, tg, lim, regs = pinfo[pid]
                    hdr = ["P", pid, str(len(st))] + [str(x) for x in st] + [str(len(tg))] + [str(x) for x in tg] + [str(lim), str(regs), str(len(vals))]
                    tf.write(" ".join(hdr) + "\n")
                    tf.write(" ".join(str(v) for v in vals) + "\n")
            out_vp = Path(str(in_vp) + ".out")
            subprocess.run([str(sched_bin), "--in", str(in_vp), "--out", str(out_vp), "--restarts", "24", "--nodes", "300000"], capture_output=True, text=True, timeout=180)
            if out_vp.exists():
                slines = out_vp.read_text(encoding="utf-8", errors="replace").splitlines()
                si = 0
                while si < len(slines):
                    toks = slines[si].split()
                    si += 1
                    if toks and toks[0] == "R" and len(toks) >= 4:
                        pid, nlen = toks[1], int(toks[3])
                        prog = []
                        for _ in range(nlen):
                            ot, a, b, d = slines[si].split()
                            si += 1
                            prog.append([ot, int(a), int(b), int(d)])
                        ok, n = validate_program(*pinfo[pid], prog)
                        if ok and n < len(best_prog[pid]):
                            old_n = len(best_prog[pid])
                            best_prog[pid] = prog
                            new_wins.append({"id": pid, "old": old_n, "len": n, "tag": f"{tag_prefix}_schedv2", "program": prog})
                out_vp.unlink(missing_ok=True)
            in_vp.unlink(missing_ok=True)

    if new_wins:
        with open("other/m49_local_wins.jsonl", "a", encoding="utf-8") as wf:
            for w in new_wins:
                wf.write(json.dumps(w, separators=(",", ":")) + "\n")
    return new_wins, v_cnt, a_cnt


def launch(args):
    if not check_auth():
        raise SystemExit("Colab CLI not authenticated. Finish 1-time OAuth first.")
    session = args.session
    gpu_prefs = tuple(x.strip() for x in args.gpu_prefs.split(",") if x.strip())
    ensure_session(session, gpu_prefs=gpu_prefs)
    hw = setup_remote_solver(session)

    puz_df, _, best_prog = load_live_best()
    fams = json.loads(Path("data/external/rosswade/families.json").read_text())
    queue = build_priority_queue(puz_df, best_prog, fams, max_puzzles=args.max_puzzles)
    alts_map = load_alts_map(puz_df, best_prog)
    puz_idx = puz_df
    pinfo = {
        pid: (
            json.loads(r["starting_values"]),
            json.loads(r["targets"]),
            int(r["value_limit"]),
            int(r["registers"]),
        )
        for pid, r in puz_idx.iterrows()
    }

    HARVEST_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_TMP.mkdir(parents=True, exist_ok=True)

    chains = args.chains if args.chains > 0 else hw["chains"]
    chunks = [queue[i : i + args.chunk_size] for i in range(0, len(queue), args.chunk_size)]
    print(f"[{session}] Dispatching {len(queue)} puzzles across {len(chunks)} chunks (chunk_size={args.chunk_size}, time={args.time_per_puzzle}s, chains={chains})", flush=True)

    total_saved = 0
    for cidx, chunk in enumerate(chunks[args.start_chunk :], start=args.start_chunk):
        cname = f"chunk_{cidx:02d}"
        local_in = LOCAL_TMP / f"{cname}.txt"
        with open(local_in, "w", encoding="utf-8") as f:
            for pid in chunk:
                st, tg, lim, regs = pinfo[pid]
                f.write(encode_p_block(pid, st, tg, lim, regs, best_prog[pid], alts_map[pid]))

        remote_in = f"/content/s26_build/{cname}.txt"
        remote_wins = f"/content/s26_out/wins_{cname}.txt"
        remote_vsets = f"/content/s26_out/vsets_{cname}.txt"
        remote_log = f"/content/s26_out/log_{cname}.txt"
        run_colab(["upload", "-s", session, str(local_in), remote_in], timeout=120, check=True)

        seed = args.seed + cidx * 101
        rcmd = (
            f"/content/s26_build/gpu_d2_triwalk_v3 --gpu 0 --chains {chains} "
            f"--time {args.time_per_puzzle} --seed {seed} "
            f"--in {remote_in} --out {remote_wins} --vset {remote_vsets} 2>{remote_log} "
            f"&& tail -n 12 {remote_log}"
        )
        t0 = time.time()
        print(f"[{session}] Running {cname} ({len(chunk)} puzzles: {chunk[0]}..{chunk[-1]})...", flush=True)
        cp = colab_ssh(session, rcmd, timeout=max(900, len(chunk) * (args.time_per_puzzle + 320)), check=False)
        print(f"[{session}] {cname} rc={cp.returncode} dt={time.time()-t0:.1f}s\n{(cp.stdout or '').strip()}", flush=True)

        lwins = LOCAL_TMP / f"wins_{cname}.txt"
        lvsets = LOCAL_TMP / f"vsets_{cname}.txt"
        llog = LOCAL_TMP / f"log_{cname}.txt"
        run_colab(["download", "-s", session, remote_wins, str(lwins)], timeout=120)
        run_colab(["download", "-s", session, remote_vsets, str(lvsets)], timeout=120)
        run_colab(["download", "-s", session, remote_log, str(llog)], timeout=120)
        for fp in (lwins, lvsets, llog):
            if fp.exists():
                shutil.copyfile(fp, HARVEST_DIR / fp.name)

        new_wins, v_cnt, a_cnt = parse_and_harvest(lwins, lvsets, puz_df, best_prog, f"colab_{hw['gpu_name'].replace(' ', '_')}_{cname}")
        saved_chunk = sum(w["old"] - w["len"] for w in new_wins)
        total_saved += saved_chunk
        cur_tot = sum(len(v) for v in best_prog.values())
        print(f"[{session}] {cname} harvested: wins={len(new_wins)} (-{saved_chunk} ops), vsets={v_cnt}, alts={a_cnt} | total_saved=-{total_saved}, live_best={cur_tot:,}", flush=True)
        for w in new_wins:
            print(f"  WIN {w['id']}: {w['old']}->{w['len']} (-{w['old']-w['len']})", flush=True)

    if args.stop_when_done:
        run_colab(["stop", "-s", session], timeout=60)
        print(f"[{session}] Stopped cleanly.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    lp = sub.add_parser("launch")
    lp.add_argument("--session", default="s26_g0")
    lp.add_argument("--gpu-prefs", default="A100,L4,H100,T4")
    lp.add_argument("--max-puzzles", type=int, default=160)
    lp.add_argument("--chunk-size", type=int, default=12)
    lp.add_argument("--start-chunk", type=int, default=0)
    lp.add_argument("--time-per-puzzle", type=int, default=120)
    lp.add_argument("--chains", type=int, default=0)
    lp.add_argument("--seed", type=int, default=60000)
    lp.add_argument("--stop-when-done", action="store_true")
    args = ap.parse_args()
    if args.cmd == "check":
        sys.exit(0 if check_auth() else 1)
    elif args.cmd == "launch":
        launch(args)


if __name__ == "__main__":
    main()
