import base64
import json
import zlib
from pathlib import Path

import pandas as pd


def main():
    puz = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m26 = pd.read_csv("Model/model26/submission.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    by_fam = {"independent": [], "mixed": []}
    for pid, row in puz.iterrows():
        fam = fams.get(pid, "unknown")
        if fam not in by_fam:
            continue
        prog = json.loads(m26.loc[pid, "program"])
        by_fam[fam].append({
            "id": pid,
            "family": fam,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "m26_len": len(prog),
        })

    # Include key named puzzles from Phase 7 Step 4 + hardest independent/mixed
    priority_ind = ["scored_0647", "scored_0001", "scored_0051", "scored_0352"]
    priority_mix = ["scored_0932", "scored_0203", "scored_0369", "scored_0493"]

    def pick_fam(fam, prio):
        pmap = {r["id"]: r for r in by_fam[fam]}
        out = [pmap[pid] for pid in prio if pid in pmap]
        seen = {r["id"] for r in out}
        rest = sorted([r for r in by_fam[fam] if r["id"] not in seen], key=lambda x: -x["m26_len"])
        out.extend(rest[: 8 - len(out)])
        return out

    ind = pick_fam("independent", priority_ind)
    mix = pick_fam("mixed", priority_mix)
    # Order first 2 for sanity check: scored_0647 (ind), scored_0932 (mix), then the rest
    puzzles = [ind[0], mix[0]] + ind[1:] + mix[1:]

    comp = base64.b64encode(zlib.compress(json.dumps(puzzles, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")
    gpu_src = Path("Model/model27/gpu_joint_synth.py").read_text(encoding="utf-8")

    runner = f"""import base64, json, zlib
{gpu_src}
if __name__ == '__main__':
    puzzles = json.loads(zlib.decompress(base64.b64decode({comp!r})).decode('utf-8'))
    run_all(puzzles)
"""
    out = Path("/tmp/run_m27_gpu.py")
    out.write_text(runner, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size:,} bytes): 16 puzzles (first 2 sanity={[p['id'] for p in puzzles[:2]]})")


if __name__ == "__main__":
    main()
