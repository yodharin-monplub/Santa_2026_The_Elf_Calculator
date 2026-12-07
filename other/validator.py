import json
import pandas as pd

def validate_program(starting_values, targets, value_limit, num_registers, program):
    if not isinstance(program, list) or len(program) > 4096:
        return False, "Program not a list or > 4096 instructions"
    regs = [None] * num_registers
    for i, v in enumerate(starting_values):
        regs[i] = int(v)
    seen = set(int(v) for v in starting_values)
    target_set = set(int(t) for t in targets)
    for step_idx, instr in enumerate(program):
        if not (isinstance(instr, list) and len(instr) == 4):
            return False, f"Step {step_idx}: bad format"
        op, s1, s2, dst = instr
        if not (0 <= s1 < num_registers and 0 <= s2 < num_registers and 0 <= dst < num_registers):
            return False, f"Step {step_idx}: register out of range"
        a, b = regs[s1], regs[s2]
        if a is None or b is None:
            return False, f"Step {step_idx}: uninitialized register"
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            if b == 0 or a % b != 0:
                return False, f"Step {step_idx}: inexact or zero division ({a}/{b})"
            res = a // b
        else:
            return False, f"Step {step_idx}: invalid op {op}"
        if not (1 <= res <= value_limit):
            return False, f"Step {step_idx}: value {res} out of [1, {value_limit}]"
        regs[dst] = res
        seen.add(res)
    missing = target_set - seen
    if missing:
        return False, f"Missing {len(missing)} targets"
    return True, len(program)

def validate_submission(puzzles_csv, sub_csv):
    puz = pd.read_csv(puzzles_csv)
    sub = pd.read_csv(sub_csv)
    if len(puz) != len(sub) or not (puz["id"] == sub["id"]).all():
        return False, "ID mismatch", None
    total_steps = 0
    for row_p, row_s in zip(puz.itertuples(), sub.itertuples()):
        starts = json.loads(row_p.starting_values)
        targets = json.loads(row_p.targets)
        prog = json.loads(row_s.program)
        ok, info = validate_program(starts, targets, int(row_p.value_limit), int(row_p.registers), prog)
        if not ok:
            return False, f"{row_p.id}: {info}", None
        total_steps += info
    return True, "OK", total_steps

if __name__ == "__main__":
    ok, msg, score = validate_submission("data/competition/puzzles.csv", "data/competition/sample_submission.csv")
    print(f"Sample submission validation: ok={ok}, msg={msg}, score={score}")
    prac = pd.read_csv("data/competition/practice_puzzles.csv")
    print("\nPractice puzzles summary:")
    print(prac.groupby(["family", "design_tier"])[["lower_bound"]].agg(["count", "sum", "mean"]))
    print("Total practice lower_bound:", prac["lower_bound"].sum())
