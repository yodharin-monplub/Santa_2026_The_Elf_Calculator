import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN = Path("other/bin/model_17_solver")
BIN.parent.mkdir(parents=True, exist_ok=True)
if not BIN.exists():
    subprocess.run([sys.executable, "-m", "ziglang", "c++", "-O3", "-std=c++17", str(HERE / "solver.cpp"), "-o", str(BIN), "-lpthread"], check=True)
print(f"Compiled {BIN} from {HERE / 'solver.cpp'}")
