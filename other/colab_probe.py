import shutil
import subprocess

print("=== GPU ===")
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
print("=== CPU ===")
print("nproc:", subprocess.run(["nproc"], capture_output=True, text=True).stdout.strip())
print(subprocess.run(["bash", "-lc", "lscpu | grep -E 'Model name|CPU\\(s\\)'"], capture_output=True, text=True).stdout)
print("=== RAM ===")
print(subprocess.run(["free", "-h"], capture_output=True, text=True).stdout)
print("=== Compilers ===")
for tool in ["g++", "nvcc"]:
    p = shutil.which(tool)
    print(tool, "->", p)
    if p:
        print(subprocess.run([tool, "--version"], capture_output=True, text=True).stdout.splitlines()[0])
print("=== Python GPU libs ===")
for mod in ["torch", "cupy", "ortools", "numba"]:
    try:
        m = __import__(mod)
        extra = ""
        if mod == "torch":
            extra = f"cuda={m.cuda.is_available()} dev={m.cuda.get_device_name(0) if m.cuda.is_available() else None}"
        elif mod == "cupy":
            extra = f"dev={m.cuda.runtime.getDeviceCount()}"
        print(f"  {mod}: OK ({extra})")
    except Exception as e:
        print(f"  {mod}: NO ({e})")
