"""Write a compact hardware/software environment summary for the report.

Usage (from the repository root):
    python src/environment.py                 # -> results/tables/environment.csv / .tex
    python src/environment.py --tag colab     # -> results/tables/environment_colab.csv / .tex

Only standard-library calls plus the project's own dependencies are used, so the script
runs unchanged on Windows (local machine) and Linux (Google Colab).
"""
import argparse
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prep import SEED  # noqa: E402

PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "seaborn", "threadpoolctl"]


def cpu_model():
    system = platform.system()
    try:
        if system == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if system == "Linux":
            m = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
            return m.group(1).strip() if m else platform.processor()
        if system == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def physical_cores():
    try:
        if platform.system() == "Linux":
            pairs = set(re.findall(r"physical id\s*:\s*(\d+).*?core id\s*:\s*(\d+)",
                                   Path("/proc/cpuinfo").read_text(), re.S))
            return len(pairs) or None
        if platform.system() == "Windows":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"], text=True)
            return int(out.strip())
    except Exception:
        pass
    return None


def ram_gb():
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            s = MEMSTAT(); s.dwLength = ctypes.sizeof(s)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return round(s.ullTotalPhys / 1024**3, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except Exception:
        return None


def blas_info():
    """Which linear-algebra library numpy/scipy use and how many threads (affects speed and last digits)."""
    try:
        from threadpoolctl import threadpool_info
        libs = [f"{i['internal_api']} {i.get('version') or ''} ({i['num_threads']} threads)".replace("  ", " ")
                for i in threadpool_info() if i.get("user_api") == "blas"]
        return "; ".join(dict.fromkeys(libs)) or "unknown"
    except Exception:
        return "unknown"


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "n/a (not a git checkout)"


def collect():
    rows = [
        ("Hardware", "CPU", cpu_model()),
        ("Hardware", "Physical cores", physical_cores()),
        ("Hardware", "Logical cores", os.cpu_count()),
        ("Hardware", "RAM (GB)", ram_gb()),
        ("Hardware", "GPU", "not used (scikit-learn runs on CPU)"),
        ("Software", "Operating system", f"{platform.system()} {platform.release()} ({platform.version()})"),
        ("Software", "Python", platform.python_version()),
    ]
    for p in PACKAGES:
        try:
            rows.append(("Software", p, version(p)))
        except PackageNotFoundError:
            rows.append(("Software", p, "not installed"))
    rows += [
        ("Software", "BLAS backend", blas_info()),
        ("Reproducibility", "Random seed", SEED),
        ("Reproducibility", "Git commit", git_commit()),
        ("Reproducibility", "Recorded at (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")),
    ]
    return pd.DataFrame(rows, columns=["group", "item", "value"])


def to_latex(df):
    esc = lambda s: str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
    lines = [r"\begin{tabular}{lll}", r"\toprule", r"Group & Item & Value \\", r"\midrule"]
    lines += [f"{esc(g)} & {esc(i)} & {esc(v)} \\\\" for g, i, v in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. 'colab'")
    args = ap.parse_args()

    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    name = "environment" + (f"_{args.tag}" if args.tag else "")
    env = collect()
    env.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.tex").write_text(to_latex(env), encoding="utf-8")
    print(env.to_string(index=False))
    print(f"\nwritten: results/tables/{name}.csv and .tex")
