from pathlib import Path
import subprocess
import sys


def main():
    source = Path(__file__).resolve().parent / "source_data"
    for script in ("weights_check.py", "scan.py", "comparison_checks.py", "plates.py"):
        subprocess.run([sys.executable, "-B", "-X", "utf8", script], cwd=source, check=True)


if __name__ == "__main__":
    main()
