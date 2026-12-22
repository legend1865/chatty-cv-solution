import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

TASKS = ("age", "mood", "gestures", "teach", "asd_av", "asd_v")
ENTRY = Path(__file__).with_name("run")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("assignment", type=Path)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    times_path = args.out / "times.json"
    times = json.loads(times_path.read_text()) if times_path.exists() else {}
    for name in args.tasks:
        task = "asd" if name.startswith("asd_") else name
        root = args.assignment / "data" / task / "test"
        variant = ["--variant", name[4:]] if task == "asd" else []
        answer = args.out / f"{name}.csv"
        start = time.perf_counter()
        subprocess.run(
            [sys.executable, str(ENTRY), task, str(root / "input"), str(answer), *variant],
            check=True,
        )
        times[name] = time.perf_counter() - start
        times_path.write_text(json.dumps(times, indent=2) + "\n")
        flags = ["--video-only"] if name == "asd_v" else []
        labels = "faces.csv" if task == "asd" else "labels.csv"
        subprocess.run(
            [
                sys.executable, str(args.assignment / "tools" / "metrics.py"), task,
                str(root / labels), str(answer), *flags,
                "--json", str(args.out / f"{name}.json"),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
