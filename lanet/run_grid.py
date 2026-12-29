import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--entry", default="train.py")
    args = ap.parse_args()

    grid = yaml.safe_load(Path(args.grid).read_text(encoding="utf-8"))
    base = grid["base"]
    jobs = grid["jobs"]
    seeds = args.seeds or grid.get("seeds", [42])

    env = os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED": "1",
    })
    results = ROOT / "results"
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)

    fails = []

    def run_one(tag, sets, seed):
        out = results / tag / f"seed{seed}.json"
        if out.exists():
            print(f"SKIP {tag} seed{seed} (exists)", flush=True)
            return None
        cmd = [sys.executable, "-u", str(CODE / args.entry),
               "--config", str(ROOT / "configs" / base), "--tag", tag, "--seeds", str(seed)]
        for k, v in sets.items():
            cmd += ["--set", f"{k}={v}"]
        logf = logs / f"{tag}_seed{seed}.log"
        t0 = time.time()
        print(f"RUN  {tag} seed{seed}  ({time.strftime('%H:%M:%S')})", flush=True)
        with open(logf, "w", encoding="utf-8") as lf:
            rc = subprocess.call(cmd, cwd=str(CODE), env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        if rc == 0:
            print(f"DONE {tag} seed{seed}  {dt:.1f} min", flush=True)
            return None
        tail = logf.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-8:]
        print(f"FAIL {tag} seed{seed} rc={rc} {dt:.1f} min\n" + "\n".join(tail), flush=True)
        return (tag, seed, rc)

    tasks = [(job["tag"], job.get("sets", {}) or {}, seed) for job in jobs for seed in seeds]
    if args.parallel <= 1:
        for tag, sets, seed in tasks:
            r = run_one(tag, sets, seed)
            if r:
                fails.append(r)
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futures = [ex.submit(run_one, tag, sets, seed) for tag, sets, seed in tasks]
            for f in futures:
                r = f.result()
                if r:
                    fails.append(r)

    print("ALL FINISHED", flush=True)
    if fails:
        print("FAILURES:", fails, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
