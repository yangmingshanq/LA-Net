import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DS = "chehablab/PAD-UFES-20"
MIRROR = "https://hf-mirror.com"
DEST = Path(r"D:\msa_net_data\data\pad_ufes20\parquet")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
LOCK = threading.Lock()
DONE = 0


def get_json(url):
    r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30)
    return json.loads(r.read().decode())


def fetch(url, local: Path, expected: int):
    global DONE
    pos = local.stat().st_size if local.exists() else 0
    if expected and pos == expected:
        return
    headers = dict(UA)
    if pos:
        headers["Range"] = f"bytes={pos}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r, open(local, "ab") as f:
        while True:
            buf = r.read(1024 * 1024)
            if not buf:
                break
            f.write(buf)
            with LOCK:
                DONE += len(buf)


def main():
    tree = get_json(f"{MIRROR}/api/datasets/{DS}/tree/main/data")
    items = [(f["path"], f["size"]) for f in tree if f["type"] == "file"]
    total = sum(s for _, s in items)
    print(f"files={len(items)} total={total/1e9:.2f} GB", flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(fetch, f"{MIRROR}/datasets/{DS}/resolve/main/{p}", DEST / Path(p).name, s) for p, s in items]
        last = 0
        while not all(f.done() for f in futs):
            time.sleep(20)
            if DONE != last:
                print(f"progress {DONE/1e9:.2f}/{total/1e9:.2f} GB  {DONE/1e6/(time.time()-t0):.1f} MB/s", flush=True)
                last = DONE
        for f in futs:
            f.result()
    print(f"ALL DONE in {(time.time()-t0)/60:.1f} min", flush=True)
    for p, s in items:
        local = DEST / Path(p).name
        print(local.name, "OK" if local.stat().st_size == s else f"MISMATCH {local.stat().st_size}!={s}", flush=True)


if __name__ == "__main__":
    main()
