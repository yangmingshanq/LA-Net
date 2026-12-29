import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(r"D:\msa_net_data\data\ham10000")
SIZE = 256
WORKERS = 8


def _load(path):
    im = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def main():
    ext = ROOT / "extracted"
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    df = pd.read_csv(ext / "HAM10000_metadata.csv")
    ids = sorted(df["image_id"].astype(str).tolist())
    n = len(ids)
    paths = [str(ext / "images" / f"{i}.jpg") for i in ids]
    print(f"building cache for {n} images -> {cache}", flush=True)

    arr = np.lib.format.open_memmap(cache / "images_256.npy", mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE, 3))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for k, im in enumerate(ex.map(_load, paths, chunksize=64)):
            arr[k] = im
            if (k + 1) % 2000 == 0:
                print(f"{k+1}/{n} ({time.time()-t0:.0f}s)", flush=True)
    arr.flush()
    del arr
    (cache / "image_index.json").write_text(json.dumps({i: k for k, i in enumerate(ids)}), encoding="utf-8")
    print(f"DONE {n} images in {time.time()-t0:.0f}s; file={ (cache/'images_256.npy').stat().st_size/1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
