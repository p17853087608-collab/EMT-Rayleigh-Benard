import os, struct, sys
import numpy as np
from scipy.ndimage import map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("EMT_GRID",os.path.join(HERE, "..")))
BASE = os.path.abspath(os.path.join(ROOT, ".."))
SRC = os.path.join(BASE, "15_原始数据重跑", "cases", "1e10", "Flow", "thermal_3099T.bin")
DST = os.path.join(ROOT, "runs", "1e10_g2048", "seed", "thermal_2050_init.bin")

def read_frame(p):
    with open(p, "rb") as f:
        nx, ny = struct.unpack("ii", f.read(8))
        dt = np.dtype([("u", "<f4"), ("v", "<f4"), ("T", "<f4"), ("g", "<i4")])
        a = np.frombuffer(f.read(), dtype=dt)
    assert a.size == nx * ny, (a.size, nx, ny)
    return nx, ny, a

def main():
    nx0, ny0, a = read_frame(SRC)
    print("src", nx0, ny0, "u rms", float(np.sqrt(np.mean(a["u"].astype(np.float64)**2))),
          "T range", float(a["T"].min()), float(a["T"].max()))
    nx, ny = 2050, 2050

    sx = np.arange(nx) / (nx - 1.0) * (nx0 - 1)
    sy = np.arange(ny) / (ny - 1.0) * (ny0 - 1)
    Y, X = np.meshgrid(sy, sx, indexing="ij")
    out = {}
    for k in ("u", "v", "T"):
        fld = a[k].astype(np.float64).reshape(ny0, nx0)
        out[k] = map_coordinates(fld, [Y, X], order=1, mode="nearest").astype(np.float32)
    g = np.zeros((ny, nx), dtype=np.int32)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 1
    dst = np.empty(nx * ny, dtype=[("u", "<f4"), ("v", "<f4"), ("T", "<f4"), ("g", "<i4")])
    dst["u"] = out["u"].ravel(); dst["v"] = out["v"].ravel(); dst["T"] = out["T"].ravel(); dst["g"] = g.ravel()
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    with open(DST, "wb") as f:
        f.write(struct.pack("ii", nx, ny)); f.write(dst.tobytes())
    print("dst", DST, os.path.getsize(DST), "bytes; u rms",
          float(np.sqrt(np.mean(out["u"].astype(np.float64)**2))), "T range",
          float(out["T"].min()), float(out["T"].max()))

if __name__ == "__main__":
    main()
