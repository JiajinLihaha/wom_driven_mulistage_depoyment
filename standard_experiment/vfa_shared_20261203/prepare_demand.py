"""Import the supplied 64 time slices into a new, isolated model input."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import argparse
import json
import numpy as np
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCE = ROOT / "ParaTestResult/wa261017_181948_d59d/c/data/real_data.npz"


def convert(source):
    source = source.resolve(strict=True)
    raw = source.read_bytes()
    book = load_workbook(BytesIO(raw), read_only=True, data_only=False)
    if book.sheetnames != [str(i) for i in range(64)]:
        raise ValueError("Expected ordered worksheets 0..63")
    m = np.zeros((10, 10, 64), dtype=np.float64)
    for t, sheet in enumerate(book):
        rows = list(sheet.values)
        if len(rows) != 10 or any(len(r) != 10 for r in rows):
            raise ValueError(f"Invalid matrix at t={t}")
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                if type(v) not in (float, int) or not np.isfinite(v) or v < 0 or int(v) != v or (i == j and v):
                    raise ValueError(f"Invalid demand at t={t}, OD={i},{j}: {v!r}")
                m[i, j, t] = v
    book.close()
    with np.load(REFERENCE, allow_pickle=False) as prev:
        tau, old = prev["tau"], prev["M"]
    if tau.shape != (10, 10) or old.shape != m.shape or np.array_equal(old, m):
        raise ValueError("Check input and reference shapes or unchanged demand")
    with np.load(ROOT / "data/real_data.npz", allow_pickle=False) as live:
        np.testing.assert_array_equal(tau, live["tau"])
    data = BytesIO()
    np.savez(data, tau=tau, M=m)
    out = HERE / "input"
    out.mkdir(exist_ok=True)
    for name, payload in [("source.xlsx", raw), ("real_data.npz", data.getvalue())]:
        p = out / name
        if p.exists():
            if p.read_bytes() != payload:
                raise FileExistsError(p)
        else:
            with p.open("xb") as stream:
                stream.write(payload)
    # Check every coordinate in the saved model against direct A1:J10 cell access.
    saved = load_workbook(out / "source.xlsx", data_only=True, read_only=False)
    with np.load(out / "real_data.npz", allow_pickle=False) as model:
        replay = model["M"]
        np.testing.assert_array_equal(tau, model["tau"])
        for i, j, t in np.ndindex(replay.shape):
            if saved[str(t)].cell(i+1, j+1).value != replay[i, j, t]:
                raise ValueError(f"Mismatch at {(i, j, t)}")
    saved.close()
    manifest = dict(source_xlsx=str(source), source_sha256=sha256(raw).hexdigest(),
                    data_sha256=sha256((out / "real_data.npz").read_bytes()).hexdigest(),
                    tau_archive=str(REFERENCE.relative_to(ROOT)), tau_archive_sha256=sha256(REFERENCE.read_bytes()).hexdigest(),
                    tau_unchanged=True, shape=list(m.shape), matched_cells=int(m.size),
                    mapping="sheet t (0-63), no header, A1:J10, row origin i, column destination j, M[i,j,t], 15 min per model slot",
                    demand_total=int(m.sum()), by_slot=m.sum(axis=(0, 1)).astype(int).tolist(),
                    diagonal_demand=int(np.trace(m).sum()), nonzero_cells=int(np.count_nonzero(m)),
                    previous_demand_total=int(old.sum()), changed_cells=int(np.count_nonzero(old != m)))
    path = out / "demand_manifest.json"
    encoded = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != encoded:
        raise FileExistsError(path)
    if not path.exists():
        path.write_text(encoded, encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(convert(parser.parse_args().source), indent=2))
