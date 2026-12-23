"""Rebuild the manuscript's fleet-value figure from the selected group-5 policy."""
import hashlib
import json
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BATCH = ROOT / "ParaTestResult/vfs261203"
ARCHIVE = BATCH / "g5/adp_best_policy.pkl"


def draw():
    audit = json.loads((BATCH / "validation/g5_independent_audit.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert audit["files_sha256"][ARCHIVE.name] == digest
    helper = runpy.run_path(str(ROOT / "standard_experiment/vfa_shared_20261203/validation/audit_finished.py"))
    with ARCHIVE.open("rb") as stream:
        best = helper["DataUnpickler"](stream).load()
    assert best["vfa_variant"] == "single_demand" and best["iteration"] == 13
    family = best["state"]["family_vfs"][6]
    assert list(family.wom_bin_edges) == [] and family.n_bins == 1
    curve, = family.fleet_vfs
    x = np.array(curve.breakpoints)
    y = np.array([helper["pwl_value"](curve, f) for f in x]) / 1e6
    np.testing.assert_allclose(np.diff(y) * 1e6 / np.diff(x), curve.slopes, atol=1e-7)
    assert np.all(np.diff(curve.slopes) <= 1e-7)
    f = best["stage_records"][6].fleet_size
    ystar = helper["pwl_value"](curve, f) / 1e6

    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.labelcolor":"#213546","xtick.color":"#435563","ytick.color":"#435563"}):
        fig, ax = plt.subplots(figsize=(6.45, 3.65), layout="constrained")
        ax.grid(axis="y",color="#DEE5E8",linewidth=.7)
        ax.set_axisbelow(True)
        ax.plot(x, y, color="#215F77", marker="o", ms=2.9, lw=1.8)
        ax.plot(f, ystar, "o", ms=6, color="#B44D21", zorder=5)
        ax.annotate(f"Selected fleet: {f:,} vehicles", (f, ystar), (f-360, ystar+3.9),
                    color="#823E22", fontsize=9, va="center",
                    arrowprops={"arrowstyle":"-", "color":"#AA6748", "lw":.9})
        ax.set(xlabel="Fleet deployed in quarter 7 (vehicles)",
               ylabel="Fleet-value component (million CNY)",
               xlim=(-22, 1630), ylim=(-.45, 20.4), xticks=range(0,1601,200), yticks=range(0,21,4))
        ax.spines[["left","bottom"]].set_color("#ADB9BF")
        ax.tick_params(length=3)
        out = HERE / "manuscript"
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "main_single_fleet_stage7.png", dpi=300)
        plt.close(fig)
    return f, ystar


if __name__ == "__main__":
    print(draw())
