"""Reference solutions from MODFLOW 6 (GWF + GWT + BUY) for the Henry problem."""
import csv
import os
import shutil
from pathlib import Path

import numpy as np

import flopy


def find_mf6():
    exe = os.environ.get("MF6_EXE") or shutil.which("mf6")
    if not exe:
        raise FileNotFoundError("mf6 executable not found: put it on PATH or set MF6_EXE")
    return exe


# Parameters of the official MODFLOW 6 Henry example (ex-gwt-henry).
# Lengths in m, times in days, concentration scaled so that seawater = 35.
HENRY = dict(
    length=2.0, height=1.0, nlay=40, ncol=80,
    K=864.0, porosity=0.35, drhodc=0.7, c_sea=35.0,
    inflow=5.7024,        # m^2/day per metre width of aquifer (freshwater, left face)
    diffc=0.57024,        # m^2/day  (= 6.6e-6 m^2/s)
    perlen=0.5, nstp=500, scheme="UPSTREAM",
)


def run_henry(workspace, **overrides):
    p = {**HENRY, **overrides}
    nlay, ncol = p["nlay"], p["ncol"]
    top = p["height"]
    delr, delv = p["length"] / ncol, p["height"] / nlay
    botm = [top - k * delv for k in range(1, nlay + 1)]
    ws = Path(workspace)
    if ws.exists():
        shutil.rmtree(ws)

    sim = flopy.mf6.MFSimulation(sim_name="flow", sim_ws=str(ws), exe_name=find_mf6())
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=((p["perlen"], p["nstp"], 1.0),), time_units="days")
    gwf = flopy.mf6.ModflowGwf(sim, modelname="flow", save_flows=True)
    ims = dict(print_option="SUMMARY", outer_dvclose=1e-10, outer_maximum=100, under_relaxation="NONE",
               inner_maximum=300, inner_dvclose=1e-10, rcloserecord=1e-6, linear_acceleration="BICGSTAB",
               scaling_method="NONE", reordering_method="NONE", relaxation_factor=0.97)
    sim.register_ims_package(flopy.mf6.ModflowIms(sim, filename="flow.ims", **ims), ["flow"])
    dis = dict(length_units="meters", nlay=nlay, nrow=1, ncol=ncol, delr=delr, delc=1.0, top=top, botm=botm)
    flopy.mf6.ModflowGwfdis(gwf, **dis)
    flopy.mf6.ModflowGwfnpf(gwf, save_specific_discharge=True, icelltype=0, k=p["K"])
    flopy.mf6.ModflowGwfic(gwf, strt=p["c_sea"])
    flopy.mf6.ModflowGwfbuy(gwf, packagedata=[(0, p["drhodc"], 0.0, "trans", "concentration")])
    cond = p["K"] * delv * 1.0 / (0.5 * delr)
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=[[(k, 0, ncol - 1), top, cond, p["c_sea"]] for k in range(nlay)],
                            pname="GHB-1", auxiliary="CONCENTRATION")
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[(k, 0, 0), p["inflow"] / nlay, 0.0] for k in range(nlay)],
                            pname="WEL-1", auxiliary="CONCENTRATION")
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="flow.hds", budget_filerecord="flow.bud",
                           saverecord=[("HEAD", "LAST"), ("BUDGET", "LAST")])

    gwt = flopy.mf6.ModflowGwt(sim, modelname="trans")
    sim.register_ims_package(flopy.mf6.ModflowIms(sim, filename="trans.ims", **ims), ["trans"])
    flopy.mf6.ModflowGwtdis(gwt, **dis)
    flopy.mf6.ModflowGwtmst(gwt, porosity=p["porosity"])
    flopy.mf6.ModflowGwtic(gwt, strt=p["c_sea"])
    flopy.mf6.ModflowGwtadv(gwt, scheme=p["scheme"])
    flopy.mf6.ModflowGwtdsp(gwt, xt3d_off=True, diffc=p["diffc"])
    flopy.mf6.ModflowGwtssm(gwt, sources=[("GHB-1", "AUX", "CONCENTRATION"), ("WEL-1", "AUX", "CONCENTRATION")])
    flopy.mf6.ModflowGwtoc(gwt, concentration_filerecord="trans.ucn", saverecord=[("CONCENTRATION", "LAST")])
    flopy.mf6.ModflowGwfgwt(sim, exgtype="GWF6-GWT6", exgmnamea="flow", exgmnameb="trans")
    sim.write_simulation(silent=True)
    ok, buff = sim.run_simulation(silent=True)
    if not ok:
        raise RuntimeError("MODFLOW 6 failed:\n" + "\n".join(buff[-20:]))

    c = sim.get_model("trans").output.concentration().get_data()[:, 0, :] / p["c_sea"]   # (nlay, ncol), 0..1
    h = sim.get_model("flow").output.head().get_data()[:, 0, :]
    bud = sim.get_model("flow").output.budget()
    names = [n.strip() for n in bud.get_unique_record_names(decode=True)]
    q_in = float(bud.get_data(text=[n for n in names if n.startswith("WEL")][0])[0]["q"].sum())
    q_out = float(bud.get_data(text=[n for n in names if n.startswith("GHB")][0])[0]["q"].sum())
    return {
        "c": c, "h": h,
        "x": (np.arange(ncol) + 0.5) * delr,
        "z": top - (np.arange(nlay) + 0.5) * delv,
        "inflow_budget": q_in, "ghb_budget": q_out, "params": p,
    }


def crossing(values, coords, level):
    """First coordinate where `values` passes through `level` (linear interpolation), or None."""
    v = np.asarray(values)
    for i in range(len(v) - 1):
        if (v[i] - level) * (v[i + 1] - level) <= 0 and v[i] != v[i + 1]:
            return float(coords[i] + (level - v[i]) * (coords[i + 1] - coords[i]) / (v[i + 1] - v[i]))
    return None


def isochlor_metrics(res, levels=(0.25, 0.5, 0.75)):
    """Toe position on the bottom, position at mid-depth, and height where it meets the sea face."""
    c, x, z = res["c"], res["x"], res["z"]
    out = {}
    for lvl in levels:
        out[lvl] = {
            "toe_bottom_x": crossing(c[-1, :], x, lvl),
            "mid_depth_x": crossing(c[len(z) // 2, :], x, lvl),
            "sea_face_z": crossing(c[:, -1], z, lvl),
        }
    return out


def save_isochlors_csv(res, path, levels=(0.25, 0.5, 0.75)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    cs = ax.contour(res["x"], res["z"], res["c"], levels=list(levels))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "x_m", "z_m"])
        for lvl, segs in zip(levels, cs.allsegs):
            for seg in segs:
                for xx, zz in seg:
                    w.writerow([lvl, f"{xx:.6f}", f"{zz:.6f}"])
    plt.close(fig)