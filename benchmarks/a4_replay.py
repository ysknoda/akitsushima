#!/usr/bin/env python3
"""Offline replay of the a4 class filter (ADR-0077 decision 4, Q4).

For every arm of a finished `akitsushima active` validation (ADR-0037)
and every round r, a local-symmetry class library (K3, `ClassLibrary`) is
built from the training structures the round's selection saw: the start
set plus every structure labelled in rounds < r.  Each explored frame of
round r is then tested with `covers`, at several tolerances.

Reported per (arm, round, tol):
  n_frames, n_cand      explored frames; candidates (sigma inside the window)
  n_sel, sel_covered    frames sent to the oracle; of these, covered
  cand_covered          candidates covered
  n_classes             library size
  t_build, t_covers     seconds to build the library; to test every frame

Stop rule of the grilling (Q4): if sel_covered / n_sel < 5 % at every
tolerance, a4 stops before the live loop; a tolerance covering > 95 % is
too coarse; a tolerance whose covers time exceeds 10 % of the round's
exploration time is not used (Q10).

The cluster radius is the descriptor's r_cut (Q3).

Usage:
  python benchmarks/a4_replay.py --arms DIR [--tol 0.05 0.1 0.2 0.3]
      [--out benchmarks/a4_replay.jsonl] [--jobs 6]
  python benchmarks/a4_replay.py --summary benchmarks/a4_replay.jsonl
"""

import argparse
import csv
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def _train_structures(cfg, r):
    from akitsushima.active import _load_split

    out = [
        (s["lattice"], s["positions"], s["atom_types"])
        for s in _load_split(cfg["model"]["train_dir"])
    ]
    for q in range(r):
        ldir = os.path.join(cfg["output_dir"], f"round_{q:03d}", "label")
        for npz in sorted(glob.glob(os.path.join(ldir, "*.npz"))):
            d = np.load(npz, allow_pickle=True)
            out.append(
                (d["lattice"], d["positions"], [str(t) for t in d["atom_types"]])
            )
    return out


def _explore_seconds(cfg, r):
    """Wall time of the round's explore stage: from the round's
    ``thresholds`` row to its ``explore`` done row (the ledger stores
    times, not durations)."""
    from datetime import datetime

    path = os.path.join(cfg["output_dir"], "active_ledger.jsonl")
    if not os.path.exists(path):
        return float("nan")
    rows = [json.loads(x) for x in open(path)]
    for k, row in enumerate(rows):
        if k and row.get("round") == r and row.get("stage") == "explore":
            fmt = "%Y-%m-%d %H:%M:%S"
            t1 = datetime.strptime(row["time"], fmt)
            start = [
                x["time"]
                for x in rows[:k]
                if x.get("round") == r and x.get("stage") == "thresholds"
            ]
            t0 = datetime.strptime(start[-1] if start else rows[k - 1]["time"], fmt)
            return (t1 - t0).total_seconds()
    return float("nan")


def replay_arm(arm_dir, tols):
    from akitsushima.active import _harvest
    from akitsushima.symmetry.local import ClassLibrary

    cfg = json.load(open(os.path.join(arm_dir, "active_config.json")))
    cfg["output_dir"] = arm_dir
    r_cut = float(cfg["train"]["descriptor"]["r_cut"])
    rows = []
    for r in range(int(cfg["rounds"])):
        fcsv = os.path.join(arm_dir, f"round_{r:03d}", "select", "frames.csv")
        if not os.path.exists(fcsv):
            break
        table = list(csv.DictReader(open(fcsv)))
        frames = _harvest(cfg, r)
        if len(frames) != len(table):
            raise RuntimeError(f"{fcsv}: {len(table)} rows, {len(frames)} frames")
        for f, row in zip(frames, table):
            if f["source"] != row["source"]:
                raise RuntimeError(f"{fcsv}: frame order differs at {row['index']}")
        train = _train_structures(cfg, r)
        for tol in tols:
            t0 = time.perf_counter()
            lib = ClassLibrary(r_cut, tol)
            for lat, pos, sp in train:
                lib.add(lat, pos, sp)
            t1 = time.perf_counter()
            cov = [
                lib.covers(f["lattice"], f["positions"], f["atom_types"])
                for f in frames
            ]
            t2 = time.perf_counter()
            cls = [row["class"] for row in table]
            sel = [row["selected"] == "1" for row in table]
            cand = [c == "candidate" for c in cls]
            rows.append(
                {
                    "arm": os.path.basename(arm_dir),
                    "round": r,
                    "tol": tol,
                    "r_cut": r_cut,
                    "n_train": len(train),
                    "n_classes": len(lib),
                    "n_frames": len(frames),
                    "covered": int(sum(cov)),
                    "n_cand": int(sum(cand)),
                    "cand_covered": int(sum(c and v for c, v in zip(cand, cov))),
                    "n_sel": int(sum(sel)),
                    "sel_covered": int(sum(s and v for s, v in zip(sel, cov))),
                    "t_build": t1 - t0,
                    "t_covers": t2 - t1,
                    "t_explore": _explore_seconds(cfg, r),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    return rows


# Stillinger & Weber, PRB 31, 5262 (1985), Si; in the `type: SW` config
# format of the GeSn oracle.
SW_SI = {
    "type": "SW",
    "species": ["Si"],
    "params": [
        {
            "i": "Si", "j": "Si", "k": "Si",
            "epsilon": 2.1683, "sigma": 2.0951, "a": 1.80, "lambda": 21.0,
            "gamma": 1.20, "A": 7.049556277, "B": 0.6022245584,
            "p": 4.0, "q": 0.0, "costheta0": -1.0 / 3.0,
        }
    ],
}
A_SI = 5.431  # A, experimental lattice parameter of Si (room temperature)


def _sw_si_frames(T, n, seed, work, every=50, equil=200):
    import akitsushima as ak
    from akitsushima import build as B
    from akitsushima.io.structure import read_extxyz
    from akitsushima.solvers.molecular_dynamics import NVTSimulation

    s = B.rattle(B.supercell(B.bulk("diamond", "Si", A_SI), matrix=[2, 2, 2]), 0.05, seed=seed)
    fn = ak.force_fn_from_config(SW_SI)
    out = os.path.join(work, f"si_T{int(T)}_s{seed}")
    NVTSimulation(
        s["lattice"], s["positions"], s["atom_types"], force_fn=fn, r_cut=fn.r_cut,
        timestep=1.0, n_steps=n * every, equil_steps=equil, temperature=T,
        traj_every=every, traj_format="extxyz", thermo_every=every, output_dir=out,
        seed=seed, verbose=False, save_plots=False, timing=False,
    ).run()
    return read_extxyz(os.path.join(out, "traj_nvt.extxyz"))[-n:]


def si_control(tols, work, r_cut=5.0):
    """Pure-Si control (Q6): the library of 20 SW-Si 300 K frames tested
    on 20 fresh frames each at 300, 900 and 1500 K (64 atoms)."""
    from akitsushima.symmetry.local import ClassLibrary

    train = _sw_si_frames(300.0, 20, 1, work)
    tests = {T: _sw_si_frames(T, 20, 2, work) for T in (300.0, 900.0, 1500.0)}
    rows = []
    for tol in tols:
        lib = ClassLibrary(r_cut, tol)
        t0 = time.perf_counter()
        for f in train:
            lib.add(f["lattice"], f["positions"], f["atom_types"])
        t1 = time.perf_counter()
        for T, frames in tests.items():
            t2 = time.perf_counter()
            cov = [lib.covers(f["lattice"], f["positions"], f["atom_types"]) for f in frames]
            # atoms whose environment is known, over all test frames
            known = sum(
                int(np.sum(lib.classify(f["lattice"], f["positions"], f["atom_types"]) >= 0))
                for f in frames
            )
            rows.append(
                {
                    "arm": f"si_T{int(T)}", "round": 0, "tol": tol, "r_cut": r_cut,
                    "n_train": len(train), "n_classes": len(lib),
                    "n_frames": len(frames), "covered": int(sum(cov)),
                    "atoms_known": known, "n_atoms": 64 * len(frames),
                    "n_cand": len(frames), "cand_covered": int(sum(cov)),
                    "n_sel": 0, "sel_covered": 0,
                    "t_build": t1 - t0, "t_covers": time.perf_counter() - t2,
                    "t_explore": float("nan"),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    return rows


def summary(path):
    rows = [json.loads(x) for x in open(path)]
    tols = sorted({r["tol"] for r in rows})
    print(
        "| tol [A] | classes (mean) | covered / frames | cand covered / cand | sel covered / sel | covers s per frame |"
    )
    print("|---|---|---|---|---|---|")
    for t in tols:
        g = [r for r in rows if r["tol"] == t]
        fr = sum(r["n_frames"] for r in g)
        print(
            f"| {t:g} | {np.mean([r['n_classes'] for r in g]):.0f} "
            f"| {sum(r['covered'] for r in g)} / {fr} "
            f"| {sum(r['cand_covered'] for r in g)} / {sum(r['n_cand'] for r in g)} "
            f"| {sum(r['sel_covered'] for r in g)} / {sum(r['n_sel'] for r in g)} "
            f"| {sum(r['t_covers'] for r in g) / max(fr, 1):.3f} |"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--arms", help="directory holding the arm directories (seedN_strategy)"
    )
    ap.add_argument("--pattern", default="seed*_uncertainty", help="arm glob")
    ap.add_argument("--tol", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3])
    ap.add_argument("--out", default="benchmarks/a4_replay.jsonl")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--summary", help="print the table of a result file and exit")
    ap.add_argument("--si", metavar="WORK", help="run the pure-Si control in WORK instead")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
        return
    if a.si:
        os.makedirs(a.si, exist_ok=True)
        with open(a.out, "w") as fh:
            for row in si_control(a.tol, a.si):
                fh.write(json.dumps(row) + "\n")
        summary(a.out)
        return
    arms = sorted(glob.glob(os.path.join(a.arms, a.pattern)))
    if not arms:
        ap.error(f"no arm matches {a.pattern} in {a.arms}")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        results = list(ex.map(replay_arm, arms, [a.tol] * len(arms)))
    with open(a.out, "w") as fh:
        for rows in results:
            fh.writelines(json.dumps(row) + "\n" for row in rows)
    summary(a.out)


if __name__ == "__main__":
    main()
