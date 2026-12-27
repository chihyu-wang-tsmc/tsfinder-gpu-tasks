"""用 DFT 查一個過渡態候選：是不是真的過渡態，兩側各接到哪裡。

在 tsfinder 資料夾裡執行，KIT 是這個檔案所在的資料夾：

    python KIT/certify_one.py --check             核對候選檔和專案的反應是否相符，不做 DFT，幾秒鐘
    python KIT/certify_one.py rxn1_s0 rxn1_s1     依序算這幾個候選，用一張顯示卡
    python KIT/certify_one.py --list              每個候選算到哪裡、結果是什麼

中斷了就再執行同一行。每次受力和曲率都存在 out/<候選>/store/，算過的不會重算。

DFT 設定、精修、數虛頻、往兩側各推 0.30 Å 再放鬆，都和 `tsfind certify --irc always` 相同。不同的有三點：

  1. 只算指定的候選，所以每張顯示卡可以各跑各的。
  2. 虛頻很弱時，受力小不代表已經在頂點。離頂點超過 0.10 Å 就先走到頂點，再數一次虛頻，最多走三輪。
  3. tsfind 放鬆到 fmax 0.006 就停。這裡停下來的結構如果還不是反應物側或產物，就繼續放鬆，一側最多 300 步。

判定規則事先定好：剛好 1 個虛頻，而且一側是反應物側、另一側是產物，才算通過。
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

try:
    import tsfind  # noqa: F401
except ImportError:
    sys.path.insert(0, os.getcwd())

HERE = Path(__file__).resolve().parent
REACTIONS = {"rxn1": "rxn1_acyclic_26", "rxn2": "rxn2_ring4_open_27",
             "rxn3": "rxn3_ring6_elim_33", "rxn4": "rxn4_ring6_open_33"}

LEVEL = dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)      # what the project certifies at
# Certified before, at this level: eV above the reactant complex and cm^-1 (docs/results/2026-08-31-*.md).
# rxn4_s0 has no frequency to compare: it depends on where within FMAX the hydrogen comes to rest. The structure that
# the project delivered has -922 cm^-1, the one reached from this candidate about -1100; the barriers differ by 0.005 eV.
KNOWN = {"rxn1_s0": (1.664, -1256.9), "rxn2_s2": (0.973, -549.0), "rxn4_s0": (1.380, None)}
SAME_EV, SAME_CM = 0.02, 30.0

FMAX, REFINE_STEPS = 0.005, 12                  # the acceptance rule of tsfind.certify.accept
OFFSET, ROUNDS = 0.10, 3                        # A from the top that still counts as on it; rounds of walk()
SIDE_STEP, SIDE_FMAX = 0.30, 0.006              # as in tsfind.certify.irc
SIDE_TIGHT, SIDE_REST, SIDE_STEPS = 0.002, 0.0002, 300
NEAR, APART = 0.10, 0.50                        # A, and
BONDED, INTACT, OPEN = 1.25, 1.10, 1.30         # multiples of the summed covalent radii; see side_of()
SIDES = {"reactant": "是反應物", "adduct": "在反應物側（氧已經靠到矽旁邊，鍵還沒換）", "product": "是產物",
         None: "還不是反應物側，也不是產物"}
CM = 521.47                                     # sqrt(eV / A^2 / amu) -> cm^-1


class Arrived(Exception):
    """A side has come to one of the two ends; there is nothing left to follow."""


# --- the candidate and the two ends it should connect ------------------------------------------

def lengths(job, x):
    p = np.asarray(x, float).reshape(-1, 3)
    return [float(np.linalg.norm(p[a - 1] - p[b - 1])) for a, b in job["rx"].changing]


def bonded(rx, x):
    """Every pair of atoms closer than 1.25 times the sum of their covalent radii."""
    p = np.asarray(x, float).reshape(-1, 3)
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    return {frozenset((i, j)) for i in range(1, len(p) + 1) for j in range(i + 1, len(p) + 1)
            if d[i - 1, j - 1] < BONDED * rx.bond_scale((i, j))}


def side_of(job, x):
    """Which side of the reaction is this structure on: 'reactant', 'adduct', 'product' or None.

    At either end the two bonds that exist must be within 0.10 A of the project's endpoint, the two that do not must
    be at least 0.50 A longer than at the end where they do, and every pair of atoms must be bonded as that side of the
    reaction says. An adduct is the reactant with the oxygen already leaning on the silicon: both bonds that will break
    are intact (below 1.10 times the covalent sum) and at least one new bond is wide open (above 1.30 times).
    tsfind's own test (_side_class) is much looser: a transition state can pass it as "reactant".
    """
    rx, d, k = job["rx"], lengths(job, x), len(job["rx"].breaking)
    r, p = job["ends"]["reactant"], job["ends"]["product"]
    broken, formed = range(k), range(k, len(d))
    scale = [rx.bond_scale(pair) for pair in rx.changing]
    pairs = bonded(rx, x)
    as_reactant, as_product = ((pairs ^ job["bonds"][end]) - job["across"] for end in ("reactant", "product"))
    if (all(abs(d[i] - r[i]) <= NEAR for i in broken) and all(d[i] >= p[i] + APART for i in formed)
            and not as_reactant):
        return "reactant"
    if (all(abs(d[i] - p[i]) <= NEAR for i in formed) and all(d[i] >= r[i] + APART for i in broken)
            and not as_product):
        return "product"
    if (all(d[i] < INTACT * scale[i] for i in broken) and any(d[i] > OPEN * scale[i] for i in formed)
            and not as_reactant - {frozenset(pair) for pair in rx.forming}):
        return "adduct"
    return None


def load(name):
    """The candidate, its reaction and the project's two endpoints. Files only; raises ValueError if they disagree."""
    from tsfind import reactions as R
    from tsfind.geometry import read_xyz
    from tsfind.reactions import _bond_map
    from tsfind.surfaces import REFERENCE_LEVEL

    if REFERENCE_LEVEL != LEVEL:
        raise ValueError(f"這份 tsfinder 的 DFT 設定是 {REFERENCE_LEVEL}，不是現在用的 {LEVEL}，請先換成 master")

    rx = R.load(REACTIONS[name.split("_")[0]])
    symbols, x = read_xyz(HERE / "candidates" / f"{name}.xyz")
    ends = np.load(R.REPO_ROOT / "data" / "endpoints" / f"{rx.name}.npz", allow_pickle=True)
    known = {"reactant": np.asarray(ends["x_react"], float), "product": np.asarray(ends["x_prod"], float)}
    job = dict(name=name, rx=rx, x=x, E_complex=float(ends["e_react"]),
               labels=["-".join(f"{rx.symbols[i - 1]}{i}" for i in pair) for pair in rx.changing],
               bonds={end: set(_bond_map(side)[0]) for end, side in zip(known, rx.smiles.split(">>"))})
    job["ends"] = {end: lengths(job, y) for end, y in known.items()}
    # Close at an endpoint without a bond between them: the two silicon atoms across a four-membered ring.
    job["across"] = set().union(*(bonded(rx, y) - job["bonds"][end] for end, y in known.items()))

    if tuple(symbols) != tuple(rx.symbols):
        raise ValueError(f"{name}：原子的種類或順序和 {rx.name} 不同")
    odd = (bonded(rx, x) ^ job["bonds"]["reactant"]) - {frozenset(p) for p in rx.changing} - job["across"]
    if len(odd) > 2:                            # one bond may well be off in a bad guess; many mean mixed-up atoms
        raise ValueError(f"{name}：有 {len(odd)} 對原子的鍵和反應物不同，順序可能錯了")
    job["odd"] = ["-".join(f"{rx.symbols[i - 1]}{i}" for i in sorted(pair)) for pair in odd]
    for end, y in known.items():
        if side_of(job, y) != end:
            raise ValueError(f"{rx.name}：專案附的 {end} 沒有被認出來")
    return job


# --- DFT, remembered on disk -------------------------------------------------------------------

def dft_surface(symbols):
    from tsfind.surfaces import make_surface

    return make_surface("dft", symbols)


class Stored:
    """A surface that writes every result to disk and reads it back when the same structure is asked for again."""

    def __init__(self, raw, symbols, level, folder, note):
        self.raw, self.folder, self.note = raw, folder, note
        self.salt = (json.dumps(level, sort_keys=True) + " ".join(symbols)).encode()
        self.count = dict(gradients=0, hessians=0, reused=0, gradient_s=0.0, hessian_s=0.0)
        folder.mkdir(parents=True, exist_ok=True)

    def _file(self, kind, x):
        # Rounded to 1e-9 A, so that a run picked up on another kind of CPU still finds what is stored; + 0.0 drops -0.
        same = (np.round(np.asarray(x, float), 9) + 0.0).tobytes()
        return self.folder / f"{kind}_{hashlib.sha1(self.salt + same).hexdigest()[:20]}.npz"

    @staticmethod
    def _save(path, **data):                    # never leave a half-written file behind
        part = path.with_name(path.stem + ".part.npz")
        np.savez(part, **data)
        os.replace(part, path)

    def _get(self, x):
        path = self._file("gradient", x)
        if path.exists():
            self.count["reused"] += 1
            d = np.load(path)
            return float(d["e"]), d["g"]
        t = time.time()
        e, g = float(self.raw.energy(x)), np.asarray(self.raw.gradient(x), float).reshape(-1)
        self._save(path, x=np.asarray(x, float), e=e, g=g)
        self.count["gradients"] += 1
        self.count["gradient_s"] += time.time() - t
        return e, g

    def energy(self, x):
        return self._get(x)[0]

    def gradient(self, x):
        return self._get(x)[1].copy()

    def hessian(self, x):
        path = self._file("hessian", x)
        if path.exists():
            self.count["reused"] += 1
            return np.load(path)["H"]
        self.note("  算曲率…")
        t = time.time()
        H = np.asarray(self.raw.hessian(x), float)
        self._save(path, x=np.asarray(x, float), H=H)
        self.count["hessians"] += 1
        self.count["hessian_s"] += time.time() - t
        self.note(f"  曲率算完，{time.time() - t:.0f} 秒")
        return H


# --- the top of the ridge ----------------------------------------------------------------------

def largest_force(g):
    return float(np.linalg.norm(np.asarray(g).reshape(-1, 3), axis=1).max())


def walk(pes, x, note, most=12, flat=0.004, near=0.03, damp=0.02, trust=0.30):
    """Walk from x to the top of the ridge beside it: up along the reaction mode, down along the others.

    One exact Hessian at the start, Bofill updates from the gradients after that. The step along the mode goes all the
    way to where the slope is zero, at most `trust`. The other modes are only relaxed, damped, while the force is above
    `flat`: the softest of them are so flat that following them would lead away. It gives up, and returns the best
    point it saw, when the mode is lost or a step has to be taken back twice in a row; a new exact Hessian is then the
    way on. Returns (x, steps).
    """
    from atomistic_foundation.saddle.refine import _bofill_update, _projected_modes

    x, g, H = np.asarray(x, float).copy(), np.asarray(pes.gradient(x)), np.asarray(pes.hessian(x))
    follow, best, back = None, (largest_force(g), x), 0
    for step in range(most + 1):
        lam, V, Q = _projected_modes(H, x)
        U = Q @ V
        same = np.ones(1) if follow is None else np.abs(U[:, :3].T @ follow)
        t = int(np.argmax(same))
        if same[t] < 0.5:
            note("  往頂點走：跟丟了原本的方向")
            break
        q = U.T @ g
        ridge = lam[t] < -1e-3                  # while it still curves upward, go up a full step
        top = -q[t] / lam[t] if ridge else np.copysign(trust, q[t])
        if ridge and largest_force(g) < flat and abs(top) < near:
            return x, step
        if step == most:
            break
        dq = -q / np.maximum(np.abs(lam), damp) if largest_force(g) >= flat else np.zeros_like(q)
        dq[t] = 0.0
        dq *= min(1.0, trust / max(np.linalg.norm(dq), 1e-12))
        dq[t] = np.clip(top, -trust, trust)
        s = U @ dq
        g1 = np.asarray(pes.gradient(x + s))
        H = _bofill_update(H, s, g1 - g)
        note(f"  往頂點走，第 {step + 1} 步：fmax {largest_force(g1):.5f}，沿虛頻 {dq[t]:+.3f} Å")
        if largest_force(g1) > 2 * max(largest_force(g), flat):     # take it back; the Hessian has learned from it
            trust, back = trust / 2, back + 1
            if back == 2:
                break
            continue
        follow, x, g, back = U[:, t], x + s, g1, 0
        if largest_force(g) < best[0]:
            best = (largest_force(g), x)
    return best[1], step


def look(pes, job, x, note):
    """The Hessian at x: how many imaginary modes, how far from the top, and the way down on either side."""
    from ase.data import atomic_masses, atomic_numbers

    from atomistic_foundation.saddle.refine import _projected_modes
    from tsfind import certify as C
    from tsfind.geometry import EV

    symbols, H = job["rx"].symbols, pes.hessian(x)
    cert, g = C.classify(pes, x, job["rx"], log=note), pes.gradient(x)      # the program's count, on this Hessian
    lam, V, Q = _projected_modes(H, x)
    v = Q @ V[:, 0]                             # the direction tsfind.certify.irc displaces along
    v /= np.linalg.norm(v)
    slope = float(g @ v)
    m = np.repeat([atomic_masses[atomic_numbers[s]] for s in symbols], 3) ** -0.5
    mw = _projected_modes((H * EV) * np.outer(m, m), x)[0]
    cm = np.sign(mw) * CM * np.sqrt(np.abs(mw))
    q = dict(E_Ha=cert.energy, barrier_vs_complex_eV=(cert.energy - job["E_complex"]) * EV, fmax=largest_force(g),
             n_negative=int(cert.n_negative), lowest_cm=cm[:8].tolist(), lowest_Ha_A2=lam[:8].tolist(),
             distance_from_top_A=-slope / float(lam[0]), bonds=dict(zip(job["labels"], lengths(job, x))), x=x.tolist())
    note(f"  虛頻 {q['n_negative']} 個，最低的 4 個頻率 {np.array2string(cm[:4], precision=0)} cm-1；fmax {q['fmax']:.5f}；"
         f"離頂點 {abs(q['distance_from_top_A']):.3f} Å；能障 {q['barrier_vs_complex_eV']:+.3f} eV（從靠在一起的反應物算）")
    return q, v


# --- the two sides -----------------------------------------------------------------------------

class Recorded:
    """The surface, writing one line and one frame per structure the minimiser asks about."""

    def __init__(self, pes, job, side, folder, note, silent, to_an_end):
        self.pes, self.job, self.side, self.note = pes, job, side, note
        self.silent, self.to_an_end = silent, to_an_end
        self.rows, self.last = [], None
        self.table = open(folder / f"steps_{side}.csv", "w", newline="", encoding="utf-8")
        self.path = open(folder / f"path_{side}.xyz", "w", encoding="utf-8")
        self.write = csv.writer(self.table)
        self.write.writerow(["step", "E_Ha", "eV_vs_TS", "eV_vs_complex", "fmax_Ha_per_A", *job["labels"]])

    def energy(self, x):
        return self.pes.energy(x)

    def gradient(self, x):
        e, g = self.pes._get(x)
        if self.last is None or not np.array_equal(x, self.last):
            self.last = np.array(x, float)
            self._record(e, g)
        return g.copy()

    def _record(self, e, g):
        from tsfind.geometry import EV

        job, step = self.job, len(self.rows)
        row = dict(step=step, E_Ha=e, eV_vs_TS=(e - job["E_ts"]) * EV, eV_vs_complex=(e - job["E_complex"]) * EV,
                   fmax=largest_force(g), bonds=dict(zip(job["labels"], lengths(job, self.last))))
        self.rows.append(row)
        self.write.writerow([step, f"{e:.8f}", f"{row['eV_vs_TS']:.4f}", f"{row['eV_vs_complex']:.4f}",
                             f"{row['fmax']:.6f}", *[f"{d:.4f}" for d in row["bonds"].values()]])
        text = (f"{self.side} {step:3d}  {row['eV_vs_TS']:+.4f} eV  fmax {row['fmax']:.5f}  "
                + "  ".join(f"{n} {d:.3f}" for n, d in row["bonds"].items()))
        self.path.write(f"{len(job['rx'].symbols)}\n{text}\n" + "".join(
            f"{s:2s} {a[0]:14.8f} {a[1]:14.8f} {a[2]:14.8f}\n"
            for s, a in zip(job["rx"].symbols, self.last.reshape(-1, 3))))
        self.table.flush()
        self.path.flush()
        if step >= self.silent:
            self.note("  " + text)
        if self.to_an_end and row["fmax"] < SIDE_TIGHT and row["eV_vs_TS"] < 0 and side_of(job, self.last):
            raise Arrived

    def close(self):
        self.table.close()
        self.path.close()


def relax(pes, job, side, start, folder, note):
    """Follow one side down. Every pass reads the one before it back from the store and goes on from there."""
    from atomistic_foundation.saddle.minimize import fire_minimize
    from tsfind.ensemble import _side_class

    seen, stops = 0, []
    for limit in (SIDE_FMAX, SIDE_TIGHT, SIDE_REST):
        surface = Recorded(pes, job, side, folder, note, silent=seen, to_an_end=limit == SIDE_REST)
        try:
            r = fire_minimize(surface, start, fmax_tol=limit, max_iter=SIDE_STEPS)
            x, stopped = r.x, bool(r.converged)
        except Arrived:
            x, stopped = surface.last, True
        surface.close()
        seen, end, where = len(surface.rows), surface.rows[-1], side_of(job, x)
        made, intact = _side_class(job["rx"], x)
        stops.append(dict(limit=limit, stopped=stopped, side_of=where, tsfind_made=bool(made),
                          tsfind_intact=bool(intact), **end))
        note(f"  {side}：{'停在' if stopped else '還沒停，已經走了'}第 {end['step']} 步（標準 {limit}），"
             f"比過渡態{'低' if end['eV_vs_TS'] < 0 else '高'} {abs(end['eV_vs_TS']):.3f} eV，"
             f"{SIDES[where]}")
        if (end["eV_vs_TS"] < 0 and where in ("reactant", "product")) or not stopped:
            break
        if end["eV_vs_TS"] < 0 and where == "adduct" and limit == SIDE_TIGHT:
            break
    return dict(stopped=stopped, side_of=where, stops=stops, last=end, x=x.tolist())


def judge(sides):
    """('pass' | 'fail' | None, reason). None means that the calculation did not settle it."""
    for side, s in sides.items():
        if s["last"]["eV_vs_TS"] >= 0:
            return None, f"{side} 停下來的地方比過渡態還高"
        if not s["stopped"]:
            return None, f"{side} 走了 {SIDE_STEPS} 步還沒停"
        if s["side_of"] is None:
            return None, f"{side} 停在反應物側和產物以外的地方"
    products = sum(s["side_of"] == "product" for s in sides.values())
    if products == 1:
        return "pass", "剛好 1 個虛頻，一側是反應物側，一側是產物"
    return "fail", f"剛好 1 個虛頻，但兩側都是{'產物' if products else '反應物側'}"


# --- one candidate from start to finish ----------------------------------------------------------

def compare(name, q, note):
    """Three candidates were certified before; the same numbers must come out here."""
    if name in KNOWN:
        eV, cm = KNOWN[name]
        same = (q["n_negative"] == 1 and abs(q["barrier_vs_complex_eV"] - eV) <= SAME_EV
                and (cm is None or abs(q["lowest_cm"][0] - cm) <= SAME_CM))
        strength = f"{cm:.0f} cm-1，" if cm else ""
        note(f"  和專案的紀錄（1 個虛頻，{strength}{eV:+.3f} eV）" + ("相符" if same else "不符，請先停下來告訴我們"))


def versions():
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for package in ("pyscf", "gpu4pyscf-cuda12x", "gpu4pyscf-cuda11x", "cupy-cuda12x", "numpy", "scipy"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            pass
    try:
        import cupy

        found["gpu"] = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
    except Exception:
        found["gpu"] = "unknown"
    return found


def run(job, folder):
    from atomistic_foundation.saddle.refine import refine_saddle
    from atomistic_foundation.saddle.verify import try_analytic_hessian
    from tsfind.surfaces import REFERENCE_LEVEL

    folder.mkdir(parents=True, exist_ok=True)
    began, log = time.time(), open(folder / "log.txt", "a", encoding="utf-8")

    def note(text):
        line = f"{time.strftime('%m-%d %H:%M:%S')}  {text}"
        print(line, flush=True)
        print(line, file=log, flush=True)

    result = dict(candidate=job["name"], reaction=job["rx"].name, dft=REFERENCE_LEVEL, versions=versions(),
                  odd_bonds_at_start=job["odd"], finished=False, verdict=None, why="", rounds=[])
    pes = Stored(dft_surface(job["rx"].symbols), job["rx"].symbols, REFERENCE_LEVEL, folder / "store", note)

    def keep(**new):
        result.update(new, hours_this_start=round((time.time() - began) / 3600, 2), cost_this_start=pes.count)
        part = folder / "result.json.part"
        part.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(part, folder / "result.json")

    def finish(verdict, why):
        keep(finished=True, verdict=verdict, why=why)
        word = {"pass": "通過", "fail": "不通過", None: "沒有結論"}[verdict]
        note(f"=== {job['name']} {word}：{why} ===")
        log.close()
        return verdict

    note(f"{job['name']}（{job['rx'].name}，{len(job['rx'].symbols)} 個原子），{result['versions']}")
    keep()
    x = job["x"]
    note(f"  起點 fmax {largest_force(pes.gradient(x)):.5f}")
    H, source = try_analytic_hessian(pes, x)    # the refinement starts from this one; better to know now
    if H is None:
        return finish(None, f"這個環境算不出解析的曲率：{source}")
    ref = refine_saddle(pes, x, fmax_tol=FMAX, max_steps=REFINE_STEPS, hessian_recompute=5, use_analytic=True)
    x, steps, how = ref.x, int(ref.steps), "精修"
    for left in range(ROUNDS, -1, -1):
        note(f"  {how} {steps} 步")
        q, v = look(pes, job, x, note)
        result["rounds"].append(dict(how=how, steps=steps, **q))
        keep(ts=result["rounds"][-1])
        compare(job["name"], q, note)
        on_top = q["fmax"] < FMAX and q["lowest_Ha_A2"][0] < 0 and abs(q["distance_from_top_A"]) <= OFFSET
        if on_top or not left:
            break
        (x, steps), how = walk(pes, x, note, trust=0.30 if left == ROUNDS else 0.15), "往頂點走"
    if not on_top:
        return finish(None, f"走了 {ROUNDS} 輪還沒到頂點：fmax {q['fmax']:.4f}，離頂點 {abs(q['distance_from_top_A']):.2f} Å")
    if q["n_negative"] != 1:
        return finish("fail", f"虛頻有 {q['n_negative']} 個，不是 1 個")

    job["E_ts"] = q["E_Ha"]
    scale, sides = SIDE_STEP / float(np.linalg.norm(v.reshape(-1, 3), axis=1).max()), {}
    for sign, side in ((+1.0, "fwd"), (-1.0, "rev")):
        sides[side] = relax(pes, job, side, x + sign * scale * v, folder, note)
        first = [s["stops"][0] for s in sides.values()]
        keep(sides=sides, tsfind_would_say_connects=any(s["tsfind_made"] for s in first) and any(
            s["tsfind_intact"] for s in first))
    return finish(*judge(sides))


def attempt(job, folder):
    """run(), except that an error in one candidate does not stop the ones after it. What was computed stays stored."""
    try:
        return run(job, folder)
    except Exception as exc:
        traceback.print_exc()                   # on the screen only: it shows the paths of this machine
        # One line, and without the paths of this machine: it goes into the files that are sent back.
        error = re.sub(r"[^\s'\"]*[/\\][^\s'\"]*", "…", " ".join(f"{type(exc).__name__}: {exc}".split()))[:300]
        line = f"=== {job['name']} 中途出錯，先跳過：{error} ==="
        print(line, flush=True)
        with open(folder / "log.txt", "a", encoding="utf-8") as log:
            print(line, file=log)
        saved = folder / "result.json"
        result = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else dict(finished=False)
        saved.write_text(json.dumps(dict(result, error=error), indent=1, ensure_ascii=False), encoding="utf-8")
        return None


def main() -> int:
    everyone = sorted(p.stem for p in (HERE / "candidates").glob("*.xyz"))
    ap = argparse.ArgumentParser(description="用 DFT 查過渡態候選，說明在檔案開頭")
    ap.add_argument("names", nargs="*", metavar="候選", help="例如 rxn1_s0；可以一次給好幾個")
    ap.add_argument("--check", action="store_true", help="只核對候選檔，不做 DFT")
    ap.add_argument("--list", action="store_true", help="每個候選算到哪裡")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果放哪裡，預設是這個檔案旁邊的 out/")
    a = ap.parse_args()
    unknown = sorted(set(a.names) - set(everyone))
    if unknown:
        ap.error(f"沒有這個候選：{'、'.join(unknown)}。可以用的有：{'、'.join(everyone)}")
    if a.list:
        for name in everyone:
            f = a.out / name / "result.json"
            r = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
            state = ("還沒開始" if r is None else r["why"] if r["finished"]
                     else ("中途出錯（" + r["error"] + "）" if "error" in r else "算到一半") + "，再執行一次就會接著算")
            word = {"pass": "通過", "fail": "不通過"}.get((r or {}).get("verdict"), "")
            print(f"{name:9s} {word}{'：' if word else ''}{state}")
        return 0
    if not a.check and not a.names:
        ap.error("請給候選的名字，或用 --check、--list")
    jobs = [load(name) for name in (a.names or everyone)]
    if a.check:
        for job in jobs:
            print(f"{job['name']:9s} {job['rx'].name:20s} " + "  ".join(
                f"{n} {d:.2f}" for n, d in zip(job["labels"], lengths(job, job["x"])))
                + (f"  （不該變的 {'、'.join(job['odd'])} 也拉長了，這是已知的）" if job["odd"] else ""))
        print(f"{len(jobs)} 個候選都和專案的反應相符")
        return 0
    settled = [attempt(job, a.out / job["name"]) for job in jobs]
    return 0 if all(settled) else 3


if __name__ == "__main__":
    sys.exit(main())
