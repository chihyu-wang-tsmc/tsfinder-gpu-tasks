"""核對 certify_one.py 算完的結果。只讀 out/，不做 DFT，不用顯示卡，也不影響正在跑的工作，幾秒鐘就好。

用跑 certify_one.py 的同一個 Python 執行，KIT 是這個檔案所在的資料夾：

    python KIT/check_results.py                   逐項核對，再列出每個候選的結果，一個畫面放得下
    python KIT/check_results.py rxn1_s2           只看這個候選的細節，可以一次給好幾個
    python KIT/check_results.py --out 路徑/out     out/ 不在這個檔案旁邊的時候

除了 numpy，不需要別的套件，也沒有用到 certify_one.py 的程式：能量和受力從存檔重新讀，虛頻用存下來的曲率重新數，
兩側用停下來那個結構的鍵長重新判斷。兩邊算出來一樣，才會印「相符」。畫面上不會出現電腦名稱、帳號或路徑。
"""
import argparse
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LEVEL = dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)
PACKAGES = {"pyscf": "2.13.1", "gpu4pyscf-cuda12x": "1.7.4", "cupy-cuda12x": "14.1.1"}     # uv.lock of tsfinder
# The project's reactant complexes at this level, in Ha (tsfinder, data/endpoints/*.npz).
E_COMPLEX = {"rxn1": -3865.152414304448, "rxn2": -2983.9355432397124,
             "rxn3": -4233.377576046228, "rxn4": -4233.369250761809}
# What the project has on record: eV, cm^-1. rxn4_s0 has no frequency to compare, see KNOWN in certify_one.py.
KNOWN = {"rxn1_s0": (1.664, -1256.9), "rxn2_s2": (0.973, -549.0), "rxn4_s0": (1.380, None)}
SAME_EV, SAME_CM = 0.02, 30.0
FMAX, OFFSET, NEGATIVE = 0.005, 0.10, 1e-3      # Ha/A; A from the top; Ha/A^2, where an imaginary mode starts to count
RADIUS = {"H": 0.31, "C": 0.76, "O": 0.66, "Si": 1.11, "Cl": 1.02}      # covalent, A
MASS = {"H": 1.008, "C": 12.011, "O": 15.999, "Si": 28.085, "Cl": 35.45}
EV, CM = 27.211386245988, 521.47                # Ha -> eV; sqrt(eV / A^2 / amu) -> cm^-1
WORD = {"pass": "通過", "fail": "不通過", None: "沒有結論"}
BOTH = ["反應物側", "產物側"]


# --- reading what is on the disk ----------------------------------------------------------------

def read_xyz(path):
    lines = path.read_text(encoding="utf-8").split("\n")
    rows = [line.split() for line in lines[2:2 + int(lines[0])]]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows]).ravel()


class Candidate:
    def __init__(self, name, out):
        self.name, self.reaction, self.folder = name, name.split("_")[0], out / name
        self.symbols, self.start = read_xyz(HERE / "candidates" / f"{name}.xyz")
        f = self.folder / "result.json"
        r = self.result = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        self.done, self.verdict = bool(r.get("finished")), r.get("verdict")
        self.ts, self.sides = r.get("ts"), r.get("sides", {})
        self.state = WORD[self.verdict] if self.done else "中途出錯" if "error" in r else "算到一半" if r else "還沒開始"

    def stored(self, kind, x):
        """What certify_one.py kept for exactly this structure, or None. The name is a hash of level, atoms and x."""
        salt = (json.dumps(LEVEL, sort_keys=True) + " ".join(self.symbols)).encode()
        same = (np.round(np.asarray(x, float), 9) + 0.0).tobytes()
        f = self.folder / "store" / f"{kind}_{hashlib.sha1(salt + same).hexdigest()[:20]}.npz"
        return np.load(f) if f.exists() else None


# --- the same quantities, worked out again ------------------------------------------------------

def modes(symbols, x, H):
    """(curvatures in Ha/A^2, frequencies in cm^-1, share of every atom in each mode), lowest first.

    The motion of the molecule as a whole is taken out: of the plain Hessian for the curvatures, which decide what
    counts as imaginary, and of the mass-weighted one for the frequencies, as Gaussian and PySCF's harmonic_analysis do.
    certify_one.py, like the project's records, forgets the masses in the motion that it takes out of the mass-weighted
    one. That makes its frequencies about one percent too small. The count comes from the curvatures and is right.
    """
    m, p, H = np.array([MASS[s] for s in symbols]), np.asarray(x, float).reshape(-1, 3), (H + H.T) / 2

    def inner(weight, centre):                  # an orthonormal basis of everything but shifts and turns
        shifts = [np.tile(e, (len(p), 1)) for e in np.eye(3)]
        turns = [np.cross(e, p - centre) for e in np.eye(3)]
        whole = np.array([(weight[:, None] * v).ravel() for v in shifts + turns]).T
        return np.linalg.svd(whole, full_matrices=True)[0][:, 6:]

    Q = inner(np.ones(len(p)), p.mean(0))
    curvature = np.linalg.eigvalsh(Q.T @ H @ Q)
    w = np.repeat(m, 3) ** -0.5
    Q = inner(np.sqrt(m), m @ p / m.sum())
    lam, V = np.linalg.eigh(Q.T @ (H * EV * np.outer(w, w)) @ Q)
    share = ((Q @ V).reshape(len(p), 3, -1) ** 2).sum(1)
    return curvature, np.sign(lam) * CM * np.sqrt(np.abs(lam)), share


def side(bonds):
    """'反應物側', '產物側' or '都不是', from the four bonds alone: the first two break, the last two form."""
    stretch = [d / sum(RADIUS[atom.rstrip("0123456789")] for atom in name.split("-")) for name, d in bonds.items()]
    old, new = stretch[:2], stretch[2:]
    if max(old) < 1.25 and max(new) > 1.30:
        return "反應物側"
    if max(new) < 1.25 and max(old) > 1.30:
        return "產物側"
    return "都不是"


def again(c):
    """What result.json says about a finished candidate, recomputed from the store. None if the files are not there."""
    top, curved = c.stored("gradient", c.ts["x"]), c.stored("hessian", c.ts["x"])
    ends = {name: c.stored("gradient", s["x"]) for name, s in c.sides.items()}
    if top is None or curved is None or None in ends.values():
        return None
    E, g, H = float(top["e"]), top["g"], curved["H"]
    curvature, cm, share = modes(c.symbols, c.ts["x"], H)
    lam, V = np.linalg.eigh((H + H.T) / 2)
    a = dict(E=E, eV=(E - E_COMPLEX[c.reaction]) * EV, n=int((curvature < -NEGATIVE).sum()), cm=cm, share=share)
    a["on_top"] = bool(np.linalg.norm(g.reshape(-1, 3), axis=1).max() < FMAX and abs(g @ V[:, 0] / lam[0]) <= OFFSET)
    a["pass"] = (a["n"] == 1 and sorted(side(s["last"]["bonds"]) for s in c.sides.values()) == BOTH
                 and all(float(end["e"]) < E for end in ends.values()))
    return a


# --- printing -----------------------------------------------------------------------------------

def row(*cells):
    """(text, width) pairs, a Chinese character being two wide; a negative width aligns to the right."""
    out = []
    for text, width in cells:
        gap = " " * (abs(width) - sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text))
        out.append(text + gap if width > 0 else gap + text)
    print("  ".join(out).rstrip())


def item(title, checked, good, bad="不符"):
    """One line of the list. `checked` maps a candidate to True, False or None (nothing stored to compare with).

    `good` is what the line says if all agree; the names of those that do not are put in front of a `good` that ends
    in a bracket, because that one holds the numbers."""
    wrong = [n for n, ok in checked.items() if ok is False]
    lost = [n for n, ok in checked.items() if ok is None]
    named = "、".join(wrong[:6]) + (f" 等 {len(wrong)} 個" if len(wrong) > 6 else "")
    word, text = (bad, f"{named}：{good}" if good.endswith("）") else named) if wrong else ("相符", good)
    if len(lost) == len(checked):
        word, text = "還不能查", "找不到存檔（out/<候選>/store）" if checked else "要查的候選還沒算完"
    elif lost:
        word, text = word if wrong else "沒查完", text + f"（{'、'.join(lost)} 找不到存檔）"
    row((title, 12), (word, 8), (text, 1))
    return not wrong and not lost


def movers(c, share):
    """Which atoms a mode moves most, and how much of it belongs to the reaction."""
    atoms = {atom for bond in c.ts["bonds"] for atom in bond.split("-")}
    active = [int(atom.lstrip("HCOSil")) - 1 for atom in atoms]
    return ("、".join(f"{c.symbols[i]}{i + 1} {100 * share[i]:.0f}%" for i in np.argsort(share)[::-1][:4])
            + f"；換鍵的四個原子合計 {100 * share[active].sum():.0f}%")


def checks(done, r):
    """The list, one line each. True if everything that should agree does."""
    def each(test, among):
        return {c.name: bool(test(c, r[c.name])) if r[c.name] else None for c in among}

    def as_known(c):
        eV, cm = KNOWN[c.name]
        return (c.ts["n_negative"] == 1 and abs(c.ts["barrier_vs_complex_eV"] - eV) <= SAME_EV
                and (cm is None or abs(c.ts["lowest_cm"][0] - cm) <= SAME_CM))

    settled, known = [c for c in done if c.verdict], [c for c in done if c.name in KNOWN]
    fine = [
        item("DFT 設定", {c.name: c.result["dft"] == LEVEL for c in done}, "都是 wB97X + D3(BJ) / 6-311+G(d,p)"),
        item("起點結構", {c.name: c.stored("gradient", c.start) is not None for c in done}, "都從任務包附的結構開始算"),
        item("能量和能障", each(lambda c, a: abs(a["E"] - c.ts["E_Ha"]) < 1e-7
                           and abs(a["eV"] - c.ts["barrier_vs_complex_eV"]) < 5e-4, done), "用存檔重算，和紀錄一樣"),
        item("虛頻個數", each(lambda c, a: a["n"] == c.ts["n_negative"]
                          and abs(a["cm"][0] - c.ts["lowest_cm"][0]) < 3 + 0.03 * abs(a["cm"][0]), done),
             "用存下來的曲率重新數，和紀錄一樣"),
        item("停在頂點上", each(lambda c, a: a["on_top"], settled), f"受力小於 {FMAX} Ha/Å，離頂點 {OFFSET:.2f} Å 以內"),
        item("通過或不通過", each(lambda c, a: a["pass"] == (c.verdict == "pass"), settled),
             "用虛頻和兩側的鍵長重新判斷，和紀錄一樣"),
        item("已知的答案", {c.name: as_known(c) for c in known},
             "、".join(f"{c.name} 是 {c.ts['barrier_vs_complex_eV']:.3f}（專案 {KNOWN[c.name][0]:.3f}）" for c in known))]
    locked = tuple(PACKAGES.values())
    used = {c.name: tuple(c.result["versions"].get(p, "沒有") for p in PACKAGES) for c in done}
    item("套件版本", {name: v == locked for name, v in used.items()},
         "pyscf {}、gpu4pyscf {}、cupy {}".format(*locked), bad="不同")
    for v in sorted(set(used.values()) - {locked}):
        print("              用的是 pyscf {}、gpu4pyscf {}、cupy {}。不一定有問題，請一起告訴我們".format(*v))
    return all(fine)


def table(everyone):
    form = (8, 8, -7, -4, -6, -6, -6, 1)
    row(*zip(("候選", "判定", "能障 eV", "虛頻", "最低", "第二低", "離頂點", "兩側停在哪裡，比過渡態低多少 eV"), form))
    for c in everyone:
        if c.ts:
            ends = "，".join(f"{side(s['last']['bonds'])} {-s['last']['eV_vs_TS']:.2f}" for s in c.sides.values())
            cm, off = c.ts["lowest_cm"], abs(c.ts["distance_from_top_A"])
            row(*zip((c.name, c.state, f"{c.ts['barrier_vs_complex_eV']:.3f}", str(c.ts["n_negative"]), f"{cm[0]:.0f}",
                      f"{cm[1]:.0f}", f"{off:.3f}", ends or ("沒查" if c.done else "")), form))
        else:
            row((c.name, 8), (c.state, 8))


def remarks(everyone, done, r):
    for reaction in sorted({c.reaction for c in done if c.verdict == "pass"}):
        best = min((c for c in done if c.reaction == reaction and c.verdict == "pass"), key=lambda c: c.ts["E_Ha"])
        left = sum(c.reaction == reaction and not c.done for c in everyone)
        print(f"這一批的 {reaction}，通過而且能障最低的是 {best.name}，{best.ts['barrier_vs_complex_eV']:.3f} eV"
              + (f"（還有 {left} 個沒算完）" if left else ""))
    for c in everyone:
        if c.state in ("中途出錯", "沒有結論"):
            print(f"{c.name} {c.state}：{c.result.get('error') or c.result['why']}"[:150])
    for c in done:
        for k in range(1, r[c.name]["n"] if r[c.name] else 0):
            print(f"{c.name} 多出來的虛頻 {r[c.name]['cm'][k]:.0f}：{movers(c, r[c.name]['share'][:, k])}")
    for i, a in enumerate(done):
        for b in done[i + 1:]:
            if a.reaction == b.reaction and abs(a.ts["E_Ha"] - b.ts["E_Ha"]) < 2e-5 and all(
                    abs(a.ts["bonds"][k] - b.ts["bonds"][k]) < 0.01 for k in a.ts["bonds"]):
                print(f"{a.name} 和 {b.name} 的能量、鍵長都一樣，應該是同一個過渡態")
    loose = [c.name for c in done if c.verdict and c.sides
             and c.result.get("tsfind_would_say_connects", False) != (c.verdict == "pass")]
    if loose:
        print(f"照 tsfind 原本的標準，兩側的判斷會相反：{'、'.join(loose)}")
    for size in sorted({len(c.symbols) for c in everyone}):
        costs = [c.result.get("cost_this_start", {}) for c in everyone if len(c.symbols) == size]
        n, s, m, t = (sum(cost.get(what, 0) for cost in costs)
                      for what in ("gradients", "gradient_s", "hessians", "hessian_s"))
        if n and m:
            print(f"{size} 個原子平均一次受力 {s / n:.0f} 秒，一次曲率 {t / m:.0f} 秒")


def details(c):
    print(f"{c.name}（{len(c.symbols)} 個原子）{c.state}：{c.result.get('error') or c.result.get('why', '')}")
    for k, t in enumerate(c.result.get("rounds", []), 1):
        print(f"  第 {k} 輪，{t['how']} {t['steps']} 步：{t['E_Ha']:.6f} Ha，能障 {t['barrier_vs_complex_eV']:.3f} eV，"
              f"受力 {t['fmax']:.5f}，離頂點 {abs(t['distance_from_top_A']):.3f} Å，虛頻 {t['n_negative']} 個")
    if not c.ts:
        return
    print("  最低的 8 個頻率：" + "  ".join(f"{v:.0f}" for v in c.ts["lowest_cm"]))
    print("  過渡態的鍵：" + "  ".join(f"{bond} {d:.3f}" for bond, d in c.ts["bonds"].items()))
    a = again(c)
    for k in range(max(1, a["n"]) if a else 0):
        print(f"  頻率 {c.ts['lowest_cm'][k]:.0f}（標準的換算是 {a['cm'][k]:.0f}）：{movers(c, a['share'][:, k])}")
    for name, s in c.sides.items():
        end = s["last"]
        print(f"  {name} 走 {end['step']} 步，比過渡態低 {-end['eV_vs_TS']:.3f} eV，受力 {end['fmax']:.5f}，{side(end['bonds'])}："
              + "  ".join(f"{bond} {d:.3f}" for bond, d in end["bonds"].items()))


def main() -> int:
    everyone = sorted(p.stem for p in (HERE / "candidates").glob("*.xyz"))
    ap = argparse.ArgumentParser(description="核對 certify_one.py 的結果，說明在檔案開頭")
    ap.add_argument("names", nargs="*", metavar="候選", help="只看這幾個候選的細節，例如 rxn1_s2")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果在哪裡，預設是這個檔案旁邊的 out/")
    a = ap.parse_args()
    if not everyone:
        ap.error("旁邊沒有 candidates 資料夾。請把這個檔案留在任務包裡執行，結果在別的地方就用 --out 指過去")
    if set(a.names) - set(everyone):
        ap.error(f"沒有這個候選：{'、'.join(sorted(set(a.names) - set(everyone)))}。可以用的有：{'、'.join(everyone)}")
    some = [Candidate(name, a.out) for name in a.names or everyone]
    if not any(c.result for c in some):
        ap.error("找不到結果。請用 --out 指到 certify_one.py 存結果的那個 out 資料夾")
    if a.names:
        for c in some:
            details(c)
        return 0

    done = [c for c in some if c.done and c.ts]
    r = {c.name: again(c) for c in done}
    cards = sorted({c.result["versions"].get("gpu", "unknown") for c in done})
    print(f"第一批核對　{time.strftime('%m-%d %H:%M')}　算完 {len(done)} 個，共 {len(some)} 個　{'、'.join(cards)}")
    good = checks(done, r)
    print()
    table(some)
    print()
    remarks(some, done, r)
    left = len(some) - len(done)
    print("結論：" + ("還沒有算完的，看不出來" if not done else "有「不符」或查不到的，請把整個畫面告訴我們" if not good else
                    "該相符的都相符" + (f"，還有 {left} 個沒算完" if left else "")))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
