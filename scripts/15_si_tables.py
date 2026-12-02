"""LaTeX tables of the Supporting Information from runs/paper_data.json.

    python scripts/15_si_tables.py --out paper/si_tables.tex
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from hdt.config import load_json

NAMES = {"Li3ScCl6": r"\ce{Li3ScCl6}", "Li3InCl6": r"\ce{Li3InCl6}", "Li3ErCl6": r"\ce{Li3ErCl6}",
         "Li3InCl6 (SevenNet-0)": r"\ce{Li3InCl6} (SevenNet-0)"}


def f(v, n=2):
    return "--" if v is None or not np.isfinite(v) else f"{v:.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/si_tables.tex")
    args = ap.parse_args()
    D = load_json(ROOT / "runs" / "paper_data.json")
    L = []
    L += [r"\begin{table}[h]", r"\caption{Li diffusion at 450~K for every run. $D$ values in \AA$^2$~ps$^{-1}$ "
          r"(shells 0--4 and $>10$~\AA); ratios with their statistical errors. Runs whose cores stayed closer than "
          r"20~\AA\ have no usable time origins; -- marks errors that could not be estimated (fewer than three usable time blocks).}", r"\label{tbl:S1}", r"\resizebox{\textwidth}{!}{%",
          r"\begin{tabular}{llcccccc}", r"\toprule",
          r"system & cores & run & $D^\mathrm{core}$ & $D^{>10\,\text{\AA}}$ & $D^\mathrm{core}/D^\mathrm{bulk}$ & "
          r"$D^\mathrm{core}/D^{>10\,\text{\AA}}$ & $D^{>10\,\text{\AA}}/D^\mathrm{bulk}$ \\", r"\midrule"]
    for name in ("Li3ScCl6", "Li3InCl6", "Li3ErCl6", "Li3InCl6 (SevenNet-0)"):
        s = D["systems"][name]
        for key, lab in (("transport_field", "circuit"), ("transport_csp", "CSP")):
            t = s.get(key)
            if not t:
                continue
            for r in t["runs"]:
                if r.get("ratio") is None:
                    L.append(f"{NAMES[name]} & {lab} & {r['run']} & \\multicolumn{{5}}{{c}}{{cores closer than 20~\\AA}} \\\\")
                    continue
                Ds, es = r["D_shells"], r["D_shells_err"]
                L.append(f"{NAMES[name]} & {lab} & {r['run']} & {f(Ds[0], 3)} $\\pm$ {f(es[0], 3)} & "
                         f"{f(Ds[-1], 3)} $\\pm$ {f(es[-1], 3)} & {f(r['ratio'])} $\\pm$ {f(r['ratio_err'])} & "
                         f"{f(r['core_far'])} $\\pm$ {f(r['core_far_err'])} & {f(r['far_bulk'])} \\\\")
            L.append(f"\\multicolumn{{3}}{{r}}{{bulk: {f(t['D_bulk'], 3)} $\\pm$ {f(t['D_bulk_err'], 3)}}} & & & "
                     f"mean {f(t['mean'])} $\\pm$ {f(t['sem'])} & {f(t['core_far_mean'])} $\\pm$ {f(t['core_far_sem'])} & "
                     f"{f(t['far_bulk_mean'])} \\\\ \\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]

    L += [r"\begin{table}[h]", r"\caption{Core motion from the Burgers-circuit tracks (1~ps windows). $D_g$, $D_n$: "
          r"core diffusivities along and normal to the glide direction from mean-squared displacements over 5--40~ps "
          r"(error: spread of the two cores and two halves of the run). Glide events with a 3~\AA\ threshold "
          r"(2 and 4~\AA\ in brackets). Pairs: opposite closure defects per snapshot that are not dislocations. "
          r"For \ce{Li3InCl6} the tracks jump between closure defects and $D_g$, $D_n$ and the event counts are "
          r"not reliable.}", r"\label{tbl:S2}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lccccccc}",
          r"\toprule", r"system & run & $T$ (K) & $D_g$ (\AA$^2$~ps$^{-1}$) & $D_n$ (\AA$^2$~ps$^{-1}$) & "
          r"events / 100~ps & pairs & cores found \\", r"\midrule"]
    for name in ("Li3ScCl6", "Li3ErCl6", "Li3InCl6", "Li3InCl6 (SevenNet-0)"):
        for m in D["systems"][name]["mobility"]:
            h = m["hops_per_100ps"]
            ev = (f"{np.mean(h['3A']):.1f} ({np.mean(h['2A']):.1f}, {np.mean(h['4A']):.1f})" if h else "--")
            L.append(f"{NAMES[name]} & {m['run'].replace('_', r'\_')} & {m['T']:.0f} & {f(m['D_glide'], 3)} $\\pm$ "
                     f"{f(m['D_glide_err'], 3)} & {f(m['D_normal'], 3)} $\\pm$ {f(m['D_normal_err'], 3)} & {ev} & "
                     f"{m['disorder_pairs']:.1f} & {100 * m['cores_found']:.0f}\\% \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]

    L += [r"\begin{table}[h]", r"\caption{Control for the local-frame estimator at 450~K: axial mean-squared "
          r"displacement after 10~ps (\AA$^2$) of Li and of the anions within 4~\AA\ and beyond 10~\AA\ of the nearest "
          r"core, measured relative to the eight nearest framework atoms.}", r"\label{tbl:S3}",
          r"\begin{tabular}{llcccc}", r"\toprule",
          r"system & run & Li, core & Li, far & anion, core & anion, far \\", r"\midrule"]
    for name in ("Li3ScCl6", "Li3InCl6", "Li3ErCl6", "Li3InCl6 (SevenNet-0)"):
        for g in D["systems"][name]["glide_check"]:
            L.append(f"{NAMES[name]} & {g['run'].replace('_', r'\_')} & {g['Li']['core']:.2f} & {g['Li']['far']:.2f} & "
                     f"{g['anion']['core']:.3f} & {g['anion']['far']:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    L += [r"\begin{table}[h]", r"\caption{Static results (MACE-MP, 0~K).}", r"\label{tbl:S4}",
          r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
          r"system & barrier (meV~\AA$^{-1}$) & band & lowest image (meV~\AA$^{-1}$) & scan spread (meV~\AA$^{-1}$) & "
          r"restarts (meV~\AA$^{-1}$) & $\tau_\mathrm{P}$, slope / sine (MPa) \\", r"\midrule"]
    for name in ("Li3ScCl6", "Li3InCl6", "Li3ErCl6"):
        p = D["systems"][name]["peierls"]
        band = p.get("band_status") or ("climbing image converged" if p.get("neb_converged") else "not converged")
        rs = ", ".join(f"{x:.1f}" for x in p.get("reseeds_meV_per_A") or []) or "none"
        L.append(f"{NAMES[name]} & {p['barrier_meV_per_A']:.1f} & {band} & {p['lowest_image_meV_per_A']:.1f} & "
                 f"{p['scan_spread_meV_per_A']:.1f} & {rs} & {1000 * p['peierls_stress_GPa']:.0f} / "
                 f"{1000 * p['peierls_stress_sine_GPa']:.0f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\par\smallskip\footnotesize Only the \ce{Li3ScCl6} value is a converged minimum-energy path; for "
          r"\ce{Li3InCl6} and \ce{Li3ErCl6} the numbers document why no Peierls barrier can be defined.",
          r"\end{table}", ""]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
