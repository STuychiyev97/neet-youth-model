"""Check that numbers printed in manuscript.tex agree with results.json.

Each claim is (literal text as it appears in the .tex, field path in results.json, scale, decimals).
The checker requires the literal to occur in the .tex AND the rounded field value to equal the
literal's number. Exit code 1 on any mismatch. Run with --control to verify that a planted
wrong number is detected (the control must FAIL).
"""
import json, re, sys

R = json.load(open("results.json"))

def get(path):
    v = R
    for k in path.split("."):
        v = v[int(k)] if isinstance(v, list) else v[k]
    return v

def eig(i):
    return sorted(e[0] for e in R["eig"])[i]

C = []  # (literal in tex, value, decimals)
def add(lit, val, dec): C.append((lit, val, dec))

# equilibrium & shares
for s in "ENUWM":
    add(f"${s}^*$ & {get('X.'+s):.2f} & ${get('shares.'+s):.2f}\\%$", None, None)
add("10000.00", get("T"), 2)
add("$u^*=11.88\\%$", 100 * get("u_star"), 2)
add("$11.9\\%$", 100 * get("u_star"), 1)
add("$9.9\\%$ NEET", get("shares.N"), 1)
add("$7.7\\%$ job-seekers", get("shares.U"), 1)
add("$57.1\\%$ employed", get("shares.W"), 1)
add("$24.4\\%$ in education", get("shares.E"), 1)
add("$1.0\\%$ abroad", get("shares.M"), 1)
add("is $17.55\\%$", get("shares.N") + get("shares.U"), 2)
# eigenvalues
for i in range(5):
    add(f"${eig(i):.6f}$", eig(i), 6)
add("$\\gamma$ & 1.874", get("params.gamma"), 3)
# sensitivity
for p, v in R["sens"].items():
    add(f"${v['S_N']:.4f}$ & ${v['S_u']:.4f}$", None, None)  # row literal; values implied
add("($S=0.506$)", get("sens.delta.S_N"), 3)
add("($S=-0.433$)", get("sens.beta.S_N"), 3)
add("($S=0.297$)", get("sens.alpha.S_N"), 3)
add("($S=-0.844$)", get("sens.gamma.S_u"), 3)
add("($S=0.501$)", get("sens.lam.S_u"), 3)
add("$S(u^*,\\beta)=0.080$", get("sens.beta.S_u"), 3)
add("$S(N^*,\\gamma)=-0.018$", get("sens.gamma.S_N"), 3)
# PRCC rows
for p, v in R["lhs"]["prcc"]["N_share"].items():
    a = v["prcc"]; b = R["lhs"]["prcc"]["u"][p]["prcc"]
    fa = f"{a:.3f}"; fb = f"{b:.3f}"
    fb = "0.000" if fb in ("-0.000",) else fb
    add(f"${fa}$ & ${fb}$", None, None)
# LHS quantiles
q = R["lhs"]["quantiles"]
add(f"${100*q['N_share'][0]:.2f}\\%$ to ${100*q['N_share'][2]:.2f}\\%$", None, None)
add(f"median ${100*q['N_share'][1]:.2f}\\%$", None, None)
add(f"${100*q['u'][0]:.2f}\\%$ to ${100*q['u'][2]:.2f}\\%$ (median ${100*q['u'][1]:.2f}\\%$)", None, None)
add(f"$n={R['lhs']['n']}$", None, None)
# band, sweep
add(f"${R['youth_band'][0]:.2f}\\%$ to ${R['youth_band'][1]:.2f}\\%$", None, None)
add(f"${R['sweep']['Nshare_min']:.2f}\\%$ to ${R['sweep']['Nshare_max']:.2f}\\%$", None, None)
# policy
P = R["policy"]
add(f"from ${get('X.N'):.2f}$ to ${P['X']['N']:.2f}$", None, None)
add(f"${100*P['N_reduction']:.1f}\\%$", None, None)
add(f"$U^*$ falls by ${-100*P['U_change']:.1f}\\%$", None, None)
add(f"$W^*$ rises by ${100*P['W_change']:.1f}\\%$", None, None)
add(f"$M^*$ falls by ${-100*P['M_change']:.1f}\\%$", None, None)
add(f"to ${100*P['u_star']:.2f}\\%$", None, None)
add(f"after ${P['t_half']}$ years and $90\\%$ after ${P['t_90']}$ years", None, None)
# data table rows
for y, d in R["data"].items():
    add(f"{y} & {d['active']:.1f} & {d['unemployed']:.1f} & {d['u_rate']:.2f} & {d['inactive_share']:.2f}", None, None)
add(f"rate of ${R['data']['2025']['u_rate']:.2f}\\%$", None, None)


# ---- national age band table (results_national.json, written by neet_national.py)
RN = json.load(open("results_national.json"))
cols = [RN["ilo"], RN["national_a"], RN["national_b"]]
def row(label, f):
    return label + " & " + " & ".join(f(c) for c in cols) + "\\\\"
def sgn(v, d):  # negative numbers are typeset in math mode
    s = f"{v:.{d}f}"
    return f"${s}$" if v < 0 else s
add(row("$\\mu=\\omega$ (yr$^{-1}$)", lambda c: f"{c['mu']:.4f}"), None, None)
add(row("$\\gamma$ (yr$^{-1}$)", lambda c: f"{c['gamma']:.3f}"), None, None)
add(row("$T^*$", lambda c: f"{c['T']:.2f}"), None, None)
for s in "ENUWM":
    add(row(f"${s}^*/T^*$ (\\%)", lambda c, s=s: f"{c['shares'][s]:.2f}"), None, None)
add(row("$(N^*+U^*)/T^*$ (\\%)", lambda c: f"{c['neet_ilo_share']:.2f}"), None, None)
add(row("$u^*$ (\\%)", lambda c: f"{100*c['u_star']:.2f}"), None, None)
add(row("Largest eigenvalue", lambda c: sgn(c['eig'][-1], 6)), None, None)
add(row("Second largest eigenvalue", lambda c: sgn(c['eig'][-2], 6)), None, None)
for k, lab in [("delta", "\\delta"), ("beta", "\\beta"), ("alpha", "\\alpha")]:
    add(row(f"$S(N^*,{lab})$", lambda c, k=k: sgn(c['S_N'][k], 4)), None, None)
for k, lab in [("gamma", "\\gamma"), ("lam", "\\lambda")]:
    add(row(f"$S(u^*,{lab})$", lambda c, k=k: sgn(c['S_u'][k], 4)), None, None)
add(row("Scenario: reduction of $N^*$ (\\%)", lambda c: f"{100*c['policy']['N_reduction']:.1f}"), None, None)
add(row("Scenario: $u^*$ after (\\%)", lambda c: f"{100*c['policy']['u_star']:.2f}"), None, None)
add(row("Scenario: half / 90\\% of adjustment (yr)", lambda c: f"{round(c['policy']['t_half'],3):g} / {round(c['policy']['t_90'],3):g}"), None, None)
add(f"reduces $N^*$ by ${100*RN['national_a']['policy']['N_reduction']:.1f}\\%$ in both readings", None, None)
add(f"(${RN['ilo']['shares']['N']:.2f}\\%$ against ${RN['national_a']['shares']['N']:.2f}$--${RN['national_b']['shares']['N']:.2f}\\%$)", None, None)
add(f"$T^*=\\Lambda/\\mu={RN['national_a']['T']:.0f}$", None, None)
assert abs(RN["national_b"]["policy"]["N_reduction"] - RN["national_a"]["policy"]["N_reduction"]) < 5e-4  # "both readings"

def run(tex):
    bad = []
    for lit, val, dec in C:
        if lit not in tex:
            bad.append(("missing", lit)); continue
        if val is not None:
            num = float(re.findall(r"-?\d+\.\d+", lit)[0])
            if round(val, dec) != num:
                bad.append(("value", lit, round(val, dec)))
    return bad

if __name__ == "__main__":
    import os
    if not os.path.exists("manuscript.tex"):
        sys.exit("manuscript.tex not found: put the manuscript source next to this script to run the check")
    tex = open("manuscript.tex").read()
    if "--control" in sys.argv:      # planted fault 1: one equilibrium table cell
        tex = tex.replace("$N^*$ & 985.94", "$N^*$ & 985.95", 1)
    if "--control3" in sys.argv:     # planted fault 3: one cell of the national-band table
        tex = tex.replace("& 59.65 &", "& 59.56 &", 1)
    if "--control2" in sys.argv:     # planted fault 2: one PRCC cell
        tex = tex.replace("$-0.939$", "$-0.993$", 1)
    bad = run(tex)
    for b in bad: print("MISMATCH", b)
    print(f"{len(C)} claims checked, {len(bad)} mismatches")
    if bad: sys.exit(1)
    print("NUMBERS MATCH results.json")
