"""Print the LaTeX rows of Tables 1 and 2 straight from the result files (no hand-typed numbers)."""
import sys

import pandas as pd

root = sys.argv[1]  # <repository dir>/results/aasb
BS = "\\\\"


def f(x, signed=False):
    if signed:
        s = f"{x:+.3f}".replace("+0.", "+.").replace("-0.", "-.")
        return "$" + s.replace("-", "{-}").replace("+", "{+}") + "$"
    return f"{x:.3f}".replace("0.", ".", 1)


t1 = pd.read_csv(f"{root}/rq1/tab1_simulators.csv").set_index("simulator")
bg = pd.read_csv(f"{root}/rq1/by_group.csv")
groups = ["Preparers", "Public+Academic+Civil", "Assurance+Advisory", "Investors"]
rows = [("Llama (n)", "r1a_llama"), ("Llama (a)", "r1b_llama"), ("GPT (n)", "r1a_gpt"),
        ("GPT (a)", "r1b_gpt"), ("Ensemble", "ens_s1"), ("Type prior", "r0_prior"),
        ("Uniform", "uniform"), ("Marginal", "marginal")]
print("% ---- Table 2 rows (tab:sim): rq1/tab1_simulators.csv (accuracy, brier, regret_maxmin); rq1/by_group.csv (welfare_bias_ed)")
for lab, s in rows:
    b = bg[bg.simulator == s].set_index("group").welfare_bias_ed
    cells = [f(t1.loc[s, "accuracy"]), f(t1.loc[s, "brier"])] + [f(b[g], True) for g in groups] \
        + [f(t1.loc[s, "regret_maxmin"])]
    print(lab, "&", " & ".join(cells), BS)

t = pd.read_csv(f"{root}/rq3/tab2_methods.csv")
# Table 3 shows: plug-in, Ensemble-LCB, HedgeTune, pilot + sim. plug-in, pilot only | GUARD-pess, GUARD, GUARD-lambda |
# oracle | certificate of GUARD. Since 2026-12-04 GUARD-lambda (method guard_ppi) takes the place of GUARD-est, which
# moved to the supplementary material. The other rows printed here are for the text.
methods = [("Draft (retain all)", "ed"), ("Simulator plug-in", "sim_plugin"), ("Ensemble-LCB", "ens_lcb"),
           ("HedgeTune", "hedgetune"), ("Pilot + sim. plug-in", "pilot_sim_plugin"), ("Pilot only", "pilot_only"),
           ("GUARD-est", "guard_est"), ("GUARD-pess", "guard_pess"), ("GUARD-cons", "guard_cons"),
           ("GUARD", "guard"), ("GUARD-$\\lambda$", "guard_ppi"), ("GUARD-split", "guard_split"), ("Oracle", "oracle")]


def val(sim, method, rho, col="true_welfare", objective="maxmin"):
    sel = t[(t.simulator == sim) & (t.method == method) & (t.objective == objective) & (t.rho == rho)]
    assert len(sel) == 1, (sim, method, rho, len(sel))
    return sel[col].iloc[0]


print("% ---- Table 3 rows (tab:rules): rq3/tab2_methods.csv (true_welfare, objective = maxmin); r1a_gpt | r1a_llama; rho 0.2 0.3 0.5")
for lab, me in methods:
    print(lab, "&", " & ".join(f(val(s, me, r)) for s in ["r1a_gpt", "r1a_llama"] for r in [0.2, 0.3, 0.5]), BS)
print("Certificate of GUARD &",
      " & ".join(f(val(s, "guard", r, "cert_betting")) for s in ["r1a_gpt", "r1a_llama"] for r in [0.2, 0.3, 0.5]), BS)
print("Certificate of GUARD-split &",
      " & ".join(f(val(s, "guard_split", r, "cert_split")) for s in ["r1a_gpt", "r1a_llama"] for r in [0.2, 0.3, 0.5]), BS)

print("% ---- extra numbers for the text")
print("% ECE", t1.ece.round(3).to_dict())
print("% accuracy3", t1.accuracy3.round(3).to_dict())
print("% regret_utilitarian", t1.regret_utilitarian.round(3).to_dict())
for obj in ["utilitarian", "nash"]:
    for me in ["sim_plugin", "pilot_only", "guard", "oracle"]:
        print("%", obj, me, [round(val("r1a_gpt", me, r, objective=obj), 3) for r in [0.2, 0.3, 0.5]],
              [round(val("r1a_llama", me, r, objective=obj), 3) for r in [0.2, 0.3, 0.5]])
for s in ["r1a_llama", "r1a_gpt", "ens_s1", "r0_prior"]:
    print("% recovered_share maxmin", s, [round(val(s, "guard", r, "recovered_share"), 3) for r in [0.2, 0.3, 0.4, 0.5]],
          "pilot_only", [round(val(s, "pilot_only", r, "recovered_share"), 3) for r in [0.2, 0.3, 0.4, 0.5]],
          "guard_ppi", [round(val(s, "guard_ppi", r, "recovered_share"), 3) for r in [0.2, 0.3, 0.4, 0.5]])
