"""Run every experiment and save the numbers to results/*.json.

    python experiments/run_all.py              # everything (about 1 minute)
    python experiments/run_all.py noise        # a subset

check      the robust LP reproduces the Hssaine-Sinclair closed form
noise      value of the forecast against its noise
censoring  value of the forecast against how heavy the censoring is
finite     everything estimated from n simulated periods
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C  # noqa: E402
from pilot import (AmbiguitySet, critical_quantile, hssaine_sinclair, regret,  # noqa: E402
                   sales_pmf, sales_quantile, simulate_history, solve_robust)

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)


def pct(x: float) -> float:
    """Regret as a percentage of the optimal expected cost."""
    return 100.0 * x / C.C_STAR


def true_pct(q: float) -> float:
    return pct(regret(q, C.P_TRUE, C.B, C.H))


def naive_q(lam: int) -> int:
    """Treat sales as demand: the critical quantile of the sales distribution."""
    return critical_quantile(sales_pmf(C.P_TRUE, C.order_levels(lam)), C.RHO)


def save(name: str, obj) -> None:
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1))


def check():
    rows = []
    for lam in (22, 26, 30, 34, 38):
        for b, h in ((4, 1), (9, 1), (3, 2), (19, 1), (1, 1)):
            F0 = float(C.P_TRUE[:lam].sum())
            q_hs, d_hs = hssaine_sinclair(F0, lam, C.M, b, h)
            sol = solve_robust(AmbiguitySet.population(C.P_TRUE, lam), b, h)
            rows.append({"lam": lam, "b": b, "h": h, "F0": F0, "q_lp": sol.q, "delta_lp": sol.value,
                         "q_closed": q_hs, "delta_closed": d_hs})
    unid = [r for r in rows if r["q_closed"] is not None]
    summary = {"cases": len(rows), "unidentifiable": len(unid),
               "max_abs_q_error": max(abs(r["q_lp"] - r["q_closed"]) for r in unid),
               "max_abs_delta_error": max(abs(r["delta_lp"] - r["delta_closed"]) for r in rows)}
    save("check_closed_form", {"summary": summary, "rows": rows})
    return summary


def noise():
    base = solve_robust(AmbiguitySet.population(C.P_TRUE, C.LAM), C.B, C.H)
    d = C.delta_allowance()
    rows = []
    for s in (0, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256):
        sol = solve_robust(AmbiguitySet.population(C.P_TRUE, C.LAM, C.signal(s), delta=d), C.B, C.H)
        rows.append({"sigma": s, "q": sol.q, "cert_pct": pct(sol.value), "true_pct": true_pct(sol.q),
                     "share_recovered": 1 - true_pct(sol.q) / true_pct(base.q)})
    out = {"q_star": C.Q_STAR, "c_star": C.C_STAR, "sd_demand": C.SD, "lam": C.LAM, "delta": d,
           "n_eff": C.N_EFF, "F0": float(C.P_TRUE[:C.LAM].sum()),
           "no_forecast": {"q": base.q, "cert_pct": pct(base.value), "true_pct": true_pct(base.q)},
           "naive": {"q": naive_q(C.LAM), "true_pct": true_pct(naive_q(C.LAM))},
           "rows": rows}
    save("value_vs_noise", out)
    main = next(r for r in rows if r["sigma"] == C.SIGMA)
    return {"no_forecast_pct": out["no_forecast"]["true_pct"], "main_pct": main["true_pct"],
            "main_share": main["share_recovered"]}


def censoring():
    rows = []
    for lam in range(20, 41, 2):
        nos = solve_robust(AmbiguitySet.population(C.P_TRUE, lam), C.B, C.H)
        sig = solve_robust(AmbiguitySet.population(C.P_TRUE, lam, C.signal(),
                                                   delta=C.delta_allowance(lam)), C.B, C.H)
        rows.append({"lam": lam, "F0": float(C.P_TRUE[:lam].sum()),
                     "naive_q": naive_q(lam), "naive_pct": true_pct(naive_q(lam)),
                     "nosig_q": nos.q, "nosig_pct": true_pct(nos.q), "nosig_cert_pct": pct(nos.value),
                     "sig_q": sig.q, "sig_pct": true_pct(sig.q), "sig_cert_pct": pct(sig.value)})
    save("value_vs_censoring", {"rho": C.RHO, "rows": rows})
    return {"lams": [r["lam"] for r in rows]}


def finite(reps: int = 100, seed: int = 2027):
    rng = np.random.default_rng(seed)
    res = {}
    for n in (250, 1000, 4000):
        rows = []
        for _ in range(reps):
            hist = simulate_history(C.P_TRUE, C.order_levels(), n, C.signal(), rng)
            qn = sales_quantile(hist.sales, C.RHO)
            nos = solve_robust(AmbiguitySet.from_history(hist, C.M), C.B, C.H)
            a_sig = AmbiguitySet.from_history(hist, C.M, C.CUTS, z=1.0)
            s = solve_robust(a_sig, C.B, C.H)
            r_sig = regret(s.q, C.P_TRUE, C.B, C.H)
            rows.append({"naive_pct": true_pct(qn), "nosig_pct": true_pct(nos.q), "sig_pct": pct(r_sig),
                         "naive_q": qn, "nosig_q": nos.q, "sig_q": s.q, "sig_cert_pct": pct(s.value),
                         "sig_covered": bool(s.value >= r_sig - 1e-9), "delta": a_sig.delta,
                         "sigma_hat": a_sig.info["sigma_hat"]})
        res[str(n)] = rows
    save("finite_sample", {"reps": reps, "seed": seed, "sigma": C.SIGMA, "results": res})
    return {n: {m: round(float(np.median([r[m] for r in rows])), 3)
                for m in ("naive_pct", "nosig_pct", "sig_pct")} | {"held": float(np.mean([r["sig_covered"] for r in rows]))}
            for n, rows in res.items()}


EXPERIMENTS = {"check": check, "noise": noise, "censoring": censoring, "finite": finite}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(EXPERIMENTS):
        t0 = time.time()
        summary = EXPERIMENTS[name]()
        print(f"{name} done in {time.time() - t0:.1f}s: {summary}")
