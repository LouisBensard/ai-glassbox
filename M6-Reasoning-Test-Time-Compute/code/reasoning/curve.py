"""minigpt/reasoning/curve.py — the shape of the coverage curve, and a sealed forecast
(M6 build Stage 5; chapter steps 10–11).

  declared_set        step 10's toy sets: n problems at the quantiles (i - 1/2)/n of Beta(alpha, beta)
  beta_failure        F(k) = B(alpha, beta + k) / B(alpha, beta), through log-Beta functions
  fit_power_law       Brown et al.'s curve fit: log(-log C(k)) = log(-a) - b log k, by least squares
  fit_beta_binomial   Schaeffer et al.'s distribution fit: (alpha, beta) maximising the beta-binomial
                      likelihood of the per-problem counts c of n
  predict_coverage    C(k) from either fit, at any k

Commands (Stage 5):
  python reasoning/curve.py toy                              # steps 10-11's tables, reproduced
  python reasoning/curve.py predict --name R110 --fit-n 32  # fit on the first 32 draws, SEAL C(256)
  python reasoning/passk.py ... --name R110 --n 256 --set-only   # only now draw the other 224
  python reasoning/curve.py report --name R110              # measured curve to 256 against the seal
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys

import numpy as np
from scipy import optimize, special, stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from reasoning.passk import KS, attempts_path, counts_of, coverage_curve, load_attempts  # noqa: E402


def declared_set(alpha: float, beta: float, n: int = 200) -> np.ndarray:
    """Step 10: n per-problem success rates placed at the Beta quantiles (i - 1/2)/n, so the
    toy curves are exactly reproducible (no random draw)."""
    return stats.beta.ppf((np.arange(1, n + 1) - 0.5) / n, alpha, beta)


def beta_failure(alpha: float, beta: float, k) -> np.ndarray:
    """Step 10's exact ratio F(k) = B(alpha, beta + k) / B(alpha, beta)."""
    k = np.asarray(k, dtype=float)
    return np.exp(special.betaln(alpha, beta + k) - special.betaln(alpha, beta))


def set_coverage(ps, k) -> np.ndarray:
    """C(k) = 1 - mean (1 - p)^k for known per-problem rates (the declared sets)."""
    ps = np.asarray(ps, dtype=float)
    return np.array([1 - np.mean((1 - ps) ** kk) for kk in np.atleast_1d(k)])


def fit_power_law(ks, C) -> tuple[float, float]:
    """Step 11's curve fit, log C(k) = a k^-b: a straight line in (log k, log(-log C)).
    Points with C = 0 or 1 carry no information on these axes and are dropped."""
    ks, C = np.asarray(ks, float), np.asarray(C, float)
    keep = (C > 0) & (C < 1)
    slope, icpt = np.polyfit(np.log(ks[keep]), np.log(-np.log(C[keep])), 1)
    return -math.exp(icpt), -slope                              # (a, b)


def fit_beta_binomial(counts, n: int) -> tuple[float, float]:
    """Step 11's distribution fit: maximum likelihood over (alpha, beta) of
    prod_x C(n, c_x) B(c_x + alpha, n - c_x + beta) / B(alpha, beta), on log parameters."""
    c = np.asarray(counts, dtype=float)
    def nll(th):
        al, be = np.exp(th)
        return -np.sum(special.betaln(c + al, n - c + be) - special.betaln(al, be))
    res = optimize.minimize(nll, [math.log(0.5), math.log(1.5)], method="Nelder-Mead",
                            options=dict(xatol=1e-9, fatol=1e-12, maxiter=20000))
    al, be = np.exp(res.x)
    return float(al), float(be)


def predict_coverage(k, *, power_law: tuple[float, float] | None = None,
                     beta_binomial: tuple[float, float] | None = None) -> np.ndarray:
    """C(k) from a fitted law: exp(a k^-b), or 1 - B(alpha, beta + k) / B(alpha, beta)."""
    k = np.asarray(k, dtype=float)
    if power_law is not None:
        a, b = power_law
        return np.exp(a * k ** (-b))
    al, be = beta_binomial
    return 1 - beta_failure(al, be, k)


def k_for_target(target: float, **fit) -> float:
    """Infrastructure: the k at which a fitted law reaches a coverage target."""
    if "power_law" in fit:
        a, b = fit["power_law"]
        return (a / math.log(target)) ** (1 / b)
    return optimize.brentq(lambda k: predict_coverage(k, **fit) - target, 1, 1e12)


# ------------------------------------------------------------------- commands
def toy() -> None:
    print("== step 10: the declared sets, exact")
    for name, al, be in (("R110", 0.5, 1.5), ("R15", 0.3, 2.7)):
        ps = declared_set(al, be)
        pref = math.gamma(al + be) / math.gamma(be)
        print(f"  {name}: Beta({al}, {be}), mean {ps.mean():.3f}, p < 0.01 for {np.mean(ps < 0.01):.1%}, hardest "
              f"{ps.min():.2g}; prefactor Gamma(a+b)/Gamma(b) = {pref:.3f}")
        print(f"     {'k':>6s} {'C(k)':>7s} {'F(k)':>7s} {'Beta F':>7s} {'power law':>10s} {'average first':>14s}")
        for k in (1, 4, 16, 64, 256, 1024):
            C = set_coverage(ps, k)[0]
            print(f"     {k:6d} {C:7.3f} {1 - C:7.3f} {beta_failure(al, be, k):7.3f} {pref * k ** -al:10.3f} "
                  f"{1 - (1 - ps.mean()) ** k:14.3f}")
        F16, F256 = 1 - set_coverage(ps, [16, 256])
        print(f"     log-log slope of F between k = 16 and 256: {(math.log(F256) - math.log(F16)) / math.log(16):.3f}")

    print("\n== step 11: simulated draws from R110's declared set (numpy default_rng(6), 200 x 256)")
    ps = declared_set(0.5, 1.5)
    draws = np.random.default_rng(6).random((200, 256)) < ps[:, None]
    c = draws.sum(1)
    C = coverage_curve(c, 256, KS)
    pl = fit_power_law(KS, C)
    bb = fit_beta_binomial(c, 256)
    print(f"  measured C(k): " + " ".join(f"{k}:{x:.3f}" for k, x in zip(KS, C)))
    print(f"  curve fit a = {pl[0]:.3f}, b = {pl[1]:.3f};  distribution fit alpha = {bb[0]:.3f}, beta = {bb[1]:.3f}")
    print(f"  zeros: {int((c == 0).sum())} problems scored 0 of 256; {int((ps < 1 / 256).sum())} have p < 1/256")
    for k in (4096,):
        print(f"  C({k}): curve {predict_coverage(k, power_law=pl):.3f}  distribution "
              f"{predict_coverage(k, beta_binomial=bb)[()]:.3f}  exact {set_coverage(ps, k)[0]:.3f}")
    for t in (0.90, 0.99):
        kx = optimize.brentq(lambda k: set_coverage(ps, k)[0] - t, 1, 1e9)
        print(f"  k for C = {t}: curve {k_for_target(t, power_law=pl):,.0f}  distribution "
              f"{k_for_target(t, beta_binomial=bb):,.0f}  exact {kx:,.0f}")


def _hash_counts(counts) -> str:
    return hashlib.sha256(",".join(map(str, counts.tolist())).encode()).hexdigest()


def predict(name: str, out_dir: str, fit_n: int, ks_pred=(64, 128, 256), force: bool = False) -> None:
    data = load_attempts(attempts_path(out_dir, name))
    n_have = data["meta"]["n"]
    path = os.path.join(out_dir, f"prediction_{name}.json")
    if n_have > fit_n:
        raise SystemExit(f"{n_have} draws per problem already exist: a forecast of C(k > {fit_n}) made now could see "
                         f"the answer. Seal it with exactly {fit_n} draws, before extending them.")
    if os.path.exists(path) and not force:
        raise SystemExit(f"{path} exists; a sealed prediction is not overwritten (--force to discard it)")
    c = counts_of(data, fit_n)
    ks = [k for k in KS if k <= fit_n]
    C = coverage_curve(c, fit_n, ks)
    pl, bb = fit_power_law(ks, C), fit_beta_binomial(c, fit_n)
    pred = dict(name=name, fit_n=fit_n, counts_sha256=_hash_counts(c), created_utc=datetime.datetime.now(
        datetime.timezone.utc).isoformat(timespec="seconds"), power_law=pl, beta_binomial=bb,
        zeros=int((c == 0).sum()), measured=dict(zip(map(str, ks), C.tolist())),
        predicted={str(k): dict(power_law=float(predict_coverage(k, power_law=pl)),
                                beta_binomial=float(predict_coverage(k, beta_binomial=bb))) for k in ks_pred})
    with open(path, "w") as f:
        json.dump(pred, f, indent=1)
    print(f"{name}: fitted on {len(c)} problems x {fit_n} draws; {pred['zeros']} problems scored 0 of {fit_n}")
    print(f"  measured C(k), k <= {fit_n}: " + " ".join(f"{k}:{x:.3f}" for k, x in zip(ks, C)))
    print(f"  curve fit a = {pl[0]:.3f}, b = {pl[1]:.3f};  distribution fit alpha = {bb[0]:.3f}, beta = {bb[1]:.3f}")
    for k in ks_pred:
        print(f"  PREDICTED C({k}): distribution fit {pred['predicted'][str(k)]['beta_binomial']:.3f}  "
              f"curve fit {pred['predicted'][str(k)]['power_law']:.3f}")
    print(f"  sealed -> {path} at {pred['created_utc']} (sha256 of the counts {pred['counts_sha256'][:12]}…)")


def report(name: str, out_dir: str, tol: float = 0.05) -> bool:
    data = load_attempts(attempts_path(out_dir, name))
    with open(os.path.join(out_dir, f"prediction_{name}.json")) as f:
        pred = json.load(f)
    n, fit_n = data["meta"]["n"], pred["fit_n"]
    same = _hash_counts(counts_of(data, fit_n)) == pred["counts_sha256"]
    c = counts_of(data)
    ks = [k for k in KS if k <= n]
    C = coverage_curve(c, n, ks)
    print(f"{name}: {len(c)} problems x {n} draws; problems with 0 of {n}: {int((c == 0).sum())} "
          f"(0 of {fit_n} when the seal was made: {pred['zeros']})")
    print(f"  sealing: the first {fit_n} draws are the ones the prediction was fitted on: {same}")
    print(f"     {'k':>5s} {'measured':>9s} {'distribution fit':>17s} {'curve fit':>10s}")
    for k, x in zip(ks, C):
        p = pred["predicted"].get(str(k))
        tail = f"{p['beta_binomial']:17.3f} {p['power_law']:10.3f}   <- sealed" if p else \
            f"{float(predict_coverage(k, beta_binomial=pred['beta_binomial'])):17.3f} " \
            f"{float(predict_coverage(k, power_law=pred['power_law'])):10.3f}"
        print(f"     {k:5d} {x:9.3f} {tail}")
    k_top = max(int(k) for k in pred["predicted"] if int(k) <= n)
    err_bb = pred["predicted"][str(k_top)]["beta_binomial"] - C[ks.index(k_top)]
    err_pl = pred["predicted"][str(k_top)]["power_law"] - C[ks.index(k_top)]
    print(f"  signed error at k = {k_top} (predicted - measured): distribution fit {100 * err_bb:+.1f} points, "
          f"curve fit {100 * err_pl:+.1f} points")
    ok = same and abs(err_bb) <= tol
    print(f"gate (|distribution-fit error at k = {k_top}| <= {100 * tol:.0f} points, sealed): "
          f"{'PASS' if ok else 'FINDING' if same else 'FAIL (seal broken)'}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("toy")
    for c in ("predict", "report"):
        s = sub.add_parser(c)
        s.add_argument("--name", default="R110")
        s.add_argument("--out-dir", default="reasoning_out")
        if c == "predict":
            s.add_argument("--fit-n", type=int, default=32)
            s.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "toy":
        toy()
    elif a.cmd == "predict":
        predict(a.name, a.out_dir, a.fit_n, force=a.force)
    else:
        report(a.name, a.out_dir)


if __name__ == "__main__":
    main()
