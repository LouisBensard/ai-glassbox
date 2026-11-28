"""The stage gates for the trained models (Stages 4-7), as PASS/FAIL lines with the measured values.
The analytic stages (1-3) are gated by pytest. Infrastructure, taught nowhere.

    python -m minidiffusion.gates                 # every gate whose checkpoint exists
    python -m minidiffusion.gates --digits mnist  # Stage 7 on MNIST instead of the offline digits
"""
import argparse
import os

from . import evaluate as E

RESULTS = []


def gate(name, ok, detail):
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def stage4(ckpt="ckpt/toy_eps.pt"):
    r = E.check_toy_model(ckpt)
    ratio = r["l_model"] / r["l_exact"]
    gate("Stage 4 loss", ratio <= 1.01, f"trained / exact optimum = {ratio:.4f} (need <= 1.01)")
    gate("Stage 4 training example", r["gap"] <= 0.05, f"max |eps_theta - eps*| at x2 = {r['gap']:.3f} (need <= 0.05)")
    d = abs(r["near"]["trained"] - r["near"]["exact"])
    gate("Stage 4 samples", d <= 0.03, f"landing fraction trained {r['near']['trained']:.3f} vs exact "
                                        f"{r['near']['exact']:.3f} (need within 0.03)")


def stage5(eps="ckpt/moons_eps.pt", flow="ckpt/moons_flow.pt"):
    rows, floor = E.nfe_sweep(eps, flow, nfes=(1, 10, 100))
    anc, ddim, eul = rows[10]
    gate("Stage 5 NFE 10", ddim < anc and eul < anc,
         f"SW ancestral {anc:.3f}, DDIM {ddim:.3f}, Euler {eul:.3f} (need DDIM and Euler below ancestral)")
    worst = max(rows[100])
    gate("Stage 5 NFE 100", worst < 0.05, f"worst SW {worst:.3f} (need < 0.05; data-vs-data {floor:.3f})")
    gate("Stage 5 NFE 1", min(rows[1]) > 0.5, f"best SW {min(rows[1]):.3f} (one pass cannot make the pile; need > 0.5)")


def stage6(ckpt="ckpt/moons_cond.pt"):
    rows = E.guidance_2d(ckpt)
    gate("Stage 6 s=0 ignores slip", 0.45 <= rows[0.0][0] <= 0.55, f"on requested moon {rows[0.0][0]:.3f} (need 0.45-0.55)")
    gate("Stage 6 s=1 follows slip", rows[1.0][0] >= 0.99, f"on requested moon {rows[1.0][0]:.3f} (need >= 0.99)")
    sw = {s: v[1] for s, v in rows.items()}
    gate("Stage 6 s>1 distorts", min(sw, key=sw.get) == 1.0 and sw[3.0] > 3 * sw[1.0],
         f"SW to requested moon by scale {', '.join(f'{s:g}: {v:.3f}' for s, v in sw.items())} "
         f"(need minimum at s=1 and s=3 above 3x it)")


def stage7(source):
    ckpt = f"ckpt/{'mnist' if source == 'mnist' else 'digits_sklearn'}_cond.pt"
    if not os.path.exists(ckpt):
        print(f"[SKIP] Stage 7: {ckpt} not found")
        return
    rows = E.digits_eval(ckpt, source)
    gate("Stage 7 s=0 near chance", rows[0.0] <= 0.25, f"agreement {rows[0.0]:.3f} (need <= 0.25; chance is 0.10)")
    gate("Stage 7 s=1 follows slip", rows[1.0] >= 0.80, f"agreement {rows[1.0]:.3f} (need >= 0.80)")
    gate("Stage 7 guidance helps", rows[3.0] >= rows[1.0], f"s=3 {rows[3.0]:.3f} vs s=1 {rows[1.0]:.3f} (need s=3 >= s=1)")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--digits", choices=["sklearn", "mnist"], default="sklearn")
    a = p.parse_args(argv)
    for f, ck in ((stage4, "ckpt/toy_eps.pt"), (stage5, "ckpt/moons_flow.pt"), (stage6, "ckpt/moons_cond.pt")):
        if os.path.exists(ck):
            f()
        else:
            print(f"[SKIP] {f.__name__}: {ck} not found")
    stage7(a.digits)
    print(f"{sum(RESULTS)}/{len(RESULTS)} gates passed")
    raise SystemExit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
