"""Run experiments E1-E5 and write figures and metrics to results/.

E1 encodings and architectures on xz, E2 the w = pi/2 trap, E3 shot noise,
E4 Fourier spectra of encoding gates, E5 harmonic content of trained models.
"""

import argparse
import json
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pennylane as qml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from sphere_qnn.analysis import (  # noqa: E402
    ENCODING_GATES,
    capacity_floor,
    fourier_check,
    harmonic_energy,
    predicted_spectrum,
    sphere_grid,
)
from sphere_qnn.data import TARGETS, make_dataset, to_cartesian  # noqa: E402
from sphere_qnn.models import MODELS  # noqa: E402
from sphere_qnn.training import predict, train  # noqa: E402

OUT = Path("results")

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#184f95", "#86b6ef", "#f0efec", "#ec8a7f", "#a8302c"])

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2,
        "font.size": 9,
    }
)

MSE_CLIP = 1e-10


def summarize(runs):
    tests = np.array([r.final_test for r in runs])
    best = runs[int(np.argmin(tests))]
    return {
        "best_test": float(tests.min()),
        "median_test": float(np.median(tests)),
        "worst_test": float(tests.max()),
        "best_train": float(best.final_train),
        "best_seed": best.seed,
        "best_params": best.params,
        "seconds_per_run": float(np.mean([r.seconds for r in runs])),
    }


def run_models(specs, data, restarts, steps, lr, log):
    out = {}
    for spec in specs:
        runs = [train(spec, data, steps=steps, lr=lr, seed=s) for s in range(restarts)]
        s = summarize(runs)
        s["capacity_floor"] = capacity_floor(spec, data.target)
        s["n_wires"], s["n_params"] = spec.n_wires, spec.n_params
        s["all_test"] = [r.final_test for r in runs]
        out[spec.name] = {"summary": s, "runs": [asdict(r) for r in runs]}
        log(
            f"  {spec.name:<20} floor={s['capacity_floor']:.2e}  best={s['best_test']:.2e}  "
            f"median={s['median_test']:.2e}  ({s['seconds_per_run']:.1f}s/run)"
        )
    return out


def fig_learning_curves(results, specs, path):
    cols = 4
    rows = int(np.ceil(len(specs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.5 * rows), sharex=True, sharey=True)
    flat = np.ravel(axes)
    for ax, spec in zip(flat, specs):
        res = results[spec.name]
        for run in res["runs"]:
            steps, vals = zip(*run["test_curve"])
            ax.plot(steps, np.clip(vals, MSE_CLIP, None), color=SERIES[0], lw=1.2, alpha=0.75)
        floor = res["summary"]["capacity_floor"]
        if floor > MSE_CLIP:
            ax.axhline(floor, color=INK2, ls="--", lw=1)
            ax.text(0.98, floor * 1.35, "encoding floor", color=INK2, fontsize=7, ha="right",
                    transform=ax.get_yaxis_transform())
        ax.set_yscale("log")
        ax.set_title(spec.label, fontsize=8.5)
    for ax in flat[len(specs):]:
        ax.axis("off")
    for ax in flat[len(specs) - cols:len(specs)]:
        ax.set_xlabel("Adam step")
        ax.xaxis.set_tick_params(labelbottom=True)
    for ax in flat[::cols]:
        ax.set_ylabel("Test MSE")
    fig.suptitle("E1  Test MSE during training, target xz (each line one random start)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_test_mse(results, specs, path):
    best = [max(results[s.name]["summary"]["best_test"], MSE_CLIP) for s in specs]
    med = [max(results[s.name]["summary"]["median_test"], MSE_CLIP) for s in specs]
    floor = [max(results[s.name]["summary"]["capacity_floor"], MSE_CLIP) for s in specs]
    y = np.arange(len(specs))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(specs) + 1.2))
    ax.barh(y, best, color=SERIES[0], height=0.55, label="Best of restarts")
    ax.scatter(med, y, color=SERIES[1], s=36, zorder=3, edgecolor=SURFACE, linewidth=1.5, label="Median of restarts")
    ax.scatter(floor, y, marker="|", s=260, color=INK, zorder=4, linewidth=2,
               label="Encoding floor (best linear readout)")
    ax.set_xscale("log")
    ax.set_xlim(MSE_CLIP / 3, 1)
    ax.set_yticks(y, [s.label for s in specs])
    ax.set_xlabel(f"Test MSE (log scale; values below {MSE_CLIP:.0e} drawn at {MSE_CLIP:.0e})")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_title("E1  Final test MSE, target xz", loc="left", pad=26)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_maps(target, panels, path):
    th = np.linspace(0, np.pi, 90)
    ph = np.linspace(0, 2 * np.pi, 180)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    items = [("Target  g = " + target, TARGETS[target](*to_cartesian(TH, PH)))]
    for label, spec, params in panels:
        items.append((label, predict(spec, params, TH.ravel(), PH.ravel()).reshape(TH.shape)))
    vmax = max(np.abs(v).max() for _, v in items)
    fig, axes = plt.subplots(1, len(items), figsize=(3.0 * len(items), 2.6), sharey=True)
    for ax, (label, v) in zip(axes, items):
        im = ax.imshow(v, extent=[0, 360, 180, 0], cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(label, fontsize=8.5)
        ax.set_xlabel("Azimuth phi (deg)")
        ax.grid(False)
        ax.set_xticks([0, 90, 180, 270, 360])
    axes[0].set_ylabel("Polar angle theta (deg)")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01).set_label("Function value")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_trap(trap, sweep, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    w = np.linspace(-np.pi, np.pi, 400)
    axes[0].plot(w, np.cos(w) ** 2 / 5 + (1 + np.sin(w)) ** 2 / 15, color=SERIES[0], label="Population loss L(w)")
    finals = np.array(sweep["final_test"])
    w0 = np.mod(np.array(sweep["init"]) + np.pi, 2 * np.pi) - np.pi
    ok = finals < 1e-3
    axes[0].scatter(w0[ok], finals[ok], color=SERIES[2], s=30, zorder=3, edgecolor=SURFACE, linewidth=1.5,
                    label="Start reached w = -pi/2")
    axes[0].scatter(w0[~ok], finals[~ok], color=SERIES[7], s=30, zorder=3, edgecolor=SURFACE, linewidth=1.5,
                    label="Start trapped near w = pi/2")
    axes[0].set_xlabel("Angle w (rad); dots: final test MSE vs starting w")
    axes[0].set_ylabel("MSE")
    axes[0].set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ["-pi", "-pi/2", "0", "pi/2", "pi"])
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))
    labels = {
        "symmetric_w0": "Start w = 0, mirrored training set",
        "symmetric_pi2": "Start w = pi/2, mirrored training set",
        "plain_pi2": "Start w = pi/2, plain uniform training set",
    }
    for i, (key, label) in enumerate(labels.items()):
        axes[1].plot(trap[key]["train_curve"], color=SERIES[i], label=label)
        axes[2].plot(trap[key]["w_curve"], color=SERIES[i], label=label)
    for ax in axes[1:]:
        ax.set_xlabel("Gradient-descent step (lr = 1)")
    axes[1].set_ylabel("Training MSE")
    axes[2].set_ylabel("Angle w (rad)")
    axes[2].axhline(-np.pi / 2, color=INK2, ls="--", lw=1)
    axes[2].text(len(trap["symmetric_w0"]["w_curve"]) - 1, -np.pi / 2 + 0.12, "solution w = -pi/2",
                 color=INK2, fontsize=7, ha="right")
    axes[1].legend(loc="center right")
    fig.suptitle("E2  Two-copy circuit C: loss landscape and the trap at w = pi/2 (slides 32-33)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_shots(shots, path):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for i, (name, rec) in enumerate(shots.items()):
        S = np.array(rec["shots"])
        vals = np.array(rec["test_mse"])
        ax.plot(S, vals.mean(axis=1), color=SERIES[i], marker="os"[i], ms=8 - 3 * i, ls="-:"[i], label=name)
        ax.fill_between(S, vals.min(axis=1), vals.max(axis=1), color=SERIES[i], alpha=0.18, lw=0)
        ax.axhline(max(rec["exact"], MSE_CLIP), color=SERIES[i], ls=":", lw=1)
    ax.plot(S, 0.5 / S, color=INK2, ls="--", lw=1, label="Reference slope 1/shots")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Shots per expectation")
    ax.set_ylabel("Test MSE")
    ax.set_title("E3  Sampling noise: mean and range over repeats\n(the two models overlap; flat dotted lines = exact MSE)",
                 loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_fourier(fourier, path):
    names = list(fourier)
    fig, axes = plt.subplots(1, len(names), figsize=(2.5 * len(names), 2.8), sharey=True)
    for ax, name in zip(axes, names):
        coef = np.maximum(np.array(fourier[name]["max_coef"][:6]), 1e-17)
        k = np.arange(len(coef))
        allowed = set(fourier[name]["predicted"])
        ax.bar(k, coef, color=[SERIES[0] if kk in allowed else SERIES[7] for kk in k], width=0.6)
        ax.set_yscale("log")
        ax.set_ylim(1e-17, 10)
        ax.set_xticks(k)
        ax.set_xlabel("Frequency k")
        ax.set_title(name, fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("max |c_k| over random W, M")
    fig.text(0.01, -0.04, "Blue: frequency predicted by eigenvalue differences.  Red: not predicted (numerically zero).",
             color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_harmonics(energies, path):
    names = list(energies)
    lmax = len(next(iter(energies.values()))) - 1
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1.3))
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    for l in range(lmax + 1):
        vals = np.array([energies[n][l] for n in names])
        ax.barh(y, vals, left=left, color=SERIES[l], height=0.6, edgecolor=SURFACE, linewidth=2, label=f"Degree {l}")
        left += vals
    ax.barh(y, 1 - left, left=left, color=GRID, height=0.6, edgecolor=SURFACE, linewidth=2,
            label=f"Degree >= {lmax + 1}")
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of squared norm in each harmonic degree")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=(lmax + 3) // 2, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer restarts and steps")
    ap.add_argument("--seed", type=int, default=2024, help="data seed")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    restarts, steps, lr = (2, 40, 0.1) if args.quick else (5, 150, 0.1)
    OUT.mkdir(exist_ok=True)
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    t0 = time.perf_counter()
    metrics = {"config": {"restarts": restarts, "steps": steps, "lr": lr, "optimizer": "adam",
                          "diff_method": "parameter-shift", "n_train": 128, "n_test": 1024,
                          "data_seed": args.seed, "pennylane": qml.__version__}}

    log("E1  encodings and architectures, target xz")
    data = make_dataset("xz", seed=args.seed)
    specs = list(MODELS.values())
    e1 = run_models(specs, data, restarts, steps, lr, log)
    metrics["E1_xz"] = {k: v["summary"] for k, v in e1.items()}
    fig_learning_curves(e1, specs, OUT / "e1_learning_curves.png")
    fig_test_mse(e1, specs, OUT / "e1_test_mse.png")

    def best(name):
        return np.array(e1[name]["summary"]["best_params"]).reshape(MODELS[name].param_shape)

    fig_maps("xz", [(MODELS[n].label.split(" (")[0], MODELS[n], best(n))
                    for n in ["angle_par_general", "bloch_1", "bloch_2", "bloch_2_general"]],
             OUT / "e1_maps.png")

    log("E2  trap of circuit C at w = pi/2, gradient descent lr=1")
    sym = make_dataset("xz", seed=args.seed, symmetric=True)
    trap = {}
    for key, ds, w0 in [("symmetric_w0", sym, 0.0), ("symmetric_pi2", sym, np.pi / 2), ("plain_pi2", data, np.pi / 2)]:
        r = train(MODELS["bloch_2"], ds, steps=60, lr=1.0, init=[w0], optimizer="gd", eval_every=10**9)
        w_curve = [p[0] for p in r.param_curve]
        trap[key] = {"train_curve": r.train_curve, "w_curve": w_curve, "final_w": w_curve[-1],
                     "final_train": r.final_train, "final_test": r.final_test}
        log(f"  {key:<14} final w={w_curve[-1]:+.4f}  train={r.final_train:.2e}  test={r.final_test:.2e}")
    inits = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    sweep_runs = [train(MODELS["bloch_2"], data, steps=60, lr=1.0, init=[w0], optimizer="gd", eval_every=10**9)
                  for w0 in inits]
    sweep = {"init": inits.tolist(), "final_test": [r.final_test for r in sweep_runs],
             "final_w": [r.params[0] for r in sweep_runs]}
    sweep["success_fraction"] = float(np.mean(np.array(sweep["final_test"]) < 1e-3))
    log(f"  init sweep: {sweep['success_fraction']:.2f} of 36 starts reach the solution (theory 2/3)")
    metrics["E2_trap"] = {k: {kk: v[kk] for kk in ["final_w", "final_train", "final_test"]} for k, v in trap.items()}
    metrics["E2_trap"]["init_sweep"] = sweep
    fig_trap(trap, sweep, OUT / "e2_trap.png")

    log("E3  exact vs sampled expectations")
    shot_list = [10, 100, 1000, 10000]
    repeats = 3 if args.quick else 5
    shots = {}
    for label, spec, params in [("C. two copies, w = -pi/2", MODELS["bloch_2"], np.array([-np.pi / 2])),
                                ("Bloch 2 copies, general (best run)", MODELS["bloch_2_general"],
                                 best("bloch_2_general"))]:
        exact = float(np.mean((predict(spec, params, data.theta_test, data.phi_test) - data.y_test) ** 2))
        vals = []
        for S in shot_list:
            row = []
            for rep in range(repeats):
                dev = qml.device("default.qubit", wires=spec.n_wires, shots=S, seed=1000 * rep + S)
                pred = np.asarray(qml.QNode(spec.body, dev)(data.theta_test, data.phi_test, params))
                row.append(float(np.mean((pred - data.y_test) ** 2)))
            vals.append(row)
            log(f"  {label:<36} shots={S:<6} test MSE mean={np.mean(row):.2e}")
        shots[label] = {"shots": shot_list, "test_mse": vals, "exact": exact}
    metrics["E3_shots"] = shots
    fig_shots(shots, OUT / "e3_shot_noise.png")

    log("E4  Fourier spectra of encoding gates")
    fourier = {}
    for name, (n, gens) in ENCODING_GATES.items():
        omega = [int(round(f)) for f in predicted_spectrum(gens)]
        coef = fourier_check(n, gens, trials=50, seed=args.seed)
        outside = np.delete(coef, omega)
        fourier[name] = {"predicted": omega, "max_coef": coef.tolist(), "max_outside": float(outside.max())}
        log(f"  {name:<30} predicted {omega}  max |c| outside = {outside.max():.1e}")
    metrics["E4_fourier"] = fourier
    fig_fourier(fourier, OUT / "e4_fourier.png")

    log("E5  harmonic content of trained models")
    th, ph, w = sphere_grid()
    energies = {"Target xz": harmonic_energy(TARGETS["xz"](*to_cartesian(th, ph)), th, ph, w)}
    for name in ["angle_sep", "angle_sep_general", "angle_par_general", "bloch_1", "bloch_2", "bloch_2_general"]:
        energies[MODELS[name].label.split(" (")[0]] = harmonic_energy(predict(MODELS[name], best(name), th, ph),
                                                                       th, ph, w)
    for k, v in energies.items():
        log(f"  {k:<34} " + "  ".join(f"l={l}:{e:.3f}" for l, e in enumerate(v)))
    metrics["E5_harmonics"] = {k: v.tolist() for k, v in energies.items()}
    fig_harmonics(energies, OUT / "e5_harmonics.png")

    metrics["total_seconds"] = time.perf_counter() - t0
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (OUT / "log.txt").write_text("\n".join(log_lines) + "\n")
    log(f"done in {metrics['total_seconds'] / 60:.1f} min -> {OUT}/")


if __name__ == "__main__":
    main()
