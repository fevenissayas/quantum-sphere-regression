# g1-quantum: VQCs on the sphere

Practical assessment for the training *Variational Quantum Circuits for Quantum Neural
Networks*: learn degree-two spherical harmonics with Bloch-sphere and angle encodings in
PennyLane, and explain where each design succeeds or fails.

The full write-up, with derivations, results and figures, is in **[REPORT.md](REPORT.md)**.

```bash
pip install -r requirements.txt
python -m pytest tests              # analytic checks (~1 s)
python run_experiments.py           # all experiments -> results/ (~3 min CPU)
python run_experiments.py --quick   # smoke test
```

| Path | Contents |
|---|---|
| `sphere_qnn/data.py` | Uniform sampling on S², the xz target, train/test split |
| `sphere_qnn/models.py` | Circuits A/B/C of the workshop and general-ansatz variants |
| `sphere_qnn/training.py` | MSE training with parameter-shift gradients (Adam or GD) |
| `sphere_qnn/analysis.py` | Harmonic content, encoding capacity floors, Fourier check of gates |
| `run_experiments.py` | Experiments E1–E5, figures and `results/metrics.json` |
| `tests/` | Checks of each proposition used in the report |
