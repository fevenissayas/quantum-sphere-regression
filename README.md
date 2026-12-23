# g1-quantum: VQCs on the sphere

Practical assessment for the training *Variational Quantum Circuits for Quantum Neural
Networks*. A variational quantum circuit is trained to approximate the degree-two spherical
harmonic g(r) = xz on the unit sphere, comparing Bloch-sphere encoding with angle encoding,
each with its own ansatz and measurement readout.

The project:

1. builds a spherical dataset (points uniform on S², target xz);
2. implements Bloch-sphere encoding VQCs (one and two parallel copies);
3. trains them with parameter-shift gradients;
4. compares them with angle-encoding VQCs;
5. analyses successful learning and its limitations (encoding, ansatz/readout, optimisation).

```bash
pip install -r requirements.txt
python -m pytest tests              # analytic checks (~1 s)
python run_experiments.py           # all experiments -> results/ (~3 min CPU)
python run_experiments.py --quick   # smoke test
```

| Path | Contents |
|---|---|
| `sphere_qnn/data.py` | Uniform sampling on S², the xz target, train/test split |
| `sphere_qnn/models.py` | Angle- and Bloch-encoding circuits, minimal and general-ansatz variants |
| `sphere_qnn/training.py` | MSE training with parameter-shift gradients (Adam or GD) |
| `sphere_qnn/analysis.py` | Harmonic content and encoding capacity floors |
| `run_experiments.py` | E1 encoding comparison, E2 optimisation trap, E3 harmonic content |
| `tests/` | Analytic checks of the encodings and circuits |
| `results/` | Figures and `metrics.json` from the last run |
