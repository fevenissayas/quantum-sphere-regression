# Learning a degree-two spherical harmonic with variational quantum circuits

Technical report for the practical assessment of the training *Variational Quantum Circuits
for Quantum Neural Networks* (task document "Amir Shibru"; workshop "VQC Expressivity", Dec 19).

**Task.** Generate a spherical dataset from a degree-two harmonic, implement a Bloch-sphere
encoding VQC, train it to approximate the target, and compare it with angle encoding, each
with its own ansatz and readout. Explain both the successful learning and the limitations.

**Summary of findings**

| Question | Answer (with evidence) |
|---|---|
| Can one Bloch copy learn `xz`? | No. Its outputs are degree ≤ 1 harmonics (Prop. 1). With a Pauli readout the population MSE is exactly **2/5** for every parameter value (Prop. 2). Measured: 0.400 on the sphere, 0.426 on the test set. |
| Can two Bloch copies learn `xz`? | Yes, exactly, with one trainable angle: w = −π/2 gives f = xz (Prop. 3). Measured test MSE **1.2·10⁻⁹**. |
| Does training always find it? | No. The loss has a **spurious local minimum** at w = π/2 (Prop. 4), and 1/3 of random starts fall into it. Measured: 25/36 of evenly spaced starts succeed (theory 24/36), and 4/5 random restarts succeed in E1. |
| Angle encoding? | One θ wire cannot reach `xz` (floor 8.8·10⁻³, reached 1.0·10⁻²). Two θ wires can (measured 8.1·10⁻⁷), but θ wires do not help with φ-frequency 2 (e.g. `xy`). |
| Frequency-2 Fourier check of gates | Every gate e^{−ixH} has a finite Fourier series. Expectation frequencies are eigenvalue differences of H. Checked numerically for 5 encodings with 50 random circuits each: coefficients outside the predicted spectrum ≤ 4.2·10⁻¹⁶. |

---

## 1. Setup

Every model has the three parts of slide 12:

$$
f_{\mathbf w}(\mathbf r) \;=\; \langle 0|\,E(\mathbf r)^\dagger U(\mathbf w)^\dagger\, M\, U(\mathbf w) E(\mathbf r)\,|0\rangle
\;=\; \mathrm{Tr}\!\left[A_{\mathbf w}\,\rho(\mathbf r)\right],
\qquad A_{\mathbf w} = U(\mathbf w)^\dagger M U(\mathbf w).
$$

- **Encoding E** prepares ρ(r) and decides *which features of r enter*.
- **Ansatz U(w)** is trainable and decides *which combinations the gates can form*.
- **Readout M** is a fixed observable and decides *which features reach the output*.

The effective observable A_w is linear in ρ, so f is a linear functional of the encoded
state. This one fact drives every expressivity result below.

### 1.1 Dataset (slide 34)

Points are drawn uniformly over the **surface** of the sphere:

$$
z \sim \mathcal U[-1,1],\quad \varphi \sim \mathcal U[0,2\pi),\quad \theta = \arccos z,\quad
x = \sqrt{1-z^2}\cos\varphi,\ y=\sqrt{1-z^2}\sin\varphi .
$$

The area element is dΩ = sin θ dθ dφ = dz dφ, so uniform z is uniform area. Uniform θ
would crowd points at the poles. Sampling matters here because MSE on the sample estimates
the population MSE ∫(f−g)² dΩ/4π only under the area measure.

- **Target:** g(r) = xz. This is a pure degree-two harmonic, because ∇²(xz) = 0 (slide 40).
- **Split:** 128 training points and 1024 test points, data seed 2024. The same split is
  used for every model.

The test `test_target_is_pure_degree_two` checks numerically that xz has 100% of its norm
in degree ℓ = 2.

### 1.2 Architectures compared

| Name in code | Encoding | Wires | Trainable part | Readout |
|---|---|---|---|---|
| `angle_sep` (**A**, slide 35) | RY(θ) on wire 0, RY(φ) on wire 1 | 2 | RY(w) on wire 0 | Z⊗Z |
| `angle_sep_general` | same as A | 2 | 2 StronglyEntanglingLayers (12 params) | Z⊗Z |
| `angle_par_general` | RY(θ) on wires 0 and 1, RY(φ) on wire 2 | 3 | 2 SEL layers (18 params) | Z⊗Z⊗Z |
| `bloch_1` (**B**, slide 35) | RZ(φ)RY(θ) on one wire | 1 | RY(w) | Z |
| `bloch_2` (**C**, slide 35) | Bloch state on both wires | 2 | RY(w) on wire 0 | Z⊗Z |
| `bloch_2_z0` (readout control) | same as C | 2 | RY(w) on wire 0 | Z on wire 0 only |
| `bloch_2_general` | same as C | 2 | 2 SEL layers (12 params) | Z on wire 0 only |

All models are trained with the same settings:
- Loss: MSE.
- Optimizer: Adam, lr = 0.1, 150 steps.
- Gradients: **parameter-shift** rule.
- Restarts: 5 random starts with w ~ U[0, 2π), seeds 0–4.

---

## 2. Mathematics

### 2.1 Bloch-sphere encoding gives the Cartesian coordinates (slide 19)

$$
R_Z(\varphi)R_Y(\theta)|0\rangle = e^{-i\varphi/2}\Big(\cos\tfrac\theta2|0\rangle + e^{i\varphi}\sin\tfrac\theta2|1\rangle\Big)
\equiv \alpha|0\rangle+\beta|1\rangle .
$$

Drop the global phase. Then:

- ⟨X⟩ = 2 Re(ᾱβ) = 2 cos(θ/2) sin(θ/2) cos φ = sin θ cos φ = **x**
- ⟨Y⟩ = 2 Im(ᾱβ) = sin θ sin φ = **y**
- ⟨Z⟩ = |α|² − |β|² = cos θ = **z**

Equivalently, ρ(r) = ½(I + xX + yY + zZ). This is checked in `test_bloch_encoding_gives_cartesian_coordinates`.

### 2.2 Proposition 1 (degree bound): n copies give harmonics of degree ≤ n only

With n parallel copies and r₀ := 1, σ₀ := I:

$$
\rho(\mathbf r)^{\otimes n} = 2^{-n}\sum_{a_1,\dots,a_n\in\{0,1,2,3\}} r_{a_1}\cdots r_{a_n}\;\sigma_{a_1}\otimes\cdots\otimes\sigma_{a_n},
\qquad
f_{\mathbf w}(\mathbf r) = 2^{-n}\sum_{\mathbf a}\mathrm{Tr}[A_{\mathbf w}\sigma_{\mathbf a}]\; r_{a_1}\cdots r_{a_n}.
$$

So f is a polynomial of degree ≤ n in (x, y, z), **whatever U and M are**. Polynomials of
degree ≤ n restricted to S² span exactly the harmonics of degree ℓ = 0…n, of dimension
(n+1)² = 4, 9, 16 (slide 27).

**Corollary.** With one copy, f ∈ H₀ ⊕ H₁. The degree-two target xz is orthogonal to that
space, so every one-copy model has

$$
\mathrm{MSE}\;\ge\;\mathbb E[x^2z^2] = \tfrac12\,\mathbb E_z[(1-z^2)z^2] = \tfrac12\big(\tfrac13-\tfrac15\big) = \tfrac1{15}\approx 0.0667 .
$$

This is the "encoding floor" drawn in the figures. It is computed by least squares over the
feature span (`capacity_floor`) and checked in `test_capacity_floors`.

### 2.3 Proposition 2 (readout norm): a Pauli readout of one copy is stuck at MSE = 2/5

The floor 1/15 needs f ≡ 0. A unitary ansatz followed by a Pauli measurement cannot produce
that. A_w = U†ZU has eigenvalues ±1 and is traceless, so A_w = n·σ with |n| = 1. Therefore

$$
f = \mathbf n\cdot\mathbf r,\qquad \mathbb E[f^2]=n_in_j\,\mathbb E[r_ir_j]=\tfrac13,\qquad
\mathrm{MSE}=\mathbb E[f^2]+\mathbb E[g^2]-2\,\mathbb E[fg]=\tfrac13+\tfrac1{15}-0=\tfrac25 .
$$

The loss is **flat in w**, so no amount of training helps.

- Measured population MSE (quadrature): **0.4000** for `bloch_1` and `bloch_2_z0`.
- The test-set value is 0.426, because this particular 1024-point sample has mean x²z² = 0.070 instead of 1/15.

**The readout control behaves the same way.** In `bloch_2_z0` nothing couples the wires and
only wire 0 is read. Its reduced state is ρ(r), so the second copy is invisible and the
model is identical to B. A second qubit helps only if the readout uses it (slide 16).

### 2.4 Proposition 3 (exact construction): two copies reach xz with one angle

$$
R_Y(w)^\dagger Z R_Y(w) = Z\cos w - X\sin w
\;\Rightarrow\;
f_w = \langle (Z\cos w - X\sin w)\otimes Z\rangle_{\rho\otimes\rho} = z^2\cos w - xz\sin w .
$$

Taking **w = −π/2** gives f = xz exactly (slides 28–29). This is checked in
`test_two_copies_represent_xz_exactly`.

### 2.5 Proposition 4 (loss landscape of C): a spurious local minimum at w = π/2

Use the sphere moments E[z⁴] = 1/5, E[x²z²] = 1/15 and E[xz³] = 0 (the last is odd in x). The
population loss of C is

$$
L(w)=\mathbb E\big[(z^2\cos w - xz(1+\sin w))^2\big] = \frac{\cos^2 w}{5}+\frac{(1+\sin w)^2}{15},
\qquad
L'(w)=\tfrac{2}{15}\cos w\,(1-2\sin w).
$$

The critical points are:

| w | type | L(w) |
|---|---|---|
| −π/2 | global minimum (f = xz) | 0 |
| **+π/2** | **local minimum** (f = −xz) | **4/15 ≈ 0.267** |
| π/6 and 5π/6 | maxima | 0.30 |

So the trap of slides 32–33 is a genuine local minimum of the population loss, not only a
point of cancelled gradients.

- **What the symmetry does.** The mirrored training set of slide 33 (each direction paired
  with its reflection across x = 0) only makes the stationary point sit *exactly* at π/2,
  with gradient 0 to machine precision (`test_symmetric_training_set_gives_zero_gradient_at_pi_over_2`).
- **Without the symmetry.** On a plain uniform sample the minimum just moves slightly, to
  w = 1.508, and gradient descent still stays there.
- **Basin size.** The basin of the solution is (5π/6, 13π/6), of length 4π/3. A uniformly
  random start therefore succeeds with probability **2/3**.

### 2.6 Angle encoding: right frequencies in θ, wrong function space

A wire prepared with RY(a)|0⟩ has Bloch vector (sin a, 0, cos a). So the A-type models
produce functions in

$$
\mathrm{span}\{1,\sin\theta,\cos\theta\}^{\otimes k_\theta}\otimes\mathrm{span}\{1,\sin\varphi,\cos\varphi\}^{\otimes k_\varphi}.
$$

This has three consequences:

1. **xz = ½ sin 2θ cos φ needs θ-frequency 2.** One θ wire (k_θ = 1) cannot give it. The
   best linear readout still leaves MSE 8.8·10⁻³.
2. **Two θ wires fix this.** With k_θ = 2 the observable X⊗Z⊗Z gives sin θ cos θ cos φ = xz exactly.
3. **φ needs its own copies.** Targets with φ-frequency 2, such as xy = ½ sin²θ sin 2φ, need
   k_φ = 2. The Bloch encoding handles
   all degree-≤ n harmonics uniformly with n copies.

There is also a geometric problem. Features like cos φ or cos θ cos φ are **not continuous
functions on the sphere**, because φ is undefined at the poles. So angle-encoded models leak
energy into high harmonic degrees: E5 measures 8% at ℓ = 4 and more beyond. The Bloch
encoding is faithful (slide 21): it is a smooth map of the sphere, so its outputs are honest
spherical functions.

### 2.7 Fourier representation of gates, limited to frequency 2 (from the session notes)

*Define a gate. Does it have a Fourier representation? For any quantum gate. Limit yourself
to frequency 2.*

**Every gate generated by a Hermitian H has a finite Fourier representation.** Let
H = Σ_j λ_j |h_j⟩⟨h_j|. Then

$$
S(x)=e^{-ixH}=\sum_j e^{-ix\lambda_j}\,|h_j\rangle\langle h_j| .
$$

The matrix entries are trigonometric polynomials whose frequencies are the eigenvalues λ_j.
For example, RY(x) = cos(x/2) I − i sin(x/2) Y has frequencies ±½.

**The model output has frequencies equal to eigenvalue differences.** For any fixed gates
W₀, W₁ and any observable M,

$$
f(x)=\langle 0|W_0^\dagger S^\dagger W_1^\dagger M W_1 S W_0|0\rangle=\sum_{j,k}c_{jk}\,e^{ix(\lambda_j-\lambda_k)},
$$

so the frequencies of f lie in Ω = {λ_j − λ_k}. With several encoding blocks, these
difference sets add (Schuld, Sweke & Meyer 2021). The half-integer frequencies of the gate
itself cancel in pairs, leaving integer frequencies in f.

**Encodings with highest frequency 2 (and their neighbours):**

| Encoding gate | Generator eigenvalues | Predicted Ω | Max coefficient outside Ω (50 random W, M) |
|---|---|---|---|
| RY(x), one copy | ±½ | {0, 1} | 2.2·10⁻¹⁶ |
| RY(2x), one rescaled gate | ±1 | **{0, 2}**, no frequency 1 | 2.6·10⁻¹⁶ |
| RY(x) · W · RY(x), re-uploading | ±½, twice | {0, 1, 2} | 3.1·10⁻¹⁶ |
| RY(x) ⊗ RY(x), parallel | −1, 0, 0, 1 | {0, 1, 2} | 2.7·10⁻¹⁶ |
| RY(x)^⊗3, parallel | −3/2 … 3/2 | {0, 1, 2, 3} | 4.2·10⁻¹⁶ |

The last column uses Haar-random W and random Hermitian M. Every predicted frequency is
present with an O(1) coefficient (`fourier_check`, figure `e4_fourier.png`).

**Link to the sphere.** A degree-ℓ harmonic has azimuthal frequencies |m| ≤ ℓ; for example
x² − y² = sin²θ cos 2φ. So **frequency 2 in φ is necessary for degree two**. In the Bloch
encoding each copy contributes one RZ(φ), so two copies give exactly φ-frequencies ≤ 2.

**Frequency alone is not sufficient.** RY(2x) reaches frequency 2 but loses frequency 1. The
angle encoding with two θ wires has the right θ-frequencies but the wrong function space
(§2.6). What really bounds expressivity on S² is the degree bound of Prop. 1.

### 2.8 Parameter-shift rule

Every trainable gate is a rotation with generator eigenvalues ±½, so by §2.7 the output in
that one angle is f(w) = a + b cos w + c sin w. Differentiating gives exactly

$$
\partial_w f=\tfrac12\big[f(w+\tfrac\pi2)-f(w-\tfrac\pi2)\big],
$$

which is evaluable on hardware. All training uses this rule (`diff_method="parameter-shift"`).
It agrees with backpropagation to 10⁻¹⁰ (`test_parameter_shift_matches_backprop`).

---

## 3. Experimental results

All numbers come from `results/metrics.json`, produced by `python run_experiments.py`
(about 3 min on a laptop CPU).

### E1. Target xz: encodings × architectures

| Model | Encoding floor | Best test MSE | Median test MSE | Diagnosis |
|---|---|---|---|---|
| A. Separate angles | 8.8·10⁻³ | 4.1·10⁻² | 4.1·10⁻² | encoding limit + one-angle ansatz limit |
| Angle, 1 θ wire, general | 8.8·10⁻³ | 1.0·10⁻² | 1.0·10⁻² | at the encoding floor (encoding limit) |
| Angle, 2 θ wires, general | 0 | **8.1·10⁻⁷** | 1.2·10⁻⁵ | learns; slower (still decreasing at step 150) |
| B. One Bloch copy | 1/15 | 0.43 | 0.43 | degree bound + norm constraint (Props. 1–2) |
| **C. Two Bloch copies** | 0 | **1.2·10⁻⁹** | 3.2·10⁻⁸ | learns exactly; 1 of 5 starts trapped (Prop. 4) |
| C, first wire only | 0 | 0.43 | 0.43 | readout limit: second copy invisible |
| Bloch, 2 copies, general | 0 | **3.5·10⁻⁹** | 1.0·10⁻⁸ | learns from every start |

![E1 learning curves](results/e1_learning_curves.png)
![E1 final test MSE](results/e1_test_mse.png)
![E1 maps](results/e1_maps.png)

**Successful learning.**
- **Model C:** the starts were w₀ = 4.00, 3.22, 1.64, 0.54 and 5.93.
  - Three of them lie inside the solution basin (5π/6, 13π/6) and converge to
    3π/2 ≡ −π/2.
  - w₀ = 1.64 lies deep in the trap basin (π/6, 5π/6) and stops at the local minimum
    (1.508 on this sample), exactly as Prop. 4 predicts.
  - w₀ = 0.54 sits just 0.02 rad past the maximum at π/6, where the loss is almost flat.
    Adam's normalised steps carried it across to the solution. Edge cases like this are why
    the init sweep in E2 gives 25/36 rather than exactly 24/36.
- **General two-copy model:** it succeeded from all 5 starts. It needs the entangling layer to route the
  second copy into the single-wire readout. For example, CNOT(1→0)(H⊗I) maps Z₀ to X₀Z₁,
  whose expectation is xz.

**Single copy vs. multi-copy.** Going from one to two Bloch copies takes the test MSE from
0.43 to 10⁻⁹. This is the entire degree-1 → degree-2 jump of slide 27.

### E2. The trap at w = π/2 (slides 32–33)

![E2 trap](results/e2_trap.png)

Settings follow slide 32: plain gradient descent, lr = 1, exact expectations.

| Start | Training set | Final w | Final test MSE |
|---|---|---|---|
| w = 0 | mirrored | −1.5708 = −π/2 | 1.4·10⁻²¹ |
| w = π/2 | mirrored | +1.5708 (gradient exactly 0) | 0.283 |
| w = π/2 | plain uniform | +1.508 (shifted local minimum) | 0.283 |
| 36 evenly spaced starts | plain | — | **25/36 = 0.69** reach the solution (theory 2/3) |

The test MSE of 0.283 is the test-set estimate of 4/15 = 0.267.

**Fix.** Use several random starts, or initialise at w = 0. The trapped start is easy to
diagnose, because its training loss stays near 4/15 while a known solution exists (slide 36:
"compare a known solution with several random starts").

### E3. Exact vs. sampled expectations

![E3 shot noise](results/e3_shot_noise.png)

At the exact solution, the estimate of each point's expectation from S shots has variance
(1 − f²)/S. So the sampled test MSE ≈ E[1 − x²z²]/S = (14/15)/S:

| Shots S | Predicted (14/15)/S | Measured (C at w = −π/2, mean of 5 repeats) |
|---|---|---|
| 10 | 9.3·10⁻² | 9.5·10⁻² |
| 100 | 9.3·10⁻³ | 9.3·10⁻³ |
| 1000 | 9.3·10⁻⁴ | 9.1·10⁻⁴ |
| 10000 | 9.3·10⁻⁵ | 9.4·10⁻⁵ |

The spread shrinks as 1/S. With 10⁴ shots, sampling error (10⁻⁴) is five orders of magnitude
above the exact model error (10⁻⁹). On hardware, shots, not expressivity, would set the
achievable accuracy.

### E4 and E5. Fourier spectra and harmonic content

![E4 Fourier](results/e4_fourier.png)
![E5 harmonics](results/e5_harmonics.png)

- **E4** verifies the frequency table of §2.7.
- **E5** projects each trained model onto real spherical harmonics (Gauss–Legendre ×
  uniform-φ quadrature, exact for these polynomial degrees):
  - Bloch models put 100% of their norm in degree 2 (two copies) or degree 1 (one copy),
    as Prop. 1 says.
  - Angle models with one θ wire leak 8% into ℓ = 4 and 5% into ℓ ≥ 5, the non-smooth
    features of §2.6.

---

## 4. Diagnosing poor fits (slide 36)

| Possible cause | Test used here | Outcome |
|---|---|---|
| Encoding limit | Encoding floor via least squares; compare target degree with copy count | One Bloch copy (floor 1/15), angle with one θ wire (8.8·10⁻³) |
| Ansatz or readout limit | Known product readout (C at w = −π/2); readout control (wire 0 only) | C, first wire only: the second copy never reaches the output |
| Optimization failure | Known solution vs. many random starts | C trapped at w = π/2 from 1/3 of starts; general models succeed from every start |
| Measurement noise | Exact vs. sampled expectations | Error ≈ (14/15)/S, shrinking as 1/S |

**Strongest conclusion supported.** The encoding sets the highest harmonic degree a VQC can
produce (n Bloch copies, degree n). The ansatz and readout then decide which of those
functions are actually reachable, and with what norm. Training then decides whether a
reachable solution is found.

All three effects appear separately in these experiments:

- **Encoding.** One copy cannot represent xz, and training cannot remove the error.
- **Ansatz and readout.** Two copies can represent xz, yet the wire-0 readout control fails.
- **Training.** Model C can fit xz exactly, yet one third of starts converge to −xz.

## 5. Limitations of this study

- Noiseless simulation (`default.qubit`), apart from the shot-noise study.
- One data seed (2024), with 128 training points.
- The fixed budget of 150 Adam steps under-trains the 18-parameter angle model, whose curves
  are still falling.
- The classification extension of slide 34 was not run.

## 6. Reproducing

```bash
pip install -r requirements.txt
python -m pytest tests          # 9 checks of the claims above (~1 s)
python run_experiments.py       # all experiments, writes results/ (~3 min)
python run_experiments.py --quick   # smoke test (~1 min)
```

Code: `sphere_qnn/data.py` (sampling and targets), `sphere_qnn/models.py` (circuits),
`sphere_qnn/training.py` (parameter-shift + Adam/GD), `sphere_qnn/analysis.py` (harmonics,
capacity floors, Fourier check). Versions and settings are recorded in
`results/metrics.json → config`.

## References

- M. Schuld, R. Sweke, J. J. Meyer, *Effect of data encoding on the expressive power of
  variational quantum machine learning models*, Phys. Rev. A 103, 032430 (2021).
- M. Schuld et al., *Evaluating analytic gradients on quantum hardware*, Phys. Rev. A 99,
  032331 (2019).
- NIST Digital Library of Mathematical Functions, §14.30 (spherical harmonics).
- PennyLane documentation: QNodes, StronglyEntanglingLayers, parameter-shift.
