# Skyrme-model instrument (work in progress)

Code used for the nucleon–nucleon work. Only the instrument and its controls are here; results will be added after their independent check.

| File | What it does |
|---|---|
| `exact_radial.py` | B=1 hedgehog profile and its integrals from the radial equation (with pion mass) |
| `calib.py` | Fits F_π, e to M_N = 938.9 MeV and M_Δ = 1232 MeV at m_π = 138 MeV; reproduces the Adkins–Nappi (1984) control |
| `sk.c` | 3D relaxation of the full Skyrme energy on a cubic grid: one-sided differences averaged over the 8 orientations (no sawtooth mode), exact discrete gradient, arrested Newton flow, 4th-order baryon number. Optional moment and core-centroid constraints |
| `controls.py` | Lattice energy of the exact hedgehog against the exact radial energy |

Energy: E = (F_π/4e) ∫ d³x [∂ᵢφ·∂ᵢφ + ½((∂ᵢφ·∂ᵢφ)(∂ⱼφ·∂ⱼφ) − (∂ᵢφ·∂ⱼφ)²) + 2m²(1 − φ₀)], |φ| = 1, lengths in 2/(eF_π), m = 2m_π/(eF_π) (Adkins–Nappi–Witten normalisation).

## Run

```
pip install numpy scipy
python3 calib.py
gcc -O3 -march=native -fopenmp sk.c -o sk -lm
python3 controls.py
```

Expected (calculated on 17 Dec 2026):

- `calib.py`: F_π 108.260 MeV, e 4.8427 from three starts; Adkins–Nappi control at (108, 4.84) gives N 937.3, Δ 1229.6 MeV. Skyrme units: 0.7528 fm, 5.589 MeV.
- `controls.py`: exact radial energy 154.885. Lattice: h 0.15 box 6 → −1.67%; h 0.12 box 6 → −1.04% (second order in h); h 0.15 box 7.5 → −1.72% (box converged). A box of half-width 3.6 is too small at the physical pion mass (the field is still 0.06 at the edge).

Status: instrument controls pass; the relaxed two-nucleon potentials computed with it are on a coarse grid and await an independent check.
