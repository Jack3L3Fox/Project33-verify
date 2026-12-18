# Project 33: public verification

This repository lets anyone check the parts of Project 33 that can be checked without seeing the model itself.
The model, its code and its working record are private. `COMMITMENT.md` commits to that full record with a single hash, so anything shown later can be matched to what existed on the date of this commit.

## What you can run

```
pip install numpy mpmath
python3 math/verify_arithmetic.py
```

22 checks, about 2 seconds. Every number is computed by the script; nothing is typed in. Expected last line: `22 of 22 checks pass`.

| | What is checked |
|---|---|
| D1 | j at the nine class-number-one CM points from the Eisenstein series; unit counts 4 (τ = i) and 6 (τ = ρ) |
| D2 | Lattice sums at τ = i and τ = ρ split as (units)·ζ(s)·L(s, χ) |
| D3 | Gross–Zagier factorisation of differences of singular moduli, against direct j values, for every coprime pair of 16 discriminants |
| D4 | The primes in those differences |
| D5 | Maximal quaternion orders at 2 (Hurwitz, 24 units) and 3 (12 units); mass (p − 1)/24 |
| D6 | Gross lattices at p = 2 and 3: Gram matrices, determinant 4p², representations, Eichler's embedding count |
| D7 | E8 as a module over the Hurwitz order: 240 roots, even, unimodular, closed under the order; unit orbits; fixed dimensions 120, 80, 60, 40 in the 248 |

All of it is standard arithmetic. The script reproduces it from first principles, and was also checked by an independent re-implementation.

## How results are held in the private work

- Every test is registered before its data, with SHA-256 hashes of the code.
- Scoring is blind, and a second, independent implementation re-scores each result.
- Nulls and failures are kept on record. Withdrawn claims stay in the record, marked as withdrawn.

## Skyrme instrument

`skyrme/` holds the Skyrme-model code and its controls (calibration at the physical pion mass, engine accuracy against the exact hedgehog). See `skyrme/README.md`. Results computed with it are not yet here.

## What is not here

The model, the results of the nucleus instrument, and the working record. The nucleus work is still in progress. Its results will be added here once they have been checked, with the same commitment scheme.
