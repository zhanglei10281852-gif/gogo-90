# Numerion release report

## What this is

Numerion is an independent, self-contained Go command line numerical toolkit built
from scratch for this repository. It is a study project; it is not derived from,
affiliated with or endorsed by any institution, publisher, library or vendor.

**Numerion is a study tool. It provides no engineering, scientific or safety
advice.** Established libraries exist for every method implemented here and are
the right choice for real work. All example documents are synthetic.

## Scope

| item                                | value                                                                  |
| ----------------------------------- | ---------------------------------------------------------------------- |
| language                            | Go, standard library only                                              |
| module                              | `Numerion`, `go 1.22`                                                  |
| third-party dependencies            | none                                                                   |
| network access at build or run time | none                                                                   |
| packages                            | 12 internal packages plus one command                                  |
| production Go lines                 | 2892 (excluding `_test.go`, blank lines and comment-only lines)        |
| test Go lines                       | 2890                                                                   |
| Go files                            | 25                                                                     |
| container                           | multi-stage `Dockerfile`, `golang:1.22` builder, `scratch` final stage |

## Verification performed

All commands were run on `linux/amd64` (the host toolchain is `go1.26.1
windows/amd64`; the container builds with `golang:1.22` and `GOTOOLCHAIN=local`).

| check                  | command                                                                                              | result                                                          |
| ---------------------- | ---------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| build                  | `go build ./...`                                                                                     | pass                                                            |
| vet                    | `go vet ./...`                                                                                       | pass                                                            |
| tests                  | `go test ./...`                                                                                      | pass, every package                                             |
| formatting             | `gofmt -l internal cmd`                                                                              | empty                                                           |
| container build        | `docker build -t numerion:local .`                                                                   | pass, including `go vet` and `go test` inside the builder stage |
| offline container run  | `docker run --rm --network none numerion:local version`                                              | pass                                                            |
| offline end-to-end run | `docker run --rm --network none numerion:local integrate -in /examples/runge-integral.json -compare` | pass, identical output to the host run                          |

## Offline smoke run

Every subcommand was exercised against the example documents on the host:

| command                                                                          | outcome                                                                                                     | exit code |
| -------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | --------- |
| `catalogue`                                                                      | lists 6 integrands, 4 systems, 4 linear methods, 4 quadrature rules, 2 integrators                          | 0         |
| `validate -in examples/spd-system.json`                                          | schema and kind reported, `ok: true`                                                                        | 0         |
| `solve -in examples/spd-system.json`                                             | dense LU, determinant reported, solution all fives, residual norm zero to working precision                 | 0         |
| `solve -in examples/spd-system.json -method cg`                                  | converged in 2 iterations on a 4 dimensional system                                                         | 0         |
| `solve -in examples/general-system.json -method cg`                              | refused: the conjugate gradient method needs a symmetric matrix                                             | 1         |
| `solve -in examples/ill-conditioned-system.json`                                 | solved, with a determinant of -1e-7 and a pivot ratio of 1.0e7 flagging how little the answer can be trusted                                    | 0         |
| `roots -in examples/cubic.json`                                                  | 1, 2 and -3, each once, residuals at machine precision                                                      | 0         |
| `roots -in examples/repeated-root.json`                                          | the double root at 2 reported once per multiplicity, plus the simple root at -1                                                              | 0         |
| `integrate -in examples/quintic-integral.json -compare`                          | exact 26; Gauss-Legendre exact in 5 evaluations, Simpson to 6e-7, trapezoid to 7e-3                         | 0         |
| `integrate -in examples/runge-integral.json -compare`                            | adaptive Simpson matches the closed form; 5 node Gauss is off by 0.16, which is the point of the comparison | 0         |
| `integrate -in examples/peak-integral.json -tolerance 1e-14 -depth 2`            | depth limit reached, best value and error estimate still reported                                           | 2         |
| `trajectory -in examples/harmonic-ode.json`                                      | one full period in 49 accepted steps, 0 rejections, final state matches the closed form                     | 0         |
| `trajectory -in examples/stiff-ode.json`                                         | 173 accepted steps and 4 rejections, the controller shrinking the step to 2e-3 at the start                 | 0         |
| `trajectory -in examples/linear-ode.json -method rk4 -step 0.01`                 | a half turn of the rotation matrix                                                                          | 0         |
| `trajectory -in examples/linear-ode.json -method rk4 -step 0.0001 -iterations 5` | step budget exhausted, partial trajectory reported                                                          | 2         |
| `describe -in examples/sample.json`                                              | 21 observations, mean, quantiles and spread                                                                 | 0         |
| `fit -in examples/quadratic-fit.json`                                            | recovers 2x^2 - 3x + 1 exactly, R^2 = 1                                                                     | 0         |
| `fit -in examples/noisy-fit.json`                                                | recovers the quadratic coefficient exactly and the others to three decimals, R^2 = 0.99999, residuals summing to zero                                    | 0         |

## Test coverage by area

| package      | what the tests pin down                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scalar`     | relative comparison with an absolute floor, compensated summation landing exactly on the value a naive loop misses, the Euclidean norm surviving entries at 1e200, half-away-from-zero rounding with no negative zero, safe division, `Linspace` hitting both ends exactly                                                                                                                                                                                                                                                                                 |
| `matrix`     | ragged and non-finite input refused, `FromRows` and `Clone` copying rather than aliasing, multiplication and application shapes, symmetry and diagonal dominance predicates, a system that only succeeds because of pivoting, the right hand side left untouched, singular matrices reported rather than solved, the determinant carrying the permutation sign, the inverse multiplying back to the identity                                                                                                                                               |
| `linsolve`   | every method reaching the known solution, conjugate gradients finishing within the dimension, Gauss-Seidel beating Jacobi on iteration count, a zero right hand side needing no iterations, the iteration limit surfacing as a typed `ErrNotConverged` while the last iterate is still returned, monotone residual history                                                                                                                                                                                                                                 |
| `poly`       | coefficients copied and trailing zeros trimmed, a nil polynomial reporting degree -1, Horner evaluation, exact derivative and antiderivative round trip, exact definite integrals including a reversed interval, synthetic division, Newton converging on the square root of two and reporting failure on `x^2+1` rather than guessing, every root of a cubic found once, Lagrange interpolation reproducing a polynomial exactly and refusing repeated abscissae                                                                                          |
| `quad`       | panel count requirements per rule, Simpson exact for a quadratic, trapezoid converging at second order, Gauss-Legendre tabulated for one to five nodes and exact through degree 2n-1, adaptive Simpson meeting its tolerance and reporting a depth limit with an error estimate, adaptive refinement spending more evaluations on a peaked integrand than a smooth one, a degenerate interval integrating to zero, a non-finite integrand reported                                                                                                         |
| `ode`        | option validation, RK4 converging at fourth order and preserving the harmonic amplitude over a period, Cash-Karp matching the closed form and keeping the oscillator on its circle, the adaptive run spending fewer evaluations than a fixed step run at the same accuracy, evaluation counts matching six per attempt and four per step, samples starting at the initial state and ending at the final one in order, an exhausted step budget reported rather than hidden, determinism across runs, the initial state left untouched, divergence reported |
| `stats`      | the unbiased variance on a textbook sample, a single observation having no variance, the variance surviving a 1e9 offset, the sample order left untouched, quantiles interpolating between order statistics, a least squares fit recovering an exact polynomial and a noisy line with residuals summing to zero, a degree zero fit equalling the mean, the coefficient of determination measured against the mean rather than zero, correlation at both extremes                                                                                           |
| `problem`    | the kind list sorted and complete, a foreign schema and unknown kind refused, the required members of all six kinds checked individually, `Bounds`, `Span` and `FitDegree` on documents that omit them, strict loading refusing misspelled members and naming the file                                                                                                                                                                                                                                                                                     |
| `catalogue`  | both tables sorted and complete, every closed form agreeing with a fine quadrature or a fine RK4 integration, the two entries without a closed form saying so, the logistic equilibrium staying put                                                                                                                                                                                                                                                                                                                                                        |
| `report`     | column widths from the widest cell, no trailing padding, every section header of every report, the error column appearing only when an exact value is known, byte-identical renderings                                                                                                                                                                                                                                                                                                                                                                     |
| `strictjson` | empty documents, misspelled members, second top-level values and trailing content all refused; byte order marks stripped; encoding indented, stable and not HTML-escaped                                                                                                                                                                                                                                                                                                                                                                                   |
| `cli`        | the exit code contract across 0, 1 and 2; unknown commands, flags and surplus arguments; each command refusing the wrong document kind; dense and iterative solves; a singular system; the iteration limit, the adaptive depth limit and the step budget each producing 2; every quadrature rule and the comparison table; named and matrix initial value problems; JSON output for every command; `-out`; `-digits`; byte-identical repeated runs                                                                                                         |

## Known limitations

- The dense factorisation is LU only. There is no Cholesky path for symmetric
  positive definite matrices and no QR path for least squares, so `stats`
  solves the normal equations, which squares the conditioning of the fit.
- The pivot ratio reported by the factorisation is the ratio of the largest to the
  smallest pivot. It is a cheap indicator, not a condition number estimate.
- Root finding locates real roots only. A polynomial whose roots are all complex is
  reported as having none rather than being solved in the complex plane.
- Gauss-Legendre nodes and weights are tabulated for one to five nodes. Higher
  orders would need the nodes to be computed, which would make the rule's accuracy
  depend on the root finder.
- The adaptive integrator has no dense output. A trajectory is sampled at the steps
  the controller happened to take, plus the final state.
- There is no expression parser. Functions and systems come from a closed
  catalogue, which is a deliberate scope decision rather than an omission.
