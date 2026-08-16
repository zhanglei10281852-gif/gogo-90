# Numerion

Numerion is a self-contained command line numerical toolkit. It reads a JSON
problem document and answers one question about it: solve a dense linear system,
locate the real roots of a polynomial, integrate a function over an interval,
integrate an initial value problem, summarise a sample, or fit a polynomial by
least squares.

It is written in Go against the standard library only, runs entirely offline, and
is deterministic: the same document produces byte-identical output on every run,
because no stage reads a clock, a locale or a terminal size, and every collection
is put into a canonical order before it is rendered.

## Scope and disclaimers

- This is an independent study and engineering-practice project. It is not
  affiliated with, endorsed by, or connected to any institution, publisher,
  library or vendor.
- **Numerion is a study tool. It provides no engineering, scientific or safety
  advice and must not be relied on for work where a wrong number matters.**
  Established libraries exist for every method implemented here and are the right
  choice for real work.
- All example documents under `examples/` are synthetic. Their values were chosen
  to exercise the code, not to describe any real measurement.

## Build and test

```
go build ./...
go vet ./...
go test ./...
```

The module targets Go 1.22 and has no third-party dependencies, so
`GOFLAGS=-mod=mod GOPROXY=off go build ./...` works on a machine with no network
access.

## Container

The repository carries a multi-stage `Dockerfile`. The builder stage vets, tests
and compiles a static binary with `CGO_ENABLED=0`, and the final stage is
`scratch` carrying only the binary and the example documents.

```
docker build -t numerion:local .
docker run --rm --network none numerion:local version
docker run --rm --network none numerion:local integrate -in /examples/quintic-integral.json -compare
```

## Commands

| command      | what it answers                                                  |
| ------------ | ---------------------------------------------------------------- |
| `validate`   | does this problem document load, and what does it hold?          |
| `solve`      | what solves this linear system, and how good is the answer?      |
| `roots`      | where are the real roots of this polynomial?                     |
| `integrate`  | what is this integral, and how does each rule compare?           |
| `trajectory` | what does this initial value problem do over its span?           |
| `describe`   | what does this sample look like?                                 |
| `fit`        | which polynomial fits this data best in the least squares sense? |
| `catalogue`  | which named integrands, systems, methods and rules exist?        |

### Exit codes

The exit code is part of the contract, so the tool is usable in a shell script:

- `0` the command ran and its answer is trustworthy.
- `1` the command could not run: bad flags, an unreadable or invalid document, a
  singular matrix, an unsupported method.
- `2` the command ran but did not reach the requested accuracy: an iterative
  solver that hit its iteration limit, an adaptive rule that hit its depth limit,
  or an integration that did not reach the end of its span. The best available
  answer is still reported.

### Flags

| flag          | meaning                                                                               |
| ------------- | ------------------------------------------------------------------------------------- |
| `-in`         | problem document, required                                                            |
| `-method`     | `lu`, `cg`, `jacobi`, `gauss-seidel` for `solve`; `rk4`, `cash-karp` for `trajectory` |
| `-rule`       | `trapezoid`, `simpson`, `gauss-legendre`, `adaptive-simpson`                          |
| `-compare`    | run every quadrature rule and compare them                                            |
| `-tolerance`  | convergence tolerance for an iterative or adaptive method                             |
| `-iterations` | iteration or step budget                                                              |
| `-panels`     | panels for the fixed quadrature rules                                                 |
| `-nodes`      | nodes for the Gauss-Legendre rule, 1 to 5                                             |
| `-step`       | initial step for an integrator                                                        |
| `-depth`      | depth limit for adaptive quadrature                                                   |
| `-guess`      | starting guess for a root search                                                      |
| `-digits`     | decimals in text output, 0 to 15                                                      |
| `-format`     | `text` (default) or `json`                                                            |
| `-out`        | write the output to a file instead of standard output                                 |

## Quick start

```
go run ./cmd/numerion catalogue

go run ./cmd/numerion solve -in examples/spd-system.json -method cg

go run ./cmd/numerion roots -in examples/cubic.json

go run ./cmd/numerion integrate -in examples/quintic-integral.json -compare

go run ./cmd/numerion trajectory -in examples/harmonic-ode.json

go run ./cmd/numerion describe -in examples/sample.json

go run ./cmd/numerion fit -in examples/quadratic-fit.json
```

## Problem documents

Every document carries an explicit `schema_version` and `kind`. Decoding is
strict: an unknown member is an error, a second top-level value is an error, and
an empty document is an error. A toolkit that silently ignored a renamed
tolerance would answer a question nobody asked.

| kind            | required members                                        |
| --------------- | ------------------------------------------------------- |
| `linear-system` | `matrix`, `rhs`                                         |
| `polynomial`    | `coefficients`, lowest degree first                     |
| `quadrature`    | `low`, `high`, and either `coefficients` or `integrand` |
| `ode`           | `initial`, `t0`, `t1`, and either `matrix` or `system`  |
| `sample`        | `values`                                                |
| `fit`           | `x`, `y`, `degree`                                      |

```json
{
  "schema_version": "numerion/v1",
  "kind": "quadrature",
  "label": "3x^5 - 2x^3 + x over [0, 2]",
  "coefficients": [0, 1, 0, -2, 0, 3],
  "low": 0,
  "high": 2
}
```

Numerion does not parse expressions. The functions it can integrate are a fixed
catalogue (`sin`, `cos`, `exp`, `gauss`, `runge`, `peak`) and the initial value
problems it can integrate are another (`decay`, `harmonic`, `logistic`, `stiff`).
Where a closed form is known it is carried alongside the function, which is what
makes a quadrature rule or an integrator checkable rather than merely plausible.

## Methods

**Dense linear systems.** LU with partial pivoting. The pivot search is
unconditional rather than a fallback for tiny pivots, since a pivot that is merely
small is exactly the case that quietly ruins a solution. The factorisation clones
its input, reports the determinant and the ratio of the largest to the smallest
pivot, and the residual is always computed and shown rather than assumed to be
zero.

**Iterative linear systems.** Conjugate gradients for symmetric positive definite
systems, plus Jacobi and Gauss-Seidel. Each reports the iterate it stopped at, how
many iterations it took, and whether it converged. A solver that runs out of
iterations returns both its last iterate and an error, so a caller that only
checks the error cannot mistake that iterate for a solution.

**Polynomials.** Horner evaluation, exact derivative, exact antiderivative and
exact definite integral. Real roots come from Newton iteration followed by
synthetic division, so each root is divided out before the next is sought.

**Quadrature.** Composite trapezoid and Simpson on a uniform grid,
Gauss-Legendre with tabulated nodes and weights for one to five nodes, and
adaptive Simpson with a Richardson error estimate and a halved error budget per
subdivision. Every rule reports its evaluation count, which is the number a caller
trades against accuracy.

**Initial value problems.** Classical RK4 at a fixed step as the reference, and
the Cash-Karp embedded fourth and fifth order pair with step control. A rejected
step leaves both the time and the state exactly where they were and only shrinks
the step, and the accepted, rejected and evaluation counts are all reported.

**Statistics.** Welford's recurrence for the variance rather than the sum of
squares, quantiles by linear interpolation between order statistics, and a least
squares polynomial fit through the normal equations with the coefficient of
determination measured against the mean.

## Numerical conventions

- Comparison is relative with an absolute floor. An absolute tolerance that works
  near one is meaningless near a million.
- Summation is compensated. A long run of terms of mixed magnitude loses digits
  that the rest of the pipeline would then report as signal.
- The Euclidean norm scales out the largest magnitude, so a vector of large
  entries reaches a finite answer instead of overflowing on the way.
- Rounding is half away from zero and never produces a negative zero, so text
  output is stable.
- Functions never modify their inputs. A factorisation clones the matrix it is
  handed, a solve leaves the right hand side alone, and a summary leaves the
  sample order alone.

## Repository layout

```
cmd/numerion           entry point
internal/catalogue     the closed set of named integrands and systems
internal/cli           command surface, flags and exit codes
internal/linsolve      conjugate gradients, Jacobi and Gauss-Seidel
internal/matrix        dense matrix, LU with partial pivoting, residuals
internal/ode           RK4 and the Cash-Karp adaptive pair
internal/poly          real polynomials, roots and interpolation
internal/problem       JSON problem documents and their validation
internal/quad          the quadrature rules
internal/report        deterministic text rendering
internal/scalar        floating point primitives
internal/stats         descriptive statistics and least squares
internal/strictjson    the only JSON entry point
examples               synthetic problem documents
```

## Licence

No licence is granted. This repository exists for study purposes.
