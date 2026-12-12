# Version Upgrade Guide

## v6.1.0 to v6.2.0

### `CTE` and `WangTransform` of `Normal` and `LogNormal` use closed forms

v6.1.0 evaluated `CTE` and `WangTransform` of a `Normal` or `LogNormal` risk by checked quadrature,
with a relative tolerance of about 1.5e-8. v6.2.0 uses the closed forms. With `z = Φ⁻¹(α)`:

- `CTE(α)(Normal(μ, σ)) = μ + σφ(z)/(1 - α)`
- `CTE(α)(LogNormal(μ, σ)) = exp(μ + σ²/2)Φ(σ - z)/(1 - α)`
- `WangTransform(α)(Normal(μ, σ)) = μ + σz`
- `WangTransform(α)(LogNormal(μ, σ)) = exp(μ + σz + σ²/2)`

`CTE(0)` is still the distribution's `mean`. Values move by the quadrature's error:

| | v6.1.0 | v6.2.0 |
|---|---|---|
| `CTE(0.99)(Normal(100, 20))` | 153.3042840837014 | 153.30428440691543 |
| `CTE(0.99)(LogNormal(4, 0.8))` | 477.15925900125865 | 477.1592602957757 |
| `CTE(0.995)(LogNormal(0, 1))` | 18.971035524704707 | 18.971035562844907 |
| `WangTransform(0.99)(Normal(100, 20))` | 146.52695748081322 | 146.52695748081692 |
| `WangTransform(0.99)(LogNormal(4, 0.8))` | 483.5130471041163 | 483.5130471040981 |
| `WangTransform(0.95)(Normal(5, 0))` | 5.000000006480034 | 5.0 |

The v6.2.0 values agree with the closed forms evaluated in 256-bit `BigFloat` to a relative
1e-14; the v6.1.0 `CTE` values were off by about 2e-9.

Derivatives now pass through every parameter. In v6.1.0, ForwardDiff through `μ` or `σ` of
`WangTransform` returned `NaN` for a `Normal` risk and threw for a `LogNormal` one, and through
`α` of `CTE` it threw for both.

## v6.0.3 to v6.0.4

### Distributions is held at 0.25.127 or earlier

Distributions 0.25.128 changed `quantile` for distributions without a closed-form quantile, such
as continuous mixtures. Where the cdf is flat at the requested level, it now returns a point
inside the flat stretch, not the smallest `x` with `cdf(x) ≥ α` that its documentation promises
and that ActuaryUtilities relies on. With v6.0.3 and Distributions 0.25.128 to 0.25.136:

```julia
gap = MixtureModel([Uniform(0, 1), Uniform(2, 3)])
VaR(0.5)(gap)                                                                # 1.5, not 1.0
wasserstein(DiscreteNonParametric([-10.0, 3.0], [0.5, 0.5]), gap; p = Inf)   # 11.5, not 11.0
transportmap(Uniform(0, 2), gap)(1.0)                                        # 1.5, not 1.0
```

v6.0.4 allows Distributions 0.25.120 to 0.25.127, which give 1.0, 11.0 and 1.0 (to within
`quantile`'s tolerance, 1.5e-11). Only levels where a distribution's cdf is flat were affected;
`CTE` and `wasserstein` with finite `p` integrate the quantile and were unchanged.

Upgrading ActuaryUtilities moves an environment that has a newer Distributions back to
0.25.127. If another package in the environment needs Distributions 0.25.128 or later, Pkg keeps
ActuaryUtilities at v6.0.3 instead. The bound will be lifted once Distributions returns the
documented quantile again.

## v6.0.2 to v6.0.3

Two behaviors change. Results not described here are unchanged.

### `wasserstein` throws when its quadrature does not converge

For finite `p`, `wasserstein` integrates the gap between two quantile functions. When that
integral missed its tolerance, v6.0.2 looked at five tail intervals and returned `Inf` if they
suggested divergence. A slowly converging heavy tail gives the same observations, so a finite
distance could be reported as infinite:

```julia
wasserstein(Pareto(1.001, 1.0), [0.0])   # v6.0.2: Inf   v6.0.3: throws   (the distance is 1001)
wasserstein(Cauchy(), Normal())          # v6.0.2: Inf   v6.0.3: throws   (the distance is infinite)
```

The integral now meets its tolerance or `wasserstein` throws an `ErrorException` that says the
integration did not converge. A pair whose distance is infinite ends in that error too.
**Migration:** code that tested a finite-`p` result with `isinf` must catch the error instead.
Pairs whose integral converges return the same values, and `p = Inf` is unchanged.

### Cashflow collections are classified by their payments, not their element type

In v6.0.0 to v6.0.2 the element type of a vector chose the calculation. A `Vector{<:Cashflow}`
was fixed cashflows, and the same payments in a vector with element type `AbstractContract`
were repriced as contracts. The default measures now look at the payments: a nonempty
collection that holds only `Cashflow` payments is fixed cashflows, whatever its element type.

```julia
curve = Yield.Constant(Continuous(0.04))
c = Cashflow(0.0, 1.0)
duration(curve, [c])                      # 0.0
duration(curve, AbstractContract[c])      # v6.0.2: NaN   v6.0.3: 0.0

payments = AbstractContract[Cashflow(5.0, 1.0), Cashflow(105.0, 2.0)]
sensitivities(curve, payments).dv01                   # v6.0.2: (discount = 0.01987, index = 0.0)
                                                      # v6.0.3: 0.01987
sensitivities(curve, payments; index = curve).dv01    # both: (discount = 0.01987, index = 0.0)
```

- **Migration:** widening the element type to `AbstractContract` no longer requests contract
  repricing. Pass `Effective()` or `Spread()` to a scalar or key-rate measure, and `index` to
  `sensitivities` for a bundle with separate discount and index exposures.
- Under a curve, scalar and key-rate results for payments that are not all zero agree with
  v6.0.2 up to rounding. All-zero payments and the shape of bundled results are what changed.
  Under a scalar rate or a `Rate`, a widened vector of payments threw `MethodError` and now
  returns the fixed-cashflow result.
- A collection that holds any other contract, such as a bond, is repriced as before.
- Scalar and key-rate measures accept contracts in a tuple, a finite generator or an `Any`
  vector, with or without `Effective()` or `Spread()`. These threw `MethodError`.

## v5.12.0 to v6.0.0

v6 measures parallel risk without tenor grids. Each single-rate input uses its own
shock coordinate; fixed cashflows on two curves use the combined rate's.
See [Shock coordinates](@ref) for the full rule.
v6 requires FinanceModels 7 and FinanceCore 3.

### Call shapes

Arguments come in one order: the valuation callback (if any), the order marker of
`sensitivities`, a measure marker such as `DV01()` or `KeyRates(tenors)`, the rate or curves,
then the cashflows and times or the contract. A contract's index curve is the keyword `index`,
which defaults to the discount curve.

| Measure | Fixed cashflows | Valuation callback | Contract or portfolio |
|:--|:--|:--|:--|
| duration | `duration([Macaulay(),] curve, cfs, times)` | `duration(valuation, curve)` | `duration([Spread(),] discount, contract; index)` |
| DV01 | `duration(DV01(), curve, cfs, times)` | `duration(valuation, DV01(), curve)` | `duration(DV01(), [Spread(),] discount, contract; index)` |
| convexity | `convexity(curve, cfs, times)` | `convexity(valuation, curve)` | `convexity([Spread(),] discount, contract; index)` |
| dollar convexity | `convexity(DollarConvexity(), curve, cfs, times)` | `convexity(valuation, DollarConvexity(), curve)` | `convexity(DollarConvexity(), [Spread(),] discount, contract; index)` |
| key rates | `duration(KeyRates(t), curve, cfs, times)` | `duration(valuation, KeyRates(t), curve)` | `duration(KeyRates(t), discount, contract; index)` |
| two curves | `duration(DV01(), base + credit, cfs, times)` | `duration(valuation, IR01(), base, credit)`, `duration(valuation, DV01(), base, credit)` | `duration(DV01(), discount, contract; index)` |
| all at once | `sensitivities([SecondOrder(),] [KeyRates(t),] curve, cfs, times)` | `sensitivities(valuation, [SecondOrder(),] [KeyRates(t),] curve)` | `sensitivities([SecondOrder(),] [KeyRates(t),] discount, contract; index)` |
| spreads | `spread(curve1, curve2, cfs, times)` | | `zspread(discount, contract, price; index)` |

- Markers come in the order `DV01()` or `DollarConvexity()`, then `Effective()` or `Spread()`,
  then `KeyRates(t)`. Contract forms default to `Effective()`.
- Callbacks also take two curves, `(valuation, base, credit)`, named curves,
  `(valuation, curves::NamedTuple)`, and market inputs, `sensitivities(valuation, inputs::NamedTuple)`.
  A [`Scenarios`](@ref) takes the place of a Hull–White curve: `Scenarios(hw; horizon, ...)`.
- `sensitivities` returns `(; value, duration, dv01)`, and with `SecondOrder()` also `convexity`
  and `dollar_convexity`.
  `value` is a number. The other fields are numbers without `KeyRates`, vectors (and a convexity
  matrix) with it, and keyed by role for several curves: `s.dv01.base`, `s.dv01.discount`,
  `s.convexity.discount.index`.

### Changes

- **Curve convexity uses continuous-zero shocks.** This changes scalar convexity
  for every yield model, including constant curves, ZeroRateCurve, Nelson–Siegel,
  and custom models. Cashflow and callback results are ≈ the sum of the full
  key-rate convexity matrix. For `[5, 5, 105]` at `[1, 2, 3]` under
  `Yield.Constant(Periodic(0.04, 1))`, convexity changes from **11.26 to 8.40**.
  Scalars and explicit `Rate` inputs retain their compounding conventions.
  See [Convexity Conventions](@ref) for formulas and examples.
- **Dollar risk preserves position sign and zero-value exposure.** DV01, IR01,
  and CS01 reverse sign when the position is reversed. Ordinary liability payments
  entered as negative cashflows contribute negative dollar risk; a mixed position's
  net present value alone does not determine the risk's sign.
  For `[-1, 1]` at `[0, 1]` under a 0% curve, they return
  `0.0001` instead of `NaN`. Contract sensitivity bundles also retain dollar
  exposure at zero value. Normalized duration and convexity remain undefined there.
  **Migration:** aggregate `asset_dv01 + liability_dv01`, not
  `asset_dv01 - liability_dv01`. Remove sign corrections added to compensate for
  the former use of absolute value.
- **Fixed-cashflow IR01 and CS01 are the combined rate's DV01.** For fixed cashflows,
  `duration(IR01(), base, credit, cfs, times)` and the matching CS01 are replaced by
  `duration(DV01(), base + credit, cfs, times)` (see the removed forms below). Scalar-only
  inputs give v5's values. Mixed inputs change: a yield-model component gives a
  continuous-zero shock (v5 shocked a scalar spread as an annual rate, so CS01 was about
  IR01 / (1 + spread)), and a sum of `Rate`s takes the left one's compounding. Use the
  callback forms when the curves play different roles. See [Two curves: IR01 and CS01](@ref).
- **Tenor grids appear only where results have a tenor dimension.** Parallel
  measures no longer accept a `tenors` argument; the grid never changed their
  values, and its position let swapped arguments return wrong numbers silently.
  The old calls now throw `MethodError`:

  | v5 call | v6 replacement |
  |:--|:--|
  | `duration(curve, tenors, cfs, times)`, `duration(curve, tenors, cashflows)` | `duration(curve, cfs, times)`, `duration(curve, cashflows)` |
  | `duration(DV01(), curve, tenors, cfs, times)` | `duration(DV01(), curve, cfs, times)` |
  | `duration(IR01(), base, credit, tenors, cfs, times)` (and `CS01`) | `duration(DV01(), base + credit, cfs, times)` |
  | `convexity(curve, tenors, cfs, times)` | `convexity(curve, cfs, times)` |
  | `convexity(base, credit, tenors, cfs, times)` | `convexity(base + credit, cfs, times)` |
  | `duration(valuation, curve, tenors)` | `duration(valuation, curve)` or `duration(curve) do c ... end` |
  | `duration(DV01(), valuation, curve, tenors)` | `duration(valuation, DV01(), curve)` or `duration(DV01(), curve) do c ... end` |
  | `duration(IR01(), valuation, base, credit, tenors)` (and `CS01`) | `duration(valuation, IR01(), base, credit)` or `duration(IR01(), base, credit) do b, c ... end` |
  | `convexity(valuation, curve, tenors)` | `convexity(valuation, curve)` or `convexity(curve) do c ... end` |
  | `convexity(valuation, base, credit, tenors)` | `convexity(valuation, base, credit)` or `convexity(base, credit) do b, c ... end` |
  | `duration(Effective(), target, curve, tenors)`, `duration(Spread(), ...)`, and the `dv01` and `convexity(Effective(), ...)` forms | `duration(Effective(), curve, target)`, `duration(Spread(), curve, target)`, and likewise for `duration(DV01(), Effective(), curve, target)` and `convexity` |
  | `duration(target, curve, tenors)` | `duration(curve, target)` |
  | two-curve contract forms `(target, forward, credit, tenors)` | `(credit, target; index = forward)` |

  `KeyRates(tenors)` forms keep their grids, and `sensitivities` takes one when it should
  decompose by tenor. The parallel measures are ≈ the sums of the key-rate results, so
  `duration(Effective(), curve, target) ≈ sum(duration(Effective(), KeyRates(tenors), curve, target))`.
- **Key-rate grids are always a `KeyRates(tenors)` marker**, after the callback and order
  markers and before the curves. The contract bundles and named-curve callbacks took a raw
  tenor vector, positionally or as a keyword; those calls now throw `MethodError`:

  | v5 call | v6 replacement |
  |:--|:--|
  | `sensitivities(target, curve, tenors)` | `sensitivities(KeyRates(tenors), curve, target)` |
  | `sensitivities(target, forward, credit, tenors)` | `sensitivities(KeyRates(tenors), credit, target; index = forward)` |
  | `sensitivities(target, tenors; discount, index)` | `sensitivities(KeyRates(tenors), discount, target; index)` |
  | `sensitivities(valuation, curves::NamedTuple; tenors)` | `sensitivities(valuation, KeyRates(tenors), curves)` |
  | `sensitivities(curves::NamedTuple; tenors) do c ... end` | `sensitivities(KeyRates(tenors), curves) do c ... end` |

  The results take v6's shape, described below. The market-input form
  `sensitivities(valuation, inputs)` has no grid.
- **The valuation callback comes first in every callback form**, then any marker, then
  the rate, curves, or inputs, as in `sensitivities(valuation, inputs)`. Do-block calls
  such as `duration(curve) do c ... end` and `sensitivities(KeyRates(tenors), curve) do c
  ... end` are unchanged, and now also work for scalar and `Rate` inputs; v5 accepted a
  do-block only for yield models. The callback-second orders throw `MethodError`:

  | v5 call | v6 replacement |
  |:--|:--|
  | `duration(rate, valuation)` | `duration(valuation, rate)` or `duration(rate) do r ... end` |
  | `duration(DV01(), rate, valuation)` | `duration(valuation, DV01(), rate)` |
  | `convexity(rate, valuation)` | `convexity(valuation, rate)` |
  | `duration(KeyRates(tenors), valuation, curve)` | `duration(valuation, KeyRates(tenors), curve)` |
  | `duration(DV01(), KeyRates(tenors), valuation, curve)` | `duration(valuation, DV01(), KeyRates(tenors), curve)` |
  | `duration(IR01(), KeyRates(tenors), valuation, base, credit)` (and `CS01`) | `duration(valuation, IR01(), KeyRates(tenors), base, credit)` |
  | `convexity(KeyRates(tenors), valuation, curve)` (and `base, credit`) | `convexity(valuation, KeyRates(tenors), curve)` |
  | `sensitivities(KeyRates(tenors), valuation, curve)` (and `base, credit`) | `sensitivities(valuation, KeyRates(tenors), curve)` |

  Contract forms put the curve before the contract; see below.
- **The finite-difference `KeyRateDuration` API is removed.** `KeyRate`,
  `KeyRateZero`, `KeyRatePar`, and `krd_points` are gone.
  Replace `duration(KeyRateZero(t), curve, cfs, times, grid)` with the entry at `t` of
  `duration(KeyRates(grid), curve, cfs, times)`. It applies the same triangular
  continuous-zero bump, differentiated exactly rather than by a ±10 bp central
  difference, so values move slightly. Wrap a scalar or `Rate` in `Yield.Constant`.
  Pass the grid explicitly; the former default grid of annual knots from year 1 is no
  longer implied.
  `KeyRatePar` has a different migration: use the market-input callback to rebuild
  a curve from par quotes. `KeyRates` is not a par-rate replacement. See
  [Par-yield sensitivities: AD and bump-and-reprice](@ref) for both AD and a
  configurable basis-point bump, including the old normalization convention.
- **Embedded cashflow times take precedence.** Key-rate forms now accept a `Cashflow`
  vector together with a `times` vector; each `Cashflow` keeps its own time. Scalar,
  key-rate, and bundled sensitivities use embedded payment times.
  Numeric amounts use the corresponding explicit times. Explicit time vectors must
  cover the collection; trailing entries are ignored. Omitted times default to
  `eachindex(cfs)` in every key-rate and `Scenarios` cashflow form, so numeric amounts are
  paid at periods `1:n` as in the scalar measures.
  **Migration:** to change payment dates, construct updated `Cashflow` objects or
  pass numeric amounts with the desired times.
- **`present_values` pays a `Cashflow` at its own time and returns numbers.** v5 discounted a
  `Cashflow` over its paired time (or its index) and returned `Cashflow`s, so
  `present_values(curve, [Cashflow(100.0, 2.0)], [10.0])` under a 3% continuous curve gave a
  `Cashflow` worth 74.08 instead of 94.18, and `Cashflow`s at different times threw.
- **Hull–White simulation is requested with `Scenarios`.** A bare `HullWhite` model is
  now a curve everywhere: a bump moves `hw.curve`, cashflows are discounted on it, and caps and
  swaptions keep their Hull–White closed forms on the bumped curve. In v5 it was a curve to
  `duration`, `convexity`, and the cashflow forms without times, but a scenario
  generator to `sensitivities` callbacks and to cashflow forms with times, so two
  believable key-rate vectors could come back for the same position. The simulation
  keywords move into [`Scenarios`](@ref):

  | v5 call | v6 replacement |
  |:--|:--|
  | `sensitivities(KeyRates(tenors), hw, cfs, times; n_scenarios, timestep, horizon, rng)` (and `DV01()`) | `sensitivities(SecondOrder(), KeyRates(tenors), Scenarios(hw; horizon, n_scenarios, timestep, rng), cfs, times)` |
  | `sensitivities(KeyRates(tenors), hw; kws...) do paths ... end` (and `DV01()`) | `sensitivities(SecondOrder(), KeyRates(tenors), Scenarios(hw; horizon, kws...)) do paths ... end` |

  `sensitivities(KeyRates(tenors), hw, cfs, times)` without `Scenarios` now discounts on
  `hw`, as `duration(KeyRates(tenors), hw, cfs, times)` does.
- **A `Scenarios` fixes its horizon, time grid and seed when it is constructed.** `horizon` is
  required: v5 defaulted to 30 years for callbacks and to one year past the last payment for
  cashflows, so two positions were simulated on different grids and their risks did not add.
  It must be a whole number of `timestep`s, up to rounding: `horizon = 0.9, timestep = 0.5`
  used to reach 1.0 silently and now throws `ArgumentError`. A payment after the horizon
  throws. The constructor draws one seed from `rng`, and every valuation with the same
  `Scenarios` reuses it, where v5 drew a new seed from `rng` on each call. Results are
  therefore reproducible and add across calls: values and dollar derivatives add, and
  normalized measures add when weighted by value. For the v5 default horizon of cashflows, pass
  `horizon` = the last payment time + 1.
- Unmarked contract and portfolio DV01 and convexity, which v5 did not define, now
  default to `Effective()`, as unmarked duration already did. So do
  `duration(DV01(), KeyRates(tenors), curve, target)` and
  `convexity(KeyRates(tenors), curve, target)`. Use `Spread()` for spread risk.
- **Scalar and `Rate` DV01 use the analytic formula.** v5 used automatic
  differentiation, so values can move in the last bits (at most 4 ulp in `Float64`).
  DV01 now keeps the rate's precision: a `Float32` rate with `Float32` amounts returns a
  `Float32` DV01, where v5 returned `Float64`. Macaulay and modified duration are
  unchanged, and so is convexity for scalars and `Rate`s.
- Callback APIs accept callable structs. Cashflow APIs accept arrays,
  tuples, and finite generators. Arrays are flattened in column-major order;
  generators are collected once before valuation.
- Results own independent arrays for each role and convexity block. Mutating one no
  longer changes another.
- **Zero cashflow streams take the type of a nonempty result.** Empty and all-zero
  streams still return exact zeros without valuing any payment, but their numeric
  type now includes the rate or curve: it is the type the same measure returns for a
  nonempty stream. The rate or curve is queried once, at time zero, for this. An
  untyped empty collection (`Any[]`, `Cashflow[]`, `()`) takes its type from the rate
  or curve instead of falling back to `Float64`. For example, a zero stream under a
  `BigFloat` curve now returns `BigFloat`, not `Float64`. An abstractly typed
  nonempty stream (`Cashflow[...]`, `Any[...]`) takes its time type from the times its
  payments use, as valuation does.
- **`moic` no longer throws for one-sign and empty streams.** A sum over no terms
  contributes zero, so a total loss (contributions only) returns `0.0`. Without
  contributions the ratio divides by zero: `Inf` for positive distributions, and `NaN`
  (undefined) for an empty or all-zero stream. v5 threw an `ArgumentError` for these.
- **`wasserstein` no longer wraps around on integer samples.** The gap between two
  quantiles was taken in the samples' own integer type: `wasserstein(UInt8[0], UInt8[1])`
  returned 255 and `wasserstein(Int8[-100], Int8[100])` returned 56. Gaps between signed or
  unsigned integer samples are now computed exactly and rounded once to the result's float
  type, so these return 1 and 200 whatever integer types hold the samples. `Float32`
  samples' gaps are no longer rounded to `Float32` first, which can change results in the
  last bits.
- **`spread` and `zspread` test convergence on the Newton step in rate units, not on
  the price residual in currency.** `tol` (default `1e-12`) now bounds the last Newton
  step. `spread` also checks that the result reprices the cashflows. Results no longer
  depend on the notional: at a notional of `1e-10`, a true 2% z-spread previously came
  back as about 1.96%. A zero `market_price` now works. Pass `tol` as a rate if you set
  it explicitly.
- **`zspread` returns its spread as a `Continuous` rate**, as `spread` returns a `Periodic`
  one. A number added to a curve is read as an annual rate, so `discount + result.zspread`
  mispriced: for a 5-year 5% semiannual bond at a 1% spread over a 4% continuous curve, by
  2.2e-4 per unit of face. The typed spread reprices. `zspread_dv01` stays a number, and `s0`
  may be a number (continuous) or a `Rate`.

  | v5 call | v6 replacement |
  |:--|:--|
  | `zspread(...).zspread` (a number) | `FinanceCore.rate(zspread(...).zspread)`; `discount + zspread(...).zspread` takes the typed rate directly |
- **Contract measures value in FinanceModels valuation contexts.** They differentiate
  `present_value(Models(discount; index), contract)`. The bumped discount curve discounts
  cashflows and values closed forms. Every key the contract reads returns the bumped
  index curve. Contracts that v5 missed now work: an `InterestRateSwap`, whose floating
  leg is a transformed contract, threw a `MethodError`. A `Composite` or a portfolio of
  self-timed contracts that share a reporting currency is worth ≈ the sum of its parts,
  so closed-form contracts inside one now have risk too.
  **Migration:** a custom contract is valued by FinanceModels: give it a cashflow
  projection, or a closed form `present_value(ctx, c::MyContract)` reading
  `discount(ctx, t)`, `ctx[key]` and `valuation_model(ctx)`. A closed form defined only for a
  yield model, `present_value(m::AbstractYieldModel, c::MyContract)`, is not reached through
  the context. v5 valued an unknown contract as if it needed no index curve, so a custom
  floating contract never saw it; a contract with neither a projection nor a closed form now
  throws a `MethodError`.
- **`sensitivities` has one result shape, and its order is a marker.** It returns
  `(; value, duration, dv01)`, or with [`SecondOrder()`](@ref) `(; value, duration, dv01, convexity, dollar_convexity)`.
  [`FirstOrder()`](@ref) is the default. `value` is always a number. Without `KeyRates` the
  derivative fields are numbers for one parallel shift; with `KeyRates(tenors)` they are
  per-tenor vectors and a convexity matrix; with several curves they are keyed by role:
  `s.dv01.base`, `s.convexity.base.credit`. Key-rate cashflow and callback forms used to
  return convexities by default: pass `SecondOrder()` for them. The `DV01()` forms of
  `sensitivities` are removed, since every result has `dv01`. Without `KeyRates`, each curve
  takes one parallel shift, so `FirstOrder()` costs one derivative per curve.

  | v5 field | v6 field |
  |:--|:--|
  | `durations`, `dv01s`, `convexities` | `duration`, `dv01`, `convexity` (`SecondOrder()`) |
  | `base_durations`, `credit_durations`, `base_dv01s`, `credit_dv01s` | `duration.base`, `duration.credit`, `dv01.base`, `dv01.credit` |
  | `convexities.base`, `.credit`, `.cross` | `convexity.base.base`, `.credit.credit`, `.base.credit` |
  | named curves and market inputs: `key_rate.role`, `key_rate_dv01.role` | `duration.role`, `dv01.role` |
  | named curves and market inputs: parallel `duration.role`, `dv01.role` | the same call without `KeyRates`, or `sum(s.duration.role)` |
  | contracts: `spread_*`, `forward_*` | `duration.discount`, `dv01.discount`; `duration.index`, `dv01.index` |
  | contracts: `effective_duration`, `effective_dv01` | `duration.discount + duration.index` (and `dv01`), or `duration(Effective(), ...)` |
  | contracts: `*_key_rate` | the same fields with `KeyRates(tenors)` |
- **Two-curve `convexity(valuation, [KeyRates(t),] base, credit)` returns the blocks keyed by
  role**, the `convexity` field of `sensitivities(valuation, SecondOrder(), ...)`: `.base`,
  `.credit` and `.cross` become `.base.base`, `.credit.credit` and `.base.credit`. `.credit.base`
  equals `.base.credit` for parallel shifts and is its transpose with `KeyRates`.
- **Dollar convexity is new.** `DollarConvexity()` selects the signed second derivative
  `∂²V/∂sᵢ∂sⱼ` in the usual shock coordinates, with no factor of one-half and no basis-point scaling:
  `convexity(DollarConvexity(), curve, cfs, times)`, `convexity(valuation, DollarConvexity(), curve)`
  and `convexity(DollarConvexity(), [Effective() | Spread(),] [KeyRates(t),] discount, contract; index)`,
  with the layouts of `convexity`. Second-order `sensitivities` return it as `dollar_convexity`. It
  is defined at zero value and adds across positions, as DV01 does; a shift of `b` basis points
  changes value by about `-dv01 * b + 0.5 * dollar_convexity * (b / 10_000)^2`.
- **`dv01` is removed**; `duration(DV01(), ...)` is the one standalone DV01, and every
  `sensitivities` result keeps its `dv01` field. The valuation callback still comes first, so
  do-blocks work: `duration(DV01(), curve) do c ... end`. With two curves or a `NamedTuple` of
  curves, the callback form returns one DV01 per role, the `dv01` field of `sensitivities`.

  | Removed call | v6 replacement |
  |:--|:--|
  | `dv01(curve, cfs, times)` | `duration(DV01(), curve, cfs, times)` |
  | `dv01(kr, curve, cfs, times)` | `duration(DV01(), kr, curve, cfs, times)` |
  | `dv01(f, curve)` | `duration(f, DV01(), curve)` |
  | `dv01(f, kr, curve)` | `duration(f, DV01(), kr, curve)` |
  | `dv01(f, base, credit)` | `duration(f, DV01(), base, credit)` |
  | `dv01(f, named_curves)` | `duration(f, DV01(), named_curves)` |
  | `dv01(Effective(), contract, curve)` | `duration(DV01(), Effective(), discount, contract; index)` |
  | `dv01(Spread(), contract, curve)` | `duration(DV01(), Spread(), discount, contract; index)` |
- **Contract measures take the curve first and the index curve as a keyword**, as FinanceCore
  and FinanceModels do: `duration(Effective(), discount, contract; index = discount)`, and the same
  for `Spread()`, `duration(DV01(), ...)`, `convexity`, `sensitivities` and `zspread(discount, contract, price; index = discount)`.
  The contract-first calls and the positional `(forward, credit)` curves throw `MethodError`.
  Contract `sensitivities` report the index exposure separately under the role names of
  `Models(discount; index)`: `s.dv01.discount` (spread risk) and `s.dv01.index` (coupon reset). The
  layered form `sensitivities(KeyRates(tenors), target; discount = (; rf, credit), index)` becomes
  `sensitivities(KeyRates(tenors), (; rf, credit), target; index)`. `convexity(Spread(), ...)` is
  new. Effective convexity includes the cross terms between the curves. A nonempty vector
  containing only `Cashflow` payments uses fixed-cashflow risk by default, including with
  element type `AbstractContract`. Pass
  `index = discount` for a contract bundle with separate discount and index exposures.
- **Amounts and times pair by position in every cashflow form**, including `present_values`,
  `breakeven` and `spread`: the k-th amount is paid at the k-th time, counted from each
  vector's first entry. Offset time vectors used to pair by index:
  `present_values(Yield.Constant(Continuous(0.03)), [100, 100], OffsetArray([1, 2, 3], 0:2))`
  valued the payments at times 2 and 3 (185.57) and now values them at 1 and 2 (191.22).
  Offset key-rate grids read out of bounds; `KeyRates` now keeps its own 1-based copy of its
  tenors. Key-rate and `Scenarios` cashflow forms accept tuples and generators, as the scalar
  forms already did. `spread` now ignores unused trailing times like the other forms, and
  `breakeven` throws `DimensionMismatch` for too few times instead of `BoundsError`.
- **`price` is removed.** It was `abs(present_value(...))`; write that instead, or use
  `present_value` when the position's sign matters.
- **The unused `Duration` supertype of the measure markers is removed.**
- **Fixed-cashflow forms that repeated one result per curve are removed.** For cashflows
  discounted at `base + credit`, every role has the same derivatives, so these forms
  returned one number or matrix several times. They now throw `MethodError`:

  | Removed call | Replacement |
  |:--|:--|
  | `duration(IR01(), base, credit, cfs, times)` (and `CS01`) | `duration(DV01(), base + credit, cfs, times)` |
  | `duration(IR01(), KeyRates(tenors), base, credit, cfs, times)` (and `CS01`) | `duration(DV01(), KeyRates(tenors), base + credit, cfs, times)` |
  | `convexity(base, credit, cfs, times)` | `convexity(base + credit, cfs, times)`, which each block equaled |
  | `convexity(KeyRates(tenors), base, credit, cfs, times)` | `convexity(KeyRates(tenors), base + credit, cfs, times)` |
  | `sensitivities(KeyRates(tenors), base, credit, cfs, times)` (and `DV01()`) | `sensitivities(KeyRates(tenors), base + credit, cfs, times)` |
  | `sensitivities(KeyRates(tenors), curves::NamedTuple, cfs, times)`, `convexity(KeyRates(tenors), curves, cfs, times)` | the same with `reduce(+, curves)` as the curve |

  The `IR01`/`CS01` callback forms remain for valuations in which the curves play different
  roles.
- **`duration(issue_date, date)` is renamed `policy_duration(issue_date, date)`**, so `duration`
  means only interest-rate duration. The old call throws `MethodError`.
- **`reproject` is removed**, because it duplicated FinanceModels' valuation contexts.
  Replace `present_value(discount, reproject(contract, index_curve))` with
  `present_value(Models(discount; index = index_curve), contract)`, or pass a model store,
  `Models(discount, Dict(key => curve, ...))`, for distinct index curves or FX. The
  projected cashflows are `collect(Projection(contract, Models(discount; index = index_curve)))`.

## v5.11.2 to v5.12.0

- ForwardDiff **1.x is now required**. Version 1.0 made Dual comparisons account
  for partials, which the exact zero-stream check needs to preserve cashflow-amount
  derivatives. Support for ForwardDiff 0.10 is removed; Julia 1.10 remains supported.
- Analytic `KeyRates` calculations preserve the numeric type of discounted cashflows,
  including `BigFloat` and automatic-differentiation values from curve parameters.
- Empty cashflow collections **and all-zero cashflow amounts** now have zero value and
  zero risk, including normalized duration and convexity by convention. This applies to
  explicit-cashflow scalar duration/convexity, DV01/IR01/CS01, legacy key rates, and
  `KeyRates` sensitivities (including Hull–White). Previously these inputs could produce
  `NaN`, a `BoundsError`, or a legacy default-grid `ArgumentError`. Results keep
  their usual shapes and use positive zeros.
  `present_values` likewise returns an empty vector or a vector of zeros.
- Covered explicit-cashflow methods accept a time grid longer than the amount
  vector and ignore trailing entries. Previously some scalar methods rejected
  them. Too few times now consistently throws `DimensionMismatch`. Legacy default
  key-rate grids and Hull–White default horizons use only the supplied cashflows'
  times. Empty streams return zero even with a populated time grid; legacy forms
  skip default-grid derivation for zero streams but still validate an explicit grid.
- Zero streams do not evaluate the curve or run simulations. Their numeric types come
  from the amounts and times, plus the tenor grid for key-rate results, **without the
  curve's numeric type**; nonzero streams still promote from discounted cashflows.
  Abstractly typed empty inputs fall back to `Float64`. (v6.0 adds the curve's type
  and drops the `Float64` fallback; see above.)
- Skipping Hull–White simulation for zero streams leaves the RNG unchanged. In a
  batch using one shared RNG, subsequent contracts therefore receive different
  draws than in prior versions. Use independently assigned RNG streams when
  contract-level reproducibility must be independent of preceding contracts.
- Nonzero amounts that offset to zero present value are not zero streams: normalized
  duration and convexity still produce `NaN`/`Inf`, and dollar exposures are not reset
  to zero. Valuation-function and contract inputs retain their existing behavior.
  Aggregate portfolio values and dollar derivatives before normalizing once. An
  unweighted average of individual durations includes zero-stream entries as zeros;
  it is not a portfolio duration. See [Zero cashflow streams](@ref).
- `VaR` and `CTE` now enforce their documented domain `0 ≤ α < 1` at construction,
  including through the `ValueAtRisk` and `ConditionalTailExpectation` aliases and
  explicitly typed constructors. `WangTransform` requires `0 < α < 1`; its earlier
  documentation incorrectly included the endpoints. Out-of-domain real values
  (including `NaN` and infinities) throw `ArgumentError`. Explicitly typed
  constructors validate the value after conversion. At zero, `VaR` remains the
  essential infimum and `CTE` remains the mean. This establishes behavior for
  invalid parameters; it does not change results at valid confidence levels.

## v5.11.1 to v5.11.2

This release fixes a class of bugs where risk measures returned believable but wrong finite numbers. Two behavior changes matter for existing code.

### VaR now uses the standard lower quantile

The old implementation selected the upper quantile at exact atom boundaries. The new `VaR(α)` is the standard generalized inverse, $\inf\{x : F(x) \ge \alpha\}$, everywhere: distributions, arrays, and discrete laws. Values can decrease by a whole atom at exact boundaries. This is an intentional correctness fix, not a numerical drift:

```julia
VaR(0.5)(Bernoulli(0.5))       # old: 1, new: 0
VaR(0.95)(collect(1.0:1000.0)) # old: 951, new: 950
```

Related details:

- `CTE` semantics are unchanged. It still averages exactly the worst `1-α` of probability mass, with fractional weight on the boundary atom.
- `VaR` on a distribution now returns `Distributions.quantile(risk, α)` and keeps its type — for example an `Int` for a count distribution.
- `VaR(0)` is the essential infimum. For a distribution with support unbounded below it returns `-Inf`; previously it returned an unconverged quadrature number.
- `robustvalue`'s adverse scenario for `VaR` now shifts the rank VaR itself selects. Previously, at an exact boundary the shifted set could exclude that rank, and the reported "robust" value equaled the base value.

### Divergent risks return honest values or throw

The old implementation integrated distorted distribution functions with unchecked quadrature and subtracted the two halves. Divergent integrals produced plausible finite numbers:

```julia
Expectation()(Cauchy())        # old: 0.0,      new: NaN  (mean does not exist)
Expectation()(Pareto(0.5, 1))  # old: ≈2.9e8,   new: Inf  (mean diverges)
CTE(0.95)(Cauchy())            # old: ≈215.14,  new: Inf  (tail mean diverges)
WangTransform(0.9)(Cauchy())   # old: a finite number, new: throws ErrorException
```

The policy: results that are provably divergent from the distribution's `mean` semantics return `NaN`/`±Inf`; a quadrature result that cannot be verified throws instead of returning a number.

Related details:

- `Expectation`, `VaR`, and `CTE` on distributions are now analytic or exact where possible. Values move within the old quadrature tolerance.
- All distortion measures on arrays and on discrete distributions (`DiscreteNonParametric`, `Binomial`, `Poisson`, …) now evaluate as exact or checked weighted sums instead of quadrature over step functions.
- `DualPower` and the internal complementary distortions now use numerically stable forms (`expm1`/`log1p`). The old algebra could silently lose the quadrature error certificate in far tails.
- Empty arrays now throw an `ArgumentError` for every risk measure.

## v5.8 to v5.9

Non-breaking unless you relied on the specific edge-case behaviors noted below.

### Risk measures

- **Array inputs to `VaR`, `CTE`, and `Expectation` are now computed as exact order statistics** (the discrete Choquet integral evaluated as a finite weighted sum) instead of adaptive quadrature over the empirical CDF's step function. The exact value of the risk measure is now returned: results may differ from v5.8 in the last few ulps, or visibly at plateaus/quantile boundaries where the quadrature approximation was least accurate. Distribution inputs are unchanged (numerical integration of the distorted CDF).
- **`Expectation` is now exported** — `using ActuaryUtilities` brings it into scope (previously `ActuaryUtilities.RiskMeasures.Expectation`).

### Financial math

- **`spread` solves via Newton + AD** on the pricing residual, converging to machine precision (previously a derivative-free minimization with ~√tolerance precision). It now **throws an `ErrorException` on non-convergence** instead of returning the best-so-far point.
- **`moic` throws an explicit `ArgumentError`** when the input has no positive or no negative cashflows ("moic requires at least one positive (distribution) and one negative (contribution) cashflow"); previously such degenerate input surfaced as an obscure reduce-over-empty-collection error.
- **Analytic fast paths** for `Modified` duration and `convexity` with flat yields (`Real`, `Rate{Periodic}`, `Rate{Continuous}`, `Yield.Constant`): same values as the AD path (equality-tested), substantially faster.
- **`present_values` is now O(n)** (previously O(n²) and recursive — very long cashflow vectors could overflow the stack) and propagates AD dual numbers through its accumulator.
- **Legacy bump-and-reprice `duration(keyrate::KeyRateZero/KeyRatePar, curve, cashflows)`** now derives the default key-rate grid from embedded `Cashflow` times rather than the vector *indices*. Pricing always used the embedded times, so values at grid points common to both versions are unchanged; what changes is the default grid *extent* (e.g. semiannual `Cashflow`s at 0.5…5.0 previously implied a grid out to 10 years, so `duration(KeyRate(7), curve, cfs)` returned `0.0` and now — like any timepoint outside the grid — raises an `ArgumentError`). Plain amount vectors are unaffected. When every timepoint is below 1, the default grid would be empty and also raises an `ArgumentError` asking for an explicit `krd_points` (previously an obscure `MethodError`).

### Dependencies & ecosystem

- **Optimization.jl and OptimizationOptimJL.jl are no longer dependencies** (`spread` was their only use).
- **FinanceCore v3 is now supported.** A failed `irr`/`internal_rate_of_return` still returns `nothing` under FinanceCore 3.0, so `isnothing(irr(x))` checks keep working.

## v5.7 to v5.8

Additive release — no existing method changed. A contract / portfolio-aware layer was added on top of the key-rate AD engine, so curve-dependent instruments (e.g. floating-rate bonds) can be passed directly and have their cashflows re-projected under bumped curves:

- **`Effective` and `Spread` duration markers**: `duration(Effective(), contract, curve, tenors)` reprices with coupons re-fixed (the correct interest-rate duration for floaters); `duration(Spread(), contract, curve, tenors)` bumps the discount curve only (discount-margin / credit duration). A contract or a `Vector` of contracts (a portfolio) is accepted.
- **`dv01` verb**: `dv01(Effective()/Spread(), target, [forward, credit,] tenors)` for the dollar versions; `dv01(args...)` is equivalent to `duration(DV01(), args...)` for the existing cashflow/curve forms.
- **`sensitivities(target, [forward, credit,] tenors)`**: one-AD-pass bundle for a contract/portfolio returning `value`, `effective_*`, `spread_*`, and `forward_*` durations / DV01s / key-rate vectors.
- **NamedTuple multi-curve `sensitivities`**: `sensitivities(target, tenors; discount = (; rf, credit, ilp), index = ...)` decomposes sensitivities per named discount role (`rf` ≈ IR01, `credit` ≈ CS01, etc.) plus the `index` (reset) sensitivity, returning `(; value, duration, dv01, key_rate)` per role. A do-block form `sensitivities(valuation, curves::NamedTuple; tenors)` is also available.
- **Helpers**: `zspread` (Newton-solved constant spread to match a market price, with its DV01), `locked_floater` (in-force floater with the current coupon locked until the next reset), and `reproject` (wrap a contract so its coupons are estimated off a given index curve).

## v5.6 to v5.7

### Overview

The key-rate sensitivity API (`duration`, `convexity`, `sensitivities`, with `KeyRates`, `IR01`, `CS01`, and two-curve variants) now carries the KRD knot grid on the `KeyRates` marker itself: `KeyRates(tenors)`. The previous `ZeroRateCurve`-specific dispatch that pulled the grid implicitly from `zrc.tenors` is gone — `KeyRates(tenors)` is now the single uniform way to specify the knot grid.

The AD pathway is also rewritten: it now layers a triangular-hat zero-rate bump on top of the user's curve via `FinanceModels.Yield.TenorShift` rather than rebuilding the curve from AD-tagged rates. This works on any `AbstractYieldModel` — composites, UFR extrapolators, fitted Nelson-Siegel models, etc. — without requiring the user to first convert to `ZeroRateCurve`.

### API Changes

**Breaking — vector / matrix key-rate calls now require `KeyRates(tenors)` carrying the knot grid.** The migration is a one-symbol replacement: `KeyRates()` → `KeyRates(tenors)`, and any trailing `tenors` argument falls out of the call. `sensitivities` also adopts the `KeyRates(tenors)` marker for uniformity.

```julia
# v5.6
duration(KeyRates(), zrc, cfs, times)
duration(DV01(), KeyRates(), zrc, cfs, times)
convexity(KeyRates(), zrc, cfs, times)
sensitivities(zrc, cfs, times)
duration(IR01(), KeyRates(), base, credit, cfs, times)
sensitivities(hw, cfs, times)                       # Hull-White MC

# v5.7 (typical migration: use zrc.tenors as the grid)
tenors = zrc.tenors
duration(KeyRates(tenors), zrc, cfs, times)
duration(DV01(), KeyRates(tenors), zrc, cfs, times)
convexity(KeyRates(tenors), zrc, cfs, times)
sensitivities(KeyRates(tenors), zrc, cfs, times)
duration(IR01(), KeyRates(tenors), base, credit, cfs, times)
sensitivities(KeyRates(tenors), hw, cfs, times)
```

You can pass any knot grid — KRD buckets are now an explicit modeling choice, not tied to the curve's storage tenors:

```julia
# A curve fit on monthly observations, KRDs reported at FRTB buckets
FRTB = [0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30]
duration(KeyRates(FRTB), pv, fitted_curve)
```

**Non-breaking — scalar duration / convexity / DV01 calls** fall through to the generic finite-difference scalar path and continue to work without `tenors`:

```julia
duration(zrc, cfs, times)              # still works (FD scalar)
duration(DV01(), zrc, cfs, times)      # still works (FD scalar)
convexity(zrc, cfs, times)             # still works (FD scalar)
duration(zrc) do c; pv(c); end         # still works (FD scalar)
```

Numerical values agree with the v5.6 AD-based scalars to FD precision (~1e-6).

**Per-knot KRDs may shift slightly for non-Linear-spline `ZeroRateCurve` inputs.** The new AD path uses triangular-hat bumps; the old path propagated AD through the curve's spline. For `Spline.Linear()` ZRCs the answers are bitwise identical. For `Spline.MonotoneConvex()` (the default), `PCHIP`, `Cubic`, etc., per-knot KRDs differ by sub-bp on discount factors at typical knot spacing. **Sum of KRDs, scalar modified duration, and parallel-shift sensitivity are all invariant.** The new convention matches the textbook KRD definition and is independent of the curve's interpolator choice.

**Hull-White** no longer requires `hw.curve` to be a `ZeroRateCurve`. Any `AbstractYieldModel` works, and the knot grid is supplied via `KeyRates(tenors)` at the call site: `sensitivities(KeyRates(tenors), hw, cfs, times)`.

**Two-curve API:** the previous `ArgumentError` on mismatched `base.tenors != credit.tenors` is gone — supply your own knot grid via `KeyRates(tenors)` and the two curves can have any storage structure.

## v3 to v4

### Overview 

The shape and API of the package is mostly unchanged. The changes that have made fall into a few categores:

- Accommodating FinanceModels.jl, the next-generation version of Yields.jl.
- Simplifying the API, generally making function calls require more specific arguments to avoid ambiguity
- Accommodating the new `Cashflow` type which makes modeling heterogeneous assets and liabilities simpler.

### API Changes

- Breaking: The functions `europut` and `eurocall` have been moved to `FinanceModels`
- Breaking: Previously, the first argument to `present_value` or `present_values` would be interpreted as a set of `Periodic(1)` one-period forward rates if a vector of real values was passed. Users should explicitly create the yield model first, instead of relying on the implicit conversion:

```julia
# old 
pv([0.05,0.1], cfs)  

# new
using FinanceModels
y = fit(Spline.Linear(), ForwardYield([0.05,0.1]), Fit.Bootstrap())
pv(y,cfs)

``` 
