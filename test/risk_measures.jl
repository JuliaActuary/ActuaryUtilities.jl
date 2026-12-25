# Test scaffolding for dispatch tests. Structs cannot be defined inside a
# @testset, so these live at the top level.

# A distribution whose own `mean` method throws. The error must propagate; the
# implementation must not silently reroute to quadrature.
struct BrokenMeanDist <: ContinuousUnivariateDistribution end
Distributions.mean(::BrokenMeanDist) = sum(nothing)

# A risk type whose cdf is NaN everywhere. Checked quadrature must throw, not
# return a silent number.
struct NaNCDFRisk end
ActuaryUtilities.RiskMeasures.cdf_func(::NaNCDFRisk) = x -> NaN

# An integer law with a long zero-mass prefix: all mass sits at 100 but the
# reported minimum is 0. The checked tail summation must scan past the gap
# instead of accepting an early all-zero truncation.
struct DelayedDirac <: DiscreteUnivariateDistribution end
Distributions.minimum(::DelayedDirac) = 0
Distributions.maximum(::DelayedDirac) = Inf
Distributions.cdf(::DelayedDirac, x::Real) = x < 100 ? 0.0 : 1.0
Distributions.ccdf(::DelayedDirac, x::Real) = x < 100 ? 1.0 : 0.0

# A proportional-hazard distortion that counts its evaluations.
struct CountingDistortion <: RiskMeasures.RiskMeasure
    calls::Base.RefValue{Int}
end
ActuaryUtilities.RiskMeasures.g(rm::CountingDistortion, x) = (rm.calls[] += 1; sqrt(x))

@testset "Risk Measures" begin

    @testset "Parameter domains" begin
        for Measure in (VaR, ValueAtRisk, CTE, ConditionalTailExpectation, WangTransform)
            for α in (-Inf, -0.5, prevfloat(0.0), 1, nextfloat(1.0), Inf, NaN)
                @test_throws ArgumentError Measure(α)
                @test_throws ArgumentError Measure{Float64}(α)
            end
            for α in (0.5f0, 0.5, big"0.5", 1 // 2)
                @test Measure(α).α === α
            end
            @test Measure{Float32}(0.5).α === 0.5f0
            @test Measure{Real}(0.5) isa Measure{Real}
            # Conversion must not create an unchecked endpoint value.
            @test_throws ArgumentError Measure{Float32}(prevfloat(1.0))
            @test Measure(prevfloat(1.0)).α == prevfloat(1.0)
        end
        for Measure in (VaR, CTE)
            @test Measure(0).α === 0
            @test Measure(-0.0).α === -0.0
            @test Measure(nextfloat(0.0)).α == nextfloat(0.0)
        end
        @test_throws ArgumentError WangTransform(0)
        @test_throws ArgumentError WangTransform(-0.0)
        @test_throws ArgumentError WangTransform{Float64}(0)
        @test_throws ArgumentError WangTransform{Float32}(nextfloat(0.0))
        @test WangTransform(nextfloat(0.0)).α == nextfloat(0.0)
    end

    @testset "Confidence levels on samples and discrete laws" begin
        # Repeated outcomes, both signs, and exact atom boundaries. The
        # distribution aggregates the same eight equally weighted observations.
        sample = [2.0, -3.0, 9.0, 2.0, 0.0, -3.0, 5.0, 2.0]
        d = DiscreteNonParametric([-3.0, 0.0, 2.0, 5.0, 9.0], [2, 1, 3, 1, 1] ./ 8)
        levels = vcat(
            collect(0.0:0.03125:0.96875),
            nextfloat(0.0), prevfloat(1.0),
            [f(α) for α in (0.25, 0.375, 0.75, 0.875) for f in (prevfloat, nextfloat)],
        )
        for α in levels, Measure in (VaR, CTE)
            rm = Measure(α)
            @test rm(sample) ≈ rm(d) atol = 1.0e-14
            @test rm(reshape(sample, 2, 4)) ≈ rm(d) atol = 1.0e-14
        end
        @test VaR(0)(sample) == VaR(0)(d) == -3
        @test CTE(0)(sample) ≈ CTE(0)(d) ≈ mean(sample)
        @test VaR(0.75)(sample) == VaR(0.75)(d) == 2
        @test VaR(nextfloat(0.75))(sample) == VaR(nextfloat(0.75))(d) == 5
        @test CTE(0.5)(sample) ≈ CTE(0.5)(d) ≈ 4.5
        for Measure in (VaR, CTE)
            @test Measure(prevfloat(1.0))(sample) == Measure(prevfloat(1.0))(d) == 9
        end
        for α in (nextfloat(0.0), 0.01, 0.5, 0.99, prevfloat(1.0))
            @test WangTransform(α)(sample) ≈ WangTransform(α)(d)
        end
        @test WangTransform(0.5)(sample) ≈ WangTransform(0.5)(d) ≈ mean(sample)
    end

    for bad in (0, -1, Inf, NaN)
        @test_throws ArgumentError DualPower(bad)
        @test_throws ArgumentError ProportionalHazard(bad)
    end
    @test DualPower(2).v == 2
    @test ProportionalHazard(2).y == 2
    @test DualPower{Float64}(2).v === 2.0
    @test ProportionalHazard{Float64}(2).y === 2.0

    # https://utstat.utoronto.ca/sam/coorses/act466/rmn.pdf pg 17
    @test RiskMeasures.g(WangTransform(cdf(Normal(), 1)), 1 - cdf(LogNormal(0, 1), 12)) ≈ 0.06879 atol = 1.0e-5
    @test RiskMeasures.Expectation()(LogNormal(0, 2 * 1)) ≈ mean(LogNormal(0, 2 * 1))


    @test CTE(0.9)(Uniform(-1, 0)) ≈ -0.05 atol = 1.0e-8
    @test RiskMeasures.Expectation()(Uniform(-1, 0)) ≈ -0.5 atol = 1.0e-8
    @test CTE(0.0)(Uniform(0, 1) - 0.5) ≈ 0.0 atol = 1.0e-8
    @test CTE(0.5)(Uniform(0, 1) - 0.5) ≈ 0.25 atol = 1.0e-8

    @test CTE(0.0)(Distributions.Normal(0, 1)) ≈ 0
    @test RiskMeasures.Expectation()(Distributions.Normal(3, 1)) ≈ 3

    # http://actuaries.org/events/congresses/cancun/afir_subject/afir_14_wang.pdf
    A = Distributions.DiscreteNonParametric([0.0, 1.0, 5.0], [0.6, 0.375, 0.025])
    B = Distributions.DiscreteNonParametric([0.0, 1.0, 11.0], [0.6, 0.39, 0.01])
    @test WangTransform(0.95)(A) ≈ 2.42 atol = 1.0e-2
    @test WangTransform(0.95)(B) ≈ 3.4 atol = 1.0e-2
    @test CTE(0.95)(A) ≈ 3
    @test CTE(0.95)(B) ≈ 3

    ## example 4.3
    @test WangTransform(0.9)(LogNormal(3, 2)) ≈ exp(3 + quantile(Normal(), 0.9) * 2 + 2^2 / 2) atol = 1.0e-3

    ## example 4.4
    C = Distributions.Exponential(1)
    α = 0.99
    @test CTE(α)(C) ≈ 5.61 atol = 1.0e-2
    @test VaR(α)(C) ≈ 4.61 atol = 1.0e-2
    @test WangTransform(α)(C) ≈ 5.02 atol = 1.0e-1

    ## example 4.5
    @test WangTransform(α)(Uniform()) ≈ 0.95 atol = 1.0e-2

    # Sepanski & Wang, "New Classes of Distortion Risk Measures and Their Estimation, Table 6
    # note the parameterization of Exp, Lomax (GP), and Weibull is different in Julia
    # than in the paper
    # TODO: add additional risk measures defined in the paper
    dists = [
        Distributions.Uniform(0, 100),
        Distributions.Exponential(1 / 0.02),
        Distributions.GeneralizedPareto(0, 580.4 / 12.61, 1 / 12.61),
        Distributions.Weibull(0.5, 5^(1 / 0.5)),
        Distributions.Weibull(1.5, 412.2^(1 / 1.5)),
    ]
    cte_targets = [
        [62.6, 75.0, 87.5, 97.5, 99.5],
        [64.38, 84.66, 119.31, 199.79, 280.26],
        [64.54, 85.61, 123.25, 219.04, 327.87],
        [66.45, 96.67, 167.36, 424.15, 810.45],
        [62.01, 76.23, 97.32, 138.63, 174.22],
    ]
    var_targets = [
        [25.0, 50.0, 75.0, 95.0, 99.0],
        [14.38, 34.66, 69.31, 149.79, 230.26],
        [13.39, 32.8, 67.45, 155.64, 255.84],
        [2.07, 12.01, 48.05, 224.36, 530.19],
        [24.14, 43.38, 68.86, 115.1, 153.31],
    ]
    alphas = [0.25, 0.5, 0.75, 0.95, 0.99]
    @testset "distribution $dist" for (i, dist) in enumerate(dists)
        @testset "alpha $α" for (j, α) in enumerate(alphas)
            @test CTE(α)(dist) ≈ cte_targets[i][j] rtol = 1.0e-2
            @test VaR(α)(dist) ≈ var_targets[i][j] rtol = 1.0e-2
        end
    end

    # Hardy, "An Introduction to Risk Measures for Actuarial Applications
    # note the difference for VaR: our VaR is L(⌈Nα⌉), the smallest k with
    # k/N ≥ α (the lower empirical quantile), as opposed to the smoothed
    # empirical estimate

    # Also, confusingly the examples for VaR don't use the same Table 1 (L) as CTE
    L = append!(
        vec(
            [
                169.1 170.4 171.3 171.9 172.3 173.3 173.8 174.3 174.9 175.9
                176.4 177.2 179.1 179.7 180.2 180.5 181.9 182.6 183.0 183.1
                183.3 184.4 186.9 187.7 188.2 188.5 191.8 191.9 193.1 193.8
                194.2 196.3 197.6 197.8 199.1 200.5 200.5 200.5 202.8 202.9
                203.0 203.7 204.4 204.8 205.1 205.8 206.7 207.5 207.9 209.2
                209.5 210.6 214.7 217.0 218.2 226.2 226.3 226.9 227.5 227.7
                229.0 231.4 231.6 233.2 237.5 237.9 238.1 240.3 241.0 241.3
                241.6 243.8 244.0 247.2 247.8 248.8 254.1 255.6 255.9 257.4
                265.0 265.0 268.9 271.2 271.6 276.5 279.2 284.1 284.3 287.8
                287.9 298.7 301.6 305.0 313.0 323.8 334.5 343.5 350.3 359.4
            ]
        ), zeros(900)
    ) |> sort

    @test VaR(0.95)(L) ≈ L[950] atol = 1.0e-2
    @test VaR(0.9505)(L) ≈ L[951] atol = 1.0e-2
    @test VaR(0.951)(L) ≈ L[951] atol = 1.0e-2
    @test VaR(0.95)(L) ≈ L[950] atol = 1.0e-2
    @test CTE(0.95)(L) ≈ 260.68 atol = 1.0e-1
    @test CTE(0.99)(L) ≈ 321.8 atol = 1.0e-1

    @testset "lower-quantile VaR" begin
        @test VaR(0.5)(Bernoulli(0.5)) == 0
        @test VaR(0.95)(collect(1.0:1000.0)) == 950
        @test VaR(0.8)([1.0, 1.0, 1.0, 1.0, 2.0]) == 1
        @test VaR(prevfloat(0.95))(collect(1.0:1000.0)) == 950
        @test VaR(nextfloat(0.95))(collect(1.0:1000.0)) == 951
        # parity: named discrete law ≡ equal-weight atomic representation ≡ quantile
        b = Binomial(10, 0.3)
        bdnp = DiscreteNonParametric(collect(support(b)), pdf.(b, support(b)))
        for α in (0.0, 0.2, 0.65, 0.99)
            @test VaR(α)(b) == VaR(α)(bdnp) == quantile(b, α)
        end
        # exact atom boundaries use F ≥ α (the lower quantile). A one-ulp step
        # above the boundary is not assertable for named laws: Distributions'
        # `quantile` is only cdf-consistent to within a ulp, so probe the
        # midpoint of the cdf gap instead.
        F3 = cdf(b, 3)
        @test VaR(F3)(b) == 3
        @test VaR(prevfloat(F3))(b) == 3
        @test VaR((F3 + cdf(b, 4)) / 2)(b) == 4
        @test VaR(0.6)(A) == 0.0            # cdf(A, 0) == 0.6 exactly
        @test VaR(nextfloat(0.6))(A) == 1.0
        @test VaR(0.95)(A) == 1.0
        # A continuous law with a gap: its cdf is flat at α between the components,
        # and the lower quantile is the left end of the flat stretch. Distributions
        # 0.25.128 to 0.25.136 return a point inside the stretch (1.5 and 1.3 here),
        # which is why Project.toml holds Distributions at 0.25.127 or earlier.
        @test VaR(0.5)(MixtureModel([Uniform(0, 1), Uniform(2, 3)])) ≈ 1.0
        @test VaR(0.3)(MixtureModel([Uniform(0, 1), Uniform(2, 3)], [0.3, 0.7])) ≈ 1.0
        # VaR(0) is the essential infimum
        @test VaR(0.0)(Normal()) == -Inf
        @test VaR(0.0)(Pareto(1.5, 1)) == 1.0
        @test VaR(0.0)([3.0, 1.0, 2.0]) == 1.0
    end

    @testset "divergent / heavy-tailed risks" begin
        @test isnan(RiskMeasures.Expectation()(Cauchy()))
        @test RiskMeasures.Expectation()(Pareto(0.5, 1.0)) == Inf
        @test isnan(CTE(0.0)(Cauchy()))     # α = 0 runs before any divergence shortcut
        @test CTE(0.95)(Cauchy()) == Inf
        @test CTE(0.5)(Pareto(0.5, 1.0)) == Inf
        @test CTE(0.95)(Pareto(1.0, 1.0)) == Inf
        # mean == -Inf is not a divergence shortcut: the upper tail is finite here
        @test CTE(0.001)(-1 * Pareto(0.5, 1.0)) ≈ -1000
        @test VaR(0.95)(Cauchy()) == quantile(Cauchy(), 0.95)
        # a distorted expectation that cannot be verified throws instead of
        # returning a plausible finite number
        @test_throws ErrorException WangTransform(0.9)(Cauchy())
        @test_throws ErrorException ProportionalHazard(2)(Pareto(0.5, 1.0))
        @test_throws ErrorException DualPower(2)(Pareto(0.5, 1.0))
    end

    @testset "stable distortions and certified quadrature" begin
        # the naive 1-(1-x)^v distortion returns ≈4.4999861 here while its
        # quadrature error certificate claims ≈7e-8 — the stable form keeps the
        # certificate honest
        @test DualPower(2)(Pareto(1.5, 1)) ≈ 4.5 rtol = 1.0e-6
        # (Normal risks have a closed form, so these call the quadrature directly.)
        @test RiskMeasures._choquet(WangTransform(0.9), Normal(0, 1)) ≈ quantile(Normal(), 0.9) rtol = 1.0e-6
        # two nearly equal one-sided integrals cancel to ~0; the acceptance rule
        # certifies at the components' scale instead of throwing
        @test abs(RiskMeasures._choquet(WangTransform(0.5), Normal(0, 1))) < 1.0e-8
        # gbar is the stable complement of g
        for rm in (WangTransform(0.9), DualPower(2), ProportionalHazard(2), CTE(0.9), VaR(0.9))
            for F in (0.2, 0.5, 0.9)
                @test RiskMeasures.gbar(rm, F) ≈ 1 - RiskMeasures.g(rm, 1 - F) atol = 1.0e-15
            end
        end
    end

    @testset "Normal and LogNormal closed forms" begin
        # The closed forms agree with the defining integrals, here by quadrature far tighter than
        # the general path's: CTE as the quantile integral over [α, 1], Wang as the Choquet integral.
        cte_integral(α, d) = QuadGK.quadgk(u -> quantile(d, u), α, 1; rtol = 1.0e-13)[1] / (1 - α)
        wang_integral(α, d) = RiskMeasures._choquet(WangTransform(α), d; rtol = 1.0e-13)
        for d in (Normal(100, 20), Normal(-5, 2), LogNormal(4, 0.8), LogNormal(0, 0.25)), α in (0.3, 0.9, 0.995)
            @test CTE(α)(d) ≈ cte_integral(α, d) rtol = 1.0e-12
            @test WangTransform(α)(d) ≈ wang_integral(α, d) rtol = 1.0e-12
        end
        # CTE(0) is the mean, Wang at α = 0.5 is the identity, and σ = 0 is a point mass.
        @test CTE(0.0)(Normal(3, 2)) === mean(Normal(3, 2))
        @test CTE(0.0)(LogNormal(0, 1)) === mean(LogNormal(0, 1))
        @test WangTransform(0.5)(Normal(3, 2)) == 3.0
        @test WangTransform(0.5)(LogNormal(0, 1)) == mean(LogNormal(0, 1))
        @test CTE(0.95)(Normal(5, 0)) == WangTransform(0.95)(Normal(5, 0)) == 5.0
        @test WangTransform(0.95)(LogNormal(1, 0)) == exp(1.0)

        # Derivatives through μ, σ and α, against their own closed forms. For a continuous law
        # dCTE/dα = (CTE - VaR)/(1 - α); Wang is the mean of N(μ + σz, σ²) or LN(μ + σz, σ²).
        local α, z, μ, σ, C, W   # the enclosing testset has its own α and C
        D(f, x) = ForwardDiff.derivative(f, x)
        α, z = 0.99, quantile(Normal(), 0.99)
        μ, σ = 100.0, 20.0
        @test D(m -> CTE(α)(Normal(m, σ)), μ) == 1
        @test D(s -> CTE(α)(Normal(μ, s)), σ) ≈ pdf(Normal(), z) / (1 - α)
        @test D(a -> CTE(a)(Normal(μ, σ)), α) ≈ (CTE(α)(Normal(μ, σ)) - VaR(α)(Normal(μ, σ))) / (1 - α) rtol = 1.0e-10
        @test D(m -> WangTransform(α)(Normal(m, σ)), μ) == 1
        @test D(s -> WangTransform(α)(Normal(μ, s)), σ) ≈ z
        @test D(a -> WangTransform(a)(Normal(μ, σ)), α) ≈ σ / pdf(Normal(), z)
        μ, σ = 4.0, 0.8
        C, W = CTE(α)(LogNormal(μ, σ)), WangTransform(α)(LogNormal(μ, σ))
        @test D(m -> CTE(α)(LogNormal(m, σ)), μ) ≈ C
        @test D(s -> CTE(α)(LogNormal(μ, s)), σ) ≈ σ * C + exp(μ + σ^2 / 2) * pdf(Normal(), σ - z) / (1 - α)
        @test D(a -> CTE(a)(LogNormal(μ, σ)), α) ≈ (C - VaR(α)(LogNormal(μ, σ))) / (1 - α) rtol = 1.0e-10
        @test D(m -> WangTransform(α)(LogNormal(m, σ)), μ) ≈ W
        @test D(s -> WangTransform(α)(LogNormal(μ, s)), σ) ≈ (z + σ) * W
        @test D(a -> WangTransform(a)(LogNormal(μ, σ)), α) ≈ σ * W / pdf(Normal(), z)
    end

    @testset "atomic robustness" begin
        # Distributions accepts probability vectors off by ~1e-8; survival values
        # must be normalized and clamped or Φ⁻¹(1 + ε) throws a DomainError
        sloppy = DiscreteNonParametric([1.0, 2.0, 3.0], [0.1, 0.2, 0.7000000001])
        @test isfinite(WangTransform(0.95)(sloppy))
        # zero-probability atoms at ±Inf must not poison the sum through Inf * 0
        @test VaR(0.5)(DiscreteNonParametric([0.0, Inf], [0.9, 0.1])) == 0
        @test RiskMeasures.Expectation()(DiscreteNonParametric([1.0, Inf], [1.0, 0.0])) == 1.0
        # an equal-weight sample and its atomic representation agree for a
        # distortion with no dedicated fast path
        xs = [0.0, 1.0, 5.0]
        @test WangTransform(0.9)(xs) ≈ WangTransform(0.9)(DiscreteNonParametric(xs, fill(1 / 3, 3)))
        # finite-support named laws ≡ their atomic representations
        for d in (Binomial(10, 0.3), DiscreteUniform(1, 6), Bernoulli(0.3), Dirac(2.5))
            atoms = collect(support(d))
            dnp = DiscreteNonParametric(atoms, pdf.(d, atoms))
            @test WangTransform(0.9)(d) ≈ WangTransform(0.9)(dnp)
            @test CTE(0.9)(d) ≈ CTE(0.9)(dnp)
        end
        # infinite-support discrete laws: checked tail summation, cross-checked
        # against an explicit truncation (tail mass beyond 60 is ~1e-40)
        @test WangTransform(0.9)(Poisson(10)) ≈ 14.2936912334644 rtol = 1.0e-8
        p10 = Poisson(10)
        p10dnp = DiscreteNonParametric(collect(0:60), pdf.(p10, 0:60))
        @test CTE(cdf(p10, 12))(p10) ≈ CTE(cdf(p10, 12))(p10dnp) rtol = 1.0e-10
        @test isfinite(CTE(0.9)(Geometric(0.2)))
        # zero-mass prefixes must not read as convergence: Poisson(1000) has
        # ccdf == 1.0 for its first hundreds of atoms (all distorted weights 0),
        # and DelayedDirac concentrates all mass at 100 with minimum 0
        p1k = Poisson(1000)
        p1kdnp = DiscreteNonParametric(collect(600:1400), pdf.(p1k, 600:1400))
        @test WangTransform(0.9)(p1k) ≈ WangTransform(0.9)(p1kdnp) rtol = 1.0e-8
        @test WangTransform(0.9)(DelayedDirac()) ≈ 100.0
        @test CTE(0.5)(DelayedDirac()) ≈ 100.0
        @test ProportionalHazard(2)(DelayedDirac()) ≈ 100.0
    end

    @testset "mean fallback and dispatch" begin
        # generic truncated wrappers have no `mean` method; Expectation falls
        # back to checked quadrature
        tr = truncated(Gamma(2, 3), 1, 5)
        @test RiskMeasures.Expectation()(tr) ≈ QuadGK.quadgk(x -> x * pdf(tr, x), 1, 5)[1] rtol = 1.0e-6
        @test CTE(0.0)(tr) ≈ RiskMeasures.Expectation()(tr)
        @test VaR(0.9)(tr) <= CTE(0.9)(tr) <= 5
        # censored distributions have a real `mean` method; it is used directly
        @test RiskMeasures.Expectation()(censored(Normal(), -1, 1)) == 0.0
        # a censored law's own `mean` needs the mean of the truncated law, which most lack
        for (loss, limit) in ((LogNormal(8, 1.2), 2.0e4), (Gamma(2, 1000.0), 5.0e3), (Weibull(1.5, 2000.0), 5.0e3), (Pareto(2.5, 1000.0), 1.0e4))
            capped = censored(loss; upper = limit)
            survival(from) = QuadGK.quadgk(x -> ccdf(loss, x), from, (from + limit) / 2, limit; rtol = 1.0e-10)[1]
            limited_mean = survival(0.0)
            @test RiskMeasures.Expectation()(capped) ≈ limited_mean rtol = 1.0e-7
            @test CTE(0.0)(capped) ≈ limited_mean rtol = 1.0e-7
            # E[X | worst half] = q + E[(X - q)⁺] / 0.5, with the limit above the median
            q = quantile(loss, 0.5)
            @test CTE(0.5)(capped) ≈ q + survival(q) / 0.5 rtol = 1.0e-7
            # a coinsurance share of it
            @test RiskMeasures.Expectation()(0.8 * capped) ≈ 0.8 * limited_mean rtol = 1.0e-7
            @test CTE(0.5)(0.8 * capped) ≈ 0.8 * CTE(0.5)(capped) rtol = 1.0e-7
        end
        # a limit near the bottom of the loss's range, and the derivative in the limit: the mean of
        # Pareto(2, θ) limited to u is 2θ - θ²/u, and its derivative in u is the survival function
        limited(θ, u) = censored(Pareto(2.0, θ); upper = u)
        for (θ, u) in ((512.0, 512.5), (512.0, 1024.0), (0.001, 0.002), (1.0, 1.0e8))
            @test RiskMeasures.Expectation()(limited(θ, u)) ≈ 2θ - θ^2 / u rtol = 1.0e-7
        end
        @test ForwardDiff.derivative(u -> RiskMeasures.Expectation()(limited(1.0, u)), 2.0) ≈ 0.25
        # the limit has more than the 5% tail's mass
        @test CTE(0.95)(censored(LogNormal(8, 1.2); upper = 2.0e4)) ≈ 2.0e4
        # censored below at 1, a Poisson count gains P(N = 0)
        @test RiskMeasures.Expectation()(censored(Poisson(3); lower = 1)) ≈ 3 + exp(-3) rtol = 1.0e-7
        # an error inside a distribution's own `mean` must propagate
        @test_throws MethodError RiskMeasures.Expectation()(BrokenMeanDist())
        # a NaN cdf must surface as an error, not a silent number
        @test_throws Exception WangTransform(0.9)(NaNCDFRisk())
        # analytic exactness on distributions
        @test RiskMeasures.Expectation()(Normal(3, 1)) == 3.0
        @test VaR(0.95)(LogNormal(0, 1)) == quantile(LogNormal(0, 1), 0.95)
    end

    @testset "tail integrals over the support" begin
        E = RiskMeasures.Expectation()
        # A large loss of small probability. The mass beyond the α-quantile is (0.999 - α) of the first
        # uniform and all of the second.
        rare = MixtureModel([Uniform(0, 1), Uniform(10_000, 10_001)], [0.999, 0.001])
        for α in (0.0, 0.5, 0.9, 0.99)
            true_cte = ((0.999^2 - α^2) / (2 * 0.999) + 0.001 * 10_000.5) / (1 - α)
            @test CTE(α)(rare) ≈ true_cte rtol = 1.0e-8
            @test CTE(α)(3.0 * rare + 2.0) ≈ 3 * true_cte + 2 rtol = 1.0e-8
        end
        # the mean of a truncated Pareto law, with the limit just above the scale and far from it
        pareto_mean(θ, u) = 2θ * (1 - θ / u) / (1 - (θ / u)^2)
        for (θ, u) in ((500.0, 512.99), (500.0, 500.01), (512.0, 1024.0), (1.0, 1.0e9))
            @test E(truncated(Pareto(2.0, θ); upper = u)) ≈ pareto_mean(θ, u) rtol = 1.0e-8
        end
        @test E(truncated(Gamma(2.0, 1000.0); upper = 1.0e9)) ≈ 2000 rtol = 1.0e-8
        # a support that does not contain zero, on either side of it
        @test WangTransform(0.8)(Uniform(5.0, 7.0)) ≈ 5 + 2 * WangTransform(0.8)(Uniform()) rtol = 1.0e-8
        @test WangTransform(0.8)(Uniform(-7.0, -5.0)) ≈ -7 + 2 * WangTransform(0.8)(Uniform()) rtol = 1.0e-8
        # closed form of a Pareto law's CTE, and its derivatives in α, the shape and the scale
        pareto_cte(α, a, θ) = a / (a - 1) * θ * (1 - α)^(-1 / a)
        @test CTE(0.99)(Pareto(2.0, 512.0)) ≈ pareto_cte(0.99, 2.0, 512.0) rtol = 1.0e-8
        D(f, x) = ForwardDiff.derivative(f, x)
        @test D(α -> CTE(α)(Pareto(3.0, 2.0)), 0.9) ≈ D(α -> pareto_cte(α, 3.0, 2.0), 0.9) rtol = 1.0e-6
        @test D(a -> CTE(0.9)(Pareto(a, 2.0)), 3.0) ≈ D(a -> pareto_cte(0.9, a, 2.0), 3.0) rtol = 1.0e-4
        @test D(θ -> CTE(0.9)(Pareto(3.0, θ)), 2.0) ≈ D(θ -> pareto_cte(0.9, 3.0, θ), 2.0) rtol = 1.0e-6
        # infinite, and no `mean` says so
        for d in (truncated(Pareto(1.0); lower = 3.0), truncated(Cauchy(); lower = 0.0))
            @test_throws "did not converge" E(d)
            @test_throws "did not converge" CTE(0.5)(d)
        end
        @test_throws "did not converge" ProportionalHazard(1.3)(MixtureModel([Pareto(1.2), Pareto(1.25)]))
    end

    @testset "one distortion evaluation per survival probability" begin
        # n outcomes have n + 1 survival probabilities, and each one's distortion is evaluated
        # once: consecutive weights share it
        counting = CountingDistortion(Ref(0))
        ph = ProportionalHazard(2)
        x = randn(Xoshiro(1), 1000)
        @test counting(x) == ph(x)
        @test counting.calls[] == 1001
        counting.calls[] = 0
        d = Binomial(20, 0.3)
        @test counting(d) == ph(d)
        @test counting.calls[] == 22
        # a law without an upper bound: one evaluation per atom scanned, and one at probability 1.
        # Poisson(3) stops after three passes, of 32, 64 and 128 atoms, the fewest that the check
        # of two agreeing doublings allows
        counting.calls[] = 0
        @test counting(Poisson(3.0)) == ph(Poisson(3.0))
        @test counting.calls[] == 128 + 1
        # CTE's distortion has one type on both sides of 1 - α, so its values fill a typed vector
        @test @inferred(RiskMeasures.g(CTE(0.5), 1.0)) === 1.0
        @test @inferred(RiskMeasures.g(CTE(0.5), 0.2)) === 0.4
        # a real `mean` method is told from Statistics' fallback for any iterator
        @test RiskMeasures._mean_available(Normal())
        @test RiskMeasures._mean_available(BrokenMeanDist())
        @test !RiskMeasures._mean_available(DelayedDirac())
    end

    @testset "numeric types and accumulation" begin
        @test RiskMeasures.Expectation()([1.0e308, 1.0e308]) == 1.0e308
        @test RiskMeasures.Expectation()(fill(typemax(Int), 4)) ≈ 9.223372036854776e18
        @test RiskMeasures.Expectation()(Float32[1, 2, 3]) ≈ 2
        @test CTE(0.5)(BigFloat[1, 2, 3, 4]) ≈ big"3.5"
    end

    @testset "CTE of a long tail without sorting it" begin
        # A tail over a quarter of a sample of 200 or more is summed in the sample's order. Against
        # the exact rational value of the sorted definition, the error is pairwise summation's,
        # a few eps times the scale Σ weight·|x|, so 1e-14 of the scale bounds it for n ≤ 10⁴.
        function exact_cte(α, x)
            n = length(x)
            k = RiskMeasures._first_index_above(n, α)
            s = sort(Rational{BigInt}.(vec(x)))
            a = Rational{BigInt}(α)
            value = ((k // n - a) * s[k] + sum(s[(k + 1):n]) // n) / (1 - a)
            scale = ((k // n - a) * abs(s[k]) + sum(abs, s[(k + 1):n]) // n) / (1 - a)
            return value, scale
        end
        samples = (
            randn(Xoshiro(41), 200),
            randn(Xoshiro(42), 10_000) .* 1.0e6,
            round.(3 .* randn(Xoshiro(43), 5_000)),                # ties at every crossing
            rand(Xoshiro(44), -5:5, 1_001),
            exp.(2 .* randn(Xoshiro(45), 999)) .- 1,
            reshape(randn(Xoshiro(46), 400), 20, 20),
            Float32.(randn(Xoshiro(47), 300)),
        )
        for x in samples, α in (0.0, nextfloat(0.0), 1 / 3, 0.5, 0.7, prevfloat(0.75))
            value, scale = exact_cte(α, x)
            @test abs(CTE(α)(x) - value) <= 1.0e-14 * scale
        end
        x = randn(Xoshiro(48), 300)
        @test CTE(0.5)([x; Inf]) == Inf
        @test CTE(0.0)([x; -Inf]) == -Inf
        @test isfinite(CTE(0.5)([x; -Inf]))
        @test isnan(CTE(0.0)([x; Inf; -Inf]))
        @test isnan(CTE(0.5)([x; NaN]))
        @test CTE(0.5)(fill(Inf, 300)) == Inf                    # ties at an infinite crossing
        @test CTE(0.5)([fill(-0.0, 150); fill(0.0, 150)]) == 0
    end

end
