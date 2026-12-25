@testset "atoms of laws built from other laws" begin
    # The outcomes and probabilities of each law, listed from the law it is built from. The infinite
    # ones are listed as far as 60, beyond which less than 1e-40 of Poisson(3) is left.
    P, B = Poisson(3.0), Binomial(10, 0.3)
    k, n = 0:60, 0:10
    p, b = pdf.(P, k), pdf.(B, n)
    within(xs, ps, lo, hi) = (keep = lo .<= xs .<= hi; (xs[keep], ps[keep] ./ sum(ps[keep])))
    cases = [
        (0.8 * B, 0.8 .* n, b),
        (-0.3 * B + 7.1, 7.1 .- 0.3 .* n, b),
        (0.1 * DiscreteUniform(1, 30), 0.1 .* (1:30), fill(1 / 30, 30)),
        (censored(P; upper = 1.5), min.(k, 1.5), p),
        (censored(P, 0.5, 3.7), clamp.(k, 0.5, 3.7), p),
        (censored(B; lower = 1.5), max.(n, 1.5), b),
        (censored(0.8 * B; upper = 5), min.(0.8 .* n, 5), b),
        (censored(0.1 * P; upper = 0.3), min.(0.1 .* k, 0.3), p),
        (censored(-0.5 * P; lower = -2.2), max.(-0.5 .* k, -2.2), p),
        (truncated(0.5 * P; upper = 3.2), within(0.5 .* k, p, -Inf, 3.2)...),
        (truncated(0.8 * B, 1, 5), within(0.8 .* n, b, 1, 5)...),
        (truncated(P; upper = 2.5), within(k, p, -Inf, 2.5)...),
        (truncated(DiscreteNonParametric([0.5, 1.7, 3.0], [0.2, 0.5, 0.3]); upper = 2), [0.5, 1.7], [2 / 7, 5 / 7]),
        (censored(truncated(P; lower = 1); upper = 4.5), (within(k, p, 1, Inf) |> ((x, q),) -> (min.(x, 4.5), q))...),
        (truncated(censored(P; lower = 2); upper = 5), within(max.(k, 2), p, -Inf, 5)...),
        (0.5 * censored(P; upper = 1.5) + 1, 1 .+ 0.5 .* min.(k, 1.5), p),
        (MixtureModel([0.8 * B, Dirac(0.0)], [0.4, 0.6]), [0.8 .* n; 0.0], [0.4 .* b; 0.6]),
        (censored(MixtureModel([P, B], [0.4, 0.6]); upper = 2.5), min.([k; n], 2.5), [0.4 .* p; 0.6 .* b]),
    ]
    for (d, xs, ps) in cases
        # equal outcomes joined, so that the listed law is an ordinary discrete law
        values = sort(unique(xs))
        listed = DiscreteNonParametric(float.(values), [sum(ps[xs .== v]) for v in values])
        for rm in (RiskMeasures.Expectation(), CTE(0.7), WangTransform(0.8), ProportionalHazard(2))
            @test rm(d) ≈ rm(listed) rtol = 1.0e-10
        end
        @test wasserstein(d, listed) <= 1.0e-7
    end
    # a law with infinitely many outcomes has no list
    @test isnothing(ActuaryUtilities.AtomicMeasures.finite_atoms(0.5 * P))
end
