@testset "duration and convexity" begin

    @testset "Macaulay weighted sum and allocations" begin
        times = [0.5, 1.0, 2.0, 4.0]
        yields = (
            0.04, FC.Periodic(0.04, 2), FC.Continuous(0.04),
            FM.Yield.Constant(0.04),
            FM.ZeroRateCurve([0.02, 0.03, 0.04, 0.05], times, FM.Spline.Linear()),
        )
        for y in yields, amounts in ([5.0, 5.0, 5.0, 105.0], [-5.0, -5.0, -5.0, -105.0], [-100.0, 5.0, 5.0, 110.0])
            weights = FC.present_value.(y, amounts, times)
            expected = sum(times .* weights) / sum(weights)
            @test duration(Macaulay(), y, amounts, times) ≈ expected
            @test duration(Macaulay(), y, reshape(amounts, :, 1), times) ≈ expected
            @test duration(Macaulay(), y, FC.Cashflow.(amounts, times)) ≈ expected
        end

        amounts = [5.0, 5.0, 5.0, 105.0]
        allocations(y, cfs, ts) = @allocated duration(Macaulay(), y, cfs, ts)
        for y in yields[1:4]
            allocations(y, amounts, times) # warm up each specialization
            @test allocations(y, amounts, times) == 0
        end
        @test_throws DimensionMismatch duration(Macaulay(), 0.04, amounts, times[1:3])
    end

    @testset "a number is the annual effective rate" begin
        # a number is converted to its rate once, and a rate or a curve is left alone
        constant_rate = ActuaryUtilities.FinancialMath._constant_rate
        @test constant_rate(0.05) === FC.Periodic(0.05, 1)
        @test constant_rate(0) === FC.Periodic(0, 1)
        @test constant_rate(FC.Continuous(0.05)) === FC.Continuous(0.05)
        @test constant_rate(FC.Periodic(0.05, 2)) === FC.Periodic(0.05, 2)
        @test constant_rate(sqrt) === sqrt
        cfs = [5.0 + 0.1k for k in 1:30]
        times = collect(1.0:30.0)
        # the duration and convexity kernels receive the rate, before their loop over the payments
        @test first(ActuaryUtilities.FinancialMath._risk_payments(0.05, cfs, times)) === FC.Periodic(0.05, 1)
        # for these yields a number gives the same bits as `Periodic(y, 1)`
        for y in (0.05, 0.0, -0.01, 0), (amounts, ts) in ((cfs, times), ([-100.0, 30.0, 40.0, 50.0], [0.0, 1.0, 2.5, 3.0]), ([10, 10, 110], [1, 2, 3]))
            annual = FC.Periodic(y, 1)
            @test duration(y, amounts, ts) === duration(annual, amounts, ts)
            @test duration(Macaulay(), y, amounts, ts) === duration(Macaulay(), annual, amounts, ts)
            @test duration(DV01(), y, amounts, ts) === duration(DV01(), annual, amounts, ts)
            @test convexity(y, amounts, ts) === convexity(annual, amounts, ts)
            @test all(map(===, present_values(y, amounts, ts), present_values(annual, amounts, ts)))
            @test breakeven(y, amounts, ts) === breakeven(annual, amounts, ts)
            # and as the per-payment discount factors of the number give
            @test present_values(y, amounts, ts)[1] ≈ sum(amounts .* FC.discount.(y, ts))
            @test spread(0.04, y, amounts, ts) === spread(0.04, annual, amounts, ts)
        end
        # the derivative in the yield is still taken in the number, a dual converted with its partials
        price(y) = sum(cfs ./ (1 + y) .^ times)
        @test duration(0.05, cfs, times) ≈ -ForwardDiff.derivative(price, 0.05) / price(0.05)
        @test ForwardDiff.derivative(y -> present_values(y, cfs, times)[1], 0.05) ≈ ForwardDiff.derivative(price, 0.05) rtol = 1.0e-12
        @test ForwardDiff.derivative(y -> FC.rate(spread(0.04, y, cfs, times)), 0.05) ≈ 1 rtol = 1.0e-10
    end

    # per issue #74
    @testset "generators" begin
        g = (10 for t in 1:10)
        v = collect(g)
        i = FM.Yield.Constant(0.04)
        @test duration(0.04, g) ≈ duration(0.04, v)
        @test duration(i, g) ≈ duration(i, v)
        @test convexity(0.04, g) ≈ convexity(0.04, v)
    end

    @testset "wikipedia example" begin
        times = [0.5, 1, 1.5, 2]
        cfs = [10, 10, 10, 110]
        cfo = FC.Cashflow.(cfs, times)
        V = present_value(0.04, cfs, times)

        @test duration(Macaulay(), 0.04, cfs, times) ≈ 1.777570320376649
        @test duration(Modified(), 0.04, cfs, times) ≈ 1.777570320376649 / (1 + 0.04)
        @test duration(0.04, cfs, times) ≈ 1.777570320376649 / (1 + 0.04)

        @test duration(Macaulay(), 0.04, cfo) ≈ 1.777570320376649
        @test duration(Modified(), 0.04, cfo) ≈ 1.777570320376649 / (1 + 0.04)
        @test duration(0.04, cfo) ≈ 1.777570320376649 / (1 + 0.04)

        # wikipedia example defines DV01 as a per point change, but industry practice is per basis point. Ref Issue #96
        @test duration(DV01(), 0.04, cfs, times) ≈ 1.777570320376649 / (1 + 0.04) * V / 10000
        @test duration(DV01(), 0.04, cfo) ≈ 1.777570320376649 / (1 + 0.04) * V / 10000

        # test with a Rate
        r = FC.Periodic(0.04, 1)
        @test duration(Macaulay(), r, cfs, times) ≈ 1.777570320376649
        @test duration(Modified(), r, cfs, times) ≈ 1.777570320376649 / (1 + 0.04)
        @test duration(r, cfs, times) ≈ 1.777570320376649 / (1 + 0.04)
        @test duration(DV01(), r, cfs, times) ≈ 1.777570320376649 / (1 + 0.04) * V / 10000

        # Macaulay duration: genuinely mixed-sign cashflows use signed PVs.
        # For [-100, 110] at t = [1, 2], the signed-PV ratio is exactly 58/3.
        @test duration(Macaulay(), 0.04, [-100.0, 110.0], [1.0, 2.0]) ≈ 58 / 3

        #test without times
        r = FC.Periodic(0.04, 1)
        @test duration(Macaulay(), r, cfs) ≈ duration(Macaulay(), r, cfs, 1:4)
        @test duration(Modified(), r, cfs) ≈ duration(Modified(), r, cfs, 1:4)
        @test duration(r, cfs) ≈ duration(r, cfs, 1:4)
        @test duration(DV01(), r, cfs) ≈ duration(DV01(), r, cfs, 1:4)

        # FM v5 CompositeYield operates in continuous zero-rate space,
        # so bump-and-reprice gives continuous modified duration (= Macaulay duration)
        @test duration(FM.Yield.Constant(0.04), cfs, times) ≈ 1.777570320376649
        @test duration(FM.Yield.Constant(0.04), -1 .* cfs, times) ≈ 1.777570320376649 atol = 0.00001
        @test duration(FM.fit(FM.Spline.Linear(), FM.ForwardYield([0.04, 0.04]), FM.Fit.Bootstrap()), cfs, times) ≈ 1.777570320376649 atol = 0.00001

        # test that dispatch resolves the ambiguity between duration(FM.Yield,vec) and duration(FM.Yield, function)
        @test duration(FM.Yield.Constant(0.03), cfs) > 0
        @test convexity(FM.Yield.Constant(0.03), cfs) > 0
    end

    @testset "finpipe example" begin
        # from https://www.finpipe.com/duration-macaulay-and-modified-duration-convexity/

        cfs = zeros(10) .+ 3.75
        cfs[10] += 100

        times = 0.5:0.5:5.0
        int = (1 + 0.075 / 2)^2 - 1 # convert bond yield to effective yield

        @test isapprox(present_value(int, cfs, times), 100.0, atol = 1.0e-2)
        @test isapprox(duration(Macaulay(), int, cfs, times), 4.26, atol = 1.0e-2)
    end

    @testset "Primer example" begin
        # from https://math.illinoisstate.edu/krzysio/Primer.pdf
        # the duration tests are commented out because I think the paper is wrong on the duration?
        cfs = [0, 0, 0, 0, 1.0e6]
        times = 1:5
        cfo = FC.Cashflow.(cfs, times)

        @test isapprox(present_value(0.04, cfs, times), 821927.11, atol = 1.0e-2)
        # @test isapprox(duration(0.04,cfs,times),4.76190476,atol=1e-6)
        @test isapprox(convexity(0.04, cfs, times), 27.7366864, atol = 1.0e-6)
        @test isapprox(convexity(0.04, cfs), 27.7366864, atol = 1.0e-6)
        @test isapprox(convexity(0.04, cfo), 27.7366864, atol = 1.0e-6)

        # the same, but with a functional argument
        value(i) = present_value(i, cfs, times)
        # @test isapprox(duration(value,0.04),4.76190476,atol=1e-6)
        @test isapprox(convexity(value, 0.04), 27.7366864, atol = 1.0e-6)
    end

    @testset "Quantlib" begin
        # https://mhittesdorf.wordpress.com/2013/03/12/introduction-to-quantlib-duration-and-convexity/
        cfs = [5, 5, 105]
        times = 1:3
        @test present_value(0.03, cfs, times) ≈ 105.6572227097894
        @test duration(Macaulay(), 0.03, cfs, times) ≈ 2.863504670671131
        @test duration(0.03, cfs, times) ≈ 2.780101622010806
        @test convexity(0.03, cfs, times) ≈ 10.62580548268594

        # test omitting the times argument
        @test duration(Macaulay(), 0.03, cfs) ≈ 2.863504670671131
        @test duration(0.03, cfs) ≈ 2.780101622010806
        @test convexity(0.03, cfs) ≈ 10.62580548268594


        # test a single matrix dimension
        cfs = [
            5 0 0
            0 5 105
        ]

        @test duration(0.03, sum(cfs, dims = 1), times) ≈ 2.780101622010806

        cfs = [
            5 0
            5 0
            0 105
        ]

        @test duration(0.03, sum(cfs, dims = 2), times) ≈ 2.780101622010806

        @test duration(Macaulay(), 0.03, sum(cfs, dims = 2), times) ≈ 2.863504670671131

    end
end

@testset "IR01 and CS01" begin
    # Fixed cashflows discounted at base + credit have one exposure, the combined curve's DV01;
    # the callback forms measure each curve's role.
    cfs = [10, 10, 10, 110]
    times = [0.5, 1, 1.5, 2]
    rates = [0.01, 0.02, 0.03, 0.04]
    mats = [1, 2, 3, 5]
    for base in (FM.Yield.Constant(0.03), FM.fit(FM.Spline.Linear(), FM.CMTYield.(rates, mats), FM.Fit.Bootstrap()))
        credit = FM.Yield.Constant(FC.Periodic(0.02, 1))
        fixed(b, c) = FC.pv(b + c, cfs, times)
        dv01 = duration(DV01(), base + credit, cfs, times)
        @test dv01 > 0
        @test duration(fixed, IR01(), base, credit) ≈ dv01 rtol = 1.0e-12
        @test duration(fixed, CS01(), base, credit) ≈ dv01 rtol = 1.0e-12
        @test duration(DV01(), base + credit, FC.Cashflow.(cfs, times)) ≈ dv01 rtol = 1.0e-14
    end
    @test duration(DV01(), 0.03 + 0.02, [5, 5, 5, 105]) ≈ duration(DV01(), 0.05, [5, 5, 5, 105], 1:4)
    # The fixed-cashflow IR01 and CS01 forms are removed.
    @test_throws MethodError duration(IR01(), 0.03, 0.02, cfs, times)
    @test_throws MethodError duration(CS01(), FM.Yield.Constant(0.03), FM.Yield.Constant(0.02), cfs)
end

@testset "do-block with AbstractYieldModel" begin
    c = FM.Yield.Constant(0.04)
    cfs = [5, 5, 5, 105]
    times = 1:4

    # duration with do-block (function-first argument order)
    d = duration(c) do i
        pv(i, cfs, times)
    end
    @test d ≈ duration(c, cfs, times)

    # convexity with do-block
    cv = convexity(c) do i
        pv(i, cfs, times)
    end
    @test cv ≈ convexity(c, cfs, times)
    @test cv ≈ convexity(FC.Continuous(log1p(0.04)), cfs, times)
end

@testset "Scalar do-block on ZRC uses continuous curve shocks" begin
    # No-tenor do-block calls use the same continuous-zero parallel shift as
    # the cashflow and key-rate APIs.
    rates = [0.04, 0.04, 0.04, 0.04, 0.04]
    tenors = [1.0, 2.0, 3.0, 4.0, 5.0]
    zrc = FM.ZeroRateCurve(rates, tenors, FM.Spline.Linear())
    cfs = [5.0, 5.0, 5.0, 5.0, 105.0]
    times = [1.0, 2.0, 3.0, 4.0, 5.0]

    vf_dur = duration(zrc) do curve
        sum(cf * curve(t) for (cf, t) in zip(cfs, times))
    end
    @test vf_dur isa Real
    @test vf_dur ≈ duration(zrc, cfs, times) atol = 1.0e-12
    @test vf_dur ≈ sum(duration(KeyRates(tenors), zrc, cfs, times)) atol = 1.0e-12

    vf_conv = convexity(zrc) do curve
        sum(cf * curve(t) for (cf, t) in zip(cfs, times))
    end
    @test vf_conv isa Real
    @test vf_conv ≈ convexity(zrc, cfs, times) atol = 1.0e-12
    @test vf_conv ≈ sum(convexity(KeyRates(tenors), zrc, cfs, times)) atol = 1.0e-10
end
