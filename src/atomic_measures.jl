module AtomicMeasures

import ..Distributions

# Shared sorted, normalized atoms for exact risk and transport calculations.
struct FiniteAtoms{X, P}
    values::X
    probabilities::P
    function FiniteAtoms(xs, ps)
        length(xs) == length(ps) || throw(DimensionMismatch("atoms and probabilities must have equal length"))
        all(p -> isfinite(p) && p >= 0, ps) || throw(ArgumentError("atom probabilities must be finite and nonnegative"))
        total = sum(ps)
        (isfinite(total) && total > 0) || throw(ArgumentError("atom probabilities must have a positive finite sum, got $total"))
        order = sortperm(xs)
        filter!(i -> !iszero(ps[i]), order)
        values = xs[order]
        probabilities = ps[order] ./ total
        return new{typeof(values), typeof(probabilities)}(values, probabilities)
    end
end

finite_atoms(d) = nothing
function finite_atoms(d::Distributions.DiscreteUnivariateDistribution)
    # Atom count can be finite even when the support contains infinity.
    (d isa Union{Distributions.DiscreteNonParametric, Distributions.Dirac} || Distributions.hasfinitesupport(d)) || return nothing
    xs = collect(Distributions.support(d))
    return FiniteAtoms(xs, Distributions.pdf.(d, xs))
end
# A law built from another takes the atoms of that law. Its own `support` and `pdf` cannot be used:
# `pdf(0.8 * Binomial(10, 0.3), x)` divides the outcome x = 0.8k by 0.8 again and is zero where that
# rounds off the integer k, and the `support` of a law with a limit of 1.5 rounds the limit to 2.
const BuiltFromDiscrete = Union{
    Distributions.LocationScale{<:Real, Distributions.Discrete},
    Distributions.Truncated{<:Distributions.UnivariateDistribution, Distributions.Discrete},
    Distributions.Censored{<:Distributions.UnivariateDistribution, Distributions.Discrete},
    Distributions.UnivariateMixture{Distributions.Discrete},
}
function finite_atoms(d::BuiltFromDiscrete)
    Distributions.hasfinitesupport(d) || return nothing
    xs, ps, _, _ = _atoms_within(d, -Inf, Inf)
    return FiniteAtoms(xs, ps)
end

# The atoms in [lo, hi] and their probabilities, then the probability below `lo` and above `hi`.
function _atoms_within(d::Distributions.DiscreteUnivariateDistribution, lo, hi)
    if d isa Distributions.DiscreteNonParametric || Distributions.hasfinitesupport(d)
        xs = collect(Distributions.support(d))
        ps = Distributions.pdf.(d, xs)
        below, above = xs .< lo, xs .> hi
        inside = .!(below .| above)
        return xs[inside], ps[inside], sum(ps[below]), sum(ps[above])
    end
    # an integer-valued law without a bound on one side, where the window has one
    xs = ceil(Int, max(lo, minimum(d))):floor(Int, min(hi, maximum(d)))
    return collect(xs), Distributions.pdf.(d, xs), Distributions.cdf(d, first(xs) - 1), Distributions.ccdf(d, last(xs))
end
function _atoms_within(d::Distributions.LocationScale, lo, hi)
    a, b = (lo - d.μ) / d.σ, (hi - d.μ) / d.σ
    xs, ps, below, above = _atoms_within(d.ρ, min(a, b), max(a, b))
    return d.μ .+ d.σ .* xs, ps, (d.σ > 0 ? (below, above) : (above, below))...
end
function _atoms_within(d::Distributions.Truncated, lo, hi)
    xs, ps, below, above = _atoms_within(d.untruncated, max(lo, something(d.lower, -Inf)), min(hi, something(d.upper, Inf)))
    return xs, ps ./ d.tp, max(below - d.lcdf, 0) / d.tp, max(above - (1 - d.ucdf), 0) / d.tp
end
function _atoms_within(d::Distributions.Censored, lo, hi)
    lower, upper = something(d.lower, -Inf), something(d.upper, Inf)
    xs, ps, below, above = _atoms_within(d.uncensored, max(lo, lower), min(hi, upper))
    # what lies beyond a limit of the law sits on the limit
    if !isnothing(d.lower) && lo <= lower
        xs, ps, below = [d.lower; xs], [below; ps], zero(below)
    end
    if !isnothing(d.upper) && upper <= hi
        xs, ps, above = [xs; d.upper], [ps; above], zero(above)
    end
    return xs, ps, below, above
end
function _atoms_within(d::Distributions.UnivariateMixture, lo, hi)
    parts = [(w, _atoms_within(c, lo, hi)) for (w, c) in zip(Distributions.probs(d), Distributions.components(d))]
    return reduce(vcat, [xs for (_, (xs, _, _, _)) in parts]), reduce(vcat, [w .* ps for (w, (_, ps, _, _)) in parts]),
        sum(w * below for (w, (_, _, below, _)) in parts), sum(w * above for (w, (_, _, _, above)) in parts)
end
function finite_atoms(xs::AbstractVector{<:Real})
    isempty(xs) && throw(ArgumentError("an empirical measure needs at least one observation"))
    # Rational ranks preserve exact i/n breakpoints, even for unequal samples.
    return FiniteAtoms(collect(xs), fill(1 // length(xs), length(xs)))
end

function probability_breaks(atoms::FiniteAtoms)
    breaks = cumsum(atoms.probabilities)
    clamp!(breaks, zero(eltype(breaks)), one(eltype(breaks)))
    breaks[end] = one(eltype(breaks))
    return breaks
end

end
