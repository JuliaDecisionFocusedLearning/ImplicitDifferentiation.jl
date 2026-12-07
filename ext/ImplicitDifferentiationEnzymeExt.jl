module ImplicitDifferentiationEnzymeExt

using ADTypes: AutoEnzyme
using EnzymeCore:
    BatchDuplicated,
    BatchDuplicatedNoNeed,
    Const,
    Duplicated,
    DuplicatedNoNeed,
    Forward,
    Reverse,
    make_zero,
    set_runtime_activity,
    set_strong_zero
using EnzymeCore.EnzymeRules: EnzymeRules, FwdConfig, RevConfig, overwritten, strong_zero
using ImplicitDifferentiation:
    ImplicitFunction,
    ImplicitFunctionPreparation,
    build_A,
    build_Aᵀ,
    build_B,
    build_Bᵀ,
    needs_adjoint,
    solve_batch

const AnyDuplicated = Union{
    Duplicated,BatchDuplicated,DuplicatedNoNeed,BatchDuplicatedNoNeed
}

# Enzyme requires shadows to have the same (inferrable) type as their primal, but linear
# solvers may return another array type (e.g. `A \ b` gives a `Vector` for a
# `ComponentVector`) or be type-unstable (e.g. when the inner Jacobian is).
function shadow_like(y::Y, dy) where {Y}
    return (dy isa Y ? dy : copyto!(make_zero(y), dy))::Y
end

# Tangents of `x` as a tuple, whatever the batch width.
tangents(x::Union{Duplicated,DuplicatedNoNeed}) = (x.dval,)
tangents(x::Union{BatchDuplicated,BatchDuplicatedNoNeed}) = x.dval

# The inner backends differentiating the conditions inherit the strong zero setting of the
# outer config (a type parameter, so the result is inferrable). Runtime activity is always
# enabled, because the `Constant` contexts of DifferentiationInterface often require it:
# without it, even outer modes without runtime activity would fail.
function inner_backends(config::Union{FwdConfig,RevConfig})
    sz = strong_zero(config)
    forward_mode = set_runtime_activity(sz ? set_strong_zero(Forward) : Forward)
    reverse_mode = set_runtime_activity(sz ? set_strong_zero(Reverse) : Reverse)
    return (
        AutoEnzyme(; mode=forward_mode, function_annotation=Const),
        AutoEnzyme(; mode=reverse_mode, function_annotation=Const),
    )
end

# Enzyme checks the return type of the rules against the primal type `T` it inferred for the
# call, which is given by the return activity `RA` as `eltype(RA)`. When the solver is not
# type-stable, `T` is abstract (e.g. `Tuple{Any,Nothing}`) and the values computed inside
# the rule may be inferred differently, so we annotate them with `T` explicitly.
# Going through a `Ref{T}` makes the inferred type exactly `T`, as Enzyme requires.
as_type(::Type{T}, x) where {T} = Ref{T}(x)[]

as_types(::Type{T}, xs::NTuple{W}) where {T,W} = ntuple(i -> as_type(T, xs[i]), Val(W))

# Batched rules whose primal type `T` is not concrete make Enzyme fail during compilation,
# and even crash the Julia process in forward mode (EnzymeAD/Enzyme.jl#4092). We throw an
# error instead. Since `W` and `T` are type parameters, the check is resolved at compile time.
function check_batched_type_stability(::Val{W}, ::Type{T}) where {W,T}
    if W > 1 && !isconcretetype(T)
        throw(
            ArgumentError(
                "Batched Enzyme modes (width $W > 1) require a type-stable solver, but the output type of the `ImplicitFunction` is inferred as `$T`. Make the solver type-stable or differentiate with a width of 1. See https://github.com/EnzymeAD/Enzyme.jl/issues/4092.",
            ),
        )
    end
    return nothing
end

## Forward

# The expected return type is given by `EnzymeRules.forward_rule_return_type`. Dispatching
# on the config type parameters rather than branching at runtime keeps it concrete.
# These parameters are documented in the docstring of `FwdConfig`: they are
# `FwdConfig{NeedsPrimal,NeedsShadow,Width,RuntimeActivity,StrongZero}`.
function forward_return(::FwdConfig{true,true,1}, ::Type{T}, primal, shadows) where {T}
    return Duplicated{T}(primal, only(shadows))
end
function forward_return(::FwdConfig{true,true,W}, ::Type{T}, primal, shadows) where {T,W}
    return BatchDuplicated{T,W}(primal, shadows)
end
function forward_return(::FwdConfig{false,true,1}, ::Type{T}, primal, shadows) where {T}
    return as_type(T, only(shadows))
end
function forward_return(::FwdConfig{false,true}, ::Type{T}, primal, shadows) where {T}
    return as_types(T, shadows)
end
function forward_return(::FwdConfig{true,false}, ::Type{T}, primal, shadows) where {T}
    return as_type(T, primal)
end
forward_return(::FwdConfig{false,false}, ::Type, primal, shadows) = nothing

# One zero shadow of the output `(y, z)` per batch direction.
zero_shadows(y, z, ::Val{W}) where {W} = ntuple(_ -> (make_zero(y), make_zero(z)), Val(W))

forward_shadows(::FwdConfig{<:Any,false}, implicit, x, y, z, args) = nothing

# Enzyme may call the rule with a constant `x` (e.g. when the output is unused).
function forward_shadows(
    ::FwdConfig{<:Any,true,W}, implicit, x::Const, y, z, args
) where {W}
    return zero_shadows(y, z, Val(W))
end

function forward_shadows(
    config::FwdConfig{<:Any,true,W}, implicit, x::AnyDuplicated, y, z, args
) where {W}
    (; conditions, linear_solver) = implicit
    c = conditions(x.val, y, z, args...)
    y0 = zero(y)
    forward_backend, reverse_backend = inner_backends(config)
    prep = ImplicitFunctionPreparation(eltype(x.val))
    A = build_A(implicit, prep, x.val, y, z, c, args...; suggested_backend=forward_backend)
    B = build_B(
        implicit,
        prep,
        x.val,
        y,
        z,
        c,
        args...;
        suggested_backend=forward_backend,
        batchsize=Val(W),
    )
    Aᵀ = if needs_adjoint(linear_solver)
        build_Aᵀ(implicit, prep, x.val, y, z, c, args...; suggested_backend=reverse_backend)
    else
        nothing
    end
    dC = B(tangents(x))  # single batched pushforward
    dY = solve_batch(linear_solver, A, Aᵀ, map(-, dC), map(Returns(y0), dC))
    return map(dY) do dₖy
        return (shadow_like(y, dₖy), make_zero(z))
    end
end

function EnzymeRules.forward(
    config::FwdConfig,
    implicit::Const{<:ImplicitFunction},
    ::Type{RA},
    x::Union{Const,AnyDuplicated},
    args::Vararg{Const,N},
) where {RA<:Union{Const,AnyDuplicated},N}
    check_batched_type_stability(Val(EnzymeRules.width(config)), eltype(RA))
    implicit = implicit.val
    args = map(a -> a.val, args)
    y, z = implicit(x.val, args...)
    shadows = forward_shadows(config, implicit, x, y, z, args)
    return forward_return(config, eltype(RA), (y, z), shadows)
end

## Reverse

function EnzymeRules.augmented_primal(
    config::RevConfig,
    implicit::Const{<:ImplicitFunction},
    ::Type{RA},
    x::Union{Const,AnyDuplicated},
    args::Vararg{Const,N},
) where {RA<:Union{Const,AnyDuplicated},N}
    check_batched_type_stability(Val(EnzymeRules.width(config)), eltype(RA))
    implicit = implicit.val
    args = map(a -> a.val, args)
    y, z = implicit(x.val, args...)
    primal = EnzymeRules.needs_primal(config) ? (y, z) : nothing
    shadow, tape = augmented_shadow_and_tape(config, implicit, x, y, z, args)
    return augmented_return(config, eltype(RA), primal, shadow, tape)
end

function augmented_shadow_and_tape(::RevConfig{<:Any,false}, implicit, x, y, z, args)
    return nothing, nothing
end

# With a constant `x`, there is nothing to pull back.
function augmented_shadow_and_tape(
    config::RevConfig{<:Any,true,W}, implicit, x::Const, y, z, args
) where {W}
    return batch_shadow(config, zero_shadows(y, z, Val(W))), nothing
end

# Type parameters of `RevConfig`, as documented in its docstring:
# `RevConfig{NeedsPrimal,NeedsShadow,Width,Overwritten,RuntimeActivity,StrongZero}`.
function augmented_shadow_and_tape(
    config::RevConfig{<:Any,true,W}, implicit, x::AnyDuplicated, y, z, args
) where {W}
    shadows = zero_shadows(y, z, Val(W))
    # the pullback captures `x`, `y` and `args`, which may be mutated before the reverse pass
    # (`overwritten(config)` starts with the function itself, then `x`, then `args`)
    ow = overwritten(config)
    x_tape = ow[2] ? copy(x.val) : x.val
    args_tape = ntuple(i -> ow[i + 2] ? deepcopy(args[i]) : args[i], Val(length(args)))
    pullback = build_pullback(config, implicit, x_tape, copy(y), z, args_tape)
    return batch_shadow(config, shadows), (; pullback, shadows)
end

batch_shadow(::RevConfig{<:Any,<:Any,1}, shadows) = only(shadows)
batch_shadow(::RevConfig, shadows) = shadows

# The expected return type is given by `EnzymeRules.augmented_rule_return_type`.
function augmented_return(
    config::RevConfig{P,S,W}, ::Type{T}, primal, shadow, tape
) where {P,S,W,T}
    PT = P ? T : Nothing
    ST = S ? (W == 1 ? T : NTuple{W,T}) : Nothing
    return EnzymeRules.AugmentedReturn{PT,ST}(primal, shadow, tape)
end

function build_pullback(config, implicit, x, y, z, args)
    (; conditions, linear_solver) = implicit
    c = conditions(x, y, z, args...)
    c0 = zero(c)
    forward_backend, reverse_backend = inner_backends(config)
    prep = ImplicitFunctionPreparation(eltype(x))
    Aᵀ = build_Aᵀ(implicit, prep, x, y, z, c, args...; suggested_backend=reverse_backend)
    Bᵀ = build_Bᵀ(implicit, prep, x, y, z, c, args...; suggested_backend=reverse_backend)
    A = if needs_adjoint(linear_solver)
        build_A(implicit, prep, x, y, z, c, args...; suggested_backend=forward_backend)
    else
        nothing
    end
    # pullback for a tuple of output cotangents
    return function (dY::Tuple)
        dC = solve_batch(linear_solver, Aᵀ, A, map(-, dY), map(Returns(c0), dY))
        return map(Bᵀ, dC)
    end
end

function EnzymeRules.reverse(
    config::RevConfig,
    ::Const{<:ImplicitFunction},
    ::Type{<:Union{Const,AnyDuplicated}},
    tape,
    x::Union{Const,AnyDuplicated},
    ::Vararg{Const,N},
) where {N}
    if !isnothing(tape)
        (; pullback, shadows) = tape
        # the byproduct `z` is treated as a constant, so its shadow `dₖz` is ignored
        # (unlike ChainRules, Enzyme has no way to mark it as not implemented)
        dY = map(first, shadows)
        foreach(tangents(x), pullback(dY), dY) do dₖx, dₖx_contrib, dₖy
            dₖx .+= dₖx_contrib
            # the output shadow has been consumed, reset it to zero
            fill!(dₖy, zero(eltype(dₖy)))
            return nothing
        end
    end
    return (nothing, ntuple(Returns(nothing), Val(N))...)
end

end # module
