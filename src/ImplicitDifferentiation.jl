"""
    ImplicitDifferentiation

A Julia package for automatic differentiation of implicit functions.

Its main export is the type [`ImplicitFunction`](@ref).
"""
module ImplicitDifferentiation

using ADTypes:
    ADTypes, AbstractADType, AbstractMode, ForwardMode, ReverseMode, ForwardOrReverseMode
using DifferentiationInterface:
    Constant,
    jacobian,
    prepare_jacobian,
    prepare_pullback,
    prepare_pullback_same_point,
    prepare_pushforward,
    prepare_pushforward_same_point,
    pullback,
    pushforward
using KrylovKit: linsolve, lssolve
using LinearAlgebra: Factorization, factorize

include("utils.jl")
include("settings.jl")
include("implicit_function.jl")
include("preparation.jl")
include("execution.jl")
include("callable.jl")

export MatrixRepresentation, OperatorRepresentation
export AbstractSolver,
    IterativeLinearSolver, IterativeLeastSquaresSolver, DirectLinearSolver
export ImplicitFunction

@static if VERSION >= v"1.11"
    eval(Meta.parse("public solve, solve_batch, needs_adjoint, prepare_operator"))
end

end
