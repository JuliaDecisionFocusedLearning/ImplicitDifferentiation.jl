# # Custom solvers

#=
We demonstrate how to plug your own linear solver into an `ImplicitFunction`.
=#

using ForwardDiff
using ImplicitDifferentiation
using Krylov: lsmr
using LinearMaps: LinearMap
using Test  #src
using Zygote

# ## Problem

#=
We consider the componentwise square root, defined by the conditions $y^2 - x = 0$.
To make things more interesting, we duplicate these conditions (with a different scaling), which leads to an overdetermined system.
=#

forward(x) = sqrt.(x), nothing

function conditions(x, y, z)
    c = y .^ 2 .- x
    return vcat(vec(c), 2 .* vec(c))
end;

# The input `x` will be a matrix.

x = [1.0 2.0; 3.0 4.0; 5.0 6.0];
J_true = ForwardDiff.jacobian(first ∘ forward, x);

# ## Plain function

#=
The simplest custom solver is a function with signature `(A, Aᵀ, b, x0) -> x`.
With a [`MatrixRepresentation`](@ref), `A` is an actual matrix acting on vectors, so we can use backslash, which solves the least-squares problem here.
Since `b` and `x0` may be arrays of any shape, we flatten the right-hand side and reshape the solution.
=#

backslash_solver(A, Aᵀ, b, x0) = reshape(A \ vec(b), size(x0))

implicit_backslash = ImplicitFunction(
    forward,
    conditions;
    linear_solver=backslash_solver,
    representation=MatrixRepresentation(),
);

# It works with both ForwardDiff.jl and Zygote.jl.

ForwardDiff.jacobian(first ∘ implicit_backslash, x)
@test ForwardDiff.jacobian(first ∘ implicit_backslash, x) ≈ J_true  #src

#-

Zygote.jacobian(first ∘ implicit_backslash, x)[1]
@test Zygote.jacobian(first ∘ implicit_backslash, x)[1] ≈ J_true  #src

# ## Iterative least-squares solver

#=
To define a solver with more features, implement [`ImplicitDifferentiation.solve`](@ref) for a new type.
Here we use `lsmr` from [Krylov.jl](https://github.com/JuliaSmoothOptimizers/Krylov.jl), which requires the transpose of `A`: we ask for it with [`ImplicitDifferentiation.needs_adjoint`](@ref).
=#

struct LSMRSolver end

ImplicitDifferentiation.needs_adjoint(::LSMRSolver) = true

#=
With the default [`OperatorRepresentation`](@ref), `A` and `Aᵀ` are not matrices but callables acting on arrays.
Krylov.jl expects an operator acting on vectors through `mul!`, so we wrap them with [LinearMaps.jl](https://github.com/JuliaLinearAlgebra/LinearMaps.jl), combined with `vec` and `reshape`.
=#

function ImplicitDifferentiation.solve(::LSMRSolver, A, Aᵀ, b, x0)
    op = LinearMap{eltype(b)}(
        v -> vec(A(reshape(v, size(x0)))),  # A acts on arrays shaped like x0
        w -> vec(Aᵀ(reshape(w, size(b)))),  # Aᵀ acts on arrays shaped like b
        length(b),
        length(x0),
    )
    x, stats = lsmr(op, vec(b))
    return reshape(x, size(x0))
end

implicit_lsmr = ImplicitFunction(forward, conditions; linear_solver=LSMRSolver());

# This solver works too.

ForwardDiff.jacobian(first ∘ implicit_lsmr, x)
@test ForwardDiff.jacobian(first ∘ implicit_lsmr, x) ≈ J_true  #src

#-

Zygote.jacobian(first ∘ implicit_lsmr, x)[1]
@test Zygote.jacobian(first ∘ implicit_lsmr, x)[1] ≈ J_true  #src

#=
Other packages providing linear solvers can be wrapped in a similar way, see the FAQ for suggestions.
=#
