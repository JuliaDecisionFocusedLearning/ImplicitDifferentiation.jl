## Linear solver

"""
    AbstractSolver

Optional abstract supertype for the linear solvers provided by this package.

Custom solvers do not need to subtype `AbstractSolver`: any object implementing [`ImplicitDifferentiation.solve`](@ref) can be passed as the `linear_solver` of an [`ImplicitFunction`](@ref).

# Implementations

- [`DirectLinearSolver`](@ref)
- [`IterativeLinearSolver`](@ref)
- [`IterativeLeastSquaresSolver`](@ref)
"""
abstract type AbstractSolver end

"""
    solve(linear_solver, A, Aᵀ, b, x0)

Return a solution `x` of the linear system `A * x = b` (or of the least-squares problem `min ‖A * x - b‖`), possibly starting from the initial guess `x0`.

This is the only function a custom `linear_solver` needs to implement, and no subtyping is required.
The default method calls `linear_solver(A, Aᵀ, b, x0)`, so a plain function can be used as a linear solver.

# Arguments

- `A`: the matrix of the system, represented according to the `representation` of the [`ImplicitFunction`](@ref).
  - With [`MatrixRepresentation`](@ref), `A` is an `AbstractMatrix` (or whatever [`ImplicitDifferentiation.prepare_operator`](@ref) returns).
  - With [`OperatorRepresentation`](@ref), `A` is a callable `v -> A * v` acting on arrays shaped like `x0`.
- `Aᵀ`: the transpose of `A`, in the same representation, if [`ImplicitDifferentiation.needs_adjoint`](@ref) returns `true`. Otherwise, `Aᵀ === nothing`.
- `b`: the right-hand side, an array with the same shape as the conditions.
- `x0`: an initial guess for the solution, an array with the same shape as the output `y`.

!!! note
    In reverse mode, the system to solve is transposed: `A` and `Aᵀ` swap roles.
    Implementations do not need to handle this distinction.

# Optional methods

- [`ImplicitDifferentiation.needs_adjoint`](@ref)
- [`ImplicitDifferentiation.prepare_operator`](@ref)
- [`ImplicitDifferentiation.solve_batch`](@ref)

# Example

```julia
struct MyDenseSolver end

ImplicitDifferentiation.solve(::MyDenseSolver, A, Aᵀ, b, x0) = A \\ b

implicit = ImplicitFunction(
    forward,
    conditions;
    linear_solver=MyDenseSolver(),
    representation=MatrixRepresentation(),
)
```
"""
solve(linear_solver, A, Aᵀ, b, x0) = linear_solver(A, Aᵀ, b, x0)

"""
    needs_adjoint(linear_solver)::Bool

Return `true` if [`ImplicitDifferentiation.solve`](@ref) needs the transpose `Aᵀ` in addition to `A`, which is the case for most least-squares solvers.

Defaults to `false`, in which case the transpose is never computed and `Aᵀ === nothing` is passed.
"""
needs_adjoint(linear_solver) = false

"""
    prepare_operator(linear_solver, A)

Return a version of `A` to be passed to [`ImplicitDifferentiation.solve`](@ref), for instance a factorization.

This function is called once per differentiated call of the [`ImplicitFunction`](@ref), before any linear solve, on both `A` and `Aᵀ` (when they are built).
Defaults to returning `A` unchanged.
"""
prepare_operator(linear_solver, A) = A

"""
    solve_batch(linear_solver, A, Aᵀ, bs::NTuple{N}, x0s::NTuple{N})

Return an `NTuple{N}` of solutions to the linear systems `A * xᵢ = bᵢ`, one for each right-hand side `bᵢ` in the tuple `bs`.

It is called when several tangents are propagated at once, for instance the partials of a ForwardDiff.jl chunk or the batched shadows of Enzyme.jl.
Defaults to calling [`ImplicitDifferentiation.solve`](@ref) on each right-hand side.
Overloading it allows block solvers to treat all right-hand sides at once, as [`DirectLinearSolver`](@ref) does.
Note that `A` can only be applied to one array at a time: block application of the operator is not yet supported.
"""
function solve_batch(linear_solver, A, Aᵀ, bs, x0s)
    # arguments are left untyped so that methods specialized on the solver type take precedence
    return map((b, x0) -> solve(linear_solver, A, Aᵀ, b, x0), bs, x0s)
end

"""
    DirectLinearSolver <: AbstractSolver

Specify that linear systems `Ax = b` should be solved with a direct method.

!!! warning
    Can only be used when the `solver` and the `conditions` both output an `AbstractVector`.

    Additionally, this solver requires a [`MatrixRepresentation`](@ref) of the matrix `A`. To do so,
    use the `representation` keyword of the [`ImplicitFunction`](@ref) constructor :

        f = ImplicitFunction(
            forward,
            conditions;
            linear_solver = DirectLinearSolver(),
            representation = MatrixRepresentation()
        )

# See also

- [`ImplicitFunction`](@ref)
- [`ImplicitDifferentiation.solve`](@ref)
"""
struct DirectLinearSolver <: AbstractSolver end

prepare_operator(::DirectLinearSolver, A::AbstractMatrix) = factorize(A)

function prepare_operator(::DirectLinearSolver, A)
    throw(
        ArgumentError(
            "`DirectLinearSolver` requires `representation=MatrixRepresentation()` in the `ImplicitFunction` constructor.",
        ),
    )
end

function solve(
    ::DirectLinearSolver,
    A::Union{AbstractMatrix,Factorization,Number},
    _Aᵀ,
    b::AbstractVector,
    x0::AbstractVector,
)
    return A \ b
end

function solve_batch(
    ::DirectLinearSolver,
    A::Union{AbstractMatrix,Factorization},
    _Aᵀ,
    bs::NTuple{N,AbstractVector},
    x0s::NTuple{N,AbstractVector},
) where {N}
    # one solve with a matrix right-hand side reuses the factorization for all columns
    X = A \ hcat(bs...)
    # each solution has the same type as its initial guess, which lives in the solution space
    return ntuple(k -> copyto!(similar(x0s[k]), view(X, :, k)), Val(N))
end

abstract type AbstractIterativeSolver <: AbstractSolver end

"""
    IterativeLinearSolver <: AbstractSolver

Specify that linear systems `Ax = b` should be solved with an iterative method.

Keyword arguments passed to the constructor are forwarded to `KrylovKit.linsolve`.

!!! warning
    Can only be used when the `solver` and the `conditions` both output `AbstractArray`s with the same type and length.

# See also

- [`ImplicitFunction`](@ref)
- [`ImplicitDifferentiation.solve`](@ref)
"""
struct IterativeLinearSolver{K} <: AbstractIterativeSolver
    kwargs::K
    function IterativeLinearSolver(; kwargs...)
        return new{typeof(kwargs)}(kwargs)
    end
end

function solve(solver::IterativeLinearSolver, A, _Aᵀ, b, x0)
    sol, info = linsolve(A, b, x0; solver.kwargs...)
    return sol
end

"""
    IterativeLeastSquaresSolver <: AbstractSolver

Specify that linear systems `Ax = b` should be solved with an iterative least-squares method.

Keyword arguments passed to the constructor are forwarded to `KrylovKit.lssolve`.

!!! tip
    Can be used when the `solver` and the `conditions` output `AbstractArray`s with different types or different lengths.

!!! warning
    To ensure performance, remember to specify both `backends` used to differentiate `condtions`.

# See also

- [`ImplicitFunction`](@ref)
- [`ImplicitDifferentiation.solve`](@ref)
"""
struct IterativeLeastSquaresSolver{K} <: AbstractIterativeSolver
    kwargs::K
    function IterativeLeastSquaresSolver(; kwargs...)
        return new{typeof(kwargs)}(kwargs)
    end
end

needs_adjoint(::IterativeLeastSquaresSolver) = true

function solve(solver::IterativeLeastSquaresSolver, A, Aᵀ, b, x0)
    sol, info = lssolve((A, Aᵀ), b; solver.kwargs...)
    return sol
end

const BuiltinSolver = Union{
    DirectLinearSolver,IterativeLinearSolver,IterativeLeastSquaresSolver
}

# kept for backward compatibility with the callable interface of v0.9.3
(solver::BuiltinSolver)(A, Aᵀ, b, x0) = solve(solver, A, Aᵀ, b, x0)

function Base.show(io::IO, linear_solver::AbstractIterativeSolver)
    (; kwargs) = linear_solver
    T = if linear_solver isa IterativeLinearSolver
        IterativeLinearSolver
    else
        IterativeLeastSquaresSolver
    end
    print(io, repr(T; context=io), "(;")
    for p in pairs(kwargs)
        print(io, " ", p[1], "=", repr(p[2]; context=io), ",")
    end
    return print(io, ")")
end

## Representation

abstract type AbstractRepresentation end

"""
    MatrixRepresentation

Specify that the matrix `A` involved in the implicit function theorem should be represented explicitly, with all its coefficients.

# See also

- [`ImplicitFunction`](@ref)
- [`OperatorRepresentation`](@ref)
"""
struct MatrixRepresentation <: AbstractRepresentation end

"""
    OperatorRepresentation

Specify that the matrix `A` involved in the implicit function theorem should be represented lazily, as a function.

# See also

- [`ImplicitFunction`](@ref)
- [`MatrixRepresentation`](@ref)
"""
struct OperatorRepresentation <: AbstractRepresentation end

## Backends

function suggested_forward_backend end
function suggested_reverse_backend end
