# FAQ

## Supported autodiff backends

To differentiate through an `ImplicitFunction`, the following backends are supported.

| Backend                                                                | Forward mode | Reverse mode |
| :--------------------------------------------------------------------- | :----------- | :----------- |
| [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl)          | yes          | -            |
| [ChainRules.jl](https://github.com/JuliaDiff/ChainRules.jl)-compatible | no           | yes          |
| [Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl)                     | yes          | yes          |

By default, the conditions are differentiated using the same "outer" backend that is trying to differentiate the `ImplicitFunction`.
However, this can be switched to any other "inner" backend compatible with [DifferentiationInterface.jl](https://github.com/gdalle/DifferentiationInterface.jl) (i.e. a subtype of `ADTypes.AbstractADType`).

!!! warning
    The Enzyme.jl rules have the following limitations:
    - The input `x` and output `y` must be mutable arrays (annotated as `Duplicated`): StaticArrays.jl is not supported.
    - Positional arguments beyond `x` must be annotated as `Const`.
    - The byproduct `z` is treated as a constant: its tangent is ignored.
    - The byproduct `z` should not contain immutable differentiable values (e.g. `z::Float64`): Enzyme.jl may then fail or even crash, especially in reverse mode with type-unstable code. Wrap such values in an array instead.
    - When the inner backend is Enzyme.jl, the conditions are differentiated with [runtime activity](https://enzyme.mit.edu/julia/stable/faq/#faq-runtime-activity) enabled.
    - The `ImplicitFunction` itself must be annotated as `Const`, which is the case when it is a global constant or an argument annotated as such. If it is built inside the function being differentiated and stores arrays (e.g. inside its `conditions`), Enzyme.jl may annotate it as `Duplicated` and the rules will not apply: build it outside the differentiated code instead.
    - The solver should be type-stable. Type-unstable solvers are supported, except with batched modes (`BatchDuplicated`, e.g. for Jacobians computed with DifferentiationInterface.jl), which throw an error until [Enzyme.jl#4092](https://github.com/EnzymeAD/Enzyme.jl/issues/4092) is fixed.

## Input and output types

### Arrays

Functions that eat or spit out arbitrary arrays are supported, as long as the forward mapping _and_ conditions return arrays of the same size.
The array types involved should be mutable.

### Scalars

Functions that eat or spit out a single number are not supported.
The forward mapping _and_ conditions need vectors: instead of returning `val` you should return `[val]` (a 1-element `Vector`).

## Number of inputs and outputs

Most of the documentation is written for the simple case where the forward mapping is `x -> y`, i.e. one input and one output.
What can you do to handle multiple inputs or outputs?
Well, it depends whether you want their derivatives or not.

|                      | Derivatives needed                      | Derivatives not needed                          |
| :------------------- | :-------------------------------------- | :---------------------------------------------- |
| **Multiple inputs**  | Make `x` a `ComponentVector`            | Supply `args...` to `forward`                   |
| **Multiple outputs** | Make `y` and `c` two `ComponentVector`s | Let `forward` return a nontrivial byproduct `z` |

We now detail each of these options.

### Multiple inputs or outputs | Derivatives needed

Say your forward mapping takes multiple inputs and returns multiple outputs, such that you want derivatives for all of them.

The trick is to leverage [ComponentArrays.jl](https://github.com/jonniedie/ComponentArrays.jl) to wrap all the inputs inside a single a `ComponentVector`, and do the same for all the outputs.
See the examples for a demonstration.

!!! warning
    You may run into issues trying to differentiate through the `ComponentVector` constructor.
    For instance, Zygote.jl will throw `ERROR: Mutating arrays is not supported`.
    Check out [this issue](https://github.com/gdalle/ImplicitDifferentiation.jl/issues/67) for a dirty workaround involving custom chain rules for the constructor.

### Multiple inputs | Derivatives not needed

If your forward mapping (or conditions) takes multiple inputs but you don't care about derivatives, then you can add further positional arguments beyond `x`.
It is important to make sure that the forward mapping and conditions accept the same set of arguments, even if each of these functions only uses a subset of them.

```julia
forward(x, arg1, arg2) = y, z
conditions(x, y, z, arg1, arg2) = c
```

All of the positional arguments apart from `x` will get zero tangents during differentiation of the implicit function.

### Multiple outputs | Derivatives not needed

The last and most tricky situation is when your forward mapping returns multiple outputs, but you only care about some of their derivatives.
Then, you need to group the objects you don't want to differentiate into a nontrivial "byproduct" `z`, returned alongside the actual output `y`.
This way, derivatives of `z` will not be computed: the byproduct is considered constant during differentiation.

This is mainly useful when the solution procedure creates objects such as Jacobians, which we want to reuse when computing or differentiating the conditions.
In that case, you may want to write the conditions differentiation rules yourself.
A more advanced application is given by [DifferentiableFrankWolfe.jl](https://github.com/gdalle/DifferentiableFrankWolfe.jl).

## Modeling tips

### Writing conditions

We recommend that the conditions themselves do not involve calls to autodiff, even when they describe a gradient.
Otherwise, you will need to make sure that nested autodiff works well in your case (i.e. that the "outer" backend can differentiate through the "inner" backend).
For instance, if you're differentiating your implicit function (and your conditions) in reverse mode with Zygote.jl, you may want to use ForwardDiff.jl mode to compute gradients inside the conditions.

### Dealing with constraints

To express constrained optimization problems as implicit functions, you might need differentiable projections or proximal operators to write the optimality conditions.
See [_Efficient and modular implicit differentiation_](https://arxiv.org/abs/2105.15183) for precise formulations.

In case these operators are too complicated to code them yourself, here are a few places you can look:

- [MathOptSetDistances.jl](https://github.com/matbesancon/MathOptSetDistances.jl)
- [ProximalOperators.jl](https://github.com/JuliaFirstOrder/ProximalOperators.jl)

An alternative is differentiating through the KKT conditions, which is exactly what [DiffOpt.jl](https://github.com/jump-dev/DiffOpt.jl) does for JuMP models.

### Memoization

In some cases, performance might be increased by using memoization to prevent redundant calls to `forward`.
For instance, this is relevant when calculating large Jacobians with forward differentiation, where the computation happens in [chunks](https://juliadiff.org/ForwardDiff.jl/stable/user/advanced/#Configuring-Chunk-Size).
Packages such as [Memoize.jl](https://github.com/JuliaCollections/Memoize.jl) and [Memoization.jl](https://github.com/marius311/Memoization.jl) are useful for defining a memoized version of `forward`:

```julia
using Memoize
@memoize Dict forward(x, args...; kwargs...) = y, z
```

### Linear solver selection

Differentiating your implicit function requires solving a linear system. By default, an iterative solver (see [`IterativeLinearSolver`](@ref)) combined with a matrix-free representation of the Jacobian (see [`OperatorRepresentation`](@ref)) is used. You can change the linear solver using the `linear_solver` keyword argument of the `ImplicitFunction` constructor, choosing between:

- [`IterativeLinearSolver`](@ref), based on `KrylovKit.linsolve`;
- [`IterativeLeastSquaresSolver`](@ref), based on `KrylovKit.lssolve`;
- [`DirectLinearSolver`](@ref), based on `LinearAlgebra.factorize`.

Keyword arguments can be passed to the constructors of `IterativeLinearSolver` and `IterativeLeastSquaresSolver`, they will be forwarded to the solver that is currently being used.

!!! warning
    The specific choice of solver is not part of the public API, and may thus change without a breaking release. If you rely on keyword arguments, please freeze the exact version of ImplicitDifferentiation in your `Project.toml`.

Note that for the `DirectLinearSolver`, you must switch to a [`MatrixRepresentation`](@ref) using the `representation` argument : `ImplicitFunction(forward, conditions; linear_solver = DirectLinearSolver(), representation = MatrixRepresentation())`.

### Custom linear solvers

Any object can be used as a `linear_solver`, as long as it implements [`ImplicitDifferentiation.solve`](@ref).
No subtyping is required, and a plain function `(A, Aᵀ, b, x0) -> x` also works.
Optionally, a solver can implement:

- [`ImplicitDifferentiation.needs_adjoint`](@ref) to receive the transpose `Aᵀ`, which least-squares solvers usually require;
- [`ImplicitDifferentiation.prepare_operator`](@ref) to preprocess `A` once before the solves, for instance by factorizing it;
- [`ImplicitDifferentiation.solve_batch`](@ref) to solve for several right-hand sides at once, for instance with a block Krylov method.

With [`OperatorRepresentation`](@ref), `A` is a callable acting on arrays shaped like the output `y`, which is not an `AbstractMatrix`.
Many solver packages expect an operator supporting `LinearAlgebra.mul!` on vectors instead: [LinearMaps.jl](https://github.com/JuliaLinearAlgebra/LinearMaps.jl) can wrap `A` into such an operator, combined with `vec` and `reshape`.
Here is a least-squares solver based on `Krylov.lsmr`:

```julia
using Krylov: lsmr
using LinearMaps: LinearMap
import ImplicitDifferentiation

struct LSMRSolver end

ImplicitDifferentiation.needs_adjoint(::LSMRSolver) = true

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

implicit = ImplicitFunction(forward, conditions; linear_solver=LSMRSolver())
```

The following packages provide linear solvers that can be wrapped in a similar way:

- [LinearSolve.jl](https://github.com/SciML/LinearSolve.jl): a common interface to many direct and iterative solvers, whose caching mechanism can be exploited inside [`ImplicitDifferentiation.prepare_operator`](@ref).
- [Krylov.jl](https://github.com/JuliaSmoothOptimizers/Krylov.jl): Krylov methods for square systems (`gmres`, `bicgstab`), least-squares problems (`lsmr`, `lsqr`) and multiple right-hand sides (`block_gmres`).
- [IterativeSolvers.jl](https://github.com/JuliaLinearAlgebra/IterativeSolvers.jl): classic iterative methods (`gmres`, `bicgstabl`, `lsmr`).
