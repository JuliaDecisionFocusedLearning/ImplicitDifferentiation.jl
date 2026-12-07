using TestItems

@testmodule CustomSolvers begin
    import ImplicitDifferentiation as ID
    using LinearAlgebra: Factorization

    # does not subtype AbstractSolver, only implements solve
    struct DenseSolver end

    function ID.solve(::DenseSolver, A, Aᵀ, b, x0)
        @assert isnothing(Aᵀ)
        return Matrix(A) \ b
    end

    # least-squares solver through the normal equations
    struct NormalEquationsSolver end

    ID.needs_adjoint(::NormalEquationsSolver) = true

    function ID.solve(::NormalEquationsSolver, A, Aᵀ, b, x0)
        @assert Aᵀ !== nothing
        return (Aᵀ * A) \ (Aᵀ * b)
    end

    # callable interface from v0.9.3
    struct LegacySolver <: ID.AbstractSolver end

    (::LegacySolver)(A, Aᵀ, b, x0) = A \ b

    export DenseSolver, NormalEquationsSolver, LegacySolver
end

@testitem "Custom solvers" setup = [TestUtils, CustomSolvers] begin
    using ADTypes, .TestUtils, .CustomSolvers
    representation = MatrixRepresentation()
    for (linear_solver, backends) in Iterators.product(
        [
            DenseSolver(),
            NormalEquationsSolver(),
            LegacySolver(),
            (A, Aᵀ, b, x0) -> A \ b,  # plain function
        ],
        [nothing, (; x=AutoForwardDiff(), y=AutoZygote())],
    )
        yield()
        scen = Scenario(;
            solver=default_solver,
            conditions=default_conditions,
            x=float.(1:3),
            implicit_kwargs=(; representation, linear_solver, backends),
        )
        test_implicit(scen)
        test_implicit(add_arg_mult(scen))
    end
end;

@testitem "Solver interface defaults" begin
    import ImplicitDifferentiation as ID
    using ForwardDiff: ForwardDiff
    using LinearAlgebra: Factorization

    A = [2.0 1.0; 1.0 3.0]
    b = [1.0, 2.0]
    f = (A, Aᵀ, b, x0) -> A \ b
    @test ID.solve(f, A, nothing, b, zero(b)) ≈ A \ b
    @test !ID.needs_adjoint(f)
    @test ID.needs_adjoint(IterativeLeastSquaresSolver())
    @test ID.prepare_operator(f, A) === A
    @test ID.prepare_operator(DirectLinearSolver(), A) isa Factorization
    @test all(
        ID.solve_batch(f, A, nothing, (b, 2b), (zero(b), zero(b))) .≈ (A \ b, A \ (2b))
    )
    # backward compatibility of the callable interface
    @test DirectLinearSolver()(A, nothing, b, zero(b)) ≈ A \ b
    @test IterativeLinearSolver()(A, nothing, b, zero(b)) ≈ A \ b

    implicit = ImplicitFunction(
        x -> (sqrt.(x), nothing),
        (x, y, z) -> y .^ 2 .- x;
        linear_solver=DirectLinearSolver(),
        representation=OperatorRepresentation(),
    )
    @test_throws ArgumentError ForwardDiff.jacobian(first ∘ implicit, [1.0, 2.0])
end;

@testitem "Batched solves" begin
    import ImplicitDifferentiation as ID
    using ComponentArrays: ComponentVector
    using ForwardDiff: ForwardDiff

    # counts the number of batched solves
    struct CountingSolver
        nb_batches::Base.RefValue{Int}
    end

    ID.solve(::CountingSolver, A, Aᵀ, b, x0) = A \ b

    function ID.solve_batch(s::CountingSolver, A, Aᵀ, bs, x0s)
        s.nb_batches[] += 1
        return map(b -> A \ b, bs)
    end

    x = float.(1:4)
    J_true = ForwardDiff.jacobian(x -> sqrt.(x), x)
    for linear_solver in [CountingSolver(Ref(0)), DirectLinearSolver()]
        implicit = ImplicitFunction(
            x -> (sqrt.(x), nothing),
            (x, y, z) -> y .^ 2 .- x;
            linear_solver,
            representation=MatrixRepresentation(),
        )
        f = first ∘ implicit
        for chunksize in (1, 2, 4)
            cfg = ForwardDiff.JacobianConfig(f, x, ForwardDiff.Chunk{chunksize}())
            if linear_solver isa CountingSolver
                linear_solver.nb_batches[] = 0
            end
            @test ForwardDiff.jacobian(f, x, cfg) ≈ J_true
            if linear_solver isa CountingSolver
                # one batched solve per chunk
                @test linear_solver.nb_batches[] == length(x) ÷ chunksize
            end
        end
    end

    A = [2.0 1.0; 1.0 3.0]
    bs = ([1.0, 2.0], [3.0, 4.0], [5.0, 6.0])
    xs = ID.solve_batch(DirectLinearSolver(), A, nothing, bs, map(zero, bs))
    @test xs isa NTuple{3,Vector{Float64}}
    @test all(xs .≈ map(b -> A \ b, bs))

    # solutions have the same type as the initial guesses
    x0s = ntuple(_ -> ComponentVector(; a=0.0, b=0.0), 3)
    xs_cv = ID.solve_batch(DirectLinearSolver(), A, nothing, bs, x0s)
    @test xs_cv isa NTuple{3,typeof(first(x0s))}
    @test all(xs_cv .≈ map(b -> A \ b, bs))
end;
