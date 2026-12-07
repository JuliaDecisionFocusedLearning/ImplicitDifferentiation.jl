using ADTypes
using ADTypes: ForwardMode, ReverseMode, ForwardOrReverseMode
using ChainRulesCore
using ChainRulesTestUtils
using ComponentArrays
import DifferentiationInterface as DI
using Enzyme:
    Enzyme,
    EnzymeRules,
    BatchDuplicated,
    BatchDuplicatedNoNeed,
    Const,
    Duplicated,
    DuplicatedNoNeed
using EnzymeTestUtils: EnzymeTestUtils
using ForwardDiff: ForwardDiff
import ImplicitDifferentiation as ID
using ImplicitDifferentiation: ImplicitFunction, prepare_implicit
using LinearAlgebra
using Random: Xoshiro, rand!
using Test
using Mooncake: Mooncake
using Zygote: Zygote, ZygoteRuleConfig

@kwdef struct Scenario{S,C,X,A,K,Xp,Ap}
    solver::S
    conditions::C
    x::X
    args::A = ()
    implicit_kwargs::K = (;)
    x_prep::Xp = zero(x)
    args_prep::Ap = map(zero, args)
end

function Base.show(io::IO, scen::Scenario)
    print(
        io,
        "Scenario(; solver=$(scen.solver), conditions=$(scen.conditions), x::$(typeof(scen.x))",
    )
    if !isempty(scen.args)
        print(io, ", args::$(typeof(scen.args))")
    end
    if !isempty(scen.implicit_kwargs)
        print(io, ", implicit_kwargs::$(typeof(scen.implicit_kwargs))")
    end
    return print(io, ")")
end

function identity_break_autodiff(x::AbstractArray{R}) where {R}
    float(first(x))  # break ForwardDiff
    (Vector{R}(undef, 1))[1] = first(x)  # break Zygote
    return copy(x)
end

# break Enzyme
function EnzymeRules.forward(
    ::EnzymeRules.FwdConfig, ::Const{typeof(identity_break_autodiff)}, ::Type, x
)
    return error("`identity_break_autodiff` is not differentiable with Enzyme")
end

function EnzymeRules.augmented_primal(
    ::EnzymeRules.RevConfig, ::Const{typeof(identity_break_autodiff)}, ::Type, x
)
    return error("`identity_break_autodiff` is not differentiable with Enzyme")
end

struct NonDifferentiable{S}
    solver::S
end

(nd::NonDifferentiable)(x, args...) = nd.solver(identity_break_autodiff(x), args...)

function add_arg_mult(scen::Scenario, a=3)
    @assert isempty(scen.args)
    function solver_with_arg_mult(x, a)
        y, z = scen.solver(x)
        return y .* a, z
    end
    function conditions_with_arg_mult(x, y, z, a)
        return scen.conditions(x, y ./ a, z)
    end
    implicit_kwargs_with_arg_mult = NamedTuple(
        Dict(k => if k == :input_example
            (only(v), a)
        else
            v
        end for (k, v) in pairs(scen.implicit_kwargs))
    )

    return Scenario(;
        solver=solver_with_arg_mult,
        conditions=conditions_with_arg_mult,
        x=scen.x,
        args=(a,),
        implicit_kwargs=implicit_kwargs_with_arg_mult,
        x_prep=scen.x_prep,
        args_prep=(zero(a),),
    )
end

function test_implicit_call(scen::Scenario)
    implicit = ImplicitFunction(
        NonDifferentiable(scen.solver), scen.conditions; scen.implicit_kwargs...
    )
    y, z = implicit(scen.x, scen.args...)
    y_true, z_true = scen.solver(scen.x, scen.args...)

    return @testset "Call" begin
        @test y ≈ y_true
        @test z == z_true
    end
end

function test_implicit_duals(scen::Scenario; type_stability::Bool)
    implicit = ImplicitFunction(
        NonDifferentiable(scen.solver), scen.conditions; scen.implicit_kwargs...
    )
    prep = prepare_implicit(ForwardMode(), implicit, scen.x_prep, scen.args_prep...)
    y_true, z_true = scen.solver(scen.x, scen.args...)

    return @testset "Duals" begin
        # several partials exercise the batched pushforward of B
        @testset "$N partials" for N in (1, 3)
            dxs = ntuple(_ -> rand!(similar(scen.x)), N)
            x_and_dx = ForwardDiff.Dual.(scen.x, dxs...)
            dys_true = DI.pushforward(
                first ∘ scen.solver,
                AutoForwardDiff(),
                scen.x,
                dxs,
                map(DI.Constant, scen.args)...,
            )
            @testset "$(isnothing(p) ? "Unprepared" : "Prepared")" for p in (prep, nothing)
                y_and_dy, z = if isnothing(p)
                    implicit(x_and_dx, scen.args...)
                else
                    implicit(p, x_and_dx, scen.args...)
                end
                @test ForwardDiff.value.(y_and_dy) ≈ y_true
                for k in 1:N
                    @test ForwardDiff.partials.(y_and_dy, k) ≈ dys_true[k]
                end
                @test z == z_true
                if type_stability
                    if isnothing(p)
                        @inferred implicit(x_and_dx, scen.args...)
                    else
                        @inferred implicit(p, x_and_dx, scen.args...)
                    end
                end
            end
        end
    end
end

function test_implicit_rrule(scen::Scenario; type_stability::Bool)
    implicit = ImplicitFunction(
        NonDifferentiable(scen.solver), scen.conditions; scen.implicit_kwargs...
    )
    y_true, z_true = scen.solver(scen.x, scen.args...)

    dy = similar(y_true)
    rand!(dy)
    dz = NoTangent()

    dx_true = DI.pullback(
        first ∘ scen.solver, AutoZygote(), scen.x, (dy,), map(DI.Constant, scen.args)...
    )[1]

    return @testset "ChainRule" begin
        (y, z), pb = rrule_via_ad(ZygoteRuleConfig(), implicit, scen.x, scen.args...)
        dimpl, dx = pb((dy, dz))
        @test y ≈ y_true
        @test z == z_true
        @test dimpl isa NoTangent
        @test dx ≈ dx_true
        if type_stability
            @inferred rrule_via_ad(ZygoteRuleConfig(), implicit, scen.x, scen.args...)
            @inferred pb((dy, dz))
        end
    end
end

function test_implicit_mooncake(scen::Scenario)
    implicit = ImplicitFunction(
        NonDifferentiable(scen.solver), scen.conditions; scen.implicit_kwargs...
    )
    rng = Xoshiro(0)
    modes = (Mooncake.ForwardMode, Mooncake.ReverseMode)
    @testset "Mooncake rule - $mode" for mode in modes
        # `unsafe_perturb` lets finite differences perturb the closures inside `implicit`
        Mooncake.TestUtils.test_rule(
            rng,
            implicit,
            scen.x,
            scen.args...;
            is_primitive=true,
            mode,
            unsafe_perturb=true,
        )
    end
end

function test_implicit_enzyme(scen::Scenario; atol=1e-6, rtol=1e-6)
    implicit = ImplicitFunction(
        NonDifferentiable(scen.solver), scen.conditions; scen.implicit_kwargs...
    )
    # the solver is not differentiable, so these only pass if our rules are used
    # only `Const` positional arguments beyond `x` are supported
    args = map(a -> (a, Const), scen.args)
    return @testset "EnzymeRules" begin
        @testset "Constant input" begin
            for Tret in (Const, Duplicated, BatchDuplicated)
                EnzymeTestUtils.test_forward(
                    implicit, Tret, (scen.x, Const), args...; atol, rtol
                )
                EnzymeTestUtils.test_reverse(
                    implicit, Tret, (scen.x, Const), args...; atol, rtol
                )
            end
        end
        @testset "Forward" begin
            for Tret in (Const, Duplicated, DuplicatedNoNeed)
                EnzymeTestUtils.test_forward(
                    implicit, Tret, (scen.x, Duplicated), args...; atol, rtol
                )
            end
            for Tret in (Const, BatchDuplicated, BatchDuplicatedNoNeed)
                EnzymeTestUtils.test_forward(
                    implicit, Tret, (scen.x, BatchDuplicated), args...; atol, rtol
                )
            end
        end
        @testset "Reverse" begin
            for Tret in (Const, Duplicated)
                EnzymeTestUtils.test_reverse(
                    implicit, Tret, (scen.x, Duplicated), args...; atol, rtol
                )
            end
            for Tret in (Const, BatchDuplicated)
                EnzymeTestUtils.test_reverse(
                    implicit, Tret, (scen.x, BatchDuplicated), args...; atol, rtol
                )
            end
        end
    end
end

function test_implicit_jacobian(scen::Scenario, outer_backend::AbstractADType)
    implicit = ImplicitFunction(
        NonDifferentiable(scen.solver), scen.conditions; scen.implicit_kwargs...
    )
    prep = prepare_implicit(
        ForwardOrReverseMode(), implicit, scen.x_prep, scen.args_prep...
    )
    jac_true = DI.jacobian(
        first ∘ scen.solver, outer_backend, scen.x, map(DI.Constant, scen.args)...
    )

    return @testset "Jacobian - $outer_backend" begin
        if outer_backend isa AutoForwardDiff
            @testset "Prepared" begin
                jac = DI.jacobian(
                    x -> first(implicit(prep, x, scen.args...)), outer_backend, scen.x
                )
                @test jac ≈ jac_true
            end
        end
        @testset "Unprepared" begin
            jac = DI.jacobian(
                first ∘ implicit, outer_backend, scen.x, map(DI.Constant, scen.args)...
            )
            @test jac ≈ jac_true
        end
    end
end

const enzyme_backends = [
    AutoEnzyme(;
        mode=Enzyme.set_runtime_activity(Enzyme.Forward), function_annotation=Enzyme.Const
    ),
    AutoEnzyme(;
        mode=Enzyme.set_runtime_activity(Enzyme.Reverse), function_annotation=Enzyme.Const
    ),
]

function test_implicit(
    scen::Scenario,
    outer_backends=[
        AutoForwardDiff(),
        AutoZygote(),
        enzyme_backends...,
        AutoMooncake(; config=nothing),
        AutoMooncakeForward(; config=nothing),
    ];
    type_stability::Bool=false,
)
    return @testset "$scen" begin
        test_implicit_call(scen)
        test_implicit_duals(scen; type_stability)
        test_implicit_rrule(scen; type_stability)
        test_implicit_enzyme(scen)
        if any(b -> b isa Union{AutoMooncake,AutoMooncakeForward}, outer_backends)
            test_implicit_mooncake(scen)
        end
        for outer_backend in outer_backends
            test_implicit_jacobian(scen, outer_backend)
        end
    end
end

# use vcat to ensure Bᵀ != B
# use reverse to ensure Aᵀ != A
default_solver(x) = reverse(vcat(sqrt.(x .+ 2), -sqrt.(x))), 2
default_conditions(x, y, z) = reverse(abs2.(y)) .- vcat(x .+ z, x)
