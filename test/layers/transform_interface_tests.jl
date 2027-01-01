module ExternalTransform

    import NeuralOperators: AbstractTransform, inverse, transform, truncate_modes

    struct IdentityTransform <: AbstractTransform{Float32}
        dimensions::Int
    end

    Base.ndims(transform::IdentityTransform) = transform.dimensions
    transform(::IdentityTransform, x::AbstractArray) = x
    truncate_modes(::IdentityTransform, transformed::AbstractArray) = transformed
    inverse(::IdentityTransform, transformed::AbstractArray, ::AbstractArray) = transformed

end


using .ExternalTransform: IdentityTransform
using Lux, NeuralOperators, Random, Test
import NeuralOperators: inverse, transform, truncate_modes
using Reactant: @jit, Reactant_jll
using MLDataDevices: cpu_device, reactant_device

@testset "Developer interface visibility" begin
    for name in (:AbstractTransform, :transform, :truncate_modes, :inverse)
        @test !Base.isexported(NeuralOperators, name)
        @static if VERSION >= v"1.11"
            @test Base.ispublic(NeuralOperators, name)
        end
    end
end

@testset "External transform implementation" begin
    tform = IdentityTransform(1)
    layer = OperatorConv(
        1 => 1,
        (3,),
        tform;
        init_weight = (rng, T, dims...) -> ones(T, dims...),
    )
    parameters, states = Lux.setup(Xoshiro(0), layer)
    x = reshape(Float32.(1:6), 3, 1, 2)

    y, new_states = layer(x, parameters, states)

    @test eltype(tform) === Float32
    @test ndims(tform) == 1
    @test y == x
    @test new_states == states
end

@testset "Fourier transform implementation" begin
    tform = FourierTransform{ComplexF32}((2,))
    x = reshape(Float32.(1:8), 4, 1, 2)
    transformed = transform(tform, x)

    @test size(transformed) == (3, 1, 2)
    @test size(truncate_modes(tform, transformed)) == (2, 1, 2)
    @test inverse(tform, transformed, x) ≈ x
end

@testset "Fourier transform with Reactant" begin
    tform = FourierTransform{ComplexF32}((2,))

    x_real = reshape(Float32.(1:8), 4, 1, 2)
    x_complex = complex.(x_real, reverse(x_real; dims = 1))

    for (x, expected_size) in (
            (x_real, (3, 1, 2)),
            (x_complex, (4, 1, 2)),
        )
        @testset "$(eltype(x)) input" begin
            transformed = transform(tform, x)
            reconstructed = inverse(tform, transformed, x)

            @test size(transformed) == expected_size
            @test eltype(reconstructed) == eltype(x)
            @test reconstructed ≈ x

            if Reactant_jll.is_available()
                xdev = reactant_device(; force = true)
                x_ra = xdev(x)

                transformed_ra = @jit transform(tform, x_ra)

                reconstructed_ra =
                    @jit inverse(tform, transformed_ra, x_ra)

                transformed_cpu = cpu_device()(transformed_ra)
                reconstructed_cpu = cpu_device()(reconstructed_ra)

                @test size(transformed_cpu) == expected_size
                @test transformed_cpu ≈ transformed

                @test eltype(reconstructed_cpu) == eltype(x)
                @test reconstructed_cpu ≈ x
            end
        end
    end
end
