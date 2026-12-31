using SafeTestsets: @safetestset
using SciMLTesting

# Each group cell is its own CI process (grouped-tests.yml@v1 launches one job per
# GROUP), so Reactant/CUDA gets the whole device: pin the memory knobs to a single
# job rather than dividing across the in-process workers the old ParallelTestRunner
# layout used.
withenv(
    "XLA_REACTANT_GPU_MEM_FRACTION" => 0.9,
    "XLA_REACTANT_GPU_PREALLOCATE" => false,
    "JULIA_CUDA_HARD_MEMORY_LIMIT" => "90%",
) do
    core_tests = function ()
        @time @safetestset "Fourier Neural Operator" begin
            include(joinpath(@__DIR__, "models", "fno_tests.jl"))
        end
        @time @safetestset "Factorized Fourier Neural Operator" begin
            include(joinpath(@__DIR__, "models", "ffno_tests.jl"))
        end
        @time @safetestset "DeepONet" begin
            include(joinpath(@__DIR__, "models", "deeponet_tests.jl"))
        end
        @time @safetestset "NOMAD" begin
            include(joinpath(@__DIR__, "models", "nomad_tests.jl"))
        end
        @time @safetestset "NORM" begin
            include(joinpath(@__DIR__, "models", "norm_tests.jl"))
        end
        @time @safetestset "GNOT" begin
            include(joinpath(@__DIR__, "models", "gnot_tests.jl"))
        end
        @time @safetestset "SpectralConv" begin
            include(joinpath(@__DIR__, "layers", "spectral_conv_tests.jl"))
        end
        @time @safetestset "SpectralKernel" begin
            include(joinpath(@__DIR__, "layers", "spectral_kernel_tests.jl"))
        end
        @time @safetestset "Transform Interface" begin
            include(joinpath(@__DIR__, "layers", "transform_interface_tests.jl"))
        end
        @time @safetestset "Adaptive Fourier Neural Operator" begin
            include(joinpath(@__DIR__, "models", "afno_tests.jl"))
        end
        @time @safetestset "Laplace-Beltrami Transform" begin
            include(joinpath(@__DIR__, "layers", "laplace_beltrami_tests.jl"))
        end
        return @time @safetestset "Precompile workload" begin
            include(joinpath(@__DIR__, "precompile_workload.jl"))
        end
    end

    run_tests(;
        core = core_tests,
        qa = (;
            env = joinpath(@__DIR__, "qa"),
            body = function ()
                @time @safetestset "Aqua / Explicit Imports" begin
                    include(joinpath(@__DIR__, "qa", "qa_tests.jl"))
                end
                return @time @safetestset "Doctests" begin
                    include(joinpath(@__DIR__, "qa", "doctests.jl"))
                end
            end,
        ),
        groups = Dict(
            "GPUCore" => (;
                env = joinpath(@__DIR__, "gpu"),
                body = function ()
                    include(joinpath(@__DIR__, "gpu", "gpu_testsetup.jl"))
                    return core_tests()
                end,
            ),
        ),
        # Keep the historical full functional + QA coverage on the CUDA runner.
        # GPUCore needs its own environment so Reactant's CUDA artifact preference
        # is active before Reactant_jll is loaded.
        umbrellas = Dict("GPU" => ["GPUCore", "QA"]),
    )
end
