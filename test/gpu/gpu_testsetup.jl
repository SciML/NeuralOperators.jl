using CUDA
using Reactant

# The model assertions in this group reach the device through `reactant_device(; force =
# true)`, which falls back to the CPU when Reactant did not pick up the GPU. Name the
# backend in the log and stop here rather than report a green GPU run that never left the
# CPU.
const REACTANT_PLATFORM = Reactant.XLA.platform_name(Reactant.XLA.default_backend())
@info "GPU test setup" REACTANT_PLATFORM cuda_functional = CUDA.functional()

CUDA.functional() || error("the GPU group needs a working CUDA device")
REACTANT_PLATFORM == "cpu" &&
    error("Reactant selected the cpu backend, so this group would not exercise the GPU")
