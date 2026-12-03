# Neural Operators on Riemannian Manifolds (NORM)

FNOs rely on the Fourier transform and are therefore tied to regular grids. NORM lifts this
restriction and learns operators between functions defined on a Riemannian manifold
$\mathcal{M}$, such as a curved surface or a solid part described by a mesh.

The idea is to replace the Fourier modes with the eigenfunctions of the Laplace–Beltrami
operator of the geometry,

```math
-\Delta_{\mathcal{M}} \phi_i = \lambda_i \phi_i, \qquad
0 \le \lambda_1 \le \lambda_2 \le \dots
```

which form an orthonormal basis of $L^2(\mathcal{M})$ and reduce to the Fourier modes on a
periodic domain. Each NORM block encodes its input into the leading $k$ spectral
coefficients, applies a learned linear map to them, and decodes the result:

```math
v^{(t+1)}(x) = \sigma\left(W^{(t)} v^{(t)}(x) +
\sum_{i=1}^{k} R^{(t)}_i \langle v^{(t)}, \phi_i \rangle_{L^2(\mathcal{M})} \, \phi_i(x)\right)
```

The learned weights $R^{(t)}_i$ act on spectral coefficients rather than on nodal values,
so the number of parameters does not depend on the number of nodes.

In `NeuralOperators.jl` the geometry enters through a
[`LaplaceBeltramiTransform`](@ref), which holds the eigenfunctions sampled at the nodes.
[`laplace_beltrami_basis`](@ref) computes them for meshes made of segments, triangles, or
tetrahedra. A basis obtained by any other means can be passed to the transform as well.

!!! warning "Scope and limitations"

    - **Same geometry for input and output.** Input and output functions are sampled at
      the same nodes. Maps between functions on different manifolds are not supported.
    - **Reusing weights on another discretization** is only meaningful if the modes
      correspond, that is, if the $i$-th basis function of both geometries represents the
      same eigenfunction, and if the basis is mass-weighted so that the coefficients
      approximate continuous inner products (pass `mass` to the transform). Eigenvalues
      with multiplicity, as on symmetric domains such as spheres, have eigenspaces whose
      basis is not unique: a rotated basis changes the output, because every mode has its
      own weights. Also avoid truncating inside such an eigenspace.
    - **No native GPU arrays.** The basis and projection matrices are stored in the
      layer, not in the parameters or states, so `Lux` device transfers do not move them.
      The model is tested on the CPU and with `Reactant`.
    - **Dense eigensolver.** [`laplace_beltrami_basis`](@ref) stores dense
      `nodes × nodes` matrices, and its time grows with the cube of the number of nodes,
      so it suits meshes of a few thousand nodes. For larger meshes, compute the basis
      with a sparse eigensolver. The learned parameters do not depend on the number of
      nodes either way.
    - **Lumped mass matrix.** The finite element discretization uses a lumped mass
      matrix, so the eigenfunctions differ slightly from those of consistent-mass
      solvers such as the one used for the results in the paper.

## Usage

Build the basis from a mesh, wrap it in a transform, and create the model. Inputs and
outputs have the shape `(nodes, channels, batch)`.

```@example norm_usage
using NeuralOperators, Lux, Random

# A triangulated unit square with 11 × 11 nodes.
n = 11
points = stack([[x, y] for y in range(0, 1; length = n) for x in range(0, 1; length = n)])
node(i, j) = (j - 1) * n + i
elements = stack(
    [
        triangle for i in 1:(n - 1) for j in 1:(n - 1) for triangle in (
            [node(i, j), node(i + 1, j), node(i + 1, j + 1)],
            [node(i, j), node(i + 1, j + 1), node(i, j + 1)],
        )
    ]
)

(; eigenvalues, basis, mass) = laplace_beltrami_basis(points, elements, 16)
norm = NORM(LaplaceBeltramiTransform(basis; mass); chs = (1, 16, 16, 16, 16, 16, 64, 1))

ps, st = Lux.setup(Xoshiro(0), norm)
a = rand(Float32, size(points, 2), 1, 4)
u, _ = norm(a, ps, st)
size(u)
```
