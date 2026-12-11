#!/bin/bash
#SBATCH --job-name=protrusions
#SBATCH -A sharpe                   # group to which you belong
#SBATCH -p gpu-el8                  # partition (queue)
#SBATCH -t 0-00:30                  # runtime limit (D-HH:MM)
#SBATCH --gres=gpu:3090:1           # Request 1 GPUs
#SBATCH -o slurmfiles/slurm_%A.out
#SBATCH -e slurmfiles/slurm_%A.err

module load CUDA
nvcc -std=c++17 -arch=native protrusions_slim.cu -o prot.exe

# call: [alpha_p] [alpha_q] [link_strength] [angle between p and q in radians]
./prot.exe 0 0.7 0.3 0[12:10 PM]// protrusions.cu — directed protrusions on a tissue
//
// A ball of cells extending stochastic protrusion links to neighbours. Allowed
// directions are set relative to two fixed, tissue-wide axes:
//   p = (0, 0, 1)                       z, pointing up
//   q = p rotated about y by `angle`    (sin(angle), 0, cos(angle))
// alpha_p and alpha_q set the confinement relative to each axis
// (see within_confinement).
//
// Build
//   nvcc -DPROT_STRATEGY=<1|2> -arch=sm_XX protrusions.cu -o protrusions   (default: 2)
//
//   PROT_STRATEGY  how the p and q confinements combine
//     1  both must hold   (ok_p and ok_q)
//     2  either may hold  (ok_p or ok_q)
//
// Run
//   ./protrusions alpha_p alpha_q ks angle
//
//   alpha_p, alpha_q  [-1, 1]   confinement relative to p and q
//                                <= 0: keep protrusions near the axis,  |cos| >= -alpha
//                                 > 0: keep protrusions away from axis, |cos| <= 1 - alpha
//                                 0 = unrestricted
//   ks                [0, 0.3]  protrusion link strength
//   angle             [0, pi/2] rotation of q away from p (radians)
//
// Output
//   Final cell positions on stdout, one cell per line: x,y,z

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include "./yalla/include/dtypes.cuh"
#include "./yalla/include/inits.cuh"
#include "./yalla/include/links.cuh"
#include "./yalla/include/mesh.cuh"
#include "./yalla/include/property.cuh"
#include "./yalla/include/solvers.cuh"
#include "./yalla/include/david_solver.cuh"
#include "./yalla/include/vtk.cuh"

#include <climits>
#include <cstdlib>

template<typename Pt>
__global__ void first_nonfinite(const int n, const Pt* d_X, int* d_bad)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto X = d_X[i];
    if (!isfinite(X.x) or !isfinite(X.y) or !isfinite(X.z)) atomicMin(d_bad, i);
}

// ---- Parameters ---------------------------------------------------------------

constexpr auto n = 50; //1024;                  // number of cells 50, 100, whatever
constexpr auto prots_per_cell = 1;

constexpr auto r_max = 1.2f;              // max contact distance between cells
constexpr auto r0 = 0.8f;                 // preferred cell-cell distance
constexpr auto k_rep = 1.0f;              // repulsion stiffness
constexpr auto k_adh = 1.0f;              // adhesion stiffness
constexpr auto force_factor = 3.0f;       // scales all forces

constexpr auto r_prot = 1.0f;             // max protrusion length
constexpr auto prot_half_life = 1.0f;     // protrusion half-life
constexpr auto max_prot_attempts = 25;    // partner draws before giving up

constexpr auto dt = 0.1f;                 // Euler time step
constexpr auto cont_time = 50.0f;         // 1000 time units ~ 40 h
constexpr auto n_time_steps = static_cast<int>(cont_time / dt);

// STRATEGY 1 = AND condition, 2 = OR condition on protrusion formation
#ifndef PROT_STRATEGY
#define PROT_STRATEGY 1 // the currently performed runs need to be swapped in their names later on -- i think i messed up...
#endif

constexpr auto strategy = PROT_STRATEGY;  // 1: both confinements, 2: either one
static_assert(strategy == 1 or strategy == 2, "PROT_STRATEGY must be 1 or 2");

__constant__ float3 d_p;                  // first confinement axis (unit vector)
__constant__ float3 d_q;                  // second confinement axis (unit vector)
__constant__ float d_alpha_p;
__constant__ float d_alpha_q;
__constant__ float d_ks;



// ---- Forces -------------------------------------------------------------------

template<typename Pt>
__device__ float friction(Pt Xi, Pt r, float dist, int i, int j)
{
    return dist < r_max ? 1.0f : 0.0f;
}

template<typename Pt>
__device__ Pt pairwise_force(Pt Xi, Pt r, float dist, int i, int j)
{
    Pt dF{0};
    if (i == j or dist < 1e-6f or dist > r_max) return dF;

    const auto F = force_factor * (k_rep * fmaxf(r0 - dist, 0.0f) - k_adh * fmaxf(dist - r0, 0.0f));
    dF.x = r.x * F / dist;
    dF.y = r.y * F / dist;
    dF.z = r.z * F / dist;
    return dF;
}

// Constant-magnitude pull between the two ends of a protrusion
template<typename Pt>
__device__ void constant_force(const Pt* __restrict__ d_X, const int a,
    const int b, const float strength, Pt* d_dX)
{
    const auto r = d_X[a] - d_X[b];
    const auto dist = norm3df(r.x, r.y, r.z);

    if (a == b or dist < 1e-6f) return;

    const auto F = force_factor * d_ks;
    atomicAdd(&d_dX[a].x, -F * r.x / dist);
    atomicAdd(&d_dX[a].y, -F * r.y / dist);
    atomicAdd(&d_dX[a].z, -F * r.z / dist);
    atomicAdd(&d_dX[b].x, F * r.x / dist);
    atomicAdd(&d_dX[b].y, F * r.y / dist);
    atomicAdd(&d_dX[b].z, F * r.z / dist);
    return;
}



// ---- Protrusion dynamics ------------------------------------------------------

// Is a protrusion at angle acos(cos_angle) to an axis allowed? Axis sign is irrelevant.
//   alpha <= 0: keep near the axis,       c >= -alpha   (alpha = 0: every link)
//   alpha >  0: keep away from the axis,  c <= 1 - alpha
__device__ bool within_confinement(const float c, const float alpha){

    
    return (alpha >= 0.0f) ? (c >= -alpha) : (c <= 1.0f - alpha);
}

template<typename Pt>
__global__ void update_protrusions(const int n_cells,
    const Grid* __restrict__ d_grid, const Pt* __restrict__ d_X,
    curandState* d_state, Link* d_link, const float prot_prob)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cells * prots_per_cell) return;

    const auto j = i / prots_per_cell;       // index in grid-sorted order
    const auto a = d_grid->d_point_id[j];    // actual cell index
    auto link = &d_link[a * prots_per_cell + i % prots_per_cell];

    // Uninitialised links are always drawn, others are redrawn with prob. prot_prob
    const auto initialized = (link->a != 0) or (link->b != 0);
    const auto roll = curand_uniform(&d_state[i]);
    if (initialized and roll > prot_prob) return;

    auto b = a;  // fallback self-link, skipped by the link-force kernel
    for (auto attempt = 0; attempt < max_prot_attempts; attempt++) {
        // Random cell from a random neighbouring grid cube
        const auto cube = d_grid->d_cube_id[j] +
            d_nhood[min(static_cast<int>(curand_uniform(&d_state[i]) * 27), 26)];
        const auto cells_in_cube =
            d_grid->d_cube_end[cube] - d_grid->d_cube_start[cube] + 1;
        if (cells_in_cube < 1) continue;

        const auto candidate = d_grid->d_point_id[d_grid->d_cube_start[cube] +
            min(static_cast<int>(curand_uniform(&d_state[i]) * cells_in_cube),
                cells_in_cube - 1)];
        if (candidate == a) continue;

        const auto r = d_X[a] - d_X[candidate];
        const auto dist = norm3df(r.x, r.y, r.z);
        if (dist > r_prot) continue;

        const auto dot_pr = fabsf(d_p.x * r.x + d_p.y * r.y + d_p.z * r.z) / dist;
        const auto dot_qr = fabsf(d_q.x * r.x + d_q.y * r.y + d_q.z * r.z) / dist;

        const auto ok_p = within_confinement(dot_pr, d_alpha_p);
        const auto ok_q = within_confinement(dot_qr, d_alpha_q);
        if ((strategy == 1) ? (ok_p and ok_q) : (ok_p or ok_q)) {
            b = candidate;
            break;
        }
    }

    D_ASSERT(a < n_cells);
    D_ASSERT(b < n_cells);
    link->a = a;
    link->b = b;
}



// ---- Main ---------------------------------------------------------------------

int main(int argc, char const* argv[])
{
    if (argc != 5) {
        std::cerr << "Usage: " << argv[0] << " alpha_p alpha_q ks angle\n";
        return 1;
    }

    float alpha_p, alpha_q, ks, angle;
    try {
        alpha_p = std::stof(argv[1]);
        alpha_q = std::stof(argv[2]);
        ks      = std::stof(argv[3]);
        angle   = std::stof(argv[4]);
    } catch (const std::exception&) {
        std::cerr << "Error: alpha_p, alpha_q, ks and angle must be numbers.\n";
        return 1;
    }
    if (angle < 0.0f or angle > 0.5f * M_PI + 1e-6f) {
        std::cerr << "Error: angle must be in [0, pi/2] radians.\n";
        return 1;
    }

    bool out = true; int steps_between_output = 100;

    // Confinement axes: p along z, q = p rotated about y by angle
    const float3 p{0.0f, 0.0f, 1.0f};
    const float3 q{std::sin(angle), 0.0f, std::cos(angle)};
    cudaMemcpyToSymbol(d_p, &p, sizeof(float3));
    cudaMemcpyToSymbol(d_q, &q, sizeof(float3));
    cudaMemcpyToSymbol(d_alpha_p, &alpha_p, sizeof(float));
    cudaMemcpyToSymbol(d_alpha_q, &alpha_q, sizeof(float));
    cudaMemcpyToSymbol(d_ks, &ks, sizeof(float));

    //Vtk_input input("initial_conditions.vtk");
    //int n_0 = input.n_points;

    Solution<float3, Gabriel_solver> cells{n, 200, r_max};
    //*cells.h_n = n_0;
    //input.read_positions(cells);
    relaxed_sphere(0.7, cells);

    cells.copy_to_device();

    // Protrusions
    Links protrusions{n * prots_per_cell, ks};
    protrusions.set_d_n(n * prots_per_cell);
    const auto prot_prob = std::log(2.0f) * dt / prot_half_life;

    auto protrusion_forces = [&](const int /*n*/,
        const float3* __restrict__ d_X, float3* d_dX) {
        link<float3, constant_force><<<(protrusions.get_d_n() + 31) / 32, 32>>>(
            d_X, d_dX, protrusions.d_link, protrusions.get_d_n(), protrusions.strength);
    };

    Grid grid{n, 200};

    Vtk_output output{"result_protrusion"};

    auto run = [&](const int n_steps, bool out=false, int steps_between_output=50) {
        for (auto step = 0; step <= n_steps; step++) {
            protrusions.set_d_n(cells.get_d_n() * prots_per_cell);
            grid.build(cells, r_max);
            update_protrusions<float3><<<(protrusions.get_d_n() + 31) / 32, 32>>>(
                cells.get_d_n(), grid.d_grid, cells.d_X, protrusions.d_state,
                protrusions.d_link, prot_prob);
            cells.take_step<pairwise_force, friction>(dt, protrusion_forces);

            if (out) {
                if (step % steps_between_output == 0) {
                    cells.copy_to_host();
                    protrusions.copy_to_host();
                    output.write_positions(cells);
                    output.write_links(protrusions);
                }
            }
        }
    };

    run(n_time_steps, out, steps_between_output);    // protrusions are drawn from scratch on the first step

    // Output: one line per cell, "x,y,z", on stdout. %.9g round-trips a float exactly.
    // Keep stdout for data only; anything diagnostic goes to stderr.
    //cells.copy_to_host();
    //for (auto i = 0; i < n; i++)
    //    std::printf("%.9g,%.9g,%.9g\n", cells.h_X[i].x, cells.h_X[i].y, cells.h_X[i].z);

    return 0;
}