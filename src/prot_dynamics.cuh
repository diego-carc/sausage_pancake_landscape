#pragma once

#include <cmath>
#include "./cells.cuh"
#include "../external/yalla/include/links.cuh"
#include "../external/yalla/include/polarity.cuh"
#include "../external/yalla/include/dtypes.cuh"

// Helper function
// Helper function
template<class VectorA, class VectorB>
__device__ float cosine_between(const VectorA& a, const VectorB& b) {
    const float dot = a.x * b.x + a.y * b.y + a.z * b.z;
    const float norm_a = norm3df(a.x, a.y, a.z);
    const float norm_b = norm3df(b.x, b.y, b.z);

    return dot / (norm_a * norm_b);
}

template<class Cell>
__device__ bool within_confinement(
    const Cell& cell_i,
    const Cell& cell_j,
    const float d_l_max,
    const float d_cos_alpha,
    const bool any = false)
{
    auto r = cell_i - cell_j;
    const float dist = norm3df(r.x, r.y, r.z);

    if (dist > d_l_max) {
        return false;
    }

    bool is_within = false;

    for (int i = 0; i < cell_i.N_POLARITIES; i++){
        const Polarity ith_polarity = cell_i.polarities[i];
        const float3 pol_vec = pol_to_float3(ith_polarity);
        const float cosine = cosine_between(pol_vec, r);

        const bool polarity_is_within =
            (d_cos_alpha >= 0.0f)
                ? (fabsf(cosine) >= fabsf(d_cos_alpha))
                : (fabsf(cosine) <= fabsf(d_cos_alpha));

        if (any && polarity_is_within) {
            return true;
        }

        if (!any && !polarity_is_within) {
            return false;
        }

        is_within = true;
    }

    return is_within;
}

// Define protrusion dynamics
namespace prot_dynamics{

    __constant__ float d_l_max;
    __constant__ float d_cos_alpha;
    __constant__ bool d_any;


    inline void set_parameters(
        float l_max,
        float cos_alpha,
        bool any){
        cudaError_t error;

        error = cudaMemcpyToSymbol(
            d_l_max, &l_max, sizeof(float));

        if (error != cudaSuccess){
            throw std::runtime_error(cudaGetErrorString(error));
        }

        error = cudaMemcpyToSymbol(
            d_cos_alpha, &cos_alpha, sizeof(float));

        if (error != cudaSuccess){
            throw std::runtime_error(cudaGetErrorString(error));
        }

        error = cudaMemcpyToSymbol(
            d_any, &any, sizeof(bool));

        if (error != cudaSuccess){
            throw std::runtime_error(cudaGetErrorString(error));
        }
    }


    template<class Cell>
    __global__ void greedy_redraw_kernel(int n_cells, int prots_per_cell, const Cell* d_X, Link* d_link){
        
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n_cells) return;

        auto cell_i = d_X[i];

        int k = 0;
        for (int j = 0; j < prots_per_cell; j++){
            int link_index = i*prots_per_cell + j;
            d_link[link_index].a = i;
            d_link[link_index].b = i;

            while (k < n_cells and d_link[link_index].b == i){
                auto cell_j = d_X[k];
                if (k != i and within_confinement(cell_i, cell_j, d_l_max, d_cos_alpha, d_any)){
                    d_link[link_index].b = k;
                }
                k++;
            }

        }
    }

    template<class Cell>
    void greedy_redraw(int n_cells, int prots_per_cell, const Cell* d_X, Links& protrusions){
        
        constexpr int block_size = 32;

        greedy_redraw_kernel<Cell><<<(n_cells + block_size - 1) / block_size, block_size>>>(n_cells, prots_per_cell, d_X, protrusions.d_link);
    }
}




