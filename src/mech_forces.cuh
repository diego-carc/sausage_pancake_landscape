#pragma once

#include <cuda_runtime.h>
#include <stdexcept>

namespace mech_forces{

    __constant__ float d_pi_rep;
    __constant__ float d_pi_adh;
    __constant__ float d_r_max;

    inline void set_parameters(
        float pi_rep,
        float pi_adh,
        float r_max)
    {
        cudaError_t error;

        error = cudaMemcpyToSymbol(
            d_pi_rep, &pi_rep, sizeof(float));

        if (error != cudaSuccess){
            throw std::runtime_error(cudaGetErrorString(error));
        }

        error = cudaMemcpyToSymbol(
            d_pi_adh, &pi_adh, sizeof(float));

        if (error != cudaSuccess){
            throw std::runtime_error(cudaGetErrorString(error));
        }

        error = cudaMemcpyToSymbol(
            d_r_max, &r_max, sizeof(float));

        if (error != cudaSuccess){
            throw std::runtime_error(cudaGetErrorString(error));
        }
    }

    template<class Cell>
    __device__ Cell linear_force(
        Cell lambda_i,
        Cell lambda_ij,
        float rho_ij,
        int i,
        int j)
    {
        // All length variables are in r0 units.
        Cell dF{};

        if (i == j || rho_ij < 1e-6f){
            return dF;
        }

        if (rho_ij > d_r_max){
            return dF;
        }

        auto F = (1.f - rho_ij) *
            (rho_ij < 1.f ? d_pi_rep : d_pi_adh);

        dF = lambda_ij / rho_ij * F;

        return dF;
    }

}