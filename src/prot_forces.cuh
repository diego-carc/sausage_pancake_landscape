#pragma once

namespace prot_forces{

    // Constant-magnitude pull between the two ends of a protrusion
    template<class Cell>
    __device__ void constant_force(const Cell* __restrict__ d_X, const int a, const int b, const float strength, Cell* d_dX){
        
        const auto r = d_X[a] - d_X[b];
        const auto dist = norm3df(r.x, r.y, r.z);
        if (a == b or dist < 1e-6f) return;

        // Forces are relative to Ks
        const auto F = strength;
        atomicAdd(&d_dX[a].x, -F * r.x / dist);
        atomicAdd(&d_dX[a].y, -F * r.y / dist);
        atomicAdd(&d_dX[a].z, -F * r.z / dist);
        atomicAdd(&d_dX[b].x, F * r.x / dist);
        atomicAdd(&d_dX[b].y, F * r.y / dist);
        atomicAdd(&d_dX[b].z, F * r.z / dist);
        return;
    }


}