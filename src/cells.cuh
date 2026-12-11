#pragma once
#include "../external/yalla/include/dtypes.cuh"
#include "../external/yalla/include/polarity.cuh"

template<int N>
class cell {
public:
    static_assert(N > 0, "A cell must have at least one polarity.");
    static constexpr int N_POLARITIES = N;

    // Position: required by Yalla.
    float x;
    float y;
    float z;

    // Embedded array: no pointers or dynamic allocation.
    Polarity polarities[N_POLARITIES];

    // Component-wise addition, used by Yalla's solver.
    friend __host__ __device__
    cell& operator+=(cell& a, const cell& b)
    {
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;

        return a;
    }

    // Component-wise multiplication by a scalar.
    friend __host__ __device__
    cell& operator*=(cell& a, float factor)
    {
        a.x *= factor;
        a.y *= factor;
        a.z *= factor;

        return a;
    }

    
    friend __device__ __host__ cell operator-(const cell& a, const cell& b){
        auto diff = a;
        diff -= b;
        return diff;
    }

    friend __device__ __host__ cell& operator-=(const cell& a, const cell& b)
    {
        a += -1 * b;
        return a;
    }
};

// Enable Yalla's generic arithmetic operators for this type.
// Define this at global scope, before using cell with the solver.
template<int N>
struct Is_vector<cell<N>> : public std::true_type {};