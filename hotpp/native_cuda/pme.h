#pragma once
#include "engine.h"

// Additional descriptors for the opt-in PME entry point. The v1 short-range
// ABI (and its scalar-only archive format) stays unchanged. All weight and
// frame pointers reference device memory owned by the caller.
struct MultipoleHead {
    const float *weight, *transpose, *bias, *last, *gain, *offset;
    float last_bias;
    const float* element_bias;
};
struct PmeSpec {
    MultipoleHead head[3];  // charge, dipole, trace-free quadrupole
    const double *cell;    // unstrained 3x3 row basis
    int nx,ny,nz,self;
    float alpha,normalization,power,eps,clamp,spacing;
    const int* types;        // optional atomic-number to center-table index
    const float* site_bias;  // optional per-element output bias
};

extern "C" const char *hotpp_prepare_pme(
    const Potential*,const Frame*,int n,int capacity,cudaStream_t,void**,size_t*,
    Geometry64,int float4_tables,const void *exact_radial,size_t limit,
    size_t *full_bytes,int *kept,const PmeSpec*,int compensated);

// Select an existing grid (0), record a new grid in the same arena (1),
// or request a larger arena (-1). Always call from the owning stream.
extern "C" const char *hotpp_pme_select(void*,int,int,int,cudaStream_t,int*);

// Current graph count and layout. Does not allocate or synchronize the GPU.
extern "C" int hotpp_pme_info(const void*,int* columns,int* planes,float* exponent);

// cuFFT automatic allocation is disabled. The dense grid or sparse
// stencil list, active bands and FFT scratch share the caller's arena.
class PmePlan {
public:
    PmePlan(const PmeSpec&,int n,int width,bool derivatives,bool strain);
    PmePlan(const PmeSpec&,int n,int width,bool derivatives,bool strain,bool compensated);
    ~PmePlan();
    PmePlan(const PmePlan&)=delete;
    PmePlan& operator=(const PmePlan&)=delete;
    // At the end of execute only the virial must survive until the
    // final strain reduction. The rest can alias short-range scratch.
    static constexpr size_t retained_bytes=256;
    size_t bytes() const;
    void describe(int& columns,int& planes,float& exponent) const;
    void execute(const Potential&,Frame,Geometry64,const int *order,
                 float* const* state,void* buffer,cudaStream_t);
    const double* virial() const;
private:
    struct Impl;
    Impl *impl;
};
