#pragma once
// Compensated products shared by the 64-channel forward and adjoint.
// Store both terms at BF16 range. Only the residual-residual product is
// omitted, and all matrix products accumulate into FP32 registers.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
namespace hotpp_bf16 {
struct Split {
    unsigned hi,lo;
    __device__ __forceinline__ Split(float2 x) {
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(hi) : "f"(x.y),"f"(x.x));
        const float a=x.x-__uint_as_float(hi<<16),b=x.y-__uint_as_float(hi&0xffff0000);
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(lo) : "f"(b),"f"(a));
    }
};

struct Fragment {
    float d[4];
    __device__ __forceinline__ void mma(unsigned a,unsigned b,unsigned c,unsigned e,
                                        unsigned x,unsigned y) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
            : "r"(a),"r"(b),"r"(c),"r"(e),"r"(x),"r"(y));
    }
    __device__ __forceinline__ void update(Fragment& low,const Split* a,uint4 h) {
        low.mma(a[0].lo,a[1].lo,a[2].lo,a[3].lo,h.x,h.y);
        low.mma(a[0].hi,a[1].hi,a[2].hi,a[3].hi,h.z,h.w);
        mma(a[0].hi,a[1].hi,a[2].hi,a[3].hi,h.x,h.y);
    }
};
} // namespace hotpp_bf16
#endif
