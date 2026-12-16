#pragma once
// Included from grouped_backward.cuh, inside dense. Eight warps process
// eight centers for one half of the channels. Warp pairs handle, in order,
// the scalar/diagonal, vector, off-diagonal and remaining tensor paths.
// A second octet in the same CTA uses the identical schedule independently.
namespace adjoint64 {
__device__ __forceinline__ Compact unpack(const SharedProjection& tile,int lane) {
    Compact a;
    const float2 pair=tile.pair[lane];
    const float4 top=tile.planes[0][lane],mid=tile.planes[1][lane];
    a.a=pair.x;a.r00=pair.y;a.r11=top.x;a.r22=top.y;
    a.w[0][0]=top.z;a.w[1][1]=top.w;a.w[2][2]=mid.x;
    a.h[0][0]=mid.y;a.h[1][1]=mid.z;a.h[2][2]=mid.w;
    float values[36];
    #pragma unroll
    for(int j=0;j<9;j++) {
        const float4 v=tile.planes[2+j][lane];
        values[4*j]=v.x;values[4*j+1]=v.y;
        values[4*j+2]=v.z;values[4*j+3]=v.w;
    }
    #pragma unroll
    for(int j=0;j<3;++j) {
        a.l[j]=values[j];a.m[j]=values[3+j];
        a.n[j]=values[6+j];a.o[j]=values[9+j];
        #pragma unroll
        for(int k=0;k<3;++k) {
            if(k!=j) {
                const int d=j*2+k-(k>j);
                a.w[j][k]=values[12+d];
                a.h[j][k]=values[18+d];
            }
            a.z[j][k]=values[24+3*j+k];
        }
    }
    a.r01=values[33];a.r02=values[34];a.r12=values[35];
    return a;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=800
using hotpp_bf16::Split;
using hotpp_bf16::Fragment;

// Pad consecutive centers to distribute the eight B-fragment reads.
// The gate tile and the projected output have disjoint lifetimes.
struct Stage {float a[13][64]; float pad[8];};
static_assert(sizeof(Stage)<=sizeof(SharedRow<64>));

__device__ __forceinline__ void activate(const LayerData& p,int i,int c,Stage& row) {
    const int k=i*64+c;
    const float value=p.z.s[k],s=1.f/(1.f+expf(-value));
    float v[3],t[9];
    gate_grad<3,64,false>(p.z.v,p.state.v,p.vw,p.vb,i,c,v,nullptr);
    gate_grad<9,64,false>(p.z.t,p.state.t,p.tw,p.tb,i,c,t,nullptr);
    row.a[0][c]=p.state.s[k]*(s*(1.f+value*(1.f-s)));
    #pragma unroll
    for(int d=0;d<3;d++)row.a[1+d][c]=v[d];
    #pragma unroll
    for(int d=0;d<9;d++)row.a[4+d][c]=t[d];
}
template<int Part>
__device__ __forceinline__ void calc(const LayerData& p,Stage* inputs,int lane,int half,Fragment (&sum)[12]) {
    const int idx=lane/4,q=lane%4;
    const auto& m=inputs[idx];
    const uint4* w=reinterpret_cast<const uint4*>(p.packed);
    #pragma unroll 1
    for(int k=0;k<4;++k) {
        const auto update=[&](int d,int path,int a,int b=-1){
            const auto x=[&](int comp,int off){return *reinterpret_cast<const float2*>(m.a[comp]+16*k+2*q+off);};
            float2 r=x(a,0),s=x(a,8);
            if(b>=0) {
                float2 v=x(b,0),t=x(b,8);
                r.x+=v.x;r.y+=v.y;s.x+=t.x;s.y+=t.y;
            }
            const int pos=((path*4+half)*4+k)*64+lane;
            const uint4 hi=__ldg(w+pos),lo=__ldg(w+pos+32);
            const Split x0(r),x1(s);
            sum[d].mma(lo.x,lo.y,lo.z,lo.w,x0.hi,x1.hi);
            sum[d].mma(hi.x,hi.y,hi.z,hi.w,x0.lo,x1.lo);
            sum[d].mma(hi.x,hi.y,hi.z,hi.w,x0.hi,x1.hi);
        };
        if constexpr(Part==0) {
            #pragma unroll
            for(int j=0;j<3;j++){
                update(j,j,0);
                update(j+3,8,4+4*j);
                update(j+6,9,4+4*j);
                update(j+9,11,4+4*j);
            }
        } else if constexpr(Part==1) {
            #pragma unroll
            for(int j=0;j<4;j++)
                #pragma unroll
                for(int h=0;h<3;h++)update(3*j+h,4+j,1+h);
        } else if constexpr(Part==2) {
            // Row-major off-diagonals of each 3x3 tensor are 1,2,3,5,6,7.
            #pragma unroll
            for(int j=0;j<2;j++)
                #pragma unroll
                for(int h=0;h<6;h++)update(j*6+h,9+j*2,5+h+(h>=3));
        } else {
            #pragma unroll
            for(int j=0;j<9;j++)update(j,10,4+j);
            update(9,8,5,7);
            update(10,8,6,10);
            update(11,8,9,11);
        }
    }
}
template<int Part,bool Sym>
__device__ __forceinline__ void scatter(SharedRow<64>* rows,int lane,int half,Fragment (&sum)[12]){
    const int idx=lane/4,q=lane%4;
    #pragma unroll
    for(int i=0;i<4;++i){
        if constexpr(Part==3 && Sym) {
            sum[1].d[i]+=sum[3].d[i];
            sum[2].d[i]+=sum[6].d[i];
            sum[5].d[i]+=sum[7].d[i];
        }
        auto& r=rows[2*q+i%2].projection;
        int col=half*16+idx+(i/2)*8;
        if constexpr(Part==0) {
            r.pair[col]=make_float2(sum[0].d[i],2*sum[3].d[i]);
            r.planes[0][col]=make_float4(2*sum[4].d[i],2*sum[5].d[i],sum[6].d[i]+sum[1].d[i],sum[7].d[i]+sum[1].d[i]);
            r.planes[1][col]=make_float4(sum[8].d[i]+sum[1].d[i],sum[9].d[i]+sum[2].d[i],sum[10].d[i]+sum[2].d[i],sum[11].d[i]+sum[2].d[i]);
        } else {
            #pragma unroll
            for(int k=0;k<3;k++)
                r.planes[2+(Part-1)*3+k][col]=make_float4(sum[k*4].d[i],sum[k*4+1].d[i],sum[k*4+2].d[i],sum[k*4+3].d[i]);
        }
    }
}
#endif
} // namespace adjoint64
