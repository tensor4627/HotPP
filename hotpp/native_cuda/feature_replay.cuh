#pragma once
// Mid-budget force plans retain all preactivations but cycle the transformed
// layer inputs. A missing input is reconstructed from the residual identity
// h[l] = embedding + sum_{j<l} activation(z[j]), then projected by U[l].
// No coordinates, messages, edge factors or channel gradients are cached.
namespace feature_replay {
constexpr int max_prefix=8;
struct Stage {
    const float *s,*v,*t,*vw,*vb,*tw,*tb;
};
struct Output {
    float *y;
    const float *w,*bias;
};
struct Args {
    Stage prefix[max_prefix];
    Output out[3];
};

template<int C,int D>
__device__ __forceinline__ void residual(float *v,const float *z,const float* gain,const float* bias,
                                         int i,int c) {
    float x[D],norm=0.f;
    #pragma unroll
    for(int k=0;k<D;k++) {
        x[k]=z[(D*i+k)*C+c];
        norm+=x[k]*x[k];
    }
    const float gate=1.f/(1.f+expf(-(norm*gain[c]+bias[c])));
    #pragma unroll
    for(int k=0;k<D;k++)v[k]+=gate*x[k];
}

template<int C>
__global__ void reconstruct(int n,int layer,const int64_t *species,const float *embedding,Args a) {
    constexpr int rows=C==32?4:1;
    struct Row { float4 sv[C],lo[C],hi[C]; float last[C]; };
    __shared__ Row storage[rows];
    const int row=threadIdx.x/C,c=threadIdx.x%C,i=blockIdx.x*rows+row;
    if(i>=n)return;
    float v[13]={};
    v[0]=embedding[species[i]*C+c];
    #pragma unroll 1
    for(int l=0;l<layer;l++) {
        const auto& p=a.prefix[l];
        const float s=p.s[i*C+c];
        v[0]+=s*(1.f/(1.f+expf(-s)));
        residual<C,3>(v+1,p.v,p.vw,p.vb,i,c);
        residual<C,9>(v+4,p.t,p.tw,p.tb,i,c);
    }
    Row& r=storage[row];
    r.sv[c]=make_float4(v[0],v[1],v[2],v[3]);
    r.lo[c]=make_float4(v[4],v[5],v[6],v[7]);
    r.hi[c]=make_float4(v[8],v[9],v[10],v[11]);
    r.last[c]=v[12];
    if constexpr(C==32) __syncwarp(); else __syncthreads();
    float y[13]={};
    #pragma unroll 4
    for(int k=0;k<C;k++) {
        const int off=k*C+c;
        const float ws=a.out[0].w[off],wv=a.out[1].w[off],wt=a.out[2].w[off];
        const float4 b=r.sv[k],d=r.lo[k],e=r.hi[k];
        y[0]+=b.x*ws;
        y[1]+=b.y*wv;y[2]+=b.z*wv;y[3]+=b.w*wv;
        y[4]+=d.x*wt;y[5]+=d.y*wt;y[6]+=d.z*wt;y[7]+=d.w*wt;
        y[8]+=e.x*wt;y[9]+=e.y*wt;y[10]+=e.z*wt;y[11]+=e.w*wt;
        y[12]+=r.last[k]*wt;
    }
    #pragma unroll
    for(int r=0;r<3;r++) {
        const int count=r==0 ? 1 : r==1 ? 3 : 9;
        const int start=r==0 ? 0 : r==1 ? 1 : 4;
        const float shift=a.out[r].bias?a.out[r].bias[c]:0.f;
        #pragma unroll
        for(int j=0;j<count;j++) a.out[r].y[(i*count+j)*C+c]=y[start+j]+shift;
    }
}
} // namespace feature_replay
