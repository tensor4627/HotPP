// Fixed-capacity CUDA graph for a frozen short-range potential.
// Python prepares descriptors once. Replay needs no autograd or graph tracing.
// These device-side bounds checks protect the index and neighbor buffers.
// Keep them active in release builds too.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "engine.h"
#ifdef HOTPP_WITH_PME
#include "pme.h"
#include <functional>
#else
struct PmeSpec;
#endif
#include "projection.cuh"
#include "channels64.cuh"
#include "start_channels.cuh"
#include "feature_replay.cuh"
#include "mma_bf16.cuh"
#include "packed_linear.cuh"
#include "exact_radial.cuh"
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <cassert>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
constexpr int B = 256;
int blocks(int count) { return (count-1)/B+1; }
__device__ float3 transform(float3 a, const float* s) {
    if (!s) return a;
    return make_float3(a.x*s[0]+a.y*s[3]+a.z*s[6],
                       a.x*s[1]+a.y*s[4]+a.z*s[7],
                       a.x*s[2]+a.y*s[5]+a.z*s[8]);
}
__device__ float3 load3(const float* p, int i) {
    return reinterpret_cast<const float3*>(p)[i];
}
// The adaptive grid may be finer in some layers. Only the analytic
// envelope and its derivative are independent of knot spacing.
bool shared_cutoff(const Potential& p) {
    const Radial& r=p.layers[0].radial;
    if((p.width!=32 && p.width!=64) || r.scale<=0 || r.origin<=0 || r.origin>=INT32_MAX/(12*p.width))
        return false;
    for(int i=1;i<p.count;++i) {
        const Radial& t=p.layers[i].radial;
        if(t.scale<=0 || t.origin<=0 || t.origin>=INT32_MAX/(12*p.width) ||
           t.power!=r.power ||
           t.cutoff!=r.cutoff || t.start!=r.start) return false;
    }
    return true;
}
__global__ void pack_coefficients(const float *src, float4 *dst, int count, int width) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    const int stride=3*width;
    const float *p=src+(i/stride)*4*stride+i%stride;
    dst[i]=make_float4(p[0],p[stride],p[2*stride],p[3*stride]);
}
// Subtract in the input precision. Rounding each absolute coordinate
// separately can lose much of a short bond in a large periodic cell.
__device__ float3 displacement(Geometry64 wide,int i,int j,int e) {
    const double *a=wide.positions+3*i, *b=wide.positions+3*j, *t=wide.offsets+3*e;
    return make_float3(float(b[0]+t[0]-a[0]),float(b[1]+t[1]-a[1]),float(b[2]+t[2]-a[2]));
}
// Z-order work permutation. Only scheduling changes with these keys.
__device__ unsigned dilate(unsigned x) {
    x &= 0x3ff;
    x=(x^(x<<16)) & 0x030000FF;
    x=(x^(x<<8)) & 0x0300F00F;
    x=(x^(x<<4)) & 0x030C30C3;
    return (x^(x<<2)) & 0x09249249;
}
__global__ void sort_keys(int n,Frame f,Geometry64 wide,unsigned* keys,int* row,float inv) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const float3 pos=wide.positions ?
        make_float3(wide.positions[3*i],wide.positions[3*i+1],wide.positions[3*i+2]) :
        load3(f.positions,i);
    keys[i]=dilate(__float2int_rd(pos.x*inv)) |
                 (dilate(__float2int_rd(pos.y*inv))<<1) |
                 (dilate(__float2int_rd(pos.z*inv))<<2);
    row[i]=i;
}
__global__ void permute(int n,const int* row,int* rank,const int64_t* z,int64_t* sorted) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const int atom=row[i];
    rank[atom]=i;
    sorted[i]=z[atom];
}
template<bool Shared, bool Wide>
__global__ void histogram(Geometry g, Frame f, Radial grid, Geometry64 wide, const int* rank) {
    const int e = blockIdx.x*blockDim.x + threadIdx.x;
    if (e >= g.e) return;
    const int64_t src = f.src[e];
    // Padding is not a neighbor: remove it from both traversals, even at
    // high spare capacity. No old pair or old coordinate is read on replay.
    if (src == INT64_MIN) { g.i[e] = -1; return; }
    const int64_t dst = f.dst[e];
    assert(src >= 0 && src < g.n && dst >= 0 && dst < g.n);
    const int i=src, j=dst;
    const int ri=rank ? rank[i] : i, rj=rank ? rank[j] : j;

    float3 dr;
    if constexpr(Wide) {
        dr=transform(displacement(wide,i,j,e),f.scaling);
    } else {
        const float3 a=transform(load3(f.positions,i),f.scaling);
        const float3 b=transform(load3(f.positions,j),f.scaling);
        const float3 t=transform(load3(f.offsets,e),f.scaling);
        dr=make_float3(b.x+t.x-a.x,b.y+t.y-a.y,b.z+t.z-a.z);
    }
    const float x=dr.x, y=dr.y, z=dr.z;
    const float r=sqrtf(x*x+y*y+z*z);
    assert(r>0.f && isfinite(r));
    // The shared table contract guarantees the same strict cutoff in every
    // layer. Omit inactive slots from both CSR views and the final chain.
    // Keep endpoint validation and the displacement check even for padding.
    if constexpr(Shared) {
        if(r>=grid.cutoff) { g.i[e]=-1; return; }
    }
    g.i[e]=ri;
    g.j[e]=rj;
    reinterpret_cast<int2*>(g.grad)[e] =
        make_int2(atomicAdd(g.ip+ri,1), atomicAdd(g.jp+rj,1));
    g.du[e]=make_float4(x/r,y/r,z/r,r);
    if constexpr (Shared) {
        if(r < grid.cutoff) {
            const float2 w=hotpp_exact::envelope(grid,r);
            g.points[e]={w.x,w.y};
        }
    }
}
// Put active geometry in center CSR order. io now maps each compact
// slot back to its physical input edge for the final chain rule.
__global__ void reorder_dense(Geometry g,Geometry raw) {
    const int e=blockIdx.x*blockDim.x+threadIdx.x;
    if(e>=g.e || raw.i[e]<0) return;
    const int2 slot=reinterpret_cast<const int2*>(raw.grad)[e];
    const int i=raw.i[e],j=raw.j[e];
    const int dst=g.ip[i]+slot.x;
    g.i[dst]=i;
    g.j[dst]=j;
    g.du[dst]=raw.du[e];
    g.points[dst]=raw.points[e];
    g.io[dst]=e;
    g.jo[g.jp[j]+slot.y]=dst;
}

__global__ void reorder(Geometry g) {
    const int e=blockIdx.x*blockDim.x+threadIdx.x;
    if (e >= g.e || g.i[e] < 0) return;
    const int2 slot = reinterpret_cast<int2*>(g.grad)[e];
    g.io[g.ip[g.i[e]]+slot.x]=e;
    g.jo[g.jp[g.j[e]]+slot.y]=e;
}

// After the last layer has consumed the reverse CSR, its edge order
// is scratch for grouping body sources. The next frame rebuilds both
// orders before reading either. Replayed prefixes never include End.
template<int G>
__global__ void build_columns(Geometry g) {
    constexpr int HashBits=ColumnTile<G>::hash_bits, Slots=1<<HashBits;
    constexpr int Capacity=Slots/2;
    static_assert(Capacity%B==0);
    __shared__ int tag[Slots], top[Slots], occupied[Capacity], size, elems;
    constexpr int PerThread=Capacity/B;
    const int block=blockIdx.x, t=threadIdx.x;
    const int start=block*G, last=min(g.n,start+G);
    const int a=g.ip[start], end=g.ip[last];
    if(a>=end) return;
    constexpr int span=Capacity;
    for(int base=a;base<end;base+=span) {
        const int stop=min(end,base+span);
        if(t==0) {size=0; elems=0;}
        for(int h=t;h<Slots;h+=blockDim.x) {
            tag[h]=-1;
            top[h]=0;
        }
        __syncthreads();
        int tags[PerThread],offsets[PerThread],edges[PerThread];
        #pragma unroll
        for(int z=0;z<PerThread;++z) {
            const int pos=base+t+z*B;
            edges[z]=-1;
            if(pos>=stop)continue;
            const int e=g.edge_at(pos);
            const int j=g.j[e];
            int h=(unsigned(j)*0x9e3779b9u)>>(32-HashBits);
            for(;;) {
                const int old=atomicCAS(tag+h,-1,j);
                if(old<0) {
                    const int k=atomicAdd(&size,1);
                    occupied[k]=h;
                    break;
                }
                if(old==j) break;
                h=(h+1)&(Slots-1);
            }
            offsets[z]=atomicAdd(top+h,1);
            tags[z]=h;
            edges[z]=e;
        }
        __syncthreads();
        const int used=size;
        for(int k=t;k<used;k+=blockDim.x) {
            const int h=occupied[k],len=top[h];
            const int dst=base+atomicAdd(&elems,len);
            top[h]=dst;
        }
        __syncthreads();
        #pragma unroll
        for(int z=0;z<PerThread;++z) {
            const int e=edges[z];
            if(e<0)continue;
            const int dst=top[tags[z]]+offsets[z];
            g.jo[dst]=int((unsigned(g.i[e]-start)<<ColumnTile<G>::edge_bits)|unsigned(e));
        }
        if(stop<end) __syncthreads();
    }
}

__global__ void embed(int n, int c, int nz, const int64_t* z, const float* table, float* state,
                      const int* types=nullptr,int* groups=nullptr) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t >= n*c) return;
    const int64_t atom=z[t/c];
    assert(atom>=0 && atom<nz);
    float v=table[atom*c+t%c];
    assert(isfinite(v));
    state[t]=v;
    if(types && t%c==0) {
        const int type=types[atom];
        assert(type>=0);
        groups[t/c]=type;
    }
}
template<class T>
__device__ T warp_sum(T v) {
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    return v;
}
// A warp consumes the three terminal moments, evaluates both scalar
// layers and returns their pullbacks in the same three slots.
inline bool supported_head32(const Pair& end,const Pair& read) {
    const auto& a=end.forward;
    const auto& b=end.reverse;
    return channels64::ready<32>(read) && !read.reverse.bias && !b.bias &&
           a.w && b.w && a.k==96 && a.n==32 && b.k==32 && b.n==96 && !a.hi && !b.hi;
}
struct EnergyOutput {
    double *sites;
    const int *rows;
    __device__ void add(double* total,int i,double value) const {
        if(sites) sites[rows ? rows[i] : i]+=value;
        else atomicAdd(total,value);
    }
};
template<class T>
__global__ void head32(Potential p,Frame f,int n,Pair end,float* paths,float* state,bool back,
                       EnergyOutput output) {
    constexpr int C=32;
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/C,c=threadIdx.x%C;
    if(i>=n)return;
    float* src=paths+i*3*C+c;
    float v=0.f;
    #pragma unroll
    for(int a=0;a<3;++a) {
        const float x=src[a*C];
        #pragma unroll 8
        for(int k=0;k<C;++k)
            v=__fmaf_rn(__shfl_sync(0xffffffff,x,k),end.reverse.w[(a*C+k)*C+c],v);
    }
    if(end.forward.bias)v+=end.forward.bias[c];
    const float z=1.f/(1.f+expf(-v));
    const float h=__fmaf_rn(v,z,state[i*C+c]);
    float hidden=0.f;
    #pragma unroll 8
    for(int k=0;k<C;++k)
        hidden=__fmaf_rn(__shfl_sync(0xffffffff,h,k),p.readout.reverse.w[k*C+c],hidden);
    if(p.readout.forward.bias) hidden+=p.readout.forward.bias[c];
    const T x=hidden,w=p.last[c],gate=T(1)/(T(1)+exp(-x));
    if(f.energy || output.sites) {
        const T sum=warp_sum(w*(x*gate));
        if(c==0) {
            T site;
            if constexpr(std::is_same_v<T,float>)
                site=__fadd_rn(__fmul_rn(sum+p.bias,p.stddev),p.mean);
            else site=(sum+p.bias)*p.stddev+p.mean;
            output.add(f.energy,i,double(site+p.ground[f.species[i]]));
        }
    }
    if(!back)return;
    const float grad=p.stddev*w*gate*(1.f+x*(1.f-gate));
    float ds=0.f;
    #pragma unroll 8
    for(int k=0;k<C;++k)
        ds=__fmaf_rn(__shfl_sync(0xffffffff,grad,k),p.readout.forward.w[k*C+c],ds);
    state[i*C+c]=ds;
    const float dv=ds*(z*(1.f+v*(1.f-z)));
    float total[3]={};
    #pragma unroll 8
    for(int k=0;k<C;++k) {
        const float dh=__shfl_sync(0xffffffff,dv,k);
        #pragma unroll
        for(int a=0;a<3;++a) total[a]=__fmaf_rn(dh,end.forward.w[(k*3+a)*C+c],total[a]);
    }
    #pragma unroll
    for(int a=0;a<3;++a) src[a*C]=total[a];
}
// Finish the scalar MLP and seed its derivative in the same pass.
// Compensated plans use double here to limit amplification by stddev.
template<class T>
__global__ void readout(Potential p, Frame f, int n, float* z, bool backward,EnergyOutput output) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i >= n) return;
    const int lane=threadIdx.x%32;
    T sum=0;
    for (int j=lane;j<p.width;j+=32) {
        const int idx=i*p.width+j;
        const T x=z[idx], w=p.last[j];
        const T a=T(1)/(T(1)+exp(-x));
        sum+=w*(x*a);
        if (backward) z[idx]=p.stddev*w*a*(1.f+x*(1.f-a));
    }
    sum=warp_sum(sum);
    if (lane==0 && (f.energy || output.sites)) {
        T site;
        if constexpr(std::is_same_v<T,float>)
            site=__fadd_rn(__fmul_rn(sum+p.bias,p.stddev),p.mean);
        else site=(sum+p.bias)*p.stddev+p.mean;
        output.add(f.energy,i,double(site+p.ground[f.species[i]]));
    }
}
// The width-64 readout can magnify small projection errors before
// cancellation between channels. Accumulate groups of four in FP32,
// then sum in double through SiLU, the derivative seed and site energy.
// Each warp owns one atom and reuses its input lanes for both halves.
__global__ void readout64(Potential p,Frame f,int n,const float* state,float* z,bool backward,
                          EnergyOutput output) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=n)return;
    const int j=threadIdx.x%32;
    constexpr int C=64, chunks=C/32;
    double values[chunks]={};
    constexpr int group=4;
    #pragma unroll
    for(int a=0;a<chunks;++a) {
        const float own=state[i*C+a*32+j];
        #pragma unroll 2
        for(int base=0;base<32;base+=group) {
            float sum[chunks]={};
            #pragma unroll
            for(int k=0;k<group;++k) {
                const float x=__shfl_sync(0xffffffff,own,base+k);
                #pragma unroll
                for(int b=0;b<chunks;++b)
                    sum[b]=__fmaf_rn(x,p.readout.reverse.w[(a*32+base+k)*C+b*32+j],sum[b]);
            }
            #pragma unroll
            for(int b=0;b<chunks;++b) values[b]+=double(sum[b]);
        }
    }
    double energy=0.;
    #pragma unroll
    for(int b=0;b<chunks;++b) {
        const int c=b*32+j;
        const double x=values[b]+(p.readout.forward.bias?p.readout.forward.bias[c]:0.f);
        const double w=p.last[c],gate=1./(1.+exp(-x));
        energy+=w*x*gate;
        if(backward) z[i*C+c]=double(p.stddev)*w*gate*(1.+x*(1.-gate));
    }
    energy=warp_sum(energy);
    if(!j && (f.energy || output.sites))
        output.add(f.energy,i,(energy+p.bias)*double(p.stddev)+double(p.mean)+double(p.ground[f.species[i]]));
}
__device__ __forceinline__ double sum_warp(double value) {
    #pragma unroll
    for(int d=16;d>0;d>>=1) value+=__shfl_down_sync(0xffffffffu,value,d);
    return value;
}
template<bool strain,bool sites=false>
__global__ void chain(Geometry g, Frame f, double* virial, Geometry64 wide,
                      const int* original,hotpp::AtomOutputs out) {
    const int e=blockIdx.x*blockDim.x+threadIdx.x;
    double tensor[9]={};
    if (e<g.e && (original ? e<g.ip[g.n] : g.i[e]>=0)) {
        const int physical=original ? original[e] : e;
        // Features use internal ranks. Positions, forces and virials always
        // use the original endpoints of this physical edge.
        const int i=f.src[physical],j=f.dst[physical];
        float4 u=g.du[e], a=g.grad[e];
        const float dot=u.x*a.x+u.y*a.y+u.z*a.z;
        float dr[3] = {(a.x-dot*u.x)/u.w+a.w*u.x,
                       (a.y-dot*u.y)/u.w+a.w*u.y,
                       (a.z-dot*u.z)/u.w+a.w*u.z};
        if constexpr (sites) {
            // GPUMD assigns r_ji (x) dE/d(r_ij) to the receiving atom j.
            // Periodic self images contribute virial but zero net force.
            constexpr int slot[9]={0,3,4,6,1,5,7,8,2};
            #pragma unroll
            for(int q=0;q<3;q++) {
                if(i!=j) {
                    atomicAdd(out.forces+q*g.n+i,double(dr[q]));
                    atomicAdd(out.forces+q*g.n+j,-double(dr[q]));
                }
                const double r=wide.positions[3*j+q]+wide.offsets[3*physical+q]-wide.positions[3*i+q];
                #pragma unroll
                for(int k=0;k<3;k++) atomicAdd(out.virial+slot[3*q+k]*g.n+j,-r*dr[k]);
            }
        }
        if constexpr (strain) {
            #pragma unroll
            for (int q=0;q<3;q++) {
                const double r=wide.positions ?
                    wide.positions[3*j+q]+wide.offsets[3*physical+q]-wide.positions[3*i+q] :
                    double(f.positions[3*j+q]+f.offsets[3*physical+q]-f.positions[3*i+q]);
                #pragma unroll
                for (int k=0;k<3;k++) tensor[q*3+k]=-r*dr[k];
            }
        }
        if(!sites && f.forces && i!=j) {
            #pragma unroll
            for (int q=0;q<3;q++) {
                // Like AtomicModule, differentiate with respect to the strained
                // Cartesian coordinates. Only the virial uses the initial frame.
                const float val=dr[q];
                atomicAdd(f.forces+3*i+q,val);
                atomicAdd(f.forces+3*j+q,-val);
            }
        }
    }
    if constexpr (strain) {
        // Include periodic self images. Padding lanes contribute zero and
        // participate in both reductions, including in a partial final CTA.
        __shared__ double partial[B/32][9];
        #pragma unroll
        for(int k=0;k<9;k++) {
            const double value=sum_warp(tensor[k]);
            if(threadIdx.x%32==0) partial[threadIdx.x/32][k]=value;
        }
        __syncthreads();
        const int k=threadIdx.x;
        if(k<9) {
            double value=0;
            #pragma unroll
            for(int w=0;w<B/32;w++) value+=partial[w][k];
            virial[k*gridDim.x+blockIdx.x]=value;
        }
    }
}
__global__ void finish(Frame f,const double* v,int count,const double* extra) {
    const int k=threadIdx.x/32, lane=threadIdx.x%32;
    double sum=0;
    for(int p=lane;p<count;p+=32) sum+=v[k*count+p];
    sum=sum_warp(sum);
    if(lane==0) {
        if(extra)sum+=extra[k];
        if(f.virial) f.virial[k]=float(sum);
        if(f.stress) f.stress[k]=-float(sum)/f.volume[0];
    }
}

#ifdef HOTPP_WITH_PME
struct PmeGraph {
    PmeSpec spec;
    PmePlan plan;
    cudaGraphExec_t handle=nullptr;
    PmeGraph(PmeSpec s,int n,int c,bool grad,bool strain,bool compensated)
        :spec(s),plan(s,n,c,grad,strain,compensated) {}
    ~PmeGraph() { if(handle) cudaGraphExecDestroy(handle); }
};
#endif
struct Engine {
    void *workspace=nullptr;
    int replay_inputs=0;
#ifdef HOTPP_WITH_PME
    // All mesh variants use the same input buffers, frame and neural
    // workspace. Only plans and graph executables are shape-specific.
    std::vector<std::unique_ptr<PmeGraph>> meshes;
    std::function<cudaGraphExec_t(PmePlan*)> capture;
    size_t mesh_budget=0;
    int n=0,c=0;
    bool derivatives=false,strain=false,compensated=false;
    // Two neighboring smooth sizes on each of three independent NPT axes.
    // The arena is shared across all eight graph executables.
    static constexpr size_t mesh_cache_limit=8;
#endif
    cudaGraphExec_t executable=nullptr;
    ~Engine() {
#ifdef HOTPP_WITH_PME
        if(!meshes.empty()) {
            executable=nullptr;  // owned by meshes.back()
            meshes.clear();
        }
#endif
        if (executable) cudaGraphExecDestroy(executable);
        if (workspace) cudaFree(workspace);
    }
};
struct Build {
    cudaStream_t stream=nullptr;
    cudaGraph_t graph=nullptr;
    cublasHandle_t handle=nullptr;
    bool capturing=false;
    ~Build() {
        if(capturing) cudaStreamEndCapture(stream,&graph);
        if(graph) cudaGraphDestroy(graph);
        if(handle) cublasDestroy(handle);
        if(stream) cudaStreamDestroy(stream);
    }
};

// Workspace is laid out twice, once for sizing and once for binding.
// No edge-by-channel or per-path tape is saved. One projection buffer
// serves all layers, including their VJPs.
struct Arena {
    char *base;
    size_t size=0;
    template<class T> T* get(size_t count) {
        const size_t start=size;
        size+=(count*sizeof(T)+255)&~size_t(255);
        return base ? reinterpret_cast<T*>(base+start) : nullptr;
    }
};
constexpr int components[]={1,3,9};
struct Tape {float *x[3]{}, *z[3]{};};
// Store a frozen [output, path, input] matrix with the paths adjacent.
// The rank-zero projection uses three paths and pads the fourth with zero.
// Reuse the space of the ordinary packed FP32 coefficients. Each group
// of 32 lanes stores the high and residual A fragments for a 16x16 tile.
__global__ void pack_adjoint64(uint4* dst,const float* src,int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=800
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    const int path=id/512,col=(id/128)%4,k=(id/32)%4,lane=id%32;
    if(path>=count)return;
    const int row=col*16+lane/4;
    unsigned hi[4],lo[4];
    #pragma unroll
    for(int t=0;t<4;t++) {
        const int skip=(t/2)*8,channel=(t%2)*8;
        const float* w=src+((k*16+2*(lane%4)+skip)*count+path)*64+row+channel;
        const float a=w[0],b=w[count*64];
        const hotpp_bf16::Split value(make_float2(a,b));
        hi[t]=value.hi;lo[t]=value.lo;
    }
    int p=(id/32)*64+lane;
    dst[p]=make_uint4(hi[0],hi[1],hi[2],hi[3]);
    dst[p+32]=make_uint4(lo[0],lo[1],lo[2],lo[3]);
#endif
}

__global__ void pack_projection(float4* dst,const float* src,int count,int width) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=width*width)return;
    const float* w=src+(t/width)*count*width+t%width;
    dst[t]=make_float4(w[0],w[width],w[2*width],count==4?w[3*width]:0.f);
}

// The compensated 64-wide projection uses the original FP32 weights,
// including when a legacy archive also provides FP16 split matrices.
// Check every input to the pre-capture pack before choosing this route.
bool can_pack_body64(const Potential& p) {
    for(int l=1;l+1<p.count;l++) {
        for(int q=0;q<3;q++) {
            const auto& f=p.layers[l].projection[q].forward;
            const auto& a=p.layers[l+1].channel[q].forward;
            if(f.k!=(q ? 256 : 192) || f.n!=64 || a.k!=64 || a.n!=64 ||
               !f.w || !a.w || ((uintptr_t(f.w)|uintptr_t(a.w))&7u)) return false;
        }
    }
    return body64_tc_supported();
}

struct Launch {
    // A vector or tensor head needs the last message layer's higher ranks.
    // Reuse the full body schedule with a scratch-only trailing bank.
    bool terminal_body=false;
    const int* types=nullptr;
#ifdef HOTPP_WITH_PME
    PmePlan* pme=nullptr;
    void* pme_buffer=nullptr;
    size_t mesh_bytes=0,mesh_capacity=0;
    bool dipole_terminal=false;
#endif
    Body64Weights* weights64=nullptr;
    std::vector<float4*> projection_weights;
    // 2048 centers limit the FP32 51-path tile to 25.5 MiB. Read all
    // source atoms from the tape regardless of the tile boundary.
    static constexpr int chunk=2048;
    bool compact=false;
    bool tensor_cores=false;
    bool recorded_tensor_body=false;
    bool tensor_adjoint=false;
    // Positive only for memory-constrained force plans. Keep this many
    // nonterminal layers, reconstruct older activations from this frame.
    int retained=0;
    // A less expensive schedule keeps every gate and cycles only the
    // projected inputs. At least two banks are needed for x and dx.
    int input_banks=0;
    PackedMatrices matrices;
    Geometry64 wide{};
    hotpp::AtomOutputs atoms{};
    Geometry g;
    int group_size=0;
    unsigned *keys=nullptr,*sorted_keys=nullptr;
    int *rank=nullptr,*rows=nullptr,*sorted_rows=nullptr;
    int64_t *sorted=nullptr;
    size_t sort_size=0;
    const ExactRadial *networks=nullptr;
    const Potential *packed=nullptr;
    // Standard ABI callers supply [interval,coefficient,rank,channel].
    // A vector-ready caller can share a single immutable copy across graphs.
    bool prepacked=false,centered=false;
    std::vector<float4*> tables;
    bool derivatives=true, strain=false;
    float *radial_scratch=nullptr;
    std::vector<Tape> tape;
    float *state[3], *temp[3], *paths;
    void *scan, *blas;
    double* virial;
    size_t scan_size=0;
    size_t blas_size=0;
    size_t layout(char* ptr, int n, int e, int c, int depth) {
        Arena a{ptr};
        const int gradient_slots=derivatives ? e : (e+1)/2;
        g={n,e,c,a.get<int>(e),a.get<int>(e),a.get<int>(n+1),a.get<int>(e),
           a.get<int>(n+1),a.get<int>(e),a.get<float4>(e),
           terminal_body ? nullptr : a.get<float4>(gradient_slots),
           packed ? a.get<RadialPoint>(e) : nullptr};
        if(types)g.groups=a.get<int>(n);
        if(packed && !prepacked) {
            tables.resize(depth);
            for(int l=0;l<depth;++l)
                tables[l]=a.get<float4>(size_t(packed->layers[l].radial.origin+1)*3*c);
        }
        if(!ptr) check(cub::DeviceScan::ExclusiveSum(nullptr,scan_size,g.ip,g.ip,n+1));
        // Batched structures and species ordering often separate spatial
        // neighbors. Refresh the feature order every frame even if the
        // current degree does not warrant a grouped backward kernel.
        const bool sort=group_size || (compact && n>=8192 && depth>2);
        if(sort) {
            sorted_rows=a.get<int>(n);
            sorted=a.get<int64_t>(n);
        }
#ifdef HOTPP_WITH_PME
        // The mesh is only live between the last forward and first reverse
        // layer. Keep its virial separate from all reused storage.
        const size_t mesh_start=a.size;
        if(mesh_bytes)pme_buffer=a.get<char>(PmePlan::retained_bytes);
#endif
        // Grad contains the histogram slots through reorder. With no scalar
        // End, its first subsequent use is a full clear after PME.
        if(terminal_body)g.grad=a.get<float4>(gradient_slots);
        // Setup, channel products and the final strain reduction run
        // sequentially on the same stream. Keep only the high-water mark.
        const size_t scratch=a.size;
        if(sort) {
            keys=a.get<unsigned>(n);
            sorted_keys=a.get<unsigned>(n);
            rows=a.get<int>(n);
            rank=a.get<int>(n);
            if(!ptr) check(cub::DeviceRadixSort::SortPairs(nullptr,sort_size,keys,sorted_keys,
                                                          rows,sorted_rows,n,0,30));
        }
        scan=a.get<char>(std::max(scan_size,sort_size));
        // Compact plans use custom channel kernels. Retain a smaller
        // workspace for the remaining narrow FP32 GEMMs and fallback tiles.
        blas_size=compact ? 128*1024 : 4*1024*1024;
        const size_t transient=std::max(blas_size,strain ? sizeof(double)*9*blocks(e) : size_t(0));
        const size_t setup_end=a.size;
        a.size=scratch;
        blas=a.get<char>(transient);
        virial=strain ? static_cast<double*>(blas) : nullptr;
        a.size=std::max(a.size,setup_end);
        const size_t nc=size_t(n)*c;
        // General paths materialize all 51 channels per intermediate
        // component group, or just the endpoint moments at depth two.
        if(!compact)paths=a.get<float>(nc*(depth>2 ? 51 : derivatives ? 16 : 13));
        if(networks) {
            size_t bytes=0;
            for(int l=0;l<depth-int(terminal_body);l++)
                bytes=std::max(bytes,exact_workspace(networks[l],e,c));
            radial_scratch=reinterpret_cast<float*>(a.get<char>(bytes));
        }
        // A final Body never writes a following channel transform. Its
        // trailing x bank holds at most a temporary projection, then dx.
        // In a circular tape the overwritten earlier input is recomputed
        // before it is used, with exactly the same slot assignment.
        const bool share_tail=terminal_body && compact && derivatives;
        const int tail=retained ? (depth-1)%(retained+1) :
                       input_banks ? 1+(depth-2)%input_banks : depth-1;
        float* trailing=share_tail ? a.get<float>(13*nc) : nullptr;
#ifdef HOTPP_WITH_PME
        // A purely scalar/vector readout never consumes the tensor
        // residual. The PME pullback clears it after its last grid read.
        if(dipole_terminal)state[2]=a.get<float>(9*nc);
        if(mesh_bytes) {
            a.size=std::max(a.size,mesh_start+mesh_bytes);
            mesh_capacity=a.size-mesh_start;
        }
#endif
        for(int q=0;q<3;q++) {
#ifdef HOTPP_WITH_PME
            if(!dipole_terminal || q!=2)
#endif
                state[q]=a.get<float>(nc*components[q]);
            temp[q]=derivatives || compact ? nullptr : a.get<float>(nc*components[q]);
        }
        // The scalar endpoint is active only after all forward higher
        // ranks have been consumed, and before their adjoints are produced.
        if(compact)paths=state[1];
        // Energy-only plans need two alternating 13-component input
        // banks. The smallest fallback tile needs 51 columns for its
        // messages plus nine for the activated tensor's scratch.
        float* bank[2]{};
        if(compact && !derivatives)
            for(float*& b:bank)b=a.get<float>(std::max(13*nc,size_t(60)*c));
        tape.assign(depth,Tape{});
        float *rolling_x=nullptr,*rolling_z=nullptr;
        if(retained) {
            // The last input is also the first dx. Before an earlier VJP,
            // the next input is always dead, so K+1 banks suffice for K
            // stored layers. The terminal scalar activation borrows the
            // expired rank-two residual until the first message pullback.
            rolling_x=a.get<float>(size_t(retained+1-int(share_tail))*13*nc);
            rolling_z=a.get<float>(size_t(retained)*13*nc);
        }
        for(int h=0;h<depth;h++) {
            if(retained) {
                const int slot=h%(retained+1);
                const size_t xoff=size_t(slot-int(share_tail && slot>tail))*13*nc;
                float* x=nullptr;
                if(ptr)x=share_tail && slot==tail ? trailing : rolling_x+xoff;
                const size_t zoff=size_t(h%retained)*13*nc;
                for(int q=0;q<3;++q) {
                    const size_t off=(q==0 ? 0 : q==1 ? nc : 4*nc);
                    tape[h].x[q]=x ? x+off : nullptr;
                    if(h+1<depth)
                        tape[h].z[q]=rolling_z?rolling_z+zoff+off:nullptr;
                    else if(!q) tape[h].z[q]=state[2];
                }
                continue;
            }
            if(compact && !derivatives) {
                float* base=bank[h%2];
                for(int q=0;q<3;++q) {
                    tape[h].x[q]=tape[h].z[q]=base?base+(q==0?0:q==1?nc:4*nc):nullptr;
                }
                continue;
            }
            // Allocate all input ranks contiguously. The first middle
            // input is free during both initial moment projection and
            // its backward computation, so those slots can hold 13*N.
            for(int q=0;q<3;q++) {
                if(input_banks && h>input_banks)
                    tape[h].x[q]=tape[1+(h-1)%input_banks].x[q];
                else if(share_tail && h==tail)
                    tape[h].x[q]=trailing ? trailing+(q==0?0:q==1?nc:4*nc) : nullptr;
                else if(h>0 || q==0)
                    tape[h].x[q]=derivatives?a.get<float>(nc*components[q]):temp[q];
            }
            for(int q=0;q<3;q++) {
                if(compact && h+1==depth && !q)tape[h].z[q]=state[2];
                else if(h+1<depth || q==0)tape[h].z[q]=derivatives?a.get<float>(nc*components[q]):temp[q];
            }
        }
        // Avoid allocating more weights than the workspace saved by
        // compact plans on tiny systems or in very deep networks.
        const size_t packed_count=size_t(3)*c*c;
        if(compact && depth>2 && derivatives &&
           size_t(depth-2)*packed_count*sizeof(float4)<=16*nc*sizeof(float)) {
            projection_weights.resize(depth);
            for(int l=1;l+1<depth;++l)
                projection_weights[l]=a.get<float4>(packed_count);
        }
        matrices.layout(a);
        return a.size;
    }
    cudaGraphExec_t record(const Potential& p,Frame frame) {
        Build b;
        check(cudaStreamCreateWithFlags(&b.stream,cudaStreamNonBlocking));
        if(cublasCreate(&b.handle)!=CUBLAS_STATUS_SUCCESS ||
           cublasSetStream(b.handle,b.stream)!=CUBLAS_STATUS_SUCCESS ||
           cublasSetWorkspace(b.handle,blas,blas_size)!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Cannot initialize cuBLAS");
        check(cudaStreamBeginCapture(b.stream,cudaStreamCaptureModeThreadLocal));
        b.capturing=true;
        execute(p,frame,b.stream,b.handle);
        auto end_result=cudaStreamEndCapture(b.stream,&b.graph);
        b.capturing=false;
        check(end_result);
        cudaGraphExec_t executable=nullptr;
        check(cudaGraphInstantiate(&executable,b.graph,0));
        return executable;
    }
    void execute(const Potential& p, Frame f, cudaStream_t s, cublasHandle_t h) {
        const int n=g.n,c=g.c;
        if(f.energy) check(cudaMemsetAsync(f.energy,0,sizeof(double),s));
        if(f.forces) check(cudaMemsetAsync(f.forces,0,3*n*sizeof(float),s));
        check(cudaMemsetAsync(g.ip,0,(n+1)*sizeof(int),s));
        check(cudaMemsetAsync(g.jp,0,(n+1)*sizeof(int),s));
        if(rank) {
            const float inv=3.f/p.layers[0].radial.cutoff;
            sort_keys<<<blocks(n),B,0,s>>>(n,f,wide,keys,rows,inv);
            check(cub::DeviceRadixSort::SortPairs(scan,sort_size,keys,sorted_keys,rows,sorted_rows,n,0,30,s));
            permute<<<blocks(n),B,0,s>>>(n,sorted_rows,rank,f.species,sorted);
            f.species=sorted;
        }
        // Before the first forward pass the 13*N*C input bank is free,
        // including on a rolling tape. Stage the histogram output here.
        // The integer slots in grad remain live through the reorder.
        Geometry raw=g;
        const int* original=nullptr;
        constexpr size_t edge_bytes=sizeof(float4)+sizeof(RadialPoint)+2*sizeof(int);
        if(compact && c==32 && p.count>2 && g.e>0 &&
           size_t(g.e)*edge_bytes<=size_t(13)*n*c*sizeof(float)) {
            raw.du=reinterpret_cast<float4*>(tape[1].x[0]);
            raw.points=reinterpret_cast<RadialPoint*>(raw.du+g.e);
            raw.i=reinterpret_cast<int*>(raw.points+g.e);
            raw.j=raw.i+g.e;
            original=g.io;
        }
        auto geometry=[&](auto shared) {
            constexpr bool reuse=decltype(shared)::value;
            const Radial r=p.layers[0].radial;
            if(wide.positions) histogram<reuse,true><<<blocks(g.e),B,0,s>>>(raw,f,r,wide,rank);
            else histogram<reuse,false><<<blocks(g.e),B,0,s>>>(raw,f,r,wide,rank);
        };
        if(packed) geometry(std::true_type{});
        else geometry(std::false_type{});
        for (int* counts : {g.ip,g.jp}) {
            check(cub::DeviceScan::ExclusiveSum(scan,scan_size,counts,counts,n+1,s));
        }
        if(original) {
            reorder_dense<<<blocks(g.e),B,0,s>>>(g,raw);
            g.io=nullptr;
        } else reorder<<<blocks(g.e),B,0,s>>>(g);
        embed<<<blocks(n*c),B,0,s>>>(n,c,p.elements,f.species,p.embedding,state[0],types,g.groups);

        // Rank arrays are [atom, component, path, channel]. Only body blocks
        // use all 51 slots. Packed outputs die after the following projection.
        // Set only during graph construction, when a body also writes
        // the transformed inputs of the following layer on the same stream.
        int ready_layer=-1;
        // With a full tape the Start moments and first channel input
        // share a row. Only this input is guaranteed symmetric. A rolling
        // tape needs the original residual and projection replay order.
        const bool fuse_start=compact && (c==32 || c==64) && !retained && p.count>2 &&
            g.points && g.e>0 && n<=INT32_MAX/(9*c) &&
            (c==32 ? start_channels::supported<32>(p.layers[0],p.layers[1]) :
                     start_channels::supported<64>(p.layers[0],p.layers[1]));
        auto channel_ok=[](const Layer& b) {
            for(int q=0;q<3;++q)
                if(!channels64::ready<32>(b.channel[q]) || b.channel[q].reverse.bias) return false;
            return true;
        };
        const bool carry=compact && derivatives && c==32 && !retained && !input_banks &&
                         p.count>=4 && g.points && g.e;
        const Pair& ep=p.layers[p.count-1].projection[0];
        const bool fused_head=compact && c==32 && p.count>2 && supported_head32(ep,p.readout)
#ifdef HOTPP_WITH_PME
                            && !pme
#endif
                            ;
        auto pass = [&](int l, bool back, bool save=true, bool tail=false) {
            // A reconstructed prefix only keeps the last K projections.
            // For its last layer we need z but never the next residual.
            save=save && derivatives;
            const Layer& b=p.layers[l];
            Radial radial=b.radial;
            // The v1 descriptor has no layout tag. Set it explicitly on
            // this local copy before any message kernel can read it.
            radial.center=centered?.5f:0.f;
            if(packed && !prepacked) radial.table=reinterpret_cast<float*>(tables[l]);
            if(networks) {
                exact_compute(g,radial,networks[l],radial_scratch,h,s);
                radial.table=radial_scratch;
                radial.origin=g.e;
                radial.scale=0;
            }
            const int kind=l==0 ? 0 : l==p.count-1 ? 2 : 1;
            Tape& a=tape[l];
            // The activation VJP owns one complete atom/channel, so it can
            // overwrite z. After projection, those slots are free for dx.
            const size_t nc=size_t(n)*c;
            float* separate[3]{};
            if(!compact) {
                separate[0]=paths+3*nc;
                separate[1]=paths+4*nc;
                separate[2]=paths+7*nc;
            }
            // A deferred channel pullback reads dx of layer l+1 from
            // x[l+2]. Keep that bank alive while zeroing and accumulating
            // dx of layer l in the now-dead x[l+1]. Rolling tapes cannot
            // guarantee three distinct inputs and retain their own schedule.
            float** end_dx=compact?tape.back().x:separate;
            if(compact && (retained || input_banks || carry) && kind==1) end_dx=tape[l+1].x;
            const bool pending=back && carry && kind==1 && l+2<p.count && channel_ok(p.layers[l+1]);
            float** dx=kind==2 ? end_dx : a.z;
            float* y[3]={paths,nullptr,nullptr};
            if(compact && kind==0) {
                for(int q=0;q<3;q++)y[q]=tape[1].x[q];
            } else if(!compact && kind!=2) {
                for(int q=1;q<3;q++)
                    y[q]=y[q-1]+size_t(n)*components[q-1]*b.projection[q-1].forward.k;
            }
            // Each projected center has its own residual and local gate.
            // x has already been computed for every source, so updating
            // state in one tile cannot affect the inputs of a later tile.
            auto project = [&](int q,int start,int count,const float* input) {
                const int d=components[q];
                const size_t offset=size_t(start)*d*c;
                float* target=a.z[q]+offset;
                if(tail) {
                    matrices.apply(h,s,b.projection[q].forward,count*d,input,target,false);
                    return;
                }
                if(compact && !save && kind==1)
                    target=tape[l+1].x[0]+size_t(51)*count*c;
                // Start needs only x[0]. When z is not saved its fallback
                // projection can borrow the unused rank-two input.
                if(retained && !save && kind==0) target=a.x[2];
                float* dst=state[q]+offset;
                if(kind==0 && channels64::start_fuse(b,q,count,g.points!=nullptr,
                    input,save ? target : nullptr,dst,s)) return;
                if(kind==1 && projection::apply(b,q,count,input,save ? target : nullptr,dst,s))
                    return;
                matrices.apply(h,s,b.projection[q].forward,count*d,input,target,false);
                activate(s,count,c,d,target,(kind || !q) ? dst : nullptr,
                         b.gate_weight[q],b.gate_bias[q],nullptr,dst);
            };
            if(!back) {
                if(ready_layer!=l && !channels64::channels(b,n,kind,false,state,a.x,s))
                    for(int q=0;q<(kind==0 ? 1 : 3);q++)
                        matrices.apply(h,s,b.channel[q].forward,n*components[q],state[q],a.x[q],false);
                if(compact && kind==1) {
                    bool prepared=false;
                    const bool end=l+2==p.count;
                    float** next=tail || (terminal_body && end) ? nullptr : tape[l+1].x;
                    const bool done=c==32 ?
                        body32_forward(g,radial,b,a.x,save?a.z:nullptr,state,p.layers[l+1],
                                       next,end,prepared,s,fuse_start && l==1,tensor_cores) :
                        grouped_message_forward(g,radial,b,a.x,save?a.z:nullptr,state,
                                                p.layers[l+1],next,end,prepared,s,fuse_start && l==1,
                                                weights64 ? weights64+(l-1) : nullptr);
                    if(done) {
                        recorded_tensor_body |= tensor_cores || weights64!=nullptr;
                        if(prepared) ready_layer=l+1;
                        return;
                    }
                    // A body that fell back did not prefill the next input.
                    // Without saved activations the projection follows the tile
                    // in that same unused bank, never the current layer's x.
                    float* scratch=tape[l+1].x[0];
                    const int tile_size=std::min(chunk,std::max(1,13*n/(save?51:60)));
                    for (int start=0;start<n;) {
                        int count=std::min(n-start,tile_size);
                        size_t extent=size_t(count)*c;
                        float* tile[3]={scratch,scratch+3*extent,scratch+15*extent};
                        body_tile(g,radial,start,count,a.x,tile,s);
                        for(int q=2;q>=0;--q) project(q,start,count,tile[q]);
                        start+=count;
                    }
                    return;
                }
                message_forward(g,radial,kind,a.x,y,s);
                if(fused_head && kind==2) return;
                if(!kind && fuse_start) {
                    if(c==32) start_channels::run<32,false>(n,b,p.layers[1],y,save?a.z:nullptr,state,nullptr,s);
                    else start_channels::run<64,false>(n,b,p.layers[1],y,save?a.z:nullptr,state,nullptr,s);
                    ready_layer=1;
                    return;
                }
            }
            // A fused VJP reads z until the last center completes. Keep dx
            // in storage disjoint from x, z and all live residuals.
            const float4* weights=projection_weights.empty()?nullptr:projection_weights[l];
            const bool fused=back && kind==1 && (c==32 ?
                compact && body32_backward(g,radial,b,a.x,a.z,state,end_dx,s,
                                           weights,group_size,fuse_start && l==1,
                                           pending ? &p.layers[l+1] : nullptr,
                                           pending ? tape[l+2].x : nullptr) :
                body64_backward(g,radial,b,a.x,a.z,state,end_dx,s,weights,group_size,
                                fuse_start && l==1,tensor_adjoint));
            if (back && kind==1 && compact && !fused)
                throw std::runtime_error("Compact body requires a fused message VJP");
            if(fused) dx=end_dx;
            const int outputs=kind==2 ? 1 : 3;
            if(!back) {
                for(int q=0;q<outputs;++q) project(q,0,n,y[q]);
                return;
            }
            if(!kind && fuse_start) {
                message_backward(g,radial,kind,a.x,y,dx,s);
                return;
            }
            if(!fused) {
                for(int q=0;q<outputs && !(fused_head && kind==2);++q) {
                    const int d=components[q];
                    if(kind==0 && channels64::start_grad(b,q,n,a.z[q],state[q],y[q],s))
                        continue;
                    activate(s,n,c,d,a.z[q],nullptr,b.gate_weight[q],b.gate_bias[q],
                             state[q],a.z[q]);
                    matrices.apply(h,s,b.projection[q].reverse,n*d,a.z[q],y[q],false);
                }
                if(kind==2 && c==32 && compact && !retained && !input_banks && p.count>2 &&
                   g.points && channel_ok(b)) {
                    // paths aliases state[1]. Keep it alive until every edge has
                    // read the scalar gradients. Instead, write the new vector
                    // gradient over the terminal vector input, dead by source.
                    float* dst[]={state[0],a.x[1],state[2]};
                    end_pull32(g,radial,b,a.x,y[0],dst,s);
                    std::swap(state[1],a.x[1]);
                    return;
                }
                message_backward(g,radial,kind,a.x,y,dx,s);
            }
            // The residual carries the previous adjoint, except for ranks
            // absent at the readout. The embedding has no spatial gradient.
            if(l==1 && fuse_start) {
                if(c==32) start_channels::run<32,true>(n,p.layers[0],b,tape[1].x,tape[0].z,state,dx,s);
                else start_channels::run<64,true>(n,p.layers[0],b,tape[1].x,tape[0].z,state,dx,s);
                return;
            }
            // Defer the channel transform to the next reverse center pass.
            // Its input is live until then. Its output is the gate input.
            if(carry && kind==1 && l>1 && channel_ok(b))return;
            if(kind && !channels64::channels(b,n,kind,true,dx,state,s))
                for(int q=0;q<3;q++)
                    matrices.apply(h,s,b.channel[q].reverse,n*components[q],dx[q],state[q],kind!=2 || !q);
        };
        for(int l=0;l<p.count-int(terminal_body);l++) pass(l,false);
        // Readout never needs the host-only layer descriptors.
        Potential head=p;
        head.layers=nullptr;
        const EnergyOutput energy{atoms.energy,sorted_rows};
        const double *extra_virial=nullptr;
#ifdef HOTPP_WITH_PME
        if(pme) {
            pme->execute(head,f,wide,sorted_rows,state,pme_buffer,s);
            extra_virial=pme->virial();
        } else
#endif
        if(fused_head) {
            if(tensor_cores) head32<double><<<blocks(n*32),B,0,s>>>(head,f,n,ep,paths,state[0],derivatives,energy);
            else head32<float><<<blocks(n*32),B,0,s>>>(head,f,n,ep,paths,state[0],derivatives,energy);
        } else if(compact && c==64 && p.count>2 && channels64::ready<64>(p.readout)) {
            readout64<<<blocks(n*32),B,0,s>>>(head,f,n,state[0],paths,derivatives,energy);
        } else {
            matrices.apply(h,s,p.readout.forward,n,state[0],paths,false);
            if(tensor_cores) readout<double><<<blocks(n*32),B,0,s>>>(head,f,n,paths,derivatives,energy);
            else readout<float><<<blocks(n*32),B,0,s>>>(head,f,n,paths,derivatives,energy);
        }
        if(derivatives) {
            if(terminal_body) {
                // No scalar End pullback to initialize the per-edge VJP.
                check(cudaMemsetAsync(g.grad,0,sizeof(float4)*size_t(g.e),s));
            } else {
#ifdef HOTPP_WITH_PME
                if(!pme)
#endif
                if(!fused_head) matrices.apply(h,s,p.readout.reverse,n,paths,state[0],false);
                pass(p.count-1,true);
            }
            if(group_size) {
                const int groups=(n-1)/group_size+1;
                if(group_size==16) build_columns<16><<<groups,B,0,s>>>(g);
                else build_columns<8><<<groups,B,0,s>>>(g);
            }
            int first=retained ? p.count-1-retained : 0;
            for(int l=p.count-2;l>=0;l--) {
                if(input_banks && l>0 && l<p.count-input_banks) {
                    feature_replay::Args args{};
                    for(int j=0;j<l;j++) {
                        const auto& b=p.layers[j];
                        const auto& z=tape[j].z;
                        args.prefix[j]={z[0],z[1],z[2],b.gate_weight[1],b.gate_bias[1],
                                        b.gate_weight[2],b.gate_bias[2]};
                    }
                    for(int q=0;q<3;q++) {
                        const auto& m=p.layers[l].channel[q];
                        args.out[q]={tape[l].x[q],m.reverse.w,m.forward.bias};
                    }
                    if(c==32)
                        feature_replay::reconstruct<32><<<(n-1)/4+1,128,0,s>>>(n,l,f.species,p.embedding,args);
                    else
                        feature_replay::reconstruct<64><<<n,64,0,s>>>(n,l,f.species,p.embedding,args);
                }
                if(l>=first) {
                    pass(l,true);
                    continue;
                }
                // A prefix ends in a body (or Start). Its last z buffer
                // is unused until then. Borrow it for the replay residual,
                // leaving the incoming adjoints in their original storage.
                first=std::max(0,l-retained+1);
                float* residual[3];
                std::copy_n(tape[l].z,3,residual);
                std::swap(state,residual);
                embed<<<blocks(n*c),B,0,s>>>(n,c,p.elements,f.species,p.embedding,state[0]);
                ready_layer=-1;
                for(int k=0;k<l;++k) pass(k,false,k>=first);
                // The next x is dead. Store the last body z there and use
                // the old residual as dx. A lone Start instead writes z
                // directly over its residual after the embedding is read.
                if(l) std::swap(tape[l].z,tape[l+1].x);
                pass(l,false,true,true);
                std::swap(state,residual);
                pass(l,true);
                if(l) std::swap(tape[l].z,tape[l+1].x);
            }
            if(atoms.forces) {
                chain<false,true><<<blocks(g.e),B,0,s>>>(g,f,nullptr,wide,original,atoms);
            } else if(f.scaling) {
                chain<true><<<blocks(g.e),B,0,s>>>(g,f,virial,wide,original,{});
                finish<<<1,9*32,0,s>>>(f,virial,blocks(g.e),extra_virial);
            } else {
                chain<false><<<blocks(g.e),B,0,s>>>(g,f,nullptr,wide,original,{});
            }
        }
        check(cudaGetLastError());
    }
};
thread_local std::string error;
} // namespace

extern "C" int hotpp_abi_version() { return 1; }
static const char *prepare_impl(const Potential* p, const Frame* f, int n, int e,
                                    cudaStream_t owner, void **result, size_t *bytes,
                                    const ExactRadial* networks, int prepacked, Geometry64 wide={},
                                    size_t limit=0, size_t* full_bytes=nullptr, int* kept=nullptr,
                                    bool allow_tc=false,const PmeSpec *mesh=nullptr,
                                    hotpp::AtomOutputs atoms={},hotpp::AtomPlanInfo* stats=nullptr) {
    try {
        if(!p || !p->layers || !f || !result || !bytes)
            throw std::invalid_argument("Missing native model, frame or output descriptor");
        if(n<=0 || e<=0 || p->count<2 || p->width<16 || p->width>128 ||
           (p->width & (p->width-1)) || size_t(n)*p->width*51>=INT32_MAX ||
           e>=INT32_MAX/3) throw std::invalid_argument("Invalid native CUDA dimensions");
        // Packing runs before capture. Validate the source tensors here so
        // an invalid pointer cannot reach that kernel before message checks.
        if(!networks) {
            const auto alignment=prepacked ? alignof(float4) : alignof(float);
            for(int l=0;l<p->count;++l) {
                const auto* table=p->layers[l].radial.table;
                if(!table || reinterpret_cast<uintptr_t>(table)%alignment)
                    throw std::invalid_argument("Missing or misaligned native radial table");
            }
        }
        if(!f->src || !f->dst || !f->species ||
           (!wide.positions && (!f->positions || !f->offsets)) ||
           ((f->virial || f->stress) && !f->scaling) ||
           (f->stress && !f->volume))
            throw std::invalid_argument("Incomplete native device frame");
        auto engine=std::make_unique<Engine>();
        Launch run;
        run.wide=wide;
        run.networks=networks;
        run.atoms=atoms;
        run.derivatives=f->forces || f->scaling || atoms.forces;
        run.strain=f->scaling!=nullptr;
#ifdef HOTPP_WITH_PME
        Potential expanded{};
        std::vector<Layer> descriptors;
        if(mesh) {
            if(mesh->types) {
#ifndef HOTPP_WITH_ELEMENTS
                throw std::invalid_argument("Rebuild the native library with element tables");
#else
                if(!prepacked || networks)
                    throw std::invalid_argument("Element tables require prepacked inline radial data");
                run.types=mesh->types;
#endif
            }
            engine->n=n;
            engine->c=p->width;
            engine->derivatives=run.derivatives;
            engine->strain=run.strain;
            engine->compensated=allow_tc;
            engine->meshes.reserve(Engine::mesh_cache_limit);
            engine->meshes.emplace_back(
                std::make_unique<PmeGraph>(*mesh,n,p->width,run.derivatives,run.strain,allow_tc));
            run.pme=&engine->meshes.back()->plan;
            run.terminal_body=mesh->head[1].weight || mesh->head[2].weight;
            run.dipole_terminal=mesh->head[1].weight && !mesh->head[2].weight;
            if(run.terminal_body) {
                // The unused End descriptor supplies a scratch bank for
                // the final body. No extra layer is evaluated.
                expanded=*p;
                descriptors.assign(p->layers,p->layers+p->count);
                descriptors.push_back(p->layers[p->count-1]);
                expanded.layers=descriptors.data();
                ++expanded.count;
                p=&expanded;
            }
        }
#endif
        if(!networks && shared_cutoff(*p)) run.packed=p;
        if(prepacked && !run.packed) throw std::invalid_argument("Invalid packed radial layout");
        if(prepacked<0 || prepacked>2)throw std::invalid_argument("Unknown radial table layout");
        run.prepacked=prepacked!=0;
        run.centered=prepacked==2;
        // A minimum of four centers leaves room for one fallback tile.
        run.compact=n>=4 && run.packed;
        const bool tc64=allow_tc && p->width==64 && p->count>2 && run.compact && can_pack_body64(*p);
        Potential local{};
        std::vector<Layer> layers;
        if(tc64) {
            // The descriptors live only through capture. The caller's
            // archive and all of its device allocations remain intact.
            local=*p;
            layers.assign(p->layers,p->layers+p->count);
            for(auto& layer:layers) {
                for(auto* maps : {layer.channel,layer.projection}) {
                    for(int q=0;q<3;q++) {
                        for(auto* m : {&maps[q].forward,&maps[q].reverse}) {
                            m->hi=m->lo=nullptr;
                            m->inverse=nullptr;
                        }
                    }
                }
            }
            local.layers=layers.data();
            run.packed=p=&local;
        }
        for (int i=1;run.compact && i+1<p->count;++i)
            for (int q=0;q<3;++q) {
                const auto& pmap=p->layers[i].projection[q];
                if (pmap.reverse.hi || pmap.forward.hi || pmap.forward.n!=p->width ||
                    pmap.forward.k!=(q ? 4 : 3)*p->width) run.compact=false;
            }
        if(run.compact && run.derivatives) {
            for(int l=1;l+1<p->count;++l)
                for(int q=0;q<3;++q) {
                    const float* w=p->layers[l].projection[q].forward.w;
                    if(!w || reinterpret_cast<uintptr_t>(w)%alignof(float))
                        throw std::invalid_argument("Missing or misaligned body projection");
                }
        }
        // Graph shape chooses a schedule. Occupancy and grouping are rebuilt
        // on-device for every frame, even if the edge capacity is unchanged.
        if(run.compact && p->count>2 && run.derivatives)
            run.group_size=configure_body_groups(p->width,n,e);
        // With compensated projections the matrix work amortizes the
        // grouping cost even for relatively sparse neighborhoods.
        if(tc64 && run.derivatives && !run.group_size && n>=2048 &&
           e>=6*n && e<ColumnTile<8>::edge_limit)
            run.group_size=8;
        run.matrices.collect(*p,run.derivatives);
        // Select once during capture. A rolling tape trades recomputation
        // for space without lowering precision or changing the neighbor list.
#ifdef HOTPP_WITH_PME
        if(run.pme)run.mesh_bytes=run.pme->bytes();
#endif
        auto measure=[&](int layers,int banks=0) {
            run.retained=layers;
            run.input_banks=banks;
            return run.layout(nullptr,n,e,p->width,p->count);
        };
        const size_t full=measure(0);
        if(full_bytes) *full_bytes=full;
        size_t free=0,total=0;
        check(cudaMemGetInfo(&free,&total));
        const size_t available=limit ? std::min(limit,free) : free;
        // Leave some room for graph creation and the caller. This is advisory:
        // an otherwise valid plan can still use the final part of the budget.
        const size_t target=std::min(available,free-std::min(free/16,size_t(256)<<20));
        const bool can_recompute=run.compact && n>=5 && run.derivatives && p->count>=3;
        *bytes=full;
        if(can_recompute && full>target) {
            const size_t smallest=measure(1);
            if(smallest<full) {
                int lo=1,hi=p->count-2;
                while(lo<hi) {
                    const int mid=lo+(hi-lo+1)/2;
                    if(measure(mid)<=target) lo=mid;
                    else hi=mid-1;
                }
                // Prefer recovering only the projected inputs. Each replay
                // uses the intact prefix of preactivations, never the edges.
                int banks=0;
                for(int k=p->count-2;k>=2 && p->count-1-k<=feature_replay::max_prefix;--k) {
                    const auto& b=p->layers[p->count-1-k];
                    bool supported=true;
                    for(const auto& map:b.channel)
                        supported &= p->width==32 ? channels64::ready<32>(map) :
                                                    channels64::ready<64>(map);
                    if(!supported) break;
                    if(measure(0,k)<=target) { banks=k; break; }
                }
                *bytes=banks ? measure(0,banks) : measure(lo);
            } else measure(0);
        }
        if(*bytes>available)
            throw std::runtime_error("Native CUDA workspace needs at least "+std::to_string(*bytes)+
                                     " bytes, available budget "+std::to_string(available)+
                                     " bytes (full plan "+std::to_string(full)+")");
        // Keep the same activation retention as the compact FP32 plan.
        // Append the frozen fragments only when the selected tape fits
        // alongside them. A tight limit leaves the FP32 schedule intact.
        const size_t extra=tc64 ? size_t(p->count-2)*sizeof(Body64Weights) : 0;
        bool pack64=tc64 && *bytes<=target && extra<=target-*bytes;
        if(pack64) *bytes+=extra;
        auto allocation=cudaMalloc(&engine->workspace,*bytes);
        if(allocation==cudaErrorMemoryAllocation && pack64) {
            cudaGetLastError();
            *bytes-=extra;
            pack64=false;
            allocation=cudaMalloc(&engine->workspace,*bytes);
        }
        if(allocation==cudaErrorMemoryAllocation && can_recompute && run.retained!=1) {
            cudaGetLastError();
            *bytes=measure(1);
            if(*bytes<=available) allocation=cudaMalloc(&engine->workspace,*bytes);
        }
        check(allocation);
        engine->replay_inputs=run.input_banks ? p->count-1-run.input_banks : 0;
        if(kept) *kept=run.input_banks ? run.input_banks-1 : run.retained;
        run.tensor_cores=allow_tc && p->width==32 && p->count>2 && run.compact &&
                         body32_tc_supported();
        auto* base=static_cast<char*>(engine->workspace);
        const size_t used=run.layout(base,n,e,p->width,p->count);
        if(pack64) {
            if(full_bytes) *full_bytes=full+extra;
            run.weights64=reinterpret_cast<Body64Weights*>(base+used);
            for(int l=1;l+1<p->count;l++)
                pack_body64(run.weights64+(l-1),p->layers[l],p->layers[l+1],owner);
        }
        const bool packed_matrices=run.matrices.enqueue(owner);
        if(!run.projection_weights.empty()) {
            run.tensor_adjoint=pack64 && run.group_size && n>=2048;
            for(int l=1;l+1<p->count;++l)
                for(int q=0;q<3;++q) {
                    float4* dst=run.projection_weights[l]+q*p->width*p->width;
                    const auto* w=p->layers[l].projection[q].forward.w;
                    if(run.tensor_adjoint)
                        pack_adjoint64<<<8,256,0,owner>>>(reinterpret_cast<uint4*>(dst),w,q?4:3);
                    else
                        pack_projection<<<blocks(p->width*p->width),B,0,owner>>>(dst,w,q?4:3,p->width);
                }
        }
        if(run.packed && !prepacked) {
            for(int l=0;l<p->count;++l) {
                const auto& radial=p->layers[l].radial;
                const int count=(radial.origin+1)*3*p->width;
                pack_coefficients<<<blocks(count),B,0,owner>>>(radial.table,run.tables[l],count,p->width);
            }
        }
        if(pack64 || !run.projection_weights.empty() || packed_matrices || (run.packed && !prepacked)) {
            check(cudaGetLastError());
            check(cudaStreamSynchronize(owner));
        }
#ifdef HOTPP_WITH_PME
        if(run.pme) {
            engine->mesh_budget=run.mesh_capacity;
            // Record from a pristine copy: execute swaps expired tape slots
            // and may replace the CSR permutation with direct indexing.
            engine->capture=[run,frame=*f,model=*p,
                             weights=std::vector<Layer>(p->layers,p->layers+p->count)](PmePlan* plan) {
                auto launch=run;
                auto potential=model;
                potential.layers=weights.data();
                if(launch.packed)launch.packed=&potential;
                launch.pme=plan;
                return launch.record(potential,frame);
            };
            engine->meshes.back()->handle=engine->capture(run.pme);
            engine->executable=engine->meshes.back()->handle;
        } else
#endif
        engine->executable=run.record(*p,*f);
        if(stats) *stats={engine->replay_inputs,run.retained,run.recorded_tensor_body,packed_matrices};
        *result=engine.release();
        return nullptr;
    } catch(const std::exception& e) { error=e.what(); return error.c_str(); }
}
#ifdef HOTPP_WITH_PME
extern "C" int hotpp_pme_info(const void* ptr,int* columns,int* planes,float* exponent) {
    const auto *engine=static_cast<const Engine*>(ptr);
    if(!engine || engine->meshes.empty() || !columns || !planes || !exponent)return 0;
    engine->meshes.back()->plan.describe(*columns,*planes,*exponent);
    return int(engine->meshes.size());
}
extern "C" const char* hotpp_pme_select(void *ptr,int x,int y,int z,cudaStream_t stream,int* status) {
    try {
        auto *engine=static_cast<Engine*>(ptr);
        if(!engine || !status || engine->meshes.empty())
            throw std::invalid_argument("No native PME graph");
        auto& cache=engine->meshes;
        auto match=std::find_if(cache.begin(),cache.end(),[=](const auto& slot) {
            const auto& s=slot->spec;
            return s.nx==x && s.ny==y && s.nz==z;
        });
        if(match!=cache.end()) {
            std::rotate(match,match+1,cache.end());
            *status=0;
        } else {
            auto s=cache.back()->spec;
            s.nx=x;s.ny=y;s.nz=z;
            auto next=std::make_unique<PmeGraph>(s,engine->n,engine->c,engine->derivatives,
                                                 engine->strain,engine->compensated);
            if(next->plan.bytes()>engine->mesh_budget) {
                *status=-1;
                return nullptr;
            }
            next->handle=engine->capture(&next->plan);
            if(cache.size()==Engine::mesh_cache_limit) {
                check(cudaStreamSynchronize(stream));
                cache.erase(cache.begin());
            }
            cache.push_back(std::move(next));
            *status=1;
        }
        engine->executable=cache.back()->handle;
        return nullptr;
    } catch(const std::exception& e) {error=e.what();return error.c_str();}
}
extern "C" const char *hotpp_prepare_pme(const Potential* p,const Frame* f,
                                    int n,int e,cudaStream_t owner,void** result,size_t* bytes,
                                    Geometry64 wide,int prepacked,const void* networks,
                                    size_t limit,size_t* full_bytes,int* kept,
                                    const PmeSpec* mesh,int compensated) {
    if(!mesh || bool(wide.positions)!=bool(wide.offsets))return "Incomplete native PME inputs";
    return prepare_impl(p,f,n,e,owner,result,bytes,static_cast<const ExactRadial*>(networks),
                        prepacked,wide,limit,full_bytes,kept,compensated!=0,mesh);
}
#endif
extern "C" const char *hotpp_prepare_atoms(const Potential* p,const Frame* f,
                                    int n,int e,cudaStream_t owner,void** result,size_t* bytes,
                                    Geometry64 wide,hotpp::AtomOutputs out,int compensated) {
    return hotpp::prepare_atoms_sized(p,f,n,e,owner,result,bytes,wide,out,compensated,0,nullptr);
}
const char *hotpp::prepare_atoms_sized(const Potential* p,const Frame* f,
                                    int n,int e,cudaStream_t owner,void** result,size_t* bytes,
                                    Geometry64 wide,AtomOutputs out,int compensated,size_t limit,
                                    AtomPlanInfo* stats) {
    if(!f || !wide.positions || !wide.offsets || !out.energy || !out.forces || !out.virial)
        return "Incomplete native per-atom frame";
    Frame input{};
    input.species=f->species;
    input.src=f->src;
    input.dst=f->dst;
    return prepare_impl(p,&input,n,e,owner,result,bytes,nullptr,0,wide,limit,nullptr,nullptr,
                        compensated!=0,nullptr,out,stats);
}
extern "C" const char *hotpp_prepare_sized(const Potential* p,const Frame* f,
                                    int n,int e,cudaStream_t owner,void** result,size_t* bytes,
                                    Geometry64 wide,int prepacked,const void* networks,
                                    size_t limit,size_t* full_bytes,int* kept) {
    if(bool(wide.positions)!=bool(wide.offsets))
        return "Incomplete double geometry";
    return prepare_impl(p,f,n,e,owner,result,bytes,static_cast<const ExactRadial*>(networks),
                        prepacked,wide,limit,full_bytes,kept);
}
extern "C" const char *hotpp_prepare_sized_tc(const Potential* p,const Frame* f,
                                    int n,int e,cudaStream_t owner,void** result,size_t* bytes,
                                    Geometry64 wide,int prepacked,const void* networks,
                                    size_t limit,size_t* full_bytes,int* kept) {
    if(bool(wide.positions)!=bool(wide.offsets))
        return "Incomplete double geometry";
    return prepare_impl(p,f,n,e,owner,result,bytes,static_cast<const ExactRadial*>(networks),
                        prepacked,wide,limit,full_bytes,kept,true);
}
extern "C" const char *hotpp_prepare_exact(const Potential* p, const Frame* f, int n, int e,
                                    cudaStream_t owner, void **result, size_t *bytes,
                                    const ExactRadial* networks) {
    return prepare_impl(p,f,n,e,owner,result,bytes,networks,false);
}
extern "C" int hotpp_centered_table_version() {return 1;}
extern "C" int hotpp_accepts_float4(const Potential* p) {
    return p && p->layers && p->count>=2 && shared_cutoff(*p);
}
extern "C" const char *hotpp_prepare_geometry64(const Potential* p, const Frame* f,
                                    int n, int e, cudaStream_t owner, void **result, size_t *bytes,
                                    Geometry64 wide, int prepacked, const void *networks) {
    if(!wide.positions || !wide.offsets) return "Missing double position or offset buffer";
    return prepare_impl(p,f,n,e,owner,result,bytes,static_cast<const ExactRadial*>(networks),
                        prepacked!=0,wide);
}
extern "C" const char *hotpp_prepare_float4(const Potential* p, const Frame* f, int n, int e,
                                    cudaStream_t stream, void **result, size_t *bytes) {
    return prepare_impl(p,f,n,e,stream,result,bytes,nullptr,true);
}
extern "C" const char *hotpp_prepare(const Potential* p, const Frame* f, int n, int e,
                                    cudaStream_t stream, void **result, size_t *bytes) {
    return hotpp_prepare_exact(p,f,n,e,stream,result,bytes,nullptr);
}
extern "C" const char *hotpp_replay(void *instance, cudaStream_t stream) {
    auto status=cudaGraphLaunch(static_cast<Engine*>(instance)->executable,stream);
    return status==cudaSuccess ? nullptr : cudaGetErrorString(status);
}
extern "C" int hotpp_recomputed_inputs(void* instance) {
    return static_cast<Engine*>(instance)->replay_inputs;
}
extern "C" void hotpp_destroy(void *instance) { delete static_cast<Engine*>(instance); }
extern "C" cudaGraphExec_t hotpp_executable(void *instance) {
    return static_cast<Engine*>(instance)->executable;
}
