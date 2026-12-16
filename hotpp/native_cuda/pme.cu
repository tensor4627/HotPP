// Native PME for frozen, rank-0/1/2 MiaoNet potentials. No host geometry
// or neural output is read while the execution graph is running.
#include "pme.h"
#include <cufft.h>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
constexpr unsigned mask=0xffffffffu;
constexpr double pi=3.14159265358979323846;
constexpr int block=256;
inline int divup(int x,int d) {return (x-1)/d+1;}
void check_fft(cufftResult code) {
    if(code!=CUFFT_SUCCESS)throw std::runtime_error("cuFFT error "+std::to_string(int(code)));
}
void check(cudaError_t code) {
    if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));
}

struct FFT {
    cufftHandle handle{};
    size_t bytes=0;
    ~FFT() {if(handle)cufftDestroy(handle);}
    void prepare(const PmeSpec& p,cufftType type) {
        check_fft(cufftCreate(&handle));
        check_fft(cufftSetAutoAllocation(handle,0));
        check_fft(cufftMakePlan3d(handle,p.nx,p.ny,p.nz,type,&bytes));
    }
    void prepare_lines(const PmeSpec& p,cufftType type,int groups) {
        check_fft(cufftCreate(&handle));
        check_fft(cufftSetAutoAllocation(handle,0));
        int length=p.nz, half=p.nz/2+1, padded=2*half;
        int input=type==CUFFT_R2C?padded:half,output=type==CUFFT_R2C?half:padded;
        check_fft(cufftMakePlanMany(handle,1,&length,&input,1,input,&output,1,output,
                                    type,p.nx*p.ny/groups,&bytes));
    }
    void prepare_planes(const PmeSpec& p,int count) {
        check_fft(cufftCreate(&handle));
        check_fft(cufftSetAutoAllocation(handle,0));
        int shape[2]={p.nx,p.ny};
        check_fft(cufftMakePlanMany(handle,2,shape,nullptr,1,0,nullptr,1,0,CUFFT_C2C,count,&bytes));
    }
    void bind(void* temp,cudaStream_t stream) {
        check_fft(cufftSetStream(handle,stream));
        check_fft(cufftSetWorkArea(handle,temp));
    }
};

struct Cell {
    double reference[9], inv[9], strain_inv[9], prefactor;
};
struct Moments {
    float q,d[3],t[9];
};
struct Mesh {
    Cell *cell;
    float *axis, *data;
    double *virial;
    Moments *multipoles;
    void *work,*xy_work;
    float2 *roots,*xroots,*yroots;
    int xkeep=0,ykeep=0,ystep=0;
    float max_t=110.f;
    int shift=0;
    float *values;
    int *heads;
    int2 *links;
    int4 *tickets;
    void *scan;
};

__device__ double invert(const double *a,double *b) {
    #pragma unroll
    for(int j=0;j<3;j++) {
        const double *r=a+3*((j+1)%3), *s=a+3*((j+2)%3);
        b[j]=r[1]*s[2]-r[2]*s[1];
        b[3+j]=r[2]*s[0]-r[0]*s[2];
        b[6+j]=r[0]*s[1]-r[1]*s[0];
    }
    const double det=a[0]*b[0]+a[1]*b[3]+a[2]*b[6];
    #pragma unroll
    for(int i=0;i<9;i++) b[i]/=det;
    return det;
}

__device__ int frequency(int i,int n) {return i<=(n-1)/2 ? i : i-n;}

// The reciprocal geometry is a live function of A and S, even when the
// integer mesh is unchanged. No [nx,ny,nz,3] wave table is necessary.
__global__ void geometry(PmeSpec p,Mesh m,const float *strain) {
    const int t=blockDim.x*blockIdx.x+threadIdx.x;
    if(t==0) {
        Cell c;
        double v=invert(p.cell,c.reference);
        double a[9];
        #pragma unroll
        for(int i=0;i<9;i++)a[i]=strain ? double(strain[i]) : double(i%4==0);
        v*=invert(a,c.strain_inv);
        c.prefactor=double(p.normalization)/fabs(v);
        #pragma unroll
        for(int i=0;i<3;i++)
            #pragma unroll
            for(int j=0;j<3;j++) {
                double z=0;
                #pragma unroll
                for(int k=0;k<3;k++) z+=c.strain_inv[3*i+k]*c.reference[3*k+j];
                c.inv[3*i+j]=z;
            }
        *m.cell=c;
        #pragma unroll
        for(int i=0;i<9;i++)m.virial[i]=0.;
    }
    if(m.xroots && t<=p.nx/2) {
        double sn,cs;
        sincos((-2.*pi/p.nx)*t,&sn,&cs);
        m.xroots[t]=make_float2(float(cs),float(sn));
    }
    if(m.yroots && t<=p.ny/2) {
        double sn,cs;
        sincos((-2.*pi/p.ny)*t,&sn,&cs);
        m.yroots[t]=make_float2(float(cs),float(sn));
    }
    if(m.roots && t<=p.nz/2) {
        double sn,cs;
        sincos((-2.*pi/p.nz)*t,&sn,&cs);
        m.roots[t]=make_float2(float(cs),float(sn));
    }
    if(t>=p.nx+p.ny+p.nz/2+1)return;
    int n,idx;
    if(t<p.nx){n=p.nx;idx=frequency(t,n);}
    else if(t<p.nx+p.ny){n=p.ny;idx=frequency(t-p.nx,n);}
    else {n=p.nz;idx=t-p.nx-p.ny;}
    const float x=float(pi)*idx/n;
    const float b=idx?sinf(x)/x:1.f;
    const float a=b*b, b7=(a*a)*(a*b);
    m.axis[t]=b7*b7;
}

template<class T> __device__ __forceinline__ T sum_warp(T x) {
    #pragma unroll
    for(int shift=16;shift;shift>>=1)x+=__shfl_down_sync(mask,x,shift);
    return x;
}

// Dense SiLU heads. A warp owns all channels and Cartesian components
// of one atom. Reevaluate the tiny affine maps in the pullback to avoid
// retaining a full tensor of hidden outputs across both FFTs.
template<int C,int P,bool Back>
__device__ __forceinline__ void mlp(const MultipoleHead& h,
                                   const float (&x)[P][C/32],float (&dx)[P][C/32],
                                   float *values,float scale=1.f) {
    constexpr int W=C/32;
    const int lane=threadIdx.x&31;
    float z[P][W]={};
    #pragma unroll
    for(int a=0;a<W;a++) {
        #pragma unroll 4
        for(int i=0;i<32;i++) {
            #pragma unroll
            for(int k=0;k<P;k++) {
                const float v=__shfl_sync(mask,x[k][a],i);
                #pragma unroll
                for(int b=0;b<W;b++) z[k][b]=fmaf(v,h.transpose[(a*32+i)*C+b*32+lane],z[k][b]);
            }
        }
    }
    float result[P]={};
    #pragma unroll
    for(int b=0;b<W;b++) {
        const int j=32*b+lane;
        float norm=0.f,dot=0.f;
        #pragma unroll
        for(int k=0;k<P;k++) {
            if(h.bias) z[k][b]+=h.bias[j];
            norm=fmaf(z[k][b],z[k][b],norm);
            if constexpr(Back)dot=fmaf(z[k][b],values[k],dot);
        }
        const float gate=1.f/(1.f+expf(-(P==1 ? z[0][b] : fmaf(h.gain[j],norm,h.offset[j]))));
        const float weight=h.last[j]*gate;
        #pragma unroll
        for(int k=0;k<P;k++) {
            if constexpr(Back) {
                const float dg=P==1 ? dot : 2.f*h.gain[j]*dot*z[k][b];
                z[k][b]=scale*weight*(values[k]+(1.f-gate)*dg);
            } else result[k]=fmaf(z[k][b],weight,result[k]);
        }
    }
    if constexpr(Back) {
        #pragma unroll
        for(int a=0;a<W;a++) {
            #pragma unroll 4
            for(int i=0;i<32;i++)
                #pragma unroll
                for(int k=0;k<P;k++) {
                    const float g=__shfl_sync(mask,z[k][a],i);
                    #pragma unroll
                    for(int b=0;b<W;b++) dx[k][b]=fmaf(g,h.weight[(a*32+i)*C+b*32+lane],dx[k][b]);
                }
        }
    } else {
        #pragma unroll
        for(int k=0;k<P;k++)values[k]=__shfl_sync(mask,sum_warp(result[k]),0)+h.last_bias;
    }
}

template<int C>
__device__ __forceinline__ void select_type(MultipoleHead& h,int index) {
    h.weight+=index*C*C;
    h.transpose+=index*C*C;
    h.last+=index*C;
    if(h.bias)h.bias+=index*C;
    if(h.element_bias)h.last_bias=h.element_bias[index];
}

template<int C,int P,bool Back>
__global__ void head(int n, Frame f, Potential p, MultipoleHead h,float *state,Moments *moments,
                     const int* types,const float* site_bias) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    if(i>=n)return;
    const int type=types ? types[f.species[i]] : 0;
    float x[P][C/32],dx[P][C/32]={},y[P]={};
    #pragma unroll
    for(int k=0;k<P;k++)
        #pragma unroll
        for(int a=0;a<C/32;a++)
            x[k][a]=state[(i*P+k)*C+a*32+lane];
    if constexpr(P==1) {
        if(Back || f.energy) {
            const auto& r=p.readout;
            // The site offset is included once, in the FP64 total below.
            MultipoleHead site{r.forward.w,r.reverse.w,r.forward.bias,p.last,nullptr,nullptr,0.f,nullptr};
            if(types)select_type<C>(site,type);
            float v[1]={1.f};
            mlp<C,1,Back>(site,x,dx,v,p.stddev);
            if(!Back && lane==0)
                atomicAdd(f.energy,(double(v[0])+(site_bias?site_bias[type]:p.bias))*p.stddev+p.mean+p.ground[f.species[i]]);
        }
    }
    if(h.weight) {
        if(types)select_type<C>(h,type);
        float *dest=P==1 ? &moments[i].q : P==3 ? moments[i].d : moments[i].t;
        if constexpr(Back) {
            #pragma unroll
            for(int k=0;k<P;k++)y[k]=dest[k];
        }
        mlp<C,P,Back>(h,x,dx,y);
        if constexpr(!Back) {
            if constexpr(P==9) {
                const float trace=(y[0]+y[4]+y[8])/3.f;
                y[0]-=trace;y[4]-=trace;y[8]-=trace;
            }
            if(!lane) {
                #pragma unroll
                for(int k=0;k<P;k++)dest[k]=y[k];
            }
        }
    }
    if constexpr(Back) {
        // A dipole terminal body has no rank-two readout. Its unused
        // residual must receive a zero adjoint, not the forward value.
        #pragma unroll
        for(int k=0;k<P;k++)
            #pragma unroll
            for(int a=0;a<C/32;a++)
                state[(i*P+k)*C+a*32+lane]=dx[k][a];
    }
}

// Polynomial coefficients of the centered seventh-order cardinal spline,
// identical to InterpolationMethod._compute_1d_weights_PME, in ascending powers.
__constant__ float coeff[7][7]={
    {1,-12,60,-160,240,-192,64},
    {722,-2832,4440,-3200,480,768,-384},
    {10543,-17340,4740,6880,-4080,-960,960},
    {23548,0,-18480,0,6720,0,-1280},
    {10543,17340,4740,-6880,-4080,960,960},
    {722,2832,4440,3200,480,-768,-384},
    {1,12,60,160,240,192,64}
};
struct Basis {float v,d,h,t;int slot;};

__device__ __forceinline__ Basis spline(double s,int j,int size) {
    const double center=nearbyint(s);
    const float x=float(s-center);
    float v=coeff[j][6],d=0.f,h=0.f,t=0.f;
    #pragma unroll
    for(int k=5;k>=0;k--) {
        t=fmaf(t,x,3.f*h);
        h=fmaf(h,x,2.f*d);
        d=fmaf(d,x,v);
        v=fmaf(v,x,coeff[j][k]);
    }
    const int base=int(center-floor(center/size)*size);
    const int slot=(base+j-3+4*size)%size;
    return {v/46080.f,d/46080.f,h/46080.f,t/46080.f,slot};
}

struct Assignment {
    Basis w[3][7];
    float q,d[3],t[6],map[9];
};
__device__ __forceinline__ int triangle(int a,int b) {
    return a==b ? a : 2+a+b;
}

template<bool D,bool Q>
__device__ void coordinates(const PmeSpec& p,Mesh m,Frame f,Geometry64 wide,
                            int atom,int i,Assignment& a) {
    const int lane=threadIdx.x;
    const int dim[]={p.nx,p.ny,p.nz};
    if(lane<21) {
        const int k=lane/7, j=lane%7;
        double r=0.;
        #pragma unroll
        for(int b=0;b<3;b++) {
            const double coord=wide.positions ? wide.positions[3*atom+b] : f.positions[3*atom+b];
            r+=coord*m.cell->reference[b*3+k];
        }
        a.w[k][j]=spline(r*dim[k],j,dim[k]);
    }
    if(lane==0)a.q=p.head[0].weight ? m.multipoles[i].q : 0.f;
    if(lane<9) a.map[lane]=float(m.cell->inv[lane]*dim[lane%3]);
    __syncthreads();
    if constexpr(D) {
        if(lane<3) {
            float sum=0;
            #pragma unroll
            for(int k=0;k<3;k++)sum+=m.multipoles[i].d[k]*a.map[3*k+lane];
            a.d[lane]=sum;
        }
    }
    if constexpr(Q) {
        if(lane<9 && lane/3<=lane%3) {
            const int j=lane/3,k=lane%3;
            float sum=0;
            #pragma unroll
            for(int b=0;b<3;b++)
                #pragma unroll
                for(int c=0;c<3;c++)
                    sum+=a.map[3*b+j]*a.map[3*c+k]*
                         (.5f*(m.multipoles[i].t[3*b+c]+m.multipoles[i].t[3*c+b]));
            a.t[triangle(j,k)]=sum*(j==k?.5f:1.f);
        }
    }
    __syncthreads();
}

template<bool D,bool Q>
__device__ __forceinline__ float rho(const Assignment& a,Basis x,Basis y,Basis z) {
    float r=a.q*x.v*y.v*z.v;
    if constexpr(D)
        r+=a.d[0]*x.d*y.v*z.v+a.d[1]*x.v*y.d*z.v+a.d[2]*x.v*y.v*z.d;
    if constexpr(Q) {
        r+=a.t[0]*x.h*y.v*z.v+a.t[1]*x.v*y.h*z.v+a.t[2]*x.v*y.v*z.h;
        r+=a.t[3]*x.d*y.d*z.v+a.t[4]*x.d*y.v*z.d+a.t[5]*x.v*y.d*z.d;
    }
    return r;
}
__device__ __forceinline__ Basis deriv(Basis b) {return {b.d,b.h,b.t,0.f,b.slot};}

// Per-atom real-space pullback. Positions and lattice deform together,
// so fractional positions do not contribute an additional strain term.
// Cartesian dipoles and quadrupoles, however, transform with S^{-1}.
template<bool D,bool Q>
__device__ void finish_atom(PmeSpec p,Mesh m,Frame f,int atom,int i,
                            const Assignment& a,const float *values) {
    auto& src=m.multipoles[i];
    float g[3]={},u[3]={},v[9]={};
    const float alpha=p.alpha,b=alpha*alpha;
    const float base=p.self ? -p.normalization*alpha/float(sqrt(pi)) : 0.f;
    const float sd=base*(2.f/3.f)*b,st=base*.4f*b*b;
    float self=0.f;
    if(p.head[0].weight) {
        self+=base*src.q*src.q;
        src.q=values[0]+2.f*base*src.q;
    }
    if constexpr(Q) {
        #pragma unroll
        for(int j=0;j<9;j++) {
            const int r=j/3,c=j%3;
            #pragma unroll
            for(int k=0;k<9;k++)
                v[j]+=.5f*a.map[r*3+k/3]*a.map[c*3+k%3]*values[4+triangle(k/3,k%3)];
            self+=st*src.t[j]*src.t[j];
        }
    }
    #pragma unroll
    for(int k=0;k<3;k++) {
        #pragma unroll
        for(int j=0;j<3;j++) {
            if constexpr(D)u[k]+=a.map[3*k+j]*values[1+j];
            g[k]+=a.map[3*k+j]*values[10+j];
        }
        if constexpr(D)self+=sd*src.d[k]*src.d[k];
        if(f.forces)f.forces[3*atom+k]=-g[k];
    }
    if(f.energy)atomicAdd(f.energy,double(self));
    if(f.scaling && (D || Q)) {
        #pragma unroll
        for(int r=0;r<3;r++)
            #pragma unroll
            for(int c=0;c<3;c++) {
                double value=0.;
                #pragma unroll
                for(int k=0;k<3;k++) {
                    float aij=0.f;
                    if constexpr(D)aij=src.d[k]*u[c];
                    if constexpr(Q)
                        #pragma unroll
                        for(int j=0;j<3;j++)
                            aij+=src.t[3*k+j]*v[3*c+j]+src.t[3*j+k]*v[3*j+c];
                    value+=m.cell->strain_inv[3*k+r]*aij;
                }
                atomicAdd(m.virial+3*r+c,value);
            }
    }
    if constexpr(D)
        #pragma unroll
        for(int k=0;k<3;k++) src.d[k]=u[k]+2.f*sd*src.d[k];
    if constexpr(Q) {
        float trace=0.f;
        #pragma unroll
        for(int k=0;k<9;k++) {
            v[k]+=2.f*st*src.t[k];
            if(k%4==0)trace+=v[k];
        }
        #pragma unroll
        for(int k=0;k<9;k++) src.t[k]=v[k]-(k%4==0 ? trace/3.f : 0.f);
    }
}

template<bool Gather,bool D,bool Q>
__global__ void stencil(PmeSpec p,Mesh m,Frame f,Geometry64 wide,const int* order) {
    constexpr int W=128,warps=W/32;
    const int i=blockIdx.x,atom=order?order[i]:i;
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    __shared__ Assignment a;
    __shared__ float shared[13][warps];
    coordinates<D,Q>(p,m,f,wide,atom,i,a);
    float sums[13]={};
    const int pitch=2*(p.nz/2+1);
    if(!Gather && m.roots && threadIdx.x<49) {
        const int node=i*49+threadIdx.x;
        const int xy=a.w[0][threadIdx.x/7].slot*p.ny+a.w[1][threadIdx.x%7].slot;
        // One ticket for each (atom, x, y) stencil column, rebuilt even
        // when the cell and integer mesh have not changed.
        const int group=xy>>m.shift;
        const int slot=atomicAdd(m.heads+group,1);
        const int pos=(a.w[2][0].slot<<m.shift)+(xy&((1<<m.shift)-1));
        m.tickets[node]=make_int4(group,slot,node,pos);
    }
    for(int j=threadIdx.x;j<343;j+=W) {
        const Basis x=a.w[0][j/49],y=a.w[1][j/7%7],z=a.w[2][j%7];
        // Sparse grids address atom slots, never the virtual dense real
        // mesh. Its padded index can exceed signed int on a large cell.
        const int pos=m.roots ? 0 : (x.slot*p.ny+y.slot)*pitch+z.slot;
        if constexpr(Gather) {
            const float h=m.roots?m.values[i*343+j]:m.data[pos];
            sums[0]+=h*x.v*y.v*z.v;
            if constexpr(D) {
                sums[1]+=h*x.d*y.v*z.v;
                sums[2]+=h*x.v*y.d*z.v;
                sums[3]+=h*x.v*y.v*z.d;
            }
            if constexpr(Q) {
                sums[4]+=h*x.h*y.v*z.v;
                sums[5]+=h*x.v*y.h*z.v;
                sums[6]+=h*x.v*y.v*z.h;
                sums[7]+=h*x.d*y.d*z.v;
                sums[8]+=h*x.d*y.v*z.d;
                sums[9]+=h*x.v*y.d*z.d;
            }
            sums[10]+=h*rho<D,Q>(a,deriv(x),y,z);
            sums[11]+=h*rho<D,Q>(a,x,deriv(y),z);
            sums[12]+=h*rho<D,Q>(a,x,y,deriv(z));
        } else if(m.roots)m.values[i*343+j]=rho<D,Q>(a,x,y,z);
        else atomicAdd(m.data+pos,rho<D,Q>(a,x,y,z));
    }
    if constexpr(Gather) {
        #pragma unroll
        for(int k=0;k<13;k++) {
            const float v=sum_warp(sums[k]);
            if(!lane)shared[k][warp]=v;
        }
        __syncthreads();
        if(!threadIdx.x) {
            #pragma unroll
            for(int k=0;k<13;k++) {
                sums[k]=0.f;
                #pragma unroll
                for(int j=0;j<warps;j++)sums[k]+=shared[k][j];
            }
            finish_atom<D,Q>(p,m,f,atom,i,a,sums);
        }
    } else if(!threadIdx.x && !f.forces && !f.scaling && f.energy)
        finish_atom<D,Q>(p,m,f,atom,i,a,sums);
}

__global__ void fill_links(Mesh m,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) {
        const int4 t=m.tickets[i];
        m.links[m.heads[t.x]+t.y]=make_int2(t.z,t.w);
    }
}
// After a z transform, kz is an independent batch dimension for the
// remaining two Fourier axes. The dense fallback explicitly restores
// zeros in the omitted high-frequency tail before C2R.
template<bool Inverse>
__global__ void transpose_planes(float2* grid,float2* active,int rows,int stride,int count,int stored) {
    __shared__ float2 tile[32][33];
    const int x=threadIdx.x,y=threadIdx.y;
    const int start=blockIdx.x*32,z=blockIdx.y*32;
    #pragma unroll
    for(int j=0;j<32;j+=8) {
        if constexpr(Inverse) {
            if(start+x<rows && z+y+j<count)
                tile[y+j][x]=active[(z+y+j)*rows+start+x];
        } else {
            if(z+x<count && start+y+j<rows)
                tile[y+j][x]=grid[(start+y+j)*stride+z+x];
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<32;j+=8) {
        if constexpr(Inverse) {
            if(start+y+j<rows && z+x<stored)
                grid[(start+y+j)*stride+z+x]=z+x<count?tile[x][y+j]:float2{};
        } else {
            if(z+y+j<count && start+x<rows)
                active[(z+y+j)*rows+start+x]=tile[x][y+j];
        }
    }
}

// Shared by the fused line solver and the cuFFT fallbacks. Keep the
// triclinic reciprocal metric, multiplicities and strain derivative identical.
struct Wave {
    float k[3],k2;
};
__device__ __forceinline__ Wave wave(const PmeSpec& p,const Mesh& m,int x,int y,int z) {
    const float h[3]={float(frequency(x,p.nx)),float(frequency(y,p.ny)),float(z)};
    Wave w{};
    #pragma unroll
    for(int j=0;j<3;j++) {
        w.k[j]=float(2*pi)*(h[0]*float(m.cell->inv[3*j])+h[1]*float(m.cell->inv[3*j+1])+
                            h[2]*float(m.cell->inv[3*j+2]));
        w.k2+=w.k[j]*w.k[j];
    }
    return w;
}

// R2C omits one half-space. Double only the interior planes for energy
// and virial. C2R supplies both conjugates when reconstructing the field.
template<int outputs>
__device__ __forceinline__ float2 convolve(const PmeSpec& p,const Mesh& m,int x,int y,int z,
    float a,const Wave& w,float2 r,double (&sum)[outputs],bool strain) {
    float green=float(4*pi)*expf(-a*w.k2)/w.k2;
    if(p.power!=0.f) {
        const float arg=m.axis[x]*m.axis[p.nx+y]*m.axis[p.nx+p.ny+z];
        const float val=fmaxf(p.eps,arg);
        const float correction=p.power==1.f?1.f/val:1.f/powf(val,p.power);
        green*=fminf(correction,p.clamp);
    }
    const float g=green*float(m.cell->prefactor);
    const double multiplicity=(z==0 || 2*z==p.nz)?.5:1.;
    const double e=multiplicity*double(g)*(r.x*r.x+r.y*r.y);
    sum[0]+=e;
    if constexpr(outputs==7) {
        if(strain) {
            const double weight=2.*e*(-a-1.f/w.k2);
            #pragma unroll
            for(int l=0;l<3;l++)
                #pragma unroll
                for(int j=l;j<3;j++)
                    sum[1+triangle(l,j)]+=weight*w.k[l]*w.k[j];
        }
    }
    return {r.x*g,r.y*g};
}

template<int outputs>
__device__ __forceinline__ void reduce_modes(const Mesh& m,double* energy,
                                              double (&sum)[outputs],bool strain) {
    // One warp per independent component for the second reduction.
    // Avoid dynamically indexing a per-thread array of seven doubles.
    __shared__ double partial[outputs][block/32],total[outputs];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    #pragma unroll
    for(int j=0;j<outputs;j++) {
        const double x=sum_warp(sum[j]);
        if(!lane)partial[j][warp]=x;
    }
    __syncthreads();
    if(warp<outputs) {
        const double value=sum_warp(lane<block/32 ? partial[warp][lane]:0.);
        if(!lane)total[warp]=value;
        if(!threadIdx.x && energy)atomicAdd(energy,value);
    }
    if constexpr(outputs==7) {
        if(!strain)return;
        __syncthreads();
        // -dE/dS = S^{-T}(E I + 2 sum_k E_k (log G)' k k^T).
        if(threadIdx.x<9) {
            const int r=lane/3,c=lane%3;
            double v=0;
            #pragma unroll
            for(int a=0;a<3;a++)
                v+=m.cell->strain_inv[3*a+r]*(total[1+triangle(a,c)]+(a==c?total[0]:0.));
            atomicAdd(m.virial+lane,v);
        }
    }
}

#include "pme_fft.cuh"

template<bool Strain,bool Pull,bool Planes=false>
__global__ void spectral(PmeSpec p,Mesh m,int bins,double* energy,int offset=0) {
    constexpr int outputs=Strain ? 7 : 1;
    const int nz=p.nz/2+1;
    int x,y,z,i;
    bool valid;
    if constexpr(Planes) {
        // Keep neighboring reciprocal frequencies together. Whole tiles
        // outside the nonzero Green factor bypass the FP64 reductions.
        x=blockIdx.y*(block/32)+threadIdx.x/32;
        y=blockIdx.x*32+threadIdx.x%32;
        z=blockIdx.z+offset;
        i=(blockIdx.z*p.nx+x)*p.ny+y;
        valid=x<p.nx && y<p.ny;
    } else {
        i=blockIdx.x*blockDim.x+threadIdx.x;
        z=i%nz;
        y=i/nz%p.ny;
        x=i/nz/p.ny;
        valid=i<bins;
    }
    const Wave w=wave(p,m,x,y,z);
    const float a=.25f/(p.alpha*p.alpha);
    const bool live=valid && (i || offset) && w.k2>0.f && a*w.k2<=m.max_t;
    float2 *field=reinterpret_cast<float2*>(m.data);
    if(Pull && !live && valid)field[i]={};
    if(!__syncthreads_or(live))return;
    double sum[outputs]={};
    if(live) {
        const float2 result=convolve(p,m,x,y,z,a,w,field[i],sum,Strain);
        if constexpr(Pull)field[i]=result;
    }
    reduce_modes(m,energy,sum,Strain);
}

template<int C,bool Back>
void readout(int n,const PmeSpec& spec,Mesh m,Frame f,Potential p,float* const* state,cudaStream_t stream) {
    const int blocks=divup(n,4);
    p.layers=nullptr;
    head<C,1,Back><<<blocks,128,0,stream>>>(n,f,p,spec.head[0],state[0],m.multipoles,spec.types,spec.site_bias);
    if(spec.head[1].weight || spec.head[2].weight) {
        if(spec.head[1].weight || Back)
            head<C,3,Back><<<blocks,128,0,stream>>>(n,f,p,spec.head[1],state[1],m.multipoles,spec.types,nullptr);
        if(spec.head[2].weight)
            head<C,9,Back><<<blocks,128,0,stream>>>(n,f,p,spec.head[2],state[2],m.multipoles,spec.types,nullptr);
        else if(Back)check(cudaMemsetAsync(state[2],0,9*size_t(n)*C*sizeof(float),stream));
    }
}
template<bool Gather>
void assign(int n,PmeSpec p,Mesh m,Frame f,Geometry64 wide,const int* order,cudaStream_t stream) {
    if(p.head[2].weight) {
        if(p.head[1].weight)stencil<Gather,true,true><<<n,128,0,stream>>>(p,m,f,wide,order);
        else stencil<Gather,false,true><<<n,128,0,stream>>>(p,m,f,wide,order);
    } else if(p.head[1].weight)stencil<Gather,true,false><<<n,128,0,stream>>>(p,m,f,wide,order);
    else stencil<Gather,false,false><<<n,128,0,stream>>>(p,m,f,wide,order);
}

// t = |k|^2/(4 alpha^2). For mesh spacing h and u_i = frequency_i / size_i,
// |u_i| <= alpha*h*sqrt(t)/(2*pi) and |u_i|<=1/2. The assignment correction
// is a product of sinc(pi*u_i)^(-14*power). From sinc(x)>=1-x*x/6 and
// -log(1-x)<=x/(1-x), its logarithm is <= gamma*t. A positive clamp can
// only lower it. Compensated automatic meshes may drop terms whose
// corrected Gaussian envelope is below exp(-32). This bounds the kernel
// factor, not the final force error. Explicit meshes keep the original path.
double screening_limit(const PmeSpec& p,bool compensated) {
    if(!compensated || !(p.spacing>0.f && p.power>=0.f && p.eps>=0.f && p.clamp>0.f))
        return 110.;
    const double ratio=double(p.alpha)*p.spacing/(2*pi);
    const double gamma=42.*double(p.power)*pi*pi/(6.-pi*pi/4.)*ratio*ratio;
    return gamma<.5 ? 32./(1.-gamma) : 110.;
}
} // namespace

struct PmePlan::Impl {
    PmeSpec spec{};
    FFT forward,reverse,xy;
    int planes=0,groups=1,stripes=1;
    int headers=0;
    bool derivatives=false,strain=false;
    int n=0,bins=0;
    Mesh m{};
    size_t scan_size=0;
    size_t layout(char* arena) {
        if(!bins)return 0;
        size_t size=0;
        auto take=[&](size_t bytes)->void* {
            const size_t old=size;
            size+=(bytes+255)&~size_t(255);
            return arena?arena+old:nullptr;
        };
        static_assert(PmePlan::retained_bytes>=9*sizeof(double));
        m.virial=static_cast<double*>(take(PmePlan::retained_bytes));
        m.cell=static_cast<Cell*>(take(sizeof(Cell)));
        m.axis=static_cast<float*>(take(size_t(spec.nx+spec.ny+spec.nz/2+1)*sizeof(float)));
        m.multipoles=static_cast<Moments*>(take(n*sizeof(Moments)));
        if(headers) {
            if(m.xkeep) {
                m.xroots=static_cast<float2*>(take((spec.nx/2+1)*sizeof(float2)));
                m.yroots=static_cast<float2*>(take((spec.ny/2+1)*sizeof(float2)));
            }
            m.roots=static_cast<float2*>(take((spec.nz/2+1)*sizeof(float2)));
            m.values=static_cast<float*>(take(size_t(n)*343*sizeof(float)));
            m.heads=static_cast<int*>(take(size_t(headers)*sizeof(int)));
            m.links=static_cast<int2*>(take(size_t(n)*49*sizeof(int2)));
            // The tickets and the scan die before the forward FFT.
            const size_t ticket_bytes=(size_t(n)*49*sizeof(int4)+255)&~size_t(255);
            const size_t active=size_t(planes)*stripes*spec.nx*spec.ny*sizeof(float2);
            m.data=static_cast<float*>(take(std::max(active,ticket_bytes+scan_size)));
            m.tickets=reinterpret_cast<int4*>(m.data);
            m.scan=arena ? reinterpret_cast<char*>(m.data)+ticket_bytes : nullptr;
            m.xy_work=xy.bytes?take(xy.bytes):m.data;
            return size;
        }
        // With one band, the main grid is dead during the XY transform.
        // With multiple bands it still holds the other z frequencies.
        const size_t grid=size_t(bins)*sizeof(float2);
        const size_t tile=size_t(planes)*spec.nx*spec.ny*sizeof(float2);
        const size_t offset=(tile+255)&~size_t(255);
        m.data=static_cast<float*>(take(stripes==1?std::max(grid,xy.bytes):grid));
        m.work=take(std::max({forward.bytes,reverse.bytes,offset+(stripes>1?xy.bytes:0)}));
        m.xy_work=m.data;
        if(arena && stripes>1 && xy.bytes)m.xy_work=static_cast<char*>(m.work)+offset;
        return size;
    }
};

PmePlan::PmePlan(const PmeSpec& p,int n,int width,bool derivatives,bool strain)
    :PmePlan(p,n,width,derivatives,strain,false) {}

PmePlan::PmePlan(const PmeSpec& p,int n,int width,bool derivatives,bool strain,bool compensated) {
    if(!p.cell && p.types && !p.nx && !p.ny && !p.nz && (width==32 || width==64) &&
       !p.head[0].weight && !p.head[1].weight && !p.head[2].weight) {
        auto h=std::make_unique<Impl>();
        h->spec=p;h->n=n;h->derivatives=derivatives;
        impl=h.release();
        return;
    }
    if((width!=32 && width!=64) || !p.cell || !n ||
       (!p.head[0].weight && !p.head[1].weight && !p.head[2].weight) ||
       !(p.alpha>0.f && std::isfinite(p.alpha) && std::isfinite(p.normalization)) ||
       p.nx<=0 || p.ny<=0 || p.nz<=0 || p.nx>=1<<28 || p.ny>=1<<28 || p.nz>=1<<28 ||
       size_t(p.nx)*p.ny>INT32_MAX/size_t(p.nz/2+1))
        throw std::invalid_argument("Invalid or oversized native PME plan");
    for(int i=0;i<3;i++) {
        const auto& head=p.head[i];
        if(head.weight && (!head.transpose || !head.last || (i && (!head.gain || !head.offset))))
            throw std::invalid_argument("Incomplete native multipole head");
    }
    auto h=std::make_unique<Impl>();
    h->spec=p;h->n=n;h->derivatives=derivatives;h->strain=strain;
    h->bins=p.nx*p.ny*(p.nz/2+1);
    // Dense R2C indexes the two floats of every complex number. A sparse
    // transform only indexes complex bins and occupied atom slots.
    const bool sparse_only=h->bins>INT32_MAX/2;
    if(sparse_only && (!(p.spacing>0.f) || !mesh_fft::columns(p.nx) ||
                       !mesh_fft::columns(p.ny) || !mesh_fft::columns(p.nz)))
        throw std::invalid_argument("PME mesh exceeds the dense CUDA indexing limit");
    // Frequency_i = cell[i] . k / (2*pi). All automatic mesh strategies
    // choose size_i >= 2*|cell[i]|/spacing+1, including tilted NPT cells.
    // Add a rounding margin to the exponent and include the zero mode.
    const double limit=screening_limit(p,compensated);
    const auto band=[&](int size) {
        return std::sqrt(limit+.25)*p.alpha*(size-1)*p.spacing/(2*pi)+1.;
    };
    const double bound=band(p.nz);
    // The tiled spectrum uses blockIdx.y for x rows and blockIdx.z
    // for the kz band. Fall back to a flat 3-D transform for extreme axes.
    if(p.spacing>0.f && bound<p.nz*.45 && p.nz<2000000 &&
       p.nx<=65535*(block/32) && bound<=65535.) {
        h->m.max_t=float(limit);
        const int rows=p.nx*p.ny;
        const int count=int(std::ceil(bound));
        const size_t mib=1u<<20,grid=size_t(h->bins)*sizeof(float2);
        h->groups=rows%2==0?2:rows%3==0?3:rows%5==0?5:1;
        // Small meshes favor one XY transform. On larger ones kz is a
        // batch dimension, so stream independent bands through a bounded
        // tile instead of keeping a second full half-spectrum resident.
        // Aim for ~16 MiB per tile and avoid many tiny cuFFT launches.
        if(grid>=64*mib) {
            const size_t active=size_t(rows)*count*sizeof(float2);
            h->stripes=std::min({32,count,1+int((active-1)/(16*mib))});
            // Prefer an even divisor for groups of contiguous z lines.
            // Each group can reuse the same FFT scratch as the XY tile.
            const int start=2*std::min(16,1+int((grid-1)/(36*mib)));
            for(int g=start;g<=start+6;g+=2)
                if(rows%g==0) {h->groups=g;break;}
        }
        // A common plan for every band can round the last one up, but
        // no band may run past the packed R2C row (including odd nz).
        while(divup(count,h->stripes)*h->stripes>p.nz/2+1)--h->stripes;
        h->planes=divup(count,h->stripes);
        const int columns=mesh_fft::columns(p.nz);
        if(columns && size_t(n)<=INT32_MAX/343) {
            // Compare storage including all 343 samples per atom before
            // constructing large plans. A dense, highly occupied mesh can
            // be smaller than a list of all contributing stencil values.
            const size_t dense=h->layout(nullptr);
            int* head=nullptr;
            h->headers=divup(rows,columns)+1;
            while((1<<h->m.shift)<columns)++h->m.shift;
            check(cub::DeviceScan::ExclusiveSum(nullptr,h->scan_size,head,head,h->headers));

            if(derivatives && mesh_fft::columns(p.nx) && mesh_fft::columns(p.ny)) {
                const int x=int(std::ceil(band(p.nx)));
                const int y=int(std::ceil(band(p.ny)));
                if(2*x-1<=p.nx && 2*y-1<=p.ny) {
                    h->m.xkeep=x;
                    h->m.ykeep=y;
                    h->m.ystep=p.ny;
                }
            }
            if(h->layout(nullptr)>dense) {
                h->headers=0;
                h->m.xkeep=h->m.ykeep=h->m.ystep=0;
            } else if(h->m.xkeep) {
                // The active x bands replace the original x rows in place.
                // No cuFFT work area or stripe padding is needed.
                h->stripes=1;
                h->planes=count;
            }
        }
        if(sparse_only && !h->headers)
            throw std::invalid_argument("PME mesh exceeds the dense CUDA indexing limit");
        if(!h->m.xkeep)h->xy.prepare_planes(p,h->planes);
        if(!h->headers) {
            h->forward.prepare_lines(p,CUFFT_R2C,h->groups);
            if(derivatives)h->reverse.prepare_lines(p,CUFFT_C2R,h->groups);
        }
    } else {
        if(sparse_only)throw std::invalid_argument("PME mesh exceeds the dense CUDA indexing limit");
        h->forward.prepare(p,CUFFT_R2C);
        if(derivatives)h->reverse.prepare(p,CUFFT_C2R);
    }
    impl=h.release();
}
PmePlan::~PmePlan() {delete impl;}
size_t PmePlan::bytes() const {return impl->layout(nullptr);}
void PmePlan::describe(int& columns,int& planes,float& exponent) const {
    columns=impl->headers ? 1<<impl->m.shift : 0;
    planes=impl->planes ? impl->planes*impl->stripes : impl->spec.nz/2+1;
    exponent=impl->m.max_t;
}
const double* PmePlan::virial() const {return impl->m.virial;}

void PmePlan::execute(const Potential& p,Frame f,Geometry64 wide,const int* order,
                      float* const* state,void* buffer,cudaStream_t stream) {
    auto& plan=*impl;
    plan.layout(static_cast<char*>(buffer));
    const auto& s=plan.spec;
    Mesh m=plan.m;
    const int n=plan.n;
    const int bins=plan.bins;
    if(!bins) {
        // Element-conditioned scalar readout without an electrostatic term.
        if(p.width==32) {
            if(f.energy)readout<32,false>(n,s,m,f,p,state,stream);
            if(plan.derivatives)readout<32,true>(n,s,m,f,p,state,stream);
        } else {
            if(f.energy)readout<64,false>(n,s,m,f,p,state,stream);
            if(plan.derivatives)readout<64,true>(n,s,m,f,p,state,stream);
        }
        return;
    }
    const int headers=plan.headers;
    if(headers)check(cudaMemsetAsync(m.heads,0,size_t(headers)*sizeof(int),stream));
    else check(cudaMemsetAsync(m.data,0,size_t(bins)*sizeof(float2),stream));
    geometry<<<divup(s.nx+s.ny+s.nz/2+1,block),block,0,stream>>>(s,m,f.scaling);
    if(p.width==32)readout<32,false>(n,s,m,f,p,state,stream);
    else readout<64,false>(n,s,m,f,p,state,stream);
    assign<false>(n,s,m,f,wide,order,stream);
    auto* spec=reinterpret_cast<cufftComplex*>(m.data);
    const int batch=bins/plan.groups;
    const int rows=s.nx*s.ny,nz=s.nz/2+1;
    if(headers) {
        check(cub::DeviceScan::ExclusiveSum(m.scan,plan.scan_size,m.heads,m.heads,headers,stream));
        fill_links<<<divup(n*49,block),block,0,stream>>>(m,n*49);
        mesh_fft::real(s.nz,m,rows,plan.stripes*plan.planes,stream);
    } else {
        plan.forward.bind(m.work,stream);
        for(int j=0;j<plan.groups;j++)
            check_fft(cufftExecR2C(plan.forward.handle,m.data+2*j*batch,spec+j*batch));
    }
    auto* active=static_cast<cufftComplex*>(m.work);
    if(m.xkeep) {
        mesh_fft::solve(s,m,plan.planes,stream,f.energy,plan.strain);
    } else if(plan.planes) {
        const int used=rows*plan.planes;
        const dim3 tiles(divup(s.ny,32),divup(s.nx,block/32),plan.planes);
        plan.xy.bind(m.xy_work,stream);
        Mesh temp=m;
        for(int j=0;j<plan.stripes;++j) {
            const int offset=j*plan.planes;
            if(headers)active=spec+offset*rows;
            else transpose_planes<false><<<dim3(divup(rows,32),divup(plan.planes,32)),dim3(32,8),0,stream>>>(
                spec+offset,active,rows,nz,plan.planes,plan.planes);
            temp.data=reinterpret_cast<float*>(active);
            check_fft(cufftExecC2C(plan.xy.handle,active,active,CUFFT_FORWARD));
            if(plan.strain)
                spectral<true,true,true><<<tiles,block,0,stream>>>(s,temp,used,f.energy,offset);
            else if(plan.derivatives)
                spectral<false,true,true><<<tiles,block,0,stream>>>(s,temp,used,f.energy,offset);
            else spectral<false,false,true><<<tiles,block,0,stream>>>(s,temp,used,f.energy,offset);
            if(plan.derivatives) {
                check_fft(cufftExecC2C(plan.xy.handle,active,active,CUFFT_INVERSE));
                // Only the last band zeros the omitted tail. Earlier
                // bands must leave later, untransformed frequencies intact.
                const int stored=j+1==plan.stripes?nz-offset:plan.planes;
                if(!headers)transpose_planes<true><<<dim3(divup(rows,32),divup(stored,32)),dim3(32,8),0,stream>>>(
                    spec+offset,active,rows,nz,plan.planes,stored);
            }
        }
    } else if(plan.strain)
        spectral<true,true><<<divup(bins,block),block,0,stream>>>(s,m,bins,f.energy);
    else if(plan.derivatives)
        spectral<false,true><<<divup(bins,block),block,0,stream>>>(s,m,bins,f.energy);
    else spectral<false,false><<<divup(bins,block),block,0,stream>>>(s,m,bins,f.energy);
    if(plan.derivatives) {
        if(headers)mesh_fft::real(s.nz,m,rows,plan.stripes*plan.planes,stream,true);
        else {
            plan.reverse.bind(m.work,stream);
            for(int j=0;j<plan.groups;j++)
                check_fft(cufftExecC2R(plan.reverse.handle,spec+j*batch,m.data+2*j*batch));
        }
        assign<true>(n,s,m,f,wide,order,stream);
        if(p.width==32)readout<32,true>(n,s,m,f,p,state,stream);
        else readout<64,true>(n,s,m,f,p,state,stream);
    }
    check(cudaGetLastError());
}
