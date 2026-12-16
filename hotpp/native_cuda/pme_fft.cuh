// Mixed-radix FFT for smooth PME grids. Included inside pme.cu.
// Deposit and gather sparse z columns, compress x in place, and convolve
// y without writing intermediate frequency-space fields to global memory.
#pragma once
namespace mesh_fft {
using C=float2;
#define ZF __device__ __forceinline__
ZF C add(C a,C b) {return {a.x+b.x,a.y+b.y};}
ZF C sub(C a,C b) {return {a.x-b.x,a.y-b.y};}
ZF C neg_i(C a) {return {a.y,-a.x};}
ZF C scale(float s,C a) {return {s*a.x,s*a.y};}
ZF C mac(float s,C a,C b) {return {fmaf(s,a.x,b.x),fmaf(s,a.y,b.y)};}
ZF C cmul(C a,C b) {return {fmaf(a.x,b.x,-a.y*b.y),fmaf(a.y,b.x,a.x*b.y)};}
ZF void pair(C& a,C& b) {
    C s=add(a,b);
    b=sub(a,b);
    a=s;
}
ZF void tri(C& a,C& b,C& c) {
    const C s=add(b,c),u=mac(-.5f,s,a),v=scale(.8660254037844386f,neg_i(sub(b,c)));
    a=add(a,s);b=add(u,v);c=sub(u,v);
}
ZF void quad(C& a,C& b,C& c,C& d) {
    C u=add(a,c),v=sub(a,c),s=add(b,d),t=neg_i(sub(b,d));
    a=add(u,s);b=add(v,t);c=sub(u,s);d=sub(v,t);
}
ZF void five(C& a,C& b,C& c,C& d,C& e) {
    constexpr float c1=.30901699437494745f,c2=-.8090169943749473f,s1=.9510565162951535f,s2=.5877852522924732f;
    const C f=add(b,e),g=add(c,d),h=sub(b,e),i=sub(c,d);
    const C u=mac(c1,f,mac(c2,g,a)),v=mac(c1,g,mac(c2,f,a));
    const C r=neg_i(mac(s1,h,scale(s2,i))),s=neg_i(mac(s2,h,scale(-s1,i)));
    a=add(a,add(f,g));b=add(u,r);c=add(v,s);d=sub(v,s);e=sub(u,r);
}

// Only four nontrivial roots occur in a radix <= 10. Spell them out:
// a loop induction variable in sin/cos can leave a full double-precision
// trig evaluation in every butterfly, even when the loop is unrolled.
template<int R>
ZF C twiddle(int k) {
    static_assert(R==6 || R==8 || R==9 || R==10);
    if constexpr(R==6)
        return {k==1?.5f:-.5f,-.8660254037844386f};
    if constexpr(R==8) {
        if(k==2)return {0.f,-1.f};
        return {k==1?.7071067811865476f:-.7071067811865476f,-.7071067811865476f};
    }
    if constexpr(R==9) {
        if(k==1)return {.766044443118978f,-.6427876096865394f};
        if(k==2)return {.1736481776669304f,-.984807753012208f};
        return {-.9396926207859084f,-.3420201433256687f};  // k=4
    }
    if constexpr(R==10) {
        if(k==1 || k==4)return {k==1?.8090169943749475f:-.8090169943749475f,-.5877852522924731f};
        return {k==2?.30901699437494745f:-.30901699437494745f,-.9510565162951535f};
    }
}

template<int R>
ZF void dft(C (&x)[R]) {
    static_assert(R>=2 && R<=10 && R!=7);
    if constexpr (R==2)pair(x[0],x[1]);
    if constexpr (R==3)tri(x[0],x[1],x[2]);
    if constexpr (R==4)quad(x[0],x[1],x[2],x[3]);
    if constexpr (R==5)five(x[0],x[1],x[2],x[3],x[4]);
    if constexpr (R==6 || R==8 || R==10) {
        constexpr int H=R/2;
        C e[H],o[H];
        #pragma unroll
        for(int j=0;j<H;j++) { e[j]=x[2*j];o[j]=x[2*j+1]; }
        dft(e);dft(o);
        #pragma unroll
        for(int j=0;j<H;j++) {
            C v=o[j];
            if(j) v=cmul(o[j],twiddle<R>(j));
            x[j]=add(e[j],v); x[j+H]=sub(e[j],v);
        }
    }
    if constexpr (R==9) {
        #pragma unroll
        for(int j=0;j<3;j++)tri(x[j],x[j+3],x[j+6]);
        #pragma unroll
        for(int j=0;j<3;j++) {
            C a=x[3*j],b=x[3*j+1],c=x[3*j+2];
            if(j) {
                b=cmul(b,twiddle<9>(j));
                c=cmul(c,twiddle<9>(2*j));
            }
            tri(a,b,c);
            x[3*j]=a;x[3*j+1]=b;x[3*j+2]=c;
        }
        #pragma unroll
        for(int j=0;j<3;j++)
            #pragma unroll
            for(int k=j+1;k<3;k++){
                const C a=x[3*j+k];x[3*j+k]=x[3*k+j];x[3*k+j]=a;
            }
    }
}

// Decompose smooth sizes at compile time. Prefer three balanced
// butterflies. A fourth one is useful for a long line or a large radix.
struct Radices { int a,b,c,d; };
constexpr Radices factor(int n) {
    Radices best{0,0,0,0};
    int cost=1000;
    for(int a=2;a<=10;++a) if(a!=7 && n%a==0)
        for(int b=a;b<=10;++b) if(b!=7 && n%(a*b)==0)
            for(int c=b;c<=10;++c) if(c!=7 && n%(a*b*c)==0) {
                const int d=n/(a*b*c);
                if(d!=1 && (d<c || d>10 || d==7))continue;
                const int score=a*a+b*b+c*c+d*d+(d==1?0:70);
                if(score<cost) {cost=score;best={a,b,c,d};}
            }
    return best;
}
template<int Len,bool Complex=false>
struct Line {
    static constexpr bool odd=!Complex && (Len%2)!=0;
    // Pack the even/odd samples of one real line, or two distinct real
    // lines for odd lengths. Complex x/y transforms use the full length.
    static constexpr int N=Complex || odd ? Len : Len/2;
    static constexpr int T=N<=192?16:N<=384?8:N<=768?4:2;
    static constexpr int group=odd ? 2*T : T;
    static constexpr int threads=block, lanes=threads/T;
    static constexpr Radices r=factor(N);
    static constexpr int A=r.a, B=r.b, D=r.c, E=r.d;
    static constexpr int stride=Len/N;
    static_assert(sizeof(C)*N*T<=32*1024);
    static_assert(A>0 && A*B*D*E==N);

    // Decimation in frequency leaves the result in digit-reversed order.
    // Fold that permutation into the consumer instead of transposing.
    ZF static int address(int k) {
        return ((k%A*B+k/A%B)*D+k/(A*B)%D)*E+k/(A*B*D);
    }

    template<int L,int R>
    ZF static void butterfly(C (&v)[R],int t,const C* roots) {
        dft(v);
        if constexpr(L>R) {
            #pragma unroll
            for(int k=1;k<R;k++) {
                const int a=k*t*(N/L);
                C w=roots[stride*(a>N/2?N-a:a)];
                if(a>N/2)w.y=-w.y;
                v[k]=cmul(v[k],w);
            }
        }
    }
    template<int L,int R>
    ZF static void stage(C *data,int tid,int col,const C* roots) {
        constexpr int M=L/R;
        #pragma unroll
        for(int t=tid;t<N/R;t+=lanes) {
            const int start=t/M*L+t%M;
            C v[R];
            #pragma unroll
            for(int k=0;k<R;k++)v[k]=data[(start+k*M)*T+col];
            butterfly<L>(v,t%M,roots);
            #pragma unroll
            for(int k=0;k<R;k++)data[(start+k*M)*T+col]=v[k];
        }
        __syncthreads();
    }

    template<bool Gather>
    ZF static void samples(C* data,Mesh m) {
        const int dz=threadIdx.x%8;
        const int lo=m.heads[blockIdx.x],hi=m.heads[blockIdx.x+1];
        // Eight lanes cooperate on the seven consecutive z samples of
        // one atom and one XY weight. Coincident contributions are summed
        // in shared memory. The adjoint writes distinct atom slots.
        for(int j=lo+threadIdx.x/8;j<hi;j+=threads/8) {
            const int2 link=m.links[j];
            const int col=link.y%group;
            int z=link.y/group+dz;
            if(z>=Len)z-=Len;
            const int k=odd?z:z/2;
            const int partner=(odd?col:z)&1;
            const int index=(Gather?address(k):k)*T+(odd?col/2:col);
            float* ptr=reinterpret_cast<float*>(data+index)+partner;
            if(dz<7) {
                if constexpr(Gather)m.values[7*link.x+dz]=partner?-*ptr:*ptr;
                else atomicAdd(ptr,m.values[7*link.x+dz]);
            }
        }
    }

    // Conjugating the input and the result uses the same butterflies
    // for both directions. C2R is intentionally unnormalized.
    ZF static C restore(const C* spec,int rows,int xy,int partner,int z,int count,const C* roots) {
        if(xy<0)return {};
        if constexpr(odd) {
            const int k=z<=N/2?z:N-z;
            if(k>=count)return {};
            const C a=spec[k*rows+xy];
            const C b=partner>=0 ? spec[k*rows+partner] : C{};
            const float sign=!z?0.f:z<=N/2?1.f:-1.f;
            return {a.x-sign*b.y,-b.x-sign*a.y};
        } else {
            C a=z<count?spec[z*rows+xy]:C{};
            C b=N-z<count?spec[(N-z)*rows+xy]:C{};
            if(!z)a.y=b.y=0.f;
            b.y=-b.y;
            C w=roots[z];w.y=-w.y;
            C x=sub(add(a,b),neg_i(cmul(sub(a,b),w)));
            return {x.x,-x.y};
        }
    }
    ZF static void spectrum(C* spec,const C* data,int rows,int xy,int partner,int col,int z,int count,const C* roots) {
        const C a=data[address(z)*T+col];
        C b=data[address(z?N-z:0)*T+col];
        if constexpr(odd) {
            spec[z*rows+xy]=make_float2(.5f*(a.x+b.x),.5f*(a.y-b.y));
            if(partner>=0)spec[z*rows+partner]=make_float2(.5f*(a.y+b.y),.5f*(b.x-a.x));
        } else {
            b.y=-b.y;
            const C u=cmul(neg_i(sub(a,b)),roots[z]);
            spec[z*rows+xy]=scale(.5f,add(add(a,b),u));
            if(!z && N<count)spec[N*rows+xy]=make_float2(a.x-a.y,0.f);
        }
    }
    // With the fused x/y path the workspace has order [x, kz, y].
    // Otherwise pitch == rows and cuFFT sees [kz, x, y] planes.
    ZF static int base(int x,int rows,int pitch,int count) {
        return x<rows ? x+(x/pitch)*pitch*(count-1) : -1;
    }
    template<bool Inverse>
    ZF static void run(Mesh m,C *data,int rows,int count) {
        C* spec=reinterpret_cast<C*>(m.data);
        const int tid=threadIdx.x/T,col=threadIdx.x%T;
        const int pitch=m.ystep?m.ystep:rows;
        const int row=blockIdx.x*group+(odd?2*col:col);
        const int xy=base(row,rows,pitch,count);
        const int partner=odd?base(row+1,rows,pitch,count):-1;
        if(m.heads[blockIdx.x]==m.heads[blockIdx.x+1]) {
            // An empty column has no samples to deposit or gather. It may
            // still contain charge on other steps. Zero its current field.
            if constexpr(!Inverse) {
                const int x=blockIdx.x*group+int(threadIdx.x%group);
                const int pos=base(x,rows,pitch,count);
                if(pos>=0)for(int z=threadIdx.x/group;z<count;z+=threads/group)
                    spec[z*pitch+pos]=C{};
            }
            return;
        }
        if constexpr(!Inverse) {
            #pragma unroll
            for(int q=tid;q<N;q+=lanes)data[q*T+col]=C{};
            __syncthreads();
            samples<false>(data,m);
            __syncthreads();
        }
        constexpr int step=N/A;
        #pragma unroll
        for(int t=tid;t<step;t+=lanes) {
            C v[A];
            #pragma unroll
            for(int k=0;k<A;k++) {
                const int z=t+step*k;
                if constexpr(Inverse)v[k]=restore(spec,pitch,xy,partner,z,count,m.roots);
                else v[k]=data[z*T+col];
            }
            butterfly<N>(v,t,m.roots);
            #pragma unroll
            for(int k=0;k<A;k++)data[(t+step*k)*T+col]=v[k];
        }
        __syncthreads();
        stage<B*D*E,B>(data,tid,col,m.roots);
        stage<D*E,D>(data,tid,col,m.roots);
        if constexpr(E!=1)stage<E,E>(data,tid,col,m.roots);
        if constexpr(Inverse)samples<true>(data,m);
        else if(xy>=0) {
            #pragma unroll
            for(int z=tid;z<N;z+=lanes)
                if(z<count)spectrum(spec,data,pitch,xy,partner,col,z,count,m.roots);
        }
    }
};
#undef ZF
template<int Len,bool Inverse>
__global__ void real_lines(Mesh m,int rows,int count) {
    __shared__ C data[Line<Len>::N*Line<Len>::T];
    Line<Len>::template run<Inverse>(m,data,rows,count);
}

// One block owns all x samples for a (kz, y) strip. All of them are
// in shared memory before any output overwrites an input. The two signed
// x bands are packed into the first 2*xkeep-1 rows of the same allocation.
template<int N,bool Back>
__global__ void column_x(Mesh m) {
    using F=Line<N,true>;
    C* field=reinterpret_cast<C*>(m.data);
    const int ny=m.ystep,kx=m.xkeep;
    constexpr int T=F::T,lanes=F::lanes;
    constexpr int A=F::A,B=F::B,D=F::D,E=F::E;
    const int col=threadIdx.x%T,tid=threadIdx.x/T;
    const int y=int(blockIdx.x)*T+col;
    const int z=int(blockIdx.y);
    const int n=2*kx-1;
    __shared__ C data[N*T];
    #pragma unroll
    for(int t=tid;t<N/A;t+=lanes) {
        C v[A];
        #pragma unroll
        for(int j=0;j<A;j++) {
            const int x=t+N/A*j;
            C a{};
            if constexpr(Back) {
                const int k=x<kx?x:x-N+n;
                if(y<ny && (x<kx || x>N-kx)) {
                    a=field[(k*int(gridDim.y)+z)*ny+y];
                    a.y=-a.y;
                }
            } else if(y<ny) a=field[(x*int(gridDim.y)+z)*ny+y];
            v[j]=a;
        }
        F::template butterfly<N>(v,t,m.xroots);
        #pragma unroll
        for(int j=0;j<A;j++)data[(t+j*(N/A))*T+col]=v[j];
    }
    __syncthreads();
    F::template stage<B*D*E,B>(data,tid,col,m.xroots);
    F::template stage<D*E,D>(data,tid,col,m.xroots);
    if constexpr(E!=1)F::template stage<E,E>(data,tid,col,m.xroots);
    if(y<ny) {
        if constexpr(Back) {
            #pragma unroll
            for(int x=tid;x<N;x+=lanes) {
                const C a=data[F::address(x)*T+col];
                field[(x*int(gridDim.y)+z)*ny+y]=C{a.x,-a.y};
            }
        } else {
            for(int j=tid;j<n;j+=lanes) {
                const int k=j<kx?j:N-n+j;
                field[(j*int(gridDim.y)+z)*ny+y]=data[F::address(k)*T+col];
            }
        }
    }
}

// A digit-reversed y spectrum is consumed locally and the reverse stages
// undo the permutation. No device-wide transpose or inverse scatter.
template<int N,int L,int R,int lanes,bool Back>
__device__ __forceinline__ void ystage(C* data,int tid,const C* roots) {
    constexpr int M=L/R;
    #pragma unroll
    for(int t=tid;t<N/R;t+=lanes) {
        const int start=t/M*L+t%M;
        C v[R];
        #pragma unroll
        for(int k=0;k<R;k++) {
            C x=data[start+k*M];
            if(Back && L>R && k) {
                const int a=k*(t%M)*(N/L);
                C w=roots[a>N/2?N-a:a];
                if(a>N/2)w.y=-w.y;
                x=cmul(x,w);
            }
            v[k]=x;
        }
        if constexpr(Back) dft(v);
        else Line<N,true>::template butterfly<L>(v,t%M,roots);
        #pragma unroll
        for(int k=0;k<R;k++)data[start+k*M]=v[k];
    }
    __syncthreads();
}
template<int N,int T>
__global__ void __launch_bounds__(block,2) sweep(PmeSpec p,Mesh m,double* energy,int count,bool strain) {
    using F=Line<N,true>;
    constexpr int lanes=block/T;
    constexpr int A=F::A,B=F::B,D=F::D,E=F::E;
    __shared__ C tile[T*N];
    const int tid=threadIdx.x%lanes,col=threadIdx.x/lanes;
    const int ix=blockIdx.y,x=ix<m.xkeep?ix:ix+p.nx-(m.xkeep*2-1);
    const int z=blockIdx.x*T+col;
    C *data=tile+col*N;
    C* addr=reinterpret_cast<C*>(m.data)+(ix*count+min(z,count-1))*N;
    #pragma unroll
    for(int y=tid;y<N;y+=lanes)data[y]=z<count?addr[y]:C{};
    __syncthreads();
    ystage<N,N,A,lanes,false>(data,tid,m.yroots);
    ystage<N,B*D*E,B,lanes,false>(data,tid,m.yroots);
    ystage<N,D*E,D,lanes,false>(data,tid,m.yroots);
    if constexpr(E!=1)ystage<N,E,E,lanes,false>(data,tid,m.yroots);

    constexpr int outputs=7;
    double sum[outputs]={};
    const float a=.25f/(p.alpha*p.alpha);
    #pragma unroll 1
    for(int y=tid;y<N;y+=lanes) {
        const int i=F::address(y);
        C out{};
        if(z<count && abs(frequency(y,N))<m.ykeep) {
            const Wave w=wave(p,m,x,y,z);
            if(w.k2>0.f && a*w.k2<=m.max_t) {
                out=convolve(p,m,x,y,z,a,w,data[i],sum,strain);
                out.y=-out.y;
            }
        }
        data[i]=out;
    }
    __syncthreads();
    if constexpr(E!=1)ystage<N,E,E,lanes,true>(data,tid,m.yroots);
    ystage<N,D*E,D,lanes,true>(data,tid,m.yroots);
    ystage<N,B*D*E,B,lanes,true>(data,tid,m.yroots);
    ystage<N,N,A,lanes,true>(data,tid,m.yroots);
    #pragma unroll
    for(int y=tid;y<N;y+=lanes)if(z<count) {
        const C v=data[y];
        addr[y]=C{v.x,-v.y};
    }
    reduce_modes(m,energy,sum,strain);
}

// Instantiate the 2/3/5-smooth lengths once per axis. Factorization and
// kernel selection happen at graph capture, never during replay.
template<int Size=1,int P=2,class Operation>
int visit(int n,const Operation& op) {
    if(n%P==0) {
        if constexpr(Size*P<=1600)return visit<Size*P,P>(n/P,op);
        return 0;
    }
    if constexpr(P!=5) {
        return visit<Size,(P==2?3:5)>(n,op);
    } else if constexpr(Size>=60) {
        if(n==1)return op(std::integral_constant<int,Size>{});
    }
    return 0;
}

int columns(int n) {
    return visit(n,[](auto size) {return Line<decltype(size)::value>::group;});
}

void real(int n,Mesh m,int rows,int count,cudaStream_t stream,bool inverse=false) {
    visit(n,[&](auto size) {
        constexpr int N=decltype(size)::value;
        const int grid=divup(rows,Line<N>::group);
        if(inverse)real_lines<N,true><<<grid,block,0,stream>>>(m,rows,count);
        else real_lines<N,false><<<grid,block,0,stream>>>(m,rows,count);
        return 1;
    });
}

void transform_x(const PmeSpec& p,Mesh m,int planes,cudaStream_t stream,bool inverse) {
    visit(p.nx,[&](auto size) {
        constexpr int N=decltype(size)::value;
        const dim3 dim(divup(p.ny,Line<N,true>::T),planes);
        if(inverse)column_x<N,true><<<dim,block,0,stream>>>(m);
        else column_x<N,false><<<dim,block,0,stream>>>(m);
        return 1;
    });
}

void solve(const PmeSpec& p,Mesh m,int planes,cudaStream_t stream,double* energy,bool strain) {
    transform_x(p,m,planes,stream,false);
    visit(p.ny,[&](auto size) {
        constexpr int N=decltype(size)::value;
        constexpr int T=N<=512 ? 8 : N<=1024 ? 4 : 2;
        const dim3 dim(divup(planes,T),2*m.xkeep-1);
        sweep<N,T><<<dim,block,0,stream>>>(p,m,energy,planes,strain);
        return 1;
    });
    transform_x(p,m,planes,stream,true);
}
} // namespace mesh_fft
