#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>
constexpr int G=1536,D=6,B=66;
inline void add(int64_t* h,double e,double slope,double prior,double t) {
    if(slope==0) return; // constant for all candidate coefficients
    double x=prior+(-t-e)/slope,y=prior+(t-e)/slope;
    double lo=std::max(-1.,std::min(x,y)),hi=std::min(1.,std::max(x,y));
    if(lo>hi)return;
    int i=std::ceil(32*lo),j=std::floor(32*hi);
    if(i<=j){h[32+i]++;h[33+j]--;}
}
extern "C" void fit(int n,int s,int d,int mode,int guard,int min_n,double t,const float* dx,
     const int16_t* groups,double* e,float* weights,int threads) {
    std::vector<int64_t> bins((long)threads*G*2*B);std::vector<int> counts((long)threads*G);
    #pragma omp parallel num_threads(threads)
    {int th=omp_get_thread_num();auto* hh=bins.data()+th*G*2*B;auto* cnt=counts.data()+th*G;
    #pragma omp for schedule(static)
    for(int i=0;i<n;++i) {
        const float* v=dx+((long)i*3+s)*3*D+d;int g=groups[(i*3+s)*2+mode];auto* h=hh+g*2*B;
        double prior=weights[(s*G+g)*D+d];const double* z=e+(long)i*12;
        for(int a=0;a<3;++a){double dir=v[a*D];if(dir!=0)cnt[g]++;
           add(h,z[s*3+a],dir,prior,t);add(h+B,z[9+a],-dir,prior,t);}
    }}
    float delta[G];
    for(int g=0;g<G;++g) {
        int k=(s*G+g)*D+d,old=std::lround(weights[k]*32);int avail=32;
        if(s>0)for(int j=0;j<D;++j)if(j!=d)avail-=std::lround(std::abs(weights[(s*G+g)*D+j])*32);
        int64_t h[2][B]={};int count=0;
        for(int th=0;th<threads;++th){count+=counts[th*G+g];auto* a=bins.data()+(th*G+g)*2*B;
          for(int u=0;u<2;++u)for(int j=0;j<B;++j)h[u][j]+=a[u*B+j];}
        for(int u=0;u<2;++u)for(int j=1;j<B;++j)h[u][j]+=h[u][j-1];
        int best=old;auto bestval=h[0][old+32]+h[1][old+32];
        if(count>=min_n)for(int v=-avail;v<=avail;++v){
            int j=v+32;if(guard && (h[0][j]<h[0][old+32] || h[1][j]<h[1][old+32]))continue;
            auto vval=h[0][j]+h[1][j];int dv=std::abs(v-old),db=std::abs(best-old);
            if(vval>bestval || (vval==bestval && (dv<db || (dv==db && std::abs(v)<std::abs(best))))){best=v;bestval=vval;}
        }
        delta[g]=(best-old)/32.f;weights[k]=best/32.f;
    }
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;++i) {
        int g=groups[(i*3+s)*2+mode];double v=delta[g];if(v==0)continue;
        double* z=e+(long)i*12;const float* x=dx+((long)i*3+s)*3*D+d;
        for(int a=0;a<3;++a){double inc=v*x[a*D];z[s*3+a]+=inc;z[9+a]-=inc;}
    }
}

