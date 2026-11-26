#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <vector>

constexpr int G=32, W=13, H=147;
const int src[W]={-1,0,1,0,1,0,1,2,2,0,1,0,1};
const int col[W]={-1,1,1,0,0,2,2,3,5,3,3,5,5};

inline double slope(int d,int s,int a,const float* v4,const float* bank) {
    if(d==0) return v4[6*s+a];
    if(s!=3 && s!=src[d]) return 0.;
    double z=bank[(src[d]*6+a)*6+col[d]];
    return s==3 ? -z:z;
}
// Endpoints are inclusive; all lambda values are exact binary fractions.
inline void interval(double e,double v,double old,double t,double& lo,double& hi) {
    if(v==0) {if(std::abs(e)>t) {lo=2.;hi=-2.;} return;}
    double x=old+(-t-e)/v, y=old+(t-e)/v;
    lo=std::max(lo,std::min(x,y)); hi=std::min(hi,std::max(x,y));
}
inline void add(std::int64_t* h,int lo,int hi,int weight) {
    if(lo<=hi) {h[lo+64]+=weight;h[hi+65]-=weight;}
}
extern "C" void fit_dimension(int d,int nr,const float* d4,const float* bank,const std::uint8_t* gr,
              double* errors,const double* tol,float* weight,std::int64_t* scores,int nthread) {
    int low=d==0?0:-64,high=d==0?80:64;
    std::vector<std::int64_t> bins(nthread*G*2*H,0);
    #pragma omp parallel num_threads(nthread)
    {
        int tid=omp_get_thread_num();auto* hist=bins.data()+tid*G*2*H;
        #pragma omp for schedule(static)
        for(int i=0;i<nr;++i) {
            const float* z=d4+(long)i*24;const float* b=bank+(long)i*108;
            const double* e=errors+(long)i*24;int g=gr[i];
            for(int domain=0;domain<2;++domain) {
                int jl=low,jh=high;double old=weight[(g*2+domain)*W+d];
                auto* h=hist+(g*2+domain)*H;
                for(int j=0;j<3;++j) {
                    int a=domain*3+j;
                    double l=low/64.,u=high/64.;
                    for(int s=0;s<4 && l<=u;++s) interval(e[6*s+a],slope(d,s,a,z,b),old,tol[domain],l,u);
                    int li=high+1,ui=low-1;
                    if(l<=u) {li=static_cast<int>(std::ceil(64.*l));ui=static_cast<int>(std::floor(64.*u));}
                    add(h,li,ui,1);jl=std::max(jl,li);jh=std::min(jh,ui);
                }
                add(h,jl,jh,3);
            }
        }
    }
    float changes[G*2];
    for(int k=0;k<G*2;++k) {
        int old=(int)std::lround(weight[k*W+d]*64),best=old;std::int64_t mx=-1,at=0;
        for(int j=low;j<=high;++j) {
            for(int t=0;t<nthread;++t)at+=bins[(t*G*2+k)*H+j+64];
            if(at>mx || (at==mx && (std::abs(j-old)<std::abs(best-old) ||
               (std::abs(j-old)==std::abs(best-old) && (std::abs(j)<std::abs(best) ||
                (std::abs(j)==std::abs(best) && j<best)))))) {best=j;mx=at;}
        }
        scores[k]=mx;changes[k]=(best-old)/64.f;weight[k*W+d]=best/64.f;
    }
    #pragma omp parallel for num_threads(nthread) schedule(static)
    for(int i=0;i<nr;++i){
        int g=gr[i];auto* e=errors+(long)i*24;auto* z=d4+(long)i*24;auto* b=bank+(long)i*108;
        for(int a=0;a<6;++a) {
            double step=changes[2*g+a/3];if(step==0)continue;
            if(d==0)for(int s=0;s<4;++s)e[s*6+a]+=step*z[s*6+a];
            else {int s=src[d];double ds=step*b[(s*6+a)*6+col[d]];e[s*6+a]+=ds;e[18+a]-=ds;}
        }
    }
}

