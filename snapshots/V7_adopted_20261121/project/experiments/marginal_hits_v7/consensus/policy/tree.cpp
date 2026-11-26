#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>
constexpr int NA=37, NB=32; const double gains[6]={-1.,-.5,-.25,.25,.5,1.};
inline int prefer(int a,int b) {
    if(a==0||b==0)return a==0;
    double aa=std::abs(gains[(a-1)%6]),bb=std::abs(gains[(b-1)%6]);
    return aa==bb?a<b:aa<bb;
}
inline int argmax(const int* x) {
    int v=0;for(int a=1;a<NA;++a)if(x[a]>x[v]||(x[a]==x[v]&&prefer(a,v)))v=a;
    return v;
}
extern "C" void rewards(int n,int s,double t,const double* e,const float* dx,uint8_t* out,int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int i=0;i<n;++i) {
        const double* z=e+(long)i*12;auto* o=out+(long)i*NA;
        for(int a=0;a<NA;++a){int hit=0;
            for(int j=0;j<3;++j){double step=a?dx[(((long)i*3+s)*3+j)*6+(a-1)/6]*gains[(a-1)%6]:0.;
                hit+=(std::abs(z[s*3+j]+step)<=t)+(std::abs(z[9+j]-step)<=t);}
            o[a]=hit;
        }
    }
}
extern "C" void level(int n,int nf,int nodes,int minleaf,const uint8_t* features,const uint8_t* r,
    const int16_t* leaf,int* best,int threads) {
    // Per-feature bin histograms. Independent features never compete on the same mutable memory.
    std::vector<int> cand((long)nf*nodes*4,0);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int f=0;f<nf;++f) {
        std::vector<int> hist((long)nodes*NB*NA,0),cnt((long)nodes*NB,0);
        for(int i=0;i<n;++i){int l=leaf[i];if(l<0)continue;
            int k=l*NB+features[(long)i*nf+f];cnt[k]++;auto* a=hist.data()+(long)k*NA;auto* b=r+(long)i*NA;
            #pragma omp simd
            for(int j=0;j<NA;++j)a[j]+=b[j];
        }
        for(int l=0;l<nodes;++l) {
            int left[NA]={},right[NA]={},ln=0,rn=0;
            for(int b=0;b<NB;++b){rn+=cnt[l*NB+b];auto* h=hist.data()+((l*NB+b)*NA);
                for(int a=0;a<NA;++a)right[a]+=h[a];}
            int action=argmax(right),bestRew=right[action];
            int* save=cand.data()+(f*nodes+l)*4;save[0]=bestRew;save[1]=-1;save[2]=action;
            for(int b=0;b<NB-1;++b){int ct=cnt[l*NB+b];if(!ct)continue;ln+=ct;rn-=ct;auto* h=hist.data()+((l*NB+b)*NA);
                for(int a=0;a<NA;++a){left[a]+=h[a];right[a]-=h[a];}
                if(ln<minleaf||rn<minleaf)continue;
                int a=argmax(left),b0=argmax(right),rew=left[a]+right[b0];
                if(rew>bestRew){bestRew=rew;save[0]=rew;save[1]=b;save[2]=a;save[3]=b0;}
            }
        }
    }
    for(int l=0;l<nodes;++l){
        int f0=0;for(int f=1;f<nf;++f)if(cand[(f*nodes+l)*4]>cand[(f0*nodes+l)*4])f0=f;
        int* s=best+5*l;s[0]=f0;for(int k=0;k<4;++k)s[k+1]=cand[(f0*nodes+l)*4+k];
    }
}

