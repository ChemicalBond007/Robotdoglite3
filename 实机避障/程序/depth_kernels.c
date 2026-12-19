/* Pixel kernels only. No ROS, device operations, timestamps, or motion. */
#include <stdint.h>
#include <math.h>
#include <stddef.h>
#ifdef _WIN32
#define PUBLIC __declspec(dllexport)
#else
#define PUBLIC __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* out: valid, corridor, ground, obstacle, below, missing, tilt, low-edge, high. */
PUBLIC int scan_frame(int n, const uint16_t *mm, const float *rx,
                      const float *ry, const float *rz, const float *p,
                      uint8_t *out, float *forward, float *hit) {
    const float cx=p[0],cy=p[1],cz=p[2],a=p[3],b=p[4],c=p[5],norm=p[6];
    const float half=p[7],threshold=p[8],range=p[9],width=p[10],inlier=p[11];
    uint8_t *valid=out,*corridor=out+n,*ground=out+2*n,*obs=out+3*n;
    uint8_t *below=out+4*n,*missing=out+5*n,*tilt=out+6*n,*edge=out+7*n,*high=out+8*n;
    float nearest=INFINITY;
    int best=-1;
    for (int i=0; i<n; ++i) {
        const int ok=mm[i]!=0 && mm[i]!=65535;
        const float d=mm[i]*.001f, r=cx+d*rx[i], f=cy+d*ry[i], z=cz+d*rz[i];
        const float h=(z-(a*r+b*f+c))/norm;
        const int inside=ok && f>0.f && f<=range && fabsf(r)<=width;
        valid[i]=ok; corridor[i]=inside; forward[i]=f;
        ground[i]=ok && fabsf(h)<=inlier;
        high[i]=ok && h>=threshold;
        obs[i]=inside && high[i];
        if (obs[i] && f<nearest) {
            best=i; nearest=f; hit[0]=f; hit[1]=r; hit[2]=h;
        }
        below[i]=missing[i]=tilt[i]=edge[i]=0;
        if (!ok || h < -p[12]) {
            const float denom=a*rx[i]+b*ry[i]-rz[i];
            const float ff=cy*denom+p[13]*ry[i], rr=cx*denom+p[13]*rx[i];
            if (denom>1.e-6f && ff>0.f && ff<=denom && fabsf(rr)<=half*denom) {
                below[i]=ok; missing[i]=!ok;
            }
        }
        if (ok && f>-.20f && f<=1.30f && fabsf(r)<=p[14] && h>=p[15]) {
            const float t=(norm*(h-p[16])+z-cz)/p[17];
            const float lf=f+b*t, lr=r+a*t;
            const int side=lf>0.f && fabsf(lr)<=half;
            tilt[i]=side && lf<=1.0000001f && h>=.100f-1.e-7f;
            edge[i]=h<.1f && ((side && lf<=1.0010001f) ||
                               (f>0.f && f<=1.0010001f && fabsf(r)<=half));
        }
    }
    return best;
}

/* Project every pixel in a gate's exact bounding rectangle. Count all 8x3
   tiles separately, including invalid returns in each denominator. */
PUBLIC void count_gate(int width,int x0,int x1,int y0,int y1,
                      const float *rx,const float *ry,const float *rz,
                      const float *p,const uint8_t *valid,const uint8_t *corridor,
                      const float *forward,uint8_t *tested,int32_t *hist) {
    const float a=p[0],bg=p[1],c=p[2],norm=p[3],gap=p[4],cx=p[5],cz=p[6];
    const float half=p[7],low=p[8],high=p[9],delta=p[10],gate=p[11];
    for (int y=y0; y<y1; ++y) {
        for (int i=y*width+x0; i<y*width+x1; ++i) {
            if (ry[i]<=1.e-6f) continue;
            const float d=gap/ry[i], r=cx+d*rx[i];
            if (d<=0.f || fabsf(r)>half) continue;
            const float h=(cz+d*rz[i]-(a*r+bg+c))/norm;
            if (h<low || h>high) continue;
            int col=(int)((r/half+1.f)*4.f),row=(int)((h-low)/delta*3.f);
            if (col<0) col=0;
            if (col>7) col=7;
            if (row<0) row=0;
            if (row>2) row=2;
            const int bin=8*row+col;
            tested[i]=1;
            hist[bin]++;
            if (valid[i] && (corridor[i] || forward[i]>=gate)) hist[24+bin]++;
        }
    }
}
#ifdef __cplusplus
}
#endif
