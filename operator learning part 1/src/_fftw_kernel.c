/* Optional FFTW3 accelerator for the identical double-precision Python algorithm.
 * No FFTW headers are required; the public ABI declarations are reproduced here.
 * FFTW is an external system dependency, not bundled. The Python fallback is complete.
 */
#include <math.h>
#include <complex.h>
#include <stdlib.h>
#include <string.h>

typedef double fftw_complex[2];
typedef struct fftw_plan_s *fftw_plan;
extern void *fftw_malloc(size_t);
extern void fftw_free(void *);
extern fftw_plan fftw_plan_dft_r2c_1d(int,double*,fftw_complex*,unsigned);
extern fftw_plan fftw_plan_dft_c2r_1d(int,fftw_complex*,double*,unsigned);
extern void fftw_execute(const fftw_plan);
extern void fftw_destroy_plan(fftw_plan);

static int nl(int N,int K,int M,int power,double coeff,const double *k,const double complex *w,
              double complex *nh, double complex *buf,double *u,double *u4,
              fftw_plan inv,fftw_plan fwd) {
    memcpy(buf,w,(size_t)K*sizeof(double complex));
    fftw_execute(inv);
    for(int i=0;i<N;++i){double q=u[i]/N,q2=q*q;u4[i]=coeff*(power==4?q2*q2:q2);if(!isfinite(u4[i]))return -2;}
    fftw_execute(fwd);
    for(int m=0;m<K;++m)nh[m]=(m<=M)?(-I*k[m]*buf[m]):0.;
    return 0;
}
static void save(int N,int K,const double complex *w,double complex *buf,double *u,
                 fftw_plan inv,double *out){
    memcpy(buf,w,(size_t)K*sizeof(double complex));fftw_execute(inv);
    for(int j=0;j<N;++j)out[j]=u[j]/N;
}
int integrate_fftw(int N,int steps,int stride,double h,int method,int power,int cutoff,double coeff,const double *k,
                  const double complex *initial,const double complex *E,const double complex *E2,
                  const double complex *Q,const double complex *b1,const double complex *b2,
                  const double complex *b3,double *out,int *failed_step){
    int K=N/2+1,M=cutoff,rc=0,ns=1;
    double *u=fftw_malloc((size_t)N*sizeof(double)),*u4=fftw_malloc((size_t)N*sizeof(double));
    double complex *buf=fftw_malloc((size_t)K*sizeof(double complex));
    double complex *work=malloc((size_t)8*K*sizeof(double complex));
    if(!u||!u4||!buf||!work){rc=-1;goto end;}
    double complex *w=work,*a=w+K,*b=a+K,*c=b+K,*n1=c+K,*n2=n1+K,*n3=n2+K,*n4=n3+K;
    fftw_plan inv=fftw_plan_dft_c2r_1d(N,(fftw_complex*)buf,u,64u);
    fftw_plan fwd=fftw_plan_dft_r2c_1d(N,u4,(fftw_complex*)buf,64u);
    if(!inv||!fwd){rc=-3;goto end;}
    memcpy(w,initial,(size_t)K*sizeof(double complex));save(N,K,w,buf,u,inv,out);
    for(int s=1;s<=steps;++s){
        *failed_step=s;
        if(nl(N,K,M,power,coeff,k,w,n1,buf,u,u4,inv,fwd)){rc=-2;break;}
        for(int m=0;m<K;++m)a[m]=method==0?E2[m]*w[m]+Q[m]*n1[m]:E2[m]*(w[m]+h*n1[m]/2);
        if(nl(N,K,M,power,coeff,k,a,n2,buf,u,u4,inv,fwd)){rc=-2;break;}
        for(int m=0;m<K;++m)b[m]=method==0?E2[m]*w[m]+Q[m]*n2[m]:E2[m]*w[m]+h*n2[m]/2;
        if(nl(N,K,M,power,coeff,k,b,n3,buf,u,u4,inv,fwd)){rc=-2;break;}
        for(int m=0;m<K;++m)c[m]=method==0?E2[m]*a[m]+Q[m]*(2*n3[m]-n1[m]):E[m]*w[m]+h*E2[m]*n3[m];
        if(nl(N,K,M,power,coeff,k,c,n4,buf,u,u4,inv,fwd)){rc=-2;break;}
        for(int m=0;m<K;++m){
            if(m>M){w[m]=0.;continue;}
            if(method==0)w[m]=E[m]*w[m]+b1[m]*n1[m]+2*b2[m]*(n2[m]+n3[m])+b3[m]*n4[m];
            else w[m]=E[m]*w[m]+h/6*(E[m]*n1[m]+2*E2[m]*(n2[m]+n3[m])+n4[m]);
        }
        if(s%stride==0||s==steps){save(N,K,w,buf,u,inv,out+(size_t)ns*N);++ns;}
    }
    fftw_destroy_plan(inv);fftw_destroy_plan(fwd);
end:
    if(u)fftw_free(u);if(u4)fftw_free(u4);if(buf)fftw_free(buf);if(work)free(work);
    return rc;
}
