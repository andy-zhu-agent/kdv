/* ETDRK4 for Fourier linear dispersion plus unchanged WENO5-JS/global LF
 * or first-order convex Godunov transport F(u)=3*u*u-frame*u.
 * All real-FFT modes are kept. No state mask, viscosity, filter, clipping,
 * or invariant correction. ETDRK4 is not an SSP method.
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

/* Ordinary finite double-complex multiplication, written in components to
 * avoid the compiler's slow NaN/Inf recovery helper inside every RK stage.
 * Inputs/outputs are explicitly checked elsewhere and nonfinite runs fail.
 * With FP contraction disabled these are the same four real products and
 * two sums used by C99 complex multiplication for finite operands.
 */
static inline double complex cmul(double complex a,double complex b){
 double ar=creal(a),ai=cimag(a),br=creal(b),bi=cimag(b);
 return (ar*br-ai*bi)+I*(ar*bi+ai*br);
}

static double rec(double a,double b,double c,double d,double e){
 double p0=(2*a-7*b+11*c)/6,p1=(-b+5*c+2*d)/6,p2=(2*c+5*d-e)/6;
 double b0=(13.0/12)*(a-2*b+c)*(a-2*b+c)+.25*(a-4*b+3*c)*(a-4*b+3*c);
 double b1=(13.0/12)*(b-2*c+d)*(b-2*c+d)+.25*(b-d)*(b-d);
 double b2=(13.0/12)*(c-2*d+e)*(c-2*d+e)+.25*(3*c-4*d+e)*(3*c-4*d+e);
 double w0=.1/((1e-6+b0)*(1e-6+b0)),w1=.6/((1e-6+b1)*(1e-6+b1)),w2=.3/((1e-6+b2)*(1e-6+b2));
 return (w0*p0+w1*p1+w2*p2)/(w0+w1+w2);
}

static int transport(int n,double dx,double frame,int scheme,const double*u,
 double*out,double*p,double*m,double*face,double*speed){
 double alpha=0.;
 for(int i=0;i<n;i++){
  if(!isfinite(u[i]))return -2;
  double q=fabs(6*u[i]-frame);if(q>alpha)alpha=q;
 }
 *speed=alpha;
 if(scheme==0){
  for(int i=0;i<n;i++){double f=3*u[i]*u[i]-frame*u[i];p[i+3]=.5*(f+alpha*u[i]);m[i+3]=.5*(f-alpha*u[i]);}
  for(int q=0;q<3;q++){p[q]=p[n+q];m[q]=m[n+q];p[n+3+q]=p[3+q];m[n+3+q]=m[3+q];}
  for(int i=0;i<n;i++){int j=i+3;face[i]=rec(p[j-2],p[j-1],p[j],p[j+1],p[j+2])+rec(m[j+3],m[j+2],m[j+1],m[j],m[j-1]);}
 }else{
  for(int i=0;i<n;i++){double l=u[i],r=u[(i+1)%n],fl=3*l*l-frame*l,fr=3*r*r-frame*r;
   face[i]=l<=r?(6*l-frame>=0?fl:(6*r-frame<=0?fr:-frame*frame/12)):(3*(l+r)-frame>=0?fl:fr);}
 }
 for(int i=0;i<n;i++){out[i]=-(face[i]-face[(i+n-1)%n])/dx;if(!isfinite(out[i]))return -2;}
 return 0;
}

int etd_transport_rhs(int n,double L,double frame,int scheme,const double*u,double*out){
 double*p=malloc((n+6)*sizeof(double)),*m=malloc((n+6)*sizeof(double)),*face=malloc(n*sizeof(double));
 int rc=-1;double speed=0.;
 if(p&&m&&face)rc=transport(n,L/n,frame,scheme,u,out,p,m,face,&speed);
 free(p);free(m);free(face);return rc;
}

static int nonlinear(int n,int K,double dx,double frame,int scheme,double h,double cfl_max,
 const double complex*w,double complex*nh,double complex*buf,double*u,double*rhs,
 double*p,double*m,double*face,fftw_plan inv,fftw_plan fwd,double*stats){
 memcpy(buf,w,(size_t)K*sizeof(double complex));fftw_execute(inv);
 for(int i=0;i<n;i++)u[i]/=n;
 double alpha=0.;int rc=transport(n,dx,frame,scheme,u,rhs,p,m,face,&alpha);
 if(rc)return rc;
 double nu=h*alpha/dx;
 if(alpha>stats[0])stats[0]=alpha;if(nu>stats[1])stats[1]=nu;
 if(nu>cfl_max)return -4;
 fftw_execute(fwd);memcpy(nh,buf,(size_t)K*sizeof(double complex));return 0;
}

static int save_state(int n,int K,const double complex*w,double complex*buf,double*u,
 fftw_plan inv,double*out){
 memcpy(buf,w,(size_t)K*sizeof(double complex));fftw_execute(inv);
 for(int j=0;j<n;j++){out[j]=u[j]/n;if(!isfinite(out[j]))return -2;}
 return 0;
}

/* stats[0]=maximum transport speed, stats[1]=maximum stage transport CFL,
 * stats[2]=completed steps. Failed output is never returned as a successful run.
 */
int integrate_etd_shock(int n,int steps,int stride,double h,double L,double frame,int scheme,
 double cfl_max,const double complex*initial,const double complex*E,const double complex*E2,
 const double complex*Q,const double complex*b1,const double complex*b2,const double complex*b3,
 double*out,double*stats,int*failed_step){
 int K=n/2+1,rc=0,ns=1;fftw_plan inv=NULL,fwd=NULL;
 double*u=fftw_malloc((size_t)n*sizeof(double)),*rhs=fftw_malloc((size_t)n*sizeof(double));
 double*p=malloc((n+6)*sizeof(double)),*m=malloc((n+6)*sizeof(double)),*face=malloc(n*sizeof(double));
 double complex*buf=fftw_malloc((size_t)K*sizeof(double complex));
 double complex*work=malloc((size_t)8*K*sizeof(double complex));
 for(int j=0;j<3;j++)stats[j]=0.;
 if(!u||!rhs||!p||!m||!face||!buf||!work){rc=-1;goto end;}
 double complex*w=work,*a=w+K,*b=a+K,*c=b+K,*n1=c+K,*n2=n1+K,*n3=n2+K,*n4=n3+K;
 inv=fftw_plan_dft_c2r_1d(n,(fftw_complex*)buf,u,64u);
 fwd=fftw_plan_dft_r2c_1d(n,rhs,(fftw_complex*)buf,64u);
 if(!inv||!fwd){rc=-3;goto end;}
 memcpy(w,initial,(size_t)K*sizeof(double complex));
 rc=save_state(n,K,w,buf,u,inv,out);if(rc)goto end;
 #define NL(v,z) nonlinear(n,K,L/n,frame,scheme,h,cfl_max,v,z,buf,u,rhs,p,m,face,inv,fwd,stats)
 for(int s=1;s<=steps;s++){
  *failed_step=s;
  rc=NL(w,n1);if(rc)break;
  for(int j=0;j<K;j++)a[j]=cmul(E2[j],w[j])+cmul(Q[j],n1[j]);
  rc=NL(a,n2);if(rc)break;
  for(int j=0;j<K;j++)b[j]=cmul(E2[j],w[j])+cmul(Q[j],n2[j]);
  rc=NL(b,n3);if(rc)break;
  for(int j=0;j<K;j++)c[j]=cmul(E2[j],a[j])+cmul(Q[j],2*n3[j]-n1[j]);
  rc=NL(c,n4);if(rc)break;
  for(int j=0;j<K;j++){
   w[j]=cmul(E[j],w[j])+cmul(b1[j],n1[j])+2*cmul(b2[j],n2[j]+n3[j])+cmul(b3[j],n4[j]);
   if(!isfinite(creal(w[j]))||!isfinite(cimag(w[j]))){rc=-2;break;}
  }
  if(rc)break;
  stats[2]=s;
  if(s%stride==0||s==steps){rc=save_state(n,K,w,buf,u,inv,out+(size_t)ns*n);if(rc)break;ns++;}
 }
 #undef NL
end:
 if(inv)fftw_destroy_plan(inv);if(fwd)fftw_destroy_plan(fwd);
 if(u)fftw_free(u);if(rhs)fftw_free(rhs);if(buf)fftw_free(buf);
 free(p);free(m);free(face);free(work);return rc;
}
