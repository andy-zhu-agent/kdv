/* Exact original WENO5-JS/global LF or Godunov plus Fourier source, SSPRK3.
   No mask, viscosity, filtering, fast-math, clipping, or invariant correction. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef double fftw_complex[2];
typedef struct fftw_plan_s *fftw_plan;
extern void *fftw_malloc(size_t);
extern void fftw_free(void*);
extern fftw_plan fftw_plan_dft_r2c_1d(int,double*,fftw_complex*,unsigned);
extern fftw_plan fftw_plan_dft_c2r_1d(int,fftw_complex*,double*,unsigned);
extern void fftw_execute(const fftw_plan);
extern void fftw_destroy_plan(fftw_plan);
typedef struct {int n,scheme;double dx,frame,omega;double *freq,*buf,*p,*m,*face,*a,*b,*c,*r;fftw_complex *z;fftw_plan fw,bw;} Ctx;
void *shock_create(int n,double L,double frame,int scheme,const double *freq){
 Ctx *s=calloc(1,sizeof(Ctx));s->n=n;s->scheme=scheme;s->dx=L/n;s->frame=frame;
 s->freq=malloc((n/2+1)*sizeof(double));memcpy(s->freq,freq,(n/2+1)*sizeof(double));
 for(int j=0;j<=n/2;j++)if(fabs(freq[j])>s->omega)s->omega=fabs(freq[j]);
 s->buf=fftw_malloc(n*sizeof(double));s->z=fftw_malloc((n/2+1)*sizeof(fftw_complex));
 s->p=malloc((n+6)*sizeof(double));s->m=malloc((n+6)*sizeof(double));
 s->face=malloc(n*sizeof(double));s->a=malloc(n*sizeof(double));s->b=malloc(n*sizeof(double));s->c=malloc(n*sizeof(double));s->r=malloc(n*sizeof(double));
 s->fw=fftw_plan_dft_r2c_1d(n,s->buf,s->z,64);s->bw=fftw_plan_dft_c2r_1d(n,s->z,s->buf,64);
 return s;
}
void shock_destroy(void *v){Ctx*s=v;fftw_destroy_plan(s->fw);fftw_destroy_plan(s->bw);fftw_free(s->buf);fftw_free(s->z);free(s->freq);free(s->p);free(s->m);free(s->face);free(s->a);free(s->b);free(s->c);free(s->r);free(s);}
static double speed(Ctx*s,const double*u){double a=0;for(int i=0;i<s->n;i++){if(!isfinite(u[i]))return INFINITY;double v=fabs(6*u[i]-s->frame);if(v>a)a=v;}return a;}
static double rec(double a,double b,double c,double d,double e){
 double p0=(2*a-7*b+11*c)/6,p1=(-b+5*c+2*d)/6,p2=(2*c+5*d-e)/6;
 double b0=(13.0/12)*(a-2*b+c)*(a-2*b+c)+.25*(a-4*b+3*c)*(a-4*b+3*c);
 double b1=(13.0/12)*(b-2*c+d)*(b-2*c+d)+.25*(b-d)*(b-d);
 double b2=(13.0/12)*(c-2*d+e)*(c-2*d+e)+.25*(3*c-4*d+e)*(3*c-4*d+e);
 double w0=.1/((1e-6+b0)*(1e-6+b0)),w1=.6/((1e-6+b1)*(1e-6+b1)),w2=.3/((1e-6+b2)*(1e-6+b2));
 return (w0*p0+w1*p1+w2*p2)/(w0+w1+w2);
}
void shock_rhs_c(void*v,const double*u,double*out){
 Ctx*s=v;int n=s->n;double frame=s->frame;
 if(s->scheme==0){
  double alpha=speed(s,u);
  for(int i=0;i<n;i++){double f=3*u[i]*u[i]-frame*u[i];s->p[i+3]=.5*(f+alpha*u[i]);s->m[i+3]=.5*(f-alpha*u[i]);}
  for(int q=0;q<3;q++){s->p[q]=s->p[n+q];s->m[q]=s->m[n+q];s->p[n+3+q]=s->p[3+q];s->m[n+3+q]=s->m[3+q];}
  for(int i=0;i<n;i++){int j=i+3;double*p=s->p,*m=s->m;s->face[i]=rec(p[j-2],p[j-1],p[j],p[j+1],p[j+2])+rec(m[j+3],m[j+2],m[j+1],m[j],m[j-1]);}
 }else{
  for(int i=0;i<n;i++){double l=u[i],r=u[(i+1)%n],fl=3*l*l-frame*l,fr=3*r*r-frame*r;
   s->face[i]=l<=r?(6*l-frame>=0?fl:(6*r-frame<=0?fr:-frame*frame/12)):(3*(l+r)-frame>=0?fl:fr);}
 }
 memcpy(s->buf,u,n*sizeof(double));fftw_execute(s->fw);
 for(int j=0;j<=n/2;j++){double re=s->z[j][0],im=s->z[j][1];s->z[j][0]=-s->freq[j]*im;s->z[j][1]=s->freq[j]*re;}
 fftw_execute(s->bw);
 for(int i=0;i<n;i++)out[i]=-(s->face[i]-s->face[(i+n-1)%n])/s->dx-s->buf[i]/n;
}
/* stats: accepted,rejected,min_dt,max_dt,max(stage transport+source number),max_source_number */
int shock_advance(void*v,double*u,double t,double target,double cfl,double fixed,double*stats){
 Ctx*s=v;int n=s->n;for(int j=0;j<6;j++)stats[j]=0;stats[2]=INFINITY;
 while(target-t>4e-13*(1+fabs(target))){
  double alpha=speed(s,u);if(!isfinite(alpha))return 1;
  double h=fixed>0?fixed:cfl/(alpha/s->dx+s->omega);if(h>target-t)h=target-t;
  int accepted=0;
  while(!accepted){
   shock_rhs_c(s,u,s->r);for(int i=0;i<n;i++)s->a[i]=u[i]+h*s->r[i];
   double a1=speed(s,s->a);shock_rhs_c(s,s->a,s->r);for(int i=0;i<n;i++)s->b[i]=.75*u[i]+.25*(s->a[i]+h*s->r[i]);
   double a2=speed(s,s->b);shock_rhs_c(s,s->b,s->r);for(int i=0;i<n;i++)s->c[i]=(u[i]+2*(s->b[i]+h*s->r[i]))/3;
   double a3=speed(s,s->c),am=fmax(fmax(alpha,a1),fmax(a2,a3)),nu=h*(am/s->dx+s->omega);
   if(!isfinite(a1)||!isfinite(a2)||!isfinite(a3)||!isfinite(nu))return 2;
   if(fixed<=0 && nu>1.05*cfl){h*=.5;stats[1]++;if(h<1e-15)return 3;continue;}
   if(nu>.9)return 4;
   memcpy(u,s->c,n*sizeof(double));t+=h;stats[0]++;if(h<stats[2])stats[2]=h;if(h>stats[3])stats[3]=h;if(nu>stats[4])stats[4]=nu;if(h*s->omega>stats[5])stats[5]=h*s->omega;accepted=1;
  }
 }
 return 0;
}
