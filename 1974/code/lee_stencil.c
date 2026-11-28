/* Lee appendix interior stencil. Optimization only; no fast-math.
   RK4 startup and remote periodic boundary are disclosed reconstruction choices. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
static inline double point(double mm,double m,double z,double p,double pp,double dx,double k,double alpha){
    double nl=(p+z+m)*(p-m)/(4*dx);
    double disp=k*(pp-2*p+2*m-mm)/(12*dx*dx*dx);
    double damp=alpha*(p+z+m)/3;
    return -nl-disp-damp;
}
static void rhs(int n,const double * restrict u,double * restrict out,double dx,double k,double a){
    for(int j=2;j<n-2;j++)out[j]=point(u[j-2],u[j-1],u[j],u[j+1],u[j+2],dx,k,a);
    out[0]=point(u[n-2],u[n-1],u[0],u[1],u[2],dx,k,a);
    out[1]=point(u[n-1],u[0],u[1],u[2],u[3],dx,k,a);
    out[n-2]=point(u[n-4],u[n-3],u[n-2],u[n-1],u[0],dx,k,a);
    out[n-1]=point(u[n-3],u[n-2],u[n-1],u[0],u[1],dx,k,a);
}
int lee_evolve(int n,const double *init,double dx,double dt,double k,double alpha,const double *targets,int nt,double *out){
    double *mem=calloc((size_t)8*n,sizeof(double));if(!mem)return -1;
    double *prev=mem,*cur=mem+n,*next=mem+2*n,*r=mem+3*n,*s=mem+4*n,*t=mem+5*n,*v=mem+6*n,*tmp=mem+7*n;
    memcpy(prev,init,n*sizeof(double));rhs(n,prev,r,dx,k,alpha);
    for(int j=0;j<n;j++)tmp[j]=prev[j]+dt*r[j]/2;
    rhs(n,tmp,s,dx,k,alpha);
    for(int j=0;j<n;j++)tmp[j]=prev[j]+dt*s[j]/2;
    rhs(n,tmp,t,dx,k,alpha);
    for(int j=0;j<n;j++)tmp[j]=prev[j]+dt*t[j];
    rhs(n,tmp,v,dx,k,alpha);
    for(int j=0;j<n;j++)cur[j]=prev[j]+dt*(r[j]+2*s[j]+2*t[j]+v[j])/6;
    long nmax=(long)ceil(targets[nt-1]/dt);int target=0;
    for(long step=1;step<=nmax;step++){
        double time=step*dt;
        while(target<nt && time>=targets[target]-1e-14){
            double w=(targets[target]-(step-1)*dt)/dt;
            for(int j=0;j<n;j++)out[target*n+j]=prev[j]*(1-w)+cur[j]*w;
            target++;
        }
        if(target==nt)break;
        rhs(n,cur,r,dx,k,alpha);
        for(int j=0;j<n;j++)next[j]=prev[j]+2*dt*r[j];
        if((step&1023)==0){for(int j=0;j<n;j++){if(!isfinite(next[j])){free(mem);return -2;}}}
        double *swap=prev;prev=cur;cur=next;next=swap;
    }
    free(mem);return target==nt?0:-3;
}
