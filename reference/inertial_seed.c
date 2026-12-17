/* Starting point only: local-inertial flood solver (guide C7.2) on made-up terrain.
   150 m grid, 6 h of rain (150 mm), 24 h simulated. Ran in ~14 s on one slow cloud core,
   and kept 150.1 mm of 150 mm. NOT yet done: real terrain, per-cell n, lakes, inflow, open
   boundaries, outflow limiter (it clips negative depth), u/v output.
   Build: cc -O3 inertial_seed.c -o inertial_seed -lm */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define NX 368
#define NY 336
static float z[NY][NX],h[NY][NX],qx[NY][NX+1],qy[NY+1][NX];
int main(){float dx=150,g=9.81f,n2=.0036f;double t=0;long s=0;
for(int j=0;j<NY;j++)for(int i=0;i<NX;i++)z[j][i]=500+.1f*(NX-i)+10*sinf(i*.1f)*cosf(j*.13f);
while(t<86400){float hm=.01f;for(int j=0;j<NY;j++)for(int i=0;i<NX;i++)if(h[j][i]>hm)hm=h[j][i];
float dt=.7f*dx/sqrtf(g*hm);if(dt>30)dt=30;
for(int j=0;j<NY;j++)for(int i=1;i<NX;i++){float a=z[j][i-1]+h[j][i-1],b=z[j][i]+h[j][i];float hf=fmaxf(a,b)-fmaxf(z[j][i-1],z[j][i]);if(hf>1e-3f){float q=qx[j][i];qx[j][i]=(q-g*hf*dt*(b-a)/dx)/(1+g*dt*n2*fabsf(q)/(hf*hf*cbrtf(hf)));}else qx[j][i]=0;}
for(int j=1;j<NY;j++)for(int i=0;i<NX;i++){float a=z[j-1][i]+h[j-1][i],b=z[j][i]+h[j][i];float hf=fmaxf(a,b)-fmaxf(z[j-1][i],z[j][i]);if(hf>1e-3f){float q=qy[j][i];qy[j][i]=(q-g*hf*dt*(b-a)/dx)/(1+g*dt*n2*fabsf(q)/(hf*hf*cbrtf(hf)));}else qy[j][i]=0;}
float r=t<21600?.15f/21600:0;
for(int j=0;j<NY;j++)for(int i=0;i<NX;i++){h[j][i]+=dt*(r+(qx[j][i]-qx[j][i+1]+qy[j][i]-qy[j+1][i])/dx);if(h[j][i]<0)h[j][i]=0;}
t+=dt;s++;}
double v=0;float m=0;for(int j=0;j<NY;j++)for(int i=0;i<NX;i++){v+=h[j][i];if(h[j][i]>m)m=h[j][i];}
printf("steps %ld mean depth %.4f m (rain .15) max %.2f\n",s,v/NX/NY,m);}
