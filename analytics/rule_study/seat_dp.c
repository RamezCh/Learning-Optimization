#include <string.h>
#define N1 81
#define K 8
void sd(int start,int G,const double*grid,const double*pu,const double*pr,const int*ng,const double*alone,float*V){
  static float W[N1][N1],T[N1];
  for(int t=100;t>=start;t--){ const float*N=V+(t+1)*N1*N1; float*O=V+t*N1*N1; memset(O,0,sizeof(float)*N1*N1);
    for(int g=0;g<ng[t];g++){ const double*a=pu+(t*G+g)*K,*b=pr+(t*G+g)*K; int kx=1,ky=1; for(int d=1;d<K;d++){ if(a[d]>1e-8)kx=d+1; if(b[d]>1e-8)ky=d+1; }
      for(int x=0;x<N1;x++){ const float*n=N+x*N1; float*w=W[x]; float b0=b[0]; for(int y=0;y<N1;y++) w[y]=b0*n[y];
        for(int d=1;d<ky;d++){ float c=b[d]; for(int y=d;y<N1;y++) w[y]+=c*n[y-d]; for(int y=0;y<d;y++) w[y]+=c*n[0]; } }
      for(int x=1;x<N1;x++){ float r=0; for(int i=1;i<kx;i++) r+=a[i]*(i<x?i:x); r*=grid[g]; float a0=a[0]; const float*w=W[x]; for(int y=0;y<N1;y++) T[y]=r+a0*w[y];
        for(int i=1;i<kx;i++){ float c=a[i]; w=W[x>i?x-i:0]; for(int y=0;y<N1;y++) T[y]+=c*w[y]; }
        float*o=O+x*N1; for(int y=0;y<N1;y++) o[y]=o[y]>T[y]?o[y]:T[y]; } }
    for(int x=0;x<N1;x++) O[x*N1]=alone[t*N1+x]; }
}
