#include <math.h>
#include <string.h>
// triangles (n x 3 x 3, x right, y up, z towards viewer, pixels) with normals per corner -> depth, normal, height
void ras(const float*T,const float*N,const float*Q,int n,int W,int H,float*Z,float*O){
 for(int i=0;i<W*H;i++)Z[i]=-1e30f; memset(O,0,sizeof(float)*W*H*4);
 for(int k=0;k<n;k++){const float*t=T+9*k,*m=N+9*k,*q=Q+3*k; float x0=t[0],y0=t[1],x1=t[3],y1=t[4],x2=t[6],y2=t[7],A=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0); if(fabsf(A)<1e-9f)continue;
  int a=(int)floorf(fminf(x0,fminf(x1,x2))),b=(int)ceilf(fmaxf(x0,fmaxf(x1,x2))),c=(int)floorf(fminf(y0,fminf(y1,y2))),d=(int)ceilf(fmaxf(y0,fmaxf(y1,y2))); if(a<0)a=0;if(c<0)c=0;if(b>W-1)b=W-1;if(d>H-1)d=H-1;
  for(int y=c;y<=d;y++)for(int x=a;x<=b;x++){float px=x+.5f,py=y+.5f,u=((x1-px)*(y2-py)-(x2-px)*(y1-py))/A,v=((x2-px)*(y0-py)-(x0-px)*(y2-py))/A,w=1-u-v; if(u<0||v<0||w<0)continue; float z=u*t[2]+v*t[5]+w*t[8]; int i=y*W+x; if(z<=Z[i])continue; Z[i]=z; for(int j=0;j<3;j++)O[4*i+j]=u*m[j]+v*m[3+j]+w*m[6+j]; O[4*i+3]=u*q[0]+v*q[1]+w*q[2];}}}
