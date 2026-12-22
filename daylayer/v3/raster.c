// small software renderer: z-buffer, smooth normals, simple daylight shading. gcc -O3 -march=native -ffast-math -shared -fPIC
#include <math.h>
static float mn(float a,float b){return a<b?a:b;} static float mx(float a,float b){return a>b?a:b;}
// v: camera xyz, nrm: camera normals, col: rgb+gloss per vertex ; up: camera-space up vector ; out rgb,alpha,z
void draw(int nt,const int*t,const float*v,const float*nr,const float*col,const float*K,const float*up,int W,int H,float*rgb,float*z){
 float L[3]={up[0]*.85f+.35f,up[1]*.85f,up[2]*.85f-.35f};float l=sqrtf(L[0]*L[0]+L[1]*L[1]+L[2]*L[2]);for(int i=0;i<3;i++)L[i]/=l;
 for(int k=0;k<nt;k++){const int*q=t+3*k;float x[3],y[3],w[3];int bad=0;
  for(int i=0;i<3;i++){float Z=v[3*q[i]+2];if(Z<.3f)bad=1;w[i]=1/Z;x[i]=K[0]*v[3*q[i]]*w[i]+K[1];y[i]=K[0]*v[3*q[i]+1]*w[i]+K[2];}
  if(bad)continue;float A=(x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]);if(fabsf(A)<1e-6f)continue;
  int x0=(int)mx(0,floorf(mn(x[0],mn(x[1],x[2])))),x1=(int)mn(W-1,ceilf(mx(x[0],mx(x[1],x[2]))));
  int y0=(int)mx(0,floorf(mn(y[0],mn(y[1],y[2])))),y1=(int)mn(H-1,ceilf(mx(y[0],mx(y[1],y[2]))));
  for(int j=y0;j<=y1;j++)for(int i=x0;i<=x1;i++){
   float b1=((i-x[0])*(y[2]-y[0])-(x[2]-x[0])*(j-y[0]))/A,b2=((x[1]-x[0])*(j-y[0])-(i-x[0])*(y[1]-y[0]))/A,b0=1-b1-b2;
   if(b0<-1e-4f||b1<-1e-4f||b2<-1e-4f)continue;float iw=b0*w[0]+b1*w[1]+b2*w[2],Z=1/iw;int p=j*W+i;if(Z>=z[p])continue;z[p]=Z;
   float c0=b0*w[0]*Z,c1=b1*w[1]*Z,c2=b2*w[2]*Z,n[3],P[3],c[4];
   for(int d=0;d<3;d++){n[d]=c0*nr[3*q[0]+d]+c1*nr[3*q[1]+d]+c2*nr[3*q[2]+d];P[d]=c0*v[3*q[0]+d]+c1*v[3*q[1]+d]+c2*v[3*q[2]+d];}
   for(int d=0;d<4;d++)c[d]=c0*col[4*q[0]+d]+c1*col[4*q[1]+d]+c2*col[4*q[2]+d];
   float nn=1/sqrtf(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]+1e-9f),pp=1/sqrtf(P[0]*P[0]+P[1]*P[1]+P[2]*P[2]);float nv=0;
   for(int d=0;d<3;d++){n[d]*=nn;P[d]*=pp;nv+=n[d]*P[d];} if(nv>0){for(int d=0;d<3;d++)n[d]=-n[d];nv=-nv;}
   float nl=0,nu=0;for(int d=0;d<3;d++){nl+=n[d]*L[d];nu+=n[d]*up[d];}
   float r[3],ru=0,rl=0;for(int d=0;d<3;d++){r[d]=P[d]-2*nv*n[d];ru+=r[d]*up[d];rl+=r[d]*L[d];}
   float dif=.34f+.34f*(nu*.5f+.5f)+.42f*mx(nl,0),fr=c[3]*(.05f+.75f*powf(1+nv,4)),sky=ru>0?.62f+.38f*mn(1,ru*2.2f):.22f+.4f*mx(0,1+ru*9),sp=c[3]*.7f*powf(mx(rl,0),60);
   float g[3]={1.0f,.985f,.97f};for(int d=0;d<3;d++)rgb[3*p+d]=mn(255,c[d]*dif*(1-fr)+255*(fr*sky*g[d]+sp));}}}
