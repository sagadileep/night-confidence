// draws a source picture (grid of 3D points) into a cylindrical view: nearest surface wins, returns where to read in the source
#include <math.h>
void warp(int w,int h,const float*P,const float*z,const unsigned char*use,float thr,int W,int H,float f,float cx,float cy,float*Z,float*U,float*V){
 static float X[1280*560],Y[1280*560],D[1280*560];
 for(int i=0;i<w*h;i++){float x=P[3*i],y=P[3*i+1],q=P[3*i+2],r=sqrtf(x*x+q*q);D[i]=r;X[i]=atan2f(x,q)*f+cx;Y[i]=y/r*f+cy;}
 for(int j=0;j<h-1;j++)for(int i=0;i<w-1;i++){int a=j*w+i,q[4]={a,a+1,a+w,a+w+1};if(use&&!(use[a]&use[a+1]&use[a+w]&use[a+w+1]))continue;
  float mn=1e9,mx=0;for(int k=0;k<4;k++){float t=z[q[k]];if(t<mn)mn=t;if(t>mx)mx=t;}if(mx>mn*thr&&mn<250)continue;
  float x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;for(int k=0;k<4;k++){float t=X[q[k]];if(t<x0)x0=t;if(t>x1)x1=t;t=Y[q[k]];if(t<y0)y0=t;if(t>y1)y1=t;}
  if(x1<0||x0>W-1||y1<0||y0>H-1||x1-x0>200||y1-y0>200)continue;
  static const int T[2][3]={{0,1,2},{3,2,1}};
  for(int t=0;t<2;t++){int A=q[T[t][0]],B=q[T[t][1]],C=q[T[t][2]];float ax=X[A],ay=Y[A],bx=X[B]-ax,by=Y[B]-ay,cx2=X[C]-ax,cy2=Y[C]-ay,d=bx*cy2-cx2*by;if(fabsf(d)<1e-7f)continue;d=1/d;
   int i0=(int)ceilf(x0),i1=(int)floorf(x1),j0=(int)ceilf(y0),j1=(int)floorf(y1);if(i0<0)i0=0;if(j0<0)j0=0;if(i1>W-1)i1=W-1;if(j1>H-1)j1=H-1;
   for(int v=j0;v<=j1;v++)for(int u=i0;u<=i1;u++){float px=u-ax,py=v-ay,b=(px*cy2-cx2*py)*d,c=(bx*py-px*by)*d;if(b<-1e-3f||c<-1e-3f||b+c>1.001f)continue;
    float zz=1/((1-b-c)/D[A]+b/D[B]+c/D[C]);int o=v*W+u;if(thr>1e8f&&mx>mn*1.12f){int F=D[A]>D[B]?(D[A]>D[C]?A:C):(D[B]>D[C]?B:C);zz=D[F];if(zz<Z[o]){Z[o]=zz;U[o]=F%w;V[o]=F/w;}}else if(zz<Z[o]){Z[o]=zz;U[o]=(1-b-c)*(A%w)+b*(B%w)+c*(C%w);V[o]=(1-b-c)*(A/w)+b*(B/w)+c*(C/w);}}}}}

// same, into a flat (pinhole) view
void flat(int w,int h,const float*P,const float*z,float thr,int W,int H,float fx,float fy,float cx,float cy,float*Z,float*U,float*V){
 static float X[1280*560],Y[1280*560],D[1280*560];
 for(int i=0;i<w*h;i++){float q=P[3*i+2];D[i]=q;if(q<.4f){D[i]=-1;continue;}X[i]=P[3*i]/q*fx+cx;Y[i]=P[3*i+1]/q*fy+cy;}
 for(int j=0;j<h-1;j++)for(int i=0;i<w-1;i++){int a=j*w+i,q[4]={a,a+1,a+w,a+w+1};float mn=1e9,mx=0,dn=1e9;for(int k=0;k<4;k++){float t=z[q[k]];if(t<mn)mn=t;if(t>mx)mx=t;if(D[q[k]]<dn)dn=D[q[k]];}if(dn<0||(mx>mn*thr&&mn<250))continue;
  float x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;for(int k=0;k<4;k++){float t=X[q[k]];if(t<x0)x0=t;if(t>x1)x1=t;t=Y[q[k]];if(t<y0)y0=t;if(t>y1)y1=t;}
  if(x1<0||x0>W-1||y1<0||y0>H-1||x1-x0>200||y1-y0>200)continue;
  static const int T[2][3]={{0,1,2},{3,2,1}};
  for(int t=0;t<2;t++){int A=q[T[t][0]],B=q[T[t][1]],C=q[T[t][2]];float ax=X[A],ay=Y[A],bx=X[B]-ax,by=Y[B]-ay,cx2=X[C]-ax,cy2=Y[C]-ay,d=bx*cy2-cx2*by;if(fabsf(d)<1e-7f)continue;d=1/d;
   int i0=(int)ceilf(x0),i1=(int)floorf(x1),j0=(int)ceilf(y0),j1=(int)floorf(y1);if(i0<0)i0=0;if(j0<0)j0=0;if(i1>W-1)i1=W-1;if(j1>H-1)j1=H-1;
   for(int v=j0;v<=j1;v++)for(int u=i0;u<=i1;u++){float px=u-ax,py=v-ay,b=(px*cy2-cx2*py)*d,c=(bx*py-px*by)*d;if(b<-1e-3f||c<-1e-3f||b+c>1.001f)continue;
    float zz=1/((1-b-c)/D[A]+b/D[B]+c/D[C]);int o=v*W+u;if(thr>1e8f&&mx>mn*1.12f){int F=D[A]>D[B]?(D[A]>D[C]?A:C):(D[B]>D[C]?B:C);zz=D[F];if(zz<Z[o]){Z[o]=zz;U[o]=F%w;V[o]=F/w;}}else if(zz<Z[o]){Z[o]=zz;U[o]=(1-b-c)*(A%w)+b*(B%w)+c*(C%w);V[o]=(1-b-c)*(A/w)+b*(B/w)+c*(C/w);}}}}}
