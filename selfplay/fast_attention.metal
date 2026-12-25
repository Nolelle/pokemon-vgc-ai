// Self-attention over 13 tokens, compiled by fast_attention.py. Layout as in fast_attention.c.
#include <metal_stdlib>
using namespace metal;
constant int T=13;
typedef float4 V;
kernel void fwd(device const V*x[[buffer(0)]],device V*out[[buffer(1)]],device float*att[[buffer(2)]],constant long&h[[buffer(3)]],constant long&d[[buffer(4)]],uint3 g[[thread_position_in_grid]]){
 int D=d/4,W=h*D;int b=g.z,e=g.y,i=g.x;float c=rsqrt(float(d));
 device const V*q=x+((b*T+i)*3)*W+e*D;device const V*k=x+((b*T)*3+1)*W+e*D;device const V*v=k+W;
 float s[13];float m=-INFINITY;
 for(int j=0;j<T;j++){V a=0;for(int u=0;u<D;u++)a=fma(q[u],k[j*3*W+u],a);s[j]=c*(a.x+a.y+a.z+a.w);m=max(m,s[j]);}
 float z=0;for(int j=0;j<T;j++){s[j]=exp(s[j]-m);z+=s[j];}
 z=1/z;device float*A=att+((b*h+e)*T+i)*T;for(int j=0;j<T;j++){s[j]*=z;A[j]=s[j];}
 device V*o=out+(b*T+i)*W+e*D;
 for(int u=0;u<D;u++){V y=0;for(int j=0;j<T;j++)y=fma(V(s[j]),v[j*3*W+u],y);o[u]=y;}
}
kernel void bq(device const V*x[[buffer(0)]],device const float*att[[buffer(1)]],device const V*go[[buffer(2)]],device V*gx[[buffer(3)]],device float*ga[[buffer(4)]],constant long&h[[buffer(5)]],constant long&d[[buffer(6)]],uint3 g[[thread_position_in_grid]]){
 int D=d/4,W=h*D;int b=g.z,e=g.y,i=g.x;float c=rsqrt(float(d));
 device const V*G=go+(b*T+i)*W+e*D;device const V*k=x+((b*T)*3+1)*W+e*D;device const V*v=k+W;int o=((b*h+e)*T+i)*T;
 float r[13],m=0;
 for(int j=0;j<T;j++){V a=0;for(int u=0;u<D;u++)a=fma(G[u],v[j*3*W+u],a);r[j]=a.x+a.y+a.z+a.w;m+=att[o+j]*r[j];}
 for(int j=0;j<T;j++){r[j]=c*att[o+j]*(r[j]-m);ga[o+j]=r[j];}
 device V*q=gx+((b*T+i)*3)*W+e*D;
 for(int u=0;u<D;u++){V y=0;for(int j=0;j<T;j++)y=fma(V(r[j]),k[j*3*W+u],y);q[u]=y;}
}
kernel void bkv(device const V*x[[buffer(0)]],device const float*att[[buffer(1)]],device const V*go[[buffer(2)]],device V*gx[[buffer(3)]],device const float*ga[[buffer(4)]],constant long&h[[buffer(5)]],constant long&d[[buffer(6)]],uint3 g[[thread_position_in_grid]]){
 int D=d/4,W=h*D;int b=g.z,e=g.y,j=g.x;int o=(b*h+e)*T*T+j;
 device const V*G=go+(b*T)*W+e*D;device const V*q=x+(b*T*3)*W+e*D;
 device V*gk=gx+((b*T+j)*3+1)*W+e*D;device V*gv=gk+W;
 float A[13],R[13];for(int i=0;i<T;i++){A[i]=att[o+i*T];R[i]=ga[o+i*T];}
 for(int u=0;u<D;u++){V y=0,z=0;for(int i=0;i<T;i++){y=fma(V(R[i]),q[i*3*W+u],y);z=fma(V(A[i]),G[i*W+u],z);}gk[u]=y;gv[u]=z;}
}
