#include <cmath>
#include <algorithm>
#include <cstdint>
// Inputs are [head, sign, query, key sign, plane, key] float SGEMM counts.
extern "C" int convert(float* p,double* lut,int n,int m,int P,float* dest) {
 int largest=0;
 #pragma omp parallel for reduction(max:largest)
 for(int row=0; row<n*4*m;row++){
  int s=row/m%4;
  float *a=p+(((row/(4*m)*2+s/2)*m+row%m)*6+3*(s%2))*P;
  for(int k=0;k<P;k++){
    int x=a[k],y=a[k+P],z=a[k+2*P];
    largest=std::max(largest,std::max(x,std::max(y,z)));
    dest[row*P+k]=lut[x]+2*lut[y]+4*lut[z];
  }
 }
 return largest;
}
extern "C" void adc(float *u,float *z,int n,int m,double *f){
 #pragma omp parallel for
 for(int r=0;r<n*m/1024;r++){
  int row=r*1024,h=row/m; double fs=f[h];
  float *a=u+h*3*m+row;
  auto code=[&](float v){return std::min(15,int(v*(15./fs)+0.5));};
  for(int i=0;i<1024;i++)z[row+i]=code(a[i])-code(a[i+m])-code(a[i+2*m])+code(a[i+3*m]);
 }
}
// two 1024-key blocks per query
extern "C" int backend(float *z, int *q,int *k,int *lut,int m,int n,float *out,float *peak, int16_t *lv,uint16_t *ex){
 int clip=0;
 #pragma omp parallel for reduction(+:clip)
 for(int r=0;r<n*m*2;r++){
  int b=r*1024, mx=-32768;
  for(int i=0;i<1024;i++){
   long long x=((int64_t(z[b+i])*q[r/2]*k[r/(2*m)*2048+r%2*1024+i]+16384)>>15);
   clip+=x<-32768||x>32767;
   int t=std::clamp<int64_t>(x,-32768,32767);
   lv[b+i]=t; mx=std::max(mx,t);
  }
  peak[r]=mx/512.f;
  for(int i=0;i<1024;i++){
   int d=std::min(8191,mx-lv[b+i]),a=d>>5;
   ex[b+i]=lut[a]-(((lut[a]-lut[a+1])*(d%32)+16)>>5);
  }
  for(int j=0;j<1024;j+=6){
   int top=0,end=std::min(1024,j+6),e=0;
   for(int i=j;i<end;i++)top=std::max(top,int(ex[b+i]));
   while(top>(496<<e))++e;
   for(int i=j;i<end;i++)out[b+i]=((ex[b+i]+(8<<e))>>(4+e))<<e;
  }
 }
 return clip;
}

extern "C" int scaled(int *f10,uint8_t *keep,int *sh,int *clips,float *z, int *q,int *k,int *lut,int m,int n,float *out,float *peak, int16_t *lv,uint16_t *ex){
 int clip=0;
 #pragma omp parallel for reduction(+:clip)
 for(int r=0;r<n*m*2;r++){
  int b=r*1024, start=r/(2*m)*2048+r%2*1024, mx=-32768, s=sh[r/2], cnt=0;
  for(int i=0;i<1024;i++){
   if (!keep[start+i]) {lv[b+i]=-32768;continue;}
   int64_t raw=int64_t(z[b+i])*q[r/2]*k[start+i];
   int64_t f=f10[r/(2*m)];
   int64_t x;
   if(!f) x=(raw+(16384LL<<s))>>(15+s);
   else {
    // Replace the four ADC codes with the signed dot in the same score units.
    int64_t den=f<<(15+s), a=150*raw+den/2;
    x=a>=0 ? a/den : -1-((-1-a)/den);
   }
   cnt+=x<=-32768||x>32767;
   int t=std::clamp<int64_t>(x,-32768,32767);
   lv[b+i]=t; mx=std::max(mx,t);
  }
  clips[r]=cnt;clip+=cnt;peak[r]=mx*(1<<s)/512.f;
  for(int i=0;i<1024;i++){
   if (!keep[start+i]) {ex[b+i]=0;continue;}
   int d=std::min(8191,(mx-lv[b+i])<<s),a=d>>5;
   ex[b+i]=lut[a]-(((lut[a]-lut[a+1])*(d%32)+16)>>5);
  }
  for(int j=0;j<1024;j+=6){
   int top=0,end=std::min(1024,j+6),e=0;
   for(int i=j;i<end;i++)top=std::max(top,int(ex[b+i]));
   while(top>(496<<e))++e;
   for(int i=j;i<end;i++)out[b+i]=((ex[b+i]+(8<<e))>>(4+e))<<e;
  }
 }
 return clip;
}
