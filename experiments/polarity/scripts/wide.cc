#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <cstdint>
extern "C" int wide(int *f10,uint8_t *keep,int *sh,int *clips,float *z, int *q,int *k,int *lut,int m,int n,float *out,float *peak, int32_t *lv,uint16_t *ex){
 int clip=0;
 #pragma omp parallel for reduction(+:clip)
 for(int r=0;r<n*m*2;r++){
  int b=r*1024, start=r/(2*m)*2048+r%2*1024, mx=-2147483647, s=sh[r/2], cnt=0;
  for(int i=0;i<1024;i++){
   if (!keep[start+i]) {lv[b+i]=-2147483647;continue;}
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
   int t=int(x);
   lv[b+i]=t; mx=std::max(mx,t);
  }
  clips[r]=cnt;clip+=cnt;peak[r]=mx*(1<<s)/512.f;
  // Encode and decode 91 bits per six positions, compare with full-width gaps.
  if(mx==-2147483647) std::abort();
  for(int i=0;i<1024;i+=6){
   int top=-4194304,p=6,end=std::min(6,1024-i);
   for(int l=0;l<end;l++)if(keep[start+i+l]){
    int v=lv[b+i+l];if(v<=-4194304||v>=4194304)std::abort();
    if(v>top){top=v;p=l;}
   }
   unsigned __int128 word=(uint32_t(top)&8388607u)|(p<<23);
   for(int l=0,k0=26;l<6;l++)if(l!=p&&k0<91){
    int gap=l>=end||!keep[start+i+l]?8191:std::min(8191,(top-lv[b+i+l])<<s);
    word|=(static_cast<unsigned __int128>(gap)<<k0);k0+=13;
   }
   int t0=int(word&8388607u);if(t0>=4194304)t0-=8388608;
   int winner=int((word>>23)&7u);
   for(int l=0,pos=26;l<end;l++){
    int local=0;
    if(l!=winner){local=int((word>>pos)&8191u);pos+=13;}
    int d=winner==6?8191:std::min(8191,((mx-t0)<<s)+local);
    int check=keep[start+i+l]?std::min(8191,(mx-lv[b+i+l])<<s):8191;
    if(d!=check)std::abort();
    int a=d>>5;
    ex[b+i+l]=lut[a]-(((lut[a]-lut[a+1])*(d%32)+16)>>5);
    if (!keep[start+i+l]&&ex[b+i+l])std::abort();
   }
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
