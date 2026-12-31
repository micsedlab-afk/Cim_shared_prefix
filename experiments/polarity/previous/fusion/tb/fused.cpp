#include "Vfused.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <cmath>
#include <array>
using namespace std;
Vfused d;
int tick;
#define CHECK(x) do {if(!(x)){cerr<<"FAIL line "<<__LINE__<<" tick "<<tick<<"\n";exit(1);}}while(0)
void edge(){d.clk=1;d.eval();d.clk=0;d.eval();}
template<class T> vector<T> get(string path,int n){
 vector<T> x(n);ifstream f(string("fusion/")+getenv("CASE")+"/"+path,ios::binary);
 CHECK(f.read((char*)x.data(),n*sizeof(T)));return x;
}
uint32_t ram[24][512][2];
int main(){
 auto ab=get<uint16_t>("inputs.bin",16*16384*2);
 auto qs=get<uint32_t>("q.bin",128);
 auto ks=get<uint32_t>("k.bin",16384);
 auto ex=get<uint16_t>("exp.bin",262144);
 auto ref=get<int16_t>("logit.bin",262144);
 auto v=get<int8_t>("v.bin",8*2048*128);
 auto sums=get<int64_t>("sums.bin",32768);
 auto den=get<uint32_t>("den.bin",256);
 d.clk=0;d.eval();mt19937 rng(792);
 auto word=[&](int n,int u,int phase)->uint32_t{
  int key=(n%11)*96+u;
  if(key>=1024)return 0;
  return ab[2*((n/11%256)*1024+key)+phase];};
 auto group=[](int wave,int query){return wave/2%8*32+2*query+wave%2;};
 for(int mode=0;mode<6;mode++){
  int i=0,j=0,u=0,b=0,o=0,first=-1,previous=0,worst=0,stalls=0;
  const int nw=mode?64:2048;
  int kloads=0,vloads=0,used=0,first_in=-1;d.kv=0;
  bool held=false;array<uint32_t,15> keep{};
  d.rst=1;d.av=d.bv=0;edge();d.rst=0;
  for(tick=0;tick<600000&&o<nw;tick++){
   if(!d.av&&i<nw*176&&(mode!=1||rng()%4))d.av=1;
   if(!d.bv&&j<nw*176&&(mode!=1||rng()%4))d.bv=1;
   d.atag=i;d.btag=j;
   d.accept=mode!=1||rng()%3;
   for(int k=0;k<48;k++){
    d.a[k]=word(i,2*k,0)|(word(i,2*k+1,0)<<16);
    d.b[k]=word(j,2*k,1)|(word(j,2*k+1,1)<<16);
   }
   int period=mode>=2? (64>>(mode-2)):0;
   if(!d.kv&&kloads<nw*171&&(!period||(tick+1)%period)&&(mode!=1||rng()%4))d.kv=1;
   for(int k=0;k<6;k++){int key=kloads%171*6+k;d.kcoef[k]=key<1024?ks[(kloads/171%16)*1024+key]:0;}
   d.eval();CHECK(!d.fault);
   d.qcoef=qs[d.iwave/2*16+d.iq];d.eval();
   CHECK(!d.clip&&!d.sync_error);
   bool load_k=d.kr&&d.kv,load_v=d.load_v;
   int vr=d.vaddr;
   if(d.sample){if(!used)first_in=tick;CHECK(d.iwave==used/176%16&&d.iq==used/11%16);used++;}
   if(load_k)CHECK(d.kstep==kloads%171);
   if(load_v)CHECK(vr==vloads%2736);
   if(d.consume){
    CHECK(d.row==u%171);
    for(int k=0;k<96;k++){
     int key=u%171*6+k%6;
     int idx=group(u/171,k/6)*1024+key;
     int16_t code=int16_t(d.logits[k/2]>>((k%2)*16));
     CHECK(code==(key<1024?ref[idx]:0));
    }
    u++;
   }
   if(d.exp_fire){
    for(int k=0;k<96;k++){
     int key=b%171*6+k%6;
     int idx=group(b/171,k/6)*1024+key;
     unsigned got=(d.exps[k/2]>>((k%2)*16))&65535;
     CHECK(got==(key<1024?ex[idx]:0));
    }
    b++;
   }
   if(held){CHECK(d.done);for(int k=0;k<15;k++)CHECK(d.totals[k]==keep[k]);}
   held=d.done&&!d.accept;
   if(held)for(int k=0;k<15;k++)keep[k]=d.totals[k];
   if(d.done){
    for(int q=0;q<16;q++){
     int n=group(o,q),col=o/16;
     int bit=30*q,db=22*q;
     uint64_t x=d.totals[bit/32],z=d.denominators[db/32];
     if(bit/32<14)x|=uint64_t(d.totals[bit/32+1])<<32;
     if(db/32<10)z|=uint64_t(d.denominators[db/32+1])<<32;
     x=(x>>(bit%32))&0x3fffffff;
     CHECK(((z>>(db%32))&0x3fffff)==den[n]);
     CHECK(int64_t(x)-((x>>29)?(1LL<<30):0)==sums[n*128+col]);
    }
    if(d.accept){
     if(!o)first=tick;else {worst=max(worst,tick-previous);if(!mode)CHECK(tick-previous==176);}
     previous=tick;o++;
    }else stalls++;
   }
   uint32_t next[48]={};
   for(int bank=0;bank<24;bank++){
    int bit=9*bank;
    uint64_t adr=d.ra[bit/32];
    if(bit/32<6)adr|=uint64_t(d.ra[bit/32+1])<<32;
    int address=(adr>>(bit%32))&511;
    if(d.ren&&d.wen)CHECK(address!=d.wa);
    for(int k=0;k<2;k++){
     if(d.ren)next[bank*2+k]=ram[bank][address][k];
     if(d.wen)ram[bank][d.wa][k]=d.wd[bank*2+k];
    }
   }
   bool read=d.ren;
   bool ai=d.av&&d.ar,bj=d.bv&&d.br;

   edge();
   for(int k=0;k<48;k++){
    if(read)d.rd[k]=next[k];
   }
   if(load_k){kloads++;d.kv=0;}
   if(load_v){
    int col=vloads/2736;vloads++;d.val=0;
    for(int k=0;k<6;k++){
     int key=(vr%171)*6+k;
     if(key<1024)d.val|=uint64_t(uint8_t(v[(vr/171*1024+key)*128+col]))<<(k*8);
    }
   }
   if(ai){i++;d.av=0;}if(bj){j++;d.bv=0;}
  }
  CHECK(used==i&&o==nw&&kloads==u&&vloads==u&&u==nw*171&&b==u&&i==nw*176&&i==j);
  cout<<"fused mode="<<mode<<" waves="<<nw<<" ticks="<<tick<<" first_in="<<first_in<<" first_sum="<<first<<" max_interval="<<worst<<" mean_gap="<<double(previous-first)/(nw-1)<<" output_stalls="<<stalls<<" PASS\n";
 }
}
