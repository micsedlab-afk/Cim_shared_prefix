#include "Vboth.h"
#include <iostream>
#include <array>
#include <cstdint>
#include <random>
#include <fstream>
#include <stdexcept>
using namespace std;
Vboth dut;
struct Out {int logit,clip;};
struct Item {bool valid;Out plain,endpoint;};
array<Item,7> pipe0{};
mt19937 rng(31);
uint64_t cases=0,stalls=0,held=0,checked=0,clips=0,ties=0,changed=0;
void check(bool good){if(!good)throw runtime_error("comparison failed at tick "+to_string(cases));}
Out ref(unsigned code,int q,int k,int boost,int shift){
 int z=0;
 for(int i=0;i<4;i++){int t=(code>>(4*i))&15;int v=t+(t==15?boost:0);z+=(i==0||i==3)?v:-v;}
 int64_t raw=int64_t(z)*q*k,divisor=int64_t(32768)<<shift;
 // Signed half-up division, independent of right shift behavior for negatives.
 int64_t y=raw+divisor/2;
 int64_t a=y>=0 ? y/divisor : -1-((-y-1)/divisor);
 if((abs(raw)%divisor)==divisor/2)ties++;
 return {int(a>32767?32767:a< -32768?-32768:a),a<=-32768||a>32767};
}
void clock_edge(){
 dut.clk=0;dut.eval();dut.clk=1;dut.eval();cases++;
}
void drive(bool step,bool valid,int c,int q,int k,int b,int s){
 dut.step=step;dut.valid=valid;dut.codes=c;dut.q=q;dut.k=k;dut.boost=b;dut.shift=s;
 if(step){
  for(int i=6;i>0;i--)pipe0[i]=pipe0[i-1];
  pipe0[0]={valid,ref(c,q,k,0,s),ref(c,q,k,b,s)};
 }else{stalls++;held+=pipe0[6].valid;}
 clock_edge();auto o=pipe0[6];
 check(dut.ov==o.valid && dut.ov0==o.valid);
 if(o.valid){
  check(int16_t(dut.logit)==o.endpoint.logit && dut.clip==o.endpoint.clip);
  check(int16_t(dut.logit0)==o.plain.logit && dut.clip0==o.plain.clip);
  if(step){checked++;changed+=o.plain.logit!=o.endpoint.logit;clips+=o.endpoint.clip;}
 }
}
void flush(){for(int i=0;i<7;i++)drive(true,false,0,0,0,0,0);}
void status(string tag){
 cout<<"PASS "<<tag<<" pairs="<<checked<<" different="<<changed<<" clipped="<<clips<<" stalls="<<stalls<<" held_valid="<<held<<" half_ties_both="<<ties<<endl;
 checked=changed=clips=stalls=held=ties=0;
}
int main(int argc,char**argv){
 dut.rst=1;dut.step=1;clock_edge();dut.rst=0;
 // q*k=32768, shift=0. The emitted logit is the reconstructed signed code.
 for(int b=0;b<=4;b++)for(int c=0;c<=65535;c++)drive(true,true,c,256,128,b,0);
 flush();check(checked==5*65536&&clips==0);status("exhaustive");
 for(int i=0;i<300000;i++){
  if((rng()&7)==0)drive(false,true,rng()&65535,0,0,0,0);
  if((rng()&15)==0)drive(true,false,0,0,0,0,0);
  int c=rng()&65535,b=rng()%5,s=rng()%8,q=rng()&65535,k=rng()&65535;
  if(i%4==0){c=(i&4)?0x0ff0:0xf00f;q=k=65535;}
  if(i%16==1){q=128;k=128<<s;c=(i&16)?1:16;}
  if(i%16==2){q=32768;k=32768;s=0;c=16;}
  drive(true,true,c,q,k,b,s);
 }
 flush();check(checked==300000&&held>0&&clips>0&&ties>0);status("random_extreme");
 for(int f=1;f<argc;f++){
  ifstream a(argv[f],ios::binary);check(bool(a));array<uint16_t,6> r;
  for(int i=0;i<81920;i++){
   check(bool(a.read((char*)r.data(),12)));
   auto [c,q,k,b,s,expected]=r;check(b<=4&&s<=7);
   auto y=ref(c,q,k,b,s);check(y.logit==int16_t(expected)&&!y.clip);
   if(rng()%5==0)drive(false,false,0,0,0,0,0);
   drive(true,true,c,q,k,b,s);
  }
  check(a.peek()==EOF);flush();check(checked==81920);status(argv[f]);
 }
}
