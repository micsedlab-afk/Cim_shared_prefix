#include "Vcheck.h"
#include <random>
#include <deque>
#include <iostream>
#include <stdexcept>
using namespace std;
Vcheck d;
void edge(){d.clk=1;d.eval();d.clk=0;d.eval();}
void verify(bool ok){if(!ok)throw runtime_error("arithmetic or handshake mismatch");}
int main(){
 mt19937 gen(90731); d.clk=0;d.rst=1;edge();d.rst=0;
 int n=0,got=0,j=0,stalls=0,ticks=0;long long t=0,den=0;
 deque<pair<long long,long long>> ref;constexpr int N=8192;
 d.valid=0;
 while(got<N&&ticks++<4000000){
  if(!d.valid&&n<N&&(gen()%5)){
   d.valid=1;d.first=j==0;d.last=j==170;d.sc=n<4?7:gen()%8;
   d.value=0;d.weight=0;
   for(int l=0;l<6;l++){
    int v=n==0?-128:n==1?127:n==2?0:int(gen()%256)-128;
    int w=(j==170&&l>=4)||n==3?0:n<3?31:gen()%32;
    d.value|=uint64_t(v&255)<<(8*l);d.weight|=w<<(5*l);
   }
  }
  d.accept=gen()%2;d.denominator=ref.empty()?0:ref.front().second;
  d.eval();verify((!d.ready||d.ready==15)&&(!d.ov||d.ov==15));
  if(d.ov){
   verify(!ref.empty());
   auto u=ref.front().first&0x3fffffff;
   verify(d.a==u&&d.b==u&&d.c==u&&d.f==u);
   if(d.accept){got++;ref.pop_front();}else stalls++;
  }
  bool take=d.valid&&d.ready;
  if(take){
   for(int l=0;l<6;l++){
    long long w=((d.weight>>(5*l))&31)<<d.sc;
    t+=w*int8_t(d.value>>(l*8));den+=w;
   }
   if(++j==171){ref.emplace_back(t,den);t=den=j=0;n++;}
  }
  edge();if(take)d.valid=0;
 }
 verify(got==N&&ref.empty());
 cout<<"PASS tiles="<<got<<" terms="<<got*1024<<" held="<<stalls<<" ticks="<<ticks<<endl;
}
