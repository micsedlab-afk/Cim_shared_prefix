#include "Vtracepath.h"
#include <random>
#include <vector>
#include <fstream>
#include <iostream>
using namespace std;
struct Data {uint16_t e[1026]; uint8_t v[1026]; int64_t d,x;};
Vtracepath p;
void edge(){p.clk=1;p.eval();p.clk=0;p.eval();}
void ck(bool b){if(!b)throw runtime_error("invalid");}
int main(){
 const int n=2*41*2*64;
 vector<Data> a(n);ifstream s("build/trace.bin",ios::binary);
 for(auto &z:a){s.read((char*)z.e,sizeof z.e);s.read((char*)z.v,sizeof z.v);s.read((char*)&z.d,8);s.read((char*)&z.x,8);}
 ck(s.good()&&s.peek()==EOF);mt19937 rng(31);
 for(int mode=0;mode<2;mode++){
  p.clk=0;p.rst=1;edge();p.rst=0;p.valid=0;
  int i=0,k=0,r=0,t=0,h=0;
  while(t++<5000000&&r<n){
   if(!p.valid&&i<n*171&&(!mode||rng()%4)){
    p.valid=1;p.first=i%171==0;p.last=i%171==170;
    auto e=a[i/171].e+6*(i%171);
    for(int j=0;j<3;j++)p.exp6[j]=unsigned(e[2*j])+(unsigned(e[2*j+1])<<16);
   }
   p.accept=!mode||rng()%3;p.value=0;
   if(k<n*171)for(int j=0;j<6;j++)p.value|=uint64_t(a[k/171].v[6*(k%171)+j])<<(8*j);
   p.eval();ck(!p.mismatch);if(p.done){
    ck(p.den==a[r].d);ck(p.signed_sum==(a[r].x&0x3fffffff));
    if(p.accept)r++;else h++;
   }
   if(p.load)k++;
   bool take=p.valid&&p.ready;
   edge();if(take){p.valid=0;i++;}
  }
  ck(i==n*171&&k==i&&r==n);
  cout<<"PASS mode="<<mode<<" tile_columns="<<r<<" terms="<<r*1024<<" ticks="<<t-1<<" held="<<h<<endl;
 }
}
