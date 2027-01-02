// Feed the two separately clocked RTL interfaces. The SRAM and the ADC
// are numerical. This test makes no cycle claim for the analog path.
#include "Vboundary.h"
#include <cstdint>
#include <cmath>
#include <fstream>
#include <vector>
#include <iostream>
#include <stdexcept>
using namespace std;
void check(bool ok){if(!ok) throw runtime_error("boundary replay mismatch");}
ifstream input;
template<class T> T get(){
    T x;input.read(reinterpret_cast<char*>(&x),sizeof x); check(bool(input));return x;
}
Vboundary dut;
void tick(){dut.clk=0;dut.eval();dut.clk=1;dut.eval();}
struct Vector {uint64_t sign=0;unsigned char mag[64];};
Vector encode(uint64_t mask){
    Vector v;
    for(int j=0;j<64;j++){
        int x=get<int8_t>();check(abs(x)<=7);
        v.mag[j]=abs(x);v.sign|=uint64_t(x<0)<<j;
    }
    dut.signs=v.sign;dut.mask=mask;tick();
    check(dut.encoded==(v.sign^mask));v.sign=dut.encoded;
    return v;
}
struct Record{long windows=0,signs=0,scores=0,at15=0,over=0,verified=0;};
int main(int argc,char**argv){
    check(argc==3);
    input.open(argv[1],ios::binary);check(input.good());
    double lut[241];for(double& x:lut)x=get<double>();
    Record records[2];
    while(input.peek()!=EOF){
        unsigned arm=get<unsigned>(),m=get<unsigned>(),n=get<unsigned>();
        check(arm<2 && m<=14 && n<=2048 && m && n);
        uint64_t mask=get<uint64_t>();double ratio=get<double>();
        unsigned expected=get<unsigned>(),flags=get<unsigned>();
        dut.rst=1;dut.valid=0;tick();
        vector<Vector> a(m),b(n);
        for(auto& x:a)x=encode(mask);
        for(auto& x:b)x=encode(mask);
        vector<uint16_t> q(m),k(n),ref(m*n);
        vector<uint8_t> sh(m);
        for(auto& x:q)x=get<uint16_t>();
        for(auto& x:k)x=get<uint16_t>();
        for(auto& x:sh)x=get<uint8_t>();
        for(auto& x:ref)x=get<uint16_t>();
        dut.rst=0;
        unsigned seen=0,count=0,high=0;
        auto consume=[&](){
            tick();if(dut.ov){check(seen<ref.size() && dut.logit==ref[seen]);seen++;}
        };
        for(unsigned i=0;i<m;i++)for(unsigned j=0;j<n;j++){
            unsigned t[4][3]={};
            for(unsigned l=0;l<64;l++){
                int z=((a[i].sign>>l)&1)*2+((b[j].sign>>l)&1);
                unsigned v=b[j].mag[l],w=a[i].mag[l];
                for(int p=0;p<3;p++) t[z][p]+=w*((v>>p)&1);
            }
            int peak=0,codes=0;
            for(int z=0;z<4;z++){
                const auto& d=t[z];check(max(d[0],max(d[1],d[2]))<=240);
                float y=float(lut[d[0]]+2*lut[d[1]]+4*lut[d[2]]);
                int r=int(floor(y*ratio+.5));peak=max(peak,r);
                codes|=min(r,15)<<(4*z);
            }
            count+=(peak>15);high+=(peak>=15);
            dut.valid=1;dut.codes=codes;dut.q=q[i];dut.k=k[j];dut.shift=sh[i];consume();
        }
        dut.valid=0;for(int z=0;z<8;z++)consume();
        check(seen==ref.size() && expected==count && flags==high);
        auto& r=records[arm];r.windows++;r.signs+=m+n;r.scores+=m*n;
        r.at15+=high;r.over+=count;r.verified+=seen;
    }
    dut.final();
    for(int h=0;h<2;h++){
        auto r=records[h];check(r.windows>0);
        cout<<argv[2]<<","<<(h?"fixed":"base")<<","<<r.windows<<","<<r.signs<<","
            <<r.scores<<","<<r.at15<<","<<r.over<<","<<r.at15-r.over<<","<<r.verified<<"\n";
    }
}
