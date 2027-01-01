// Classify clipping for all channel-sign assignments of one quantized dot.
// Input counts index [batch, Q sign, query, K sign, plane, key].
#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>
#include <unordered_map>
using namespace std;
struct Table {
 double f,minsum[241],*p;
 int16_t cap[241][241];
 unordered_map<int,bool> relaxed;
 bool clips(int a,int b,int c) const{
  float u=p[a]+2*p[b]+4*p[c];
  return int(u*(15./f)+0.5)>15;
 }
 Table(double *curve,double fs):f(fs),p(curve){
  for(int x=0;x<=240;++x){
   int z=240;minsum[x]=1.e9;
   for(int a=0;a<=x;++a)minsum[x]=min(minsum[x],p[a]+p[x-a]);
   for(int y=0;y<=240;++y){
    while(z>=0&&clips(x,y,z))--z;
    cap[x][y]=z;
   }
  }
 }
 bool relax(int a,int b,int c){
  // If the continuous sum of two responses exceeds twice the threshold,
  // no partition can pass. Margin includes both FP32 roundings.
  if(minsum[a]+2*minsum[b]+4*minsum[c]>31*f/15+0.001)return false;
  int key=a*241*241+b*241+c;
  auto it=relaxed.find(key);
  if(it!=relaxed.end())return it->second;
  for(int x=0;x<=a/2;++x)for(int y=0;y<=b;++y){
   int lo=max(0,c-cap[a-x][b-y]),hi=min(c,int(cap[x][y]));
   if(lo<=hi)return relaxed[key]=true;
  }
  return relaxed[key]=false;
 }
 // Exact fallback. For each attainable pair of first and second counts
 // keep one bitset of attainable third counts. Descend to use each item once.
 int dynamic(int a,int b,int c,const int8_t*q,const int8_t*k,int parity){
  vector<bitset<241>> dp((a+1)*(b+1));
  dp[0][0]=1;
  int sx=0,sy=0;
  for(int i=0;i<64;i++){
   int u=q[i],v=k[i];
   if(u*v==0||int(u*v<0)!=parity)continue;
   int x=abs(v)&1?abs(u):0,y=abs(v)&2?abs(u):0,z=abs(v)&4?abs(u):0;
   for(int l=sx;l>=0;l--)for(int m=sy;m>=0;m--){
    int pos=l*(b+1)+m;
    dp[pos+x*(b+1)+y] |= dp[pos]<<z;
   }
   sx+=x;sy+=y;
  }
  assert(sx==a && sy==b && dp[a*(b+1)+b][c]);
  for(int x=0;x<=a/2;x++)for(int y=0;y<=b;y++){
   int lo=max(0,c-cap[a-x][b-y]),hi=min(c,int(cap[x][y]));
   for(int z=lo;z<=hi;z++)if(dp[x*(b+1)+y][z])return 0;
  }
  return 1;
 }
 // Select subsets by magnitude of K. Each pattern contributes its attainable
 // scalar counts to all set bit planes together. Independent singletons last.
 int search(int a,int b,int c,const int8_t*q,const int8_t*k,int parity,long long cutoff){
  if(!relax(a,b,c))return 1;
  bitset<241> sets[8];int tot[8]={};
  for(auto &s:sets)s[0]=1;
  for(int i=0;i<64;i++){
   int u=q[i],v=k[i];
   if(u*v==0||int(u*v<0)!=parity)continue;
   sets[abs(v)] |= sets[abs(v)]<<abs(u);
   tot[abs(v)]+=abs(u);
  }
  int next[242];next[241]=999;
  for(int i=240;i>=0;--i)next[i]=sets[4][i]?i:next[i+1];
  int vals[8][241],size[8]={};
  for(int i:{1,2,3,5,6,7}){
   int t=tot[i];
   for(int j=0;j<=t;++j){
    int v=(j%2)? (t-j)/2 : (t+j+1)/2;
    if(sets[i][v])vals[i][size[i]++]=v;
   }
  }
  // Complementing a partition leaves the event invariant. Only half the
  // sums for pattern 7 need to be tested.
  for(int i7=0;i7<size[7];++i7){
   int s=vals[7][i7];if(2*s>tot[7])continue;
   for(int i3=0;i3<size[3];++i3)for(int i5=0;i5<size[5];++i5)for(int i6=0;i6<size[6];++i6){
    int l=vals[3][i3],m=vals[5][i5],n=vals[6][i6];
    int x0=s+l+m,y0=s+l+n,z0=s+m+n;
    if(--cutoff<0)return dynamic(a,b,c,q,k,parity);
    if(z0>cap[x0][y0] || c-z0-tot[4]>cap[a-x0-tot[1]][b-y0-tot[2]])continue;
    for(int i1=0;i1<size[1];++i1)for(int i2=0;i2<size[2];++i2){
     int x=x0+vals[1][i1],y=y0+vals[2][i2];
     int lo=max(0,c-z0-cap[a-x][b-y]),hi=cap[x][y]-z0;
     if(--cutoff<0)return dynamic(a,b,c,q,k,parity);
     if(lo<=240 && next[lo]<=hi)return 0;
    }
   }
  }
  return 1;
 }
};
extern "C" int certify(float*cnt,int8_t*q,int8_t*k,uint8_t*active,double*curve,double fs,int n,int rows,int P,uint8_t*out,int limit){
 Table t(curve,fs);int worst=0;
 for(int h=0;h<n;++h)for(int i=0;i<rows;++i)for(int j=0;j<P;++j){
  if(!active[j])continue;
  auto at=[&](int u,int v,int z)->int{return cnt[((((h*2+u)*rows+i)*2+v)*3+z)*P+j];};
  int a[2],b[2],c[2];bool outside=false,any=false,orig=false;
  bool bad[2];
  for(int d=0;d<2;++d){
   a[d]=at(0,d,0)+at(1,d^1,0);b[d]=at(0,d,1)+at(1,d^1,1);c[d]=at(0,d,2)+at(1,d^1,2);
   worst=max({worst,a[d],b[d],c[d]});
   if(max({a[d],b[d],c[d]})>240){outside=true;break;}
   any|=t.clips(a[d],b[d],c[d]);
   bad[d]=false;
   for(int r=0;r<2;r++)bad[d]|=t.clips(at(r,r^d,0),at(r,r^d,1),at(r,r^d,2));
   orig|=bad[d];
  }
  int status=outside?4:(!any?0:1);
  if(!outside && orig){
   status=2;
   for(int d=0;d<2;d++)if(bad[d]){
    int res=t.search(a[d],b[d],c[d],q+(h*rows+i)*64,k+(h*P+j)*64,d,limit);
    if(res==1){status=3;break;}
    if(res==2)status=5;
   }
  }
  out[(h*rows+i)*P+j]=status;
 }
 return worst;
}
