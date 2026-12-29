// Equal relative deadlines: prefix feasibility for a new arrival reduces to total work.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cassert>
#include <chrono>
using namespace std;
struct RNG {
 uint64_t x;
 uint64_t next(){uint64_t z=(x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
 double u(){return ((next()>>11)+0.5)*0x1p-53;}
};
struct Job {int deadline,i,left,used,original;};
struct Queue {
 Job jobs[8];int size=0,work=0,hit=0,fail=0,admit=0,unsafe=0,attempt=0,early=0,miss=0;
 void step(int t,int d,int *ids,int count,int *K,double *p,int *Y, uint64_t salt){
   // All outstanding packets have earlier deadlines. Order new equal-deadline jobs by device after admission.
   int old=size;
   for(int a=0;a<count;a++){
     int i=ids[a],k=K[i];if(k==0||k+work>d)continue;
     work+=k;admit++;unsafe+=pow(1-p[i],k)>.05+1e-13;
     int j=size++;while(j>old&&jobs[j-1].i>i){jobs[j]=jobs[j-1];j--;}
     jobs[j]={t+d-1,i,k,0,k};
   }
   if(size){
    Job &j=jobs[0];assert(j.deadline>=t);
    RNG coin{salt+uint64_t(j.i)*0xd1342543de82ef95ULL};
    bool ack=coin.u()<p[j.i];j.used++;j.left--;work--;attempt++;
    if(ack||!j.left){
     if(ack){hit++;Y[j.i]++;early+=j.used<j.original;}
     else {fail++;miss+=j.used!=j.original;}
     work-=j.left;size--;for(int k=0;k<size;k++)jobs[k]=jobs[k+1];
    }
    int w=0;for(int k=0;k<size;k++){w+=jobs[k].left;assert(w<=jobs[k].deadline-t);}
    assert(w==work);
   }
 }
};
extern "C" void run(int m,int d,int F,int H,double rate,int nplan,int reps,uint64_t seed,double *p,int *gates,int *res,int *G,int *Y){
 // event times via zero-truncated binomial batch law and geometric empty runs
 double r=rate/m,empty=pow(1-r,m),prob=empty,logempty=log(empty),cdf[257]={};
 for(int j=1;j<=m;j++){prob*=((m-j+1)*r)/(j*(1-r));cdf[j]=cdf[j-1]+prob/(1-empty);}
 cdf[m]=1;
 for(int s=0;s<reps;s++){
  RNG rng{seed+uint64_t(s)*0x6a09e667f3bcc909ULL};
  Queue q[3];int ids[256],seen[256]={},off=0;
  auto jump=[&](){return 1+int(log(rng.u())/logempty);};
  int next=jump()-1;
  for(int t=0;t<F+H+d-1;){
   int n=0;
   if(t==next&&t<F+H){
    double u=rng.u();int b=1;while(u>cdf[b])b++;
    for(int j=0;j<b;j++){
      int i;do{i=rng.next()%m;}while(seen[i]==t+1);seen[i]=t+1;G[i]++;off++;
      int a=j;while(a>0&&(ids[a-1]+m-(t-F)%m)%m>(i+m-(t-F)%m)%m){ids[a]=ids[a-1];a--;}ids[a]=i;
    }
    n=b;next=t+jump();
   }
   bool active=false;
   if(t>=F){
    RNG h{seed^((uint64_t(s+1)<<32)|uint64_t(t))};uint64_t salt=h.next();
    for(int a=0;a<nplan;a++){q[a].step(t-F,d,ids,n,gates+(s*nplan+a)*m,p,Y+a*m,salt);active|=q[a].size>0;}
   }
   if(active)t++;else t=next<F+H?next:F+H+d-1;
  }
  for(int a=0;a<nplan;a++){
   auto &z=q[a];assert(!z.size&&z.hit+z.fail==z.admit&&!z.miss);
   int *v=res+(s*nplan+a)*8;
   int vals[]={off,z.hit,z.admit,z.fail,z.attempt,z.unsafe,z.early,z.miss};copy(vals,vals+8,v);
  }
 }
}
