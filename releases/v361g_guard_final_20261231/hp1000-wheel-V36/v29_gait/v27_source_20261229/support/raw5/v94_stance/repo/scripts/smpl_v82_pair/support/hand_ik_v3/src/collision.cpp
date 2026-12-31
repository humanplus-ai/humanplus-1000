#include <cmath>
#include <numeric>
#include <algorithm>
#include <vector>
#include <array>
using namespace std;
struct V{
 double x,y,z;
 V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}
 V cross(V b)const{return{y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 double at(int i)const{return i==0?x:i==1?y:z;}
};
struct Face{int a,b,c;};
struct Box{V lo,hi;};
inline Box mergebox(const Box&a,const Box&b){
 return {{min(a.lo.x,b.lo.x),min(a.lo.y,b.lo.y),min(a.lo.z,b.lo.z)},{max(a.hi.x,b.hi.x),max(a.hi.y,b.hi.y),max(a.hi.z,b.hi.z)}};
}
inline bool overlaps(const Box&a,const Box&b){
 return a.lo.x<b.hi.x&&a.hi.x>b.lo.x&&a.lo.y<b.hi.y&&a.hi.y>b.lo.y&&a.lo.z<b.hi.z&&a.hi.z>b.lo.z;
}
inline bool edge(V a,V b,V c,V d,V e){
 V v=b-a,u=d-c,w=e-c,h=v.cross(w),s=a-c;
 double det=u.dot(h);
 if(abs(det)<1e-15)return false;
 double j=s.dot(h)/det;if(j<=1e-8||j>=1.-1e-8)return false;
 V q=s.cross(u);double k=v.dot(q)/det;
 if(k<=1e-8||k+j>=1.-1e-8)return false;
 double t=w.dot(q)/det;return t>1e-8&&t<1.-1e-8;
}
inline bool crossTri(const V* p,Face f, Face g){
 if(f.a==g.a||f.a==g.b||f.a==g.c||f.b==g.a||f.b==g.b||f.b==g.c||f.c==g.a||f.c==g.b||f.c==g.c)return false;
 V a=p[f.a],b=p[f.b],c=p[f.c],d=p[g.a],e=p[g.b],z=p[g.c];
 V n=(b-a).cross(c-a); double x1=(d-a).dot(n),x2=(e-a).dot(n),x3=(z-a).dot(n);
 if(min({x1,x2,x3})>=0||max({x1,x2,x3})<=0)return false;
 V m=(e-d).cross(z-d);x1=(a-d).dot(m);x2=(b-d).dot(m);x3=(c-d).dot(m);
 if(min({x1,x2,x3})>=0||max({x1,x2,x3})<=0)return false;
 return edge(a,b,d,e,z)||edge(b,c,d,e,z)||edge(c,a,d,e,z)||edge(d,e,a,b,c)||edge(e,z,a,b,c)||edge(z,d,a,b,c);
}
struct Node{int l,r,f;};
struct Tree{
 vector<Node> nodes;vector<int> idx;vector<V> center;const Face* faces;const int* labels;
 int build(int a,int b){
    int id=nodes.size();nodes.push_back({-1,-1,-1});
    if(a+1==b){nodes[id].f=idx[a];return id;}
    Box bb={center[idx[a]],center[idx[a]]};
    for(int i=a+1;i<b;i++){V p=center[idx[i]];bb=mergebox(bb,{p,p});}
    V d=bb.hi-bb.lo;int dim=d.x>d.y?0:1;if(d.z>d.at(dim))dim=2;
    int mid=(a+b)/2;
    nth_element(idx.begin()+a,idx.begin()+mid,idx.begin()+b,[&](int x,int y){return center[x].at(dim)<center[y].at(dim);});
    int l=build(a,mid),r=build(mid,b);nodes[id]={l,r,-1};return id;
 }
 void check(const V*p,const Box*box,int i,int j,int*out)const{
    Node a=nodes[i],b=nodes[j];
    if(i==j){
        if(a.f<0){check(p,box,a.l,a.l,out);check(p,box,a.r,a.r,out);check(p,box,a.l,a.r,out);}return;
    }
    if(!overlaps(box[i],box[j]))return;
    if(a.f>=0&&b.f>=0){
        if(crossTri(p,faces[a.f],faces[b.f])){int x=labels[a.f],y=labels[b.f];out[min(x,y)*9+max(x,y)]++;}
    }else if(a.f<0&&b.f<0){
        check(p,box,a.l,b.l,out);check(p,box,a.l,b.r,out);check(p,box,a.r,b.l,out);check(p,box,a.r,b.r,out);
    }else if(a.f<0){check(p,box,a.l,j,out);check(p,box,a.r,j,out);}
    else{check(p,box,i,b.l,out);check(p,box,i,b.r,out);}
 }
};
extern "C" void run(const V*rest,const Face*f,const int*lab,int nf,const V*x,int nv,int nt,int*out){
 Tree t;t.faces=f;t.labels=lab;t.idx.resize(nf);iota(t.idx.begin(),t.idx.end(),0);
 for(int i=0;i<nf;i++){V a=rest[f[i].a],b=rest[f[i].b],c=rest[f[i].c];t.center.push_back({a.x+b.x+c.x,a.y+b.y+c.y,a.z+b.z+c.z});}
 t.nodes.reserve(2*nf);t.build(0,nf);
 #pragma omp parallel num_threads(6)
 {
 vector<Box> b(t.nodes.size());
 #pragma omp for schedule(dynamic,2)
 for(int k=0;k<nt;k++){
    const V*p=x+nv*k;
    for(int i=t.nodes.size()-1;i>=0;i--){
        Node n=t.nodes[i];
        if(n.f>=0){Face r=f[n.f];V a=p[r.a],u=p[r.b],v=p[r.c];b[i]=mergebox(mergebox({a,a},{u,u}),{v,v});}
        else b[i]=mergebox(b[n.l],b[n.r]);
    }
    t.check(p,b.data(),0,0,out+81*k);
 }}
}
