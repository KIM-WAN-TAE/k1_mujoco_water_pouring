// CPU-only, single-worker ray tracer for the tracked pour. Units are millimetres.
#include <embree4/rtcore.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
using std::min; using std::max;
struct V {
 float x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(float b)const{return {x*b,y*b,z*b};}
 V operator*(V b)const{return {x*b.x,y*b.y,z*b.z};}
 float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 V unit()const{return *this*(1.f/sqrtf(max(1.e-18f,dot(*this))));}
};
struct Tri {int a,b,c;};
struct Mesh {int type; std::vector<V> ns; Tri *idx;};
static RTCDevice dev=nullptr;
static RTCScene scene;
static Mesh meshes[20];
static V mouth, axis;
static const V white={1,1,1};
static inline float sat(float x){return min(1.f,max(x,0.f));}
static inline float sq(float x){return x*x;}
static inline float bell(float x){return expf(-x*x);}
static inline float smooth(float x){x=sat(x);return x*x*(3-2*x);}
static inline float hash(int x,int y){
 uint32_t v=uint32_t(x)*0x85ebca6bu+uint32_t(y)*0x9e3779b9u;
 v=(v^(v>>16))*0x7feb352du;v=(v^(v>>15))*0x846ca68bu;
 return (v^(v>>16))*(1.f/4294967296.f);
}
static float noise(float x,float y){
 int a=floorf(x),b=floorf(y);float u=smooth(x-a),v=smooth(y-b);
 return ((1-u)*hash(a,b)+u*hash(a+1,b))*(1-v)+((1-u)*hash(a,b+1)+u*hash(a+1,b+1))*v;
}
static float panel(float u,float v,float w,float h){
 return smooth((w-fabsf(u))/(w*.17f))*smooth((h-fabsf(v))/(h*.19f));
}
static V sky(V d){
 float x=d.x,y=d.y,z=d.z;
 float ambient=.09f+.18f*sat(z+.2f)+.10f*noise(x*6+z*2,y*5);
 float bright=0;
 if(z>0.23f){
  float u=x/z,v=y/z;
  bright+=3.9f*panel(u+.36f,v-.19f,.19f,.41f)+4.4f*panel(u-.13f,v-.51f,.34f,.085f);
  bright+=2.1f*panel(u-.64f,v+.34f,.076f,.60f)+2.9f*panel(u+.05f,v+.48f,.33f,.048f);
  bright+=4.7f*panel(u+.12f,v-.85f,.45f,.14f);
 }
 if(fabsf(x)>.4f)bright+=2.8f*panel(y/x+.26f,z/fabsf(x)-.28f,.098f,.94f);
 if(fabsf(y)>.4f)bright+=1.57f*panel(x/y-.34f,z/fabsf(y)-.19f,.47f,.075f);
 return V{.76f,.86f,1.f}*ambient+V{.90f,.955f,1.f}*bright;
}
static V ceiling(V d){
 // Extended ceiling lights, integrated over their angular falloff.
 float x=d.x,y=d.y,z=d.z;
 float a=.25f+.12f*noise(3*x,5*y);
 a+=3.6f*expf(-sq((x+.17f)/.21f)-sq((y-.42f)/.15f));
 a+=2.8f*expf(-sq((x-.33f)/.15f)-sq((y-.26f)/.31f));
 a+=1.1f*expf(-sq((x+.49f)/.094f)-sq((y-.12f)/.29f));
 return V{.85f,.94f,1.0f}*a;
}
static V desk(V p){
 float x=.79f*p.x+.61f*p.y,y=.61f*p.x-.79f*p.y;
 float g=noise(x*.12f,y*4.1f+.24f*sinf(.24f*x))-.5f;
 float m=noise(.038f*x,.35f*y+.23f*sinf(.12f*x));
 float grain=.025f*g+.018f*(m-.5f)+.010f*(noise(x*3,y*3)-.5f);
 float r=sqrtf(sq(p.x)+sq(p.y));
 float ao=.28f*bell((r-24.f)/5.4f)+.18f*bell((r-24)/15.f);
 float shade=.24f*expf(-sq((p.x-8)/32.f)-sq((p.y+10)/35.f));
 float s=sat(((p-mouth).x*axis.x+(p-mouth).y*axis.y)/100.f)*100;
 V k=p-(mouth+axis*s);
 float bottle=.15f*expf(-sq((k.x-7)/24.f)-sq((k.y+12)/22.f))*sat((145.f-mouth.z)/85.f);
 float sheen=.055f*expf(-sq((p.x-21)/45.f)-sq((p.y+29)/48.f));
 return V{.475f+grain,.319f+grain,.201f+grain}*(1-ao-shade-bottle)+V{.81f,.91f,1}*sheen;
}
static V paper(V p,V n){
 float r=sqrtf(p.x*p.x+p.y*p.y);
 float f=sat((p.z-4.4f)/61.6f);
 float shade=(p.x*.62f+p.y*.7f)/36.f;
 float tone=.55f+.085f*f-.038f*shade;
 if(p.z<4.53f && r<24.6f){
  tone=.622f-.062f*shade-.108f*expf(-max(0.f,24.5f-r)*.64f);
 }else if(n.x*p.x+n.y*p.y>0 && p.z<64.9f){
  tone=.32f+.17f*f+.09f*n.x-.035f*n.y;
 }else{
  tone-=.052f*bell((p.z-5)/5.f);
  tone+=.025f*bell((p.z-44)/19.f);
 }
 if(p.z>64.8f)tone+=.15f*smooth((p.z-64.8f)/1.15f)*(.76f+.24f*n.z);
 tone+=.004f*(noise(p.x*3,p.y*3)-.5f);
 float t=sat(((p-mouth).x*axis.x+(p-mouth).y*axis.y)/90.f)*90;
 V a=p-(mouth+axis*t);
 float shadow=.08f*expf(-sq((a.x-3)/20)-sq((a.y+6)/17));
 return V{.828f,.934f,.991f}*(tone-shadow);
}
static V ray(V p,V d){
 V accum{},through=white;
 for(int step=0;step<17;++step){
  RTCRayHit rh{};
  rh.ray.org_x=p.x;rh.ray.org_y=p.y;rh.ray.org_z=p.z;
  rh.ray.dir_x=d.x;rh.ray.dir_y=d.y;rh.ray.dir_z=d.z;
  rh.ray.tnear=.005f;rh.ray.tfar=1500;rh.ray.mask=~0u;rh.hit.geomID=RTC_INVALID_GEOMETRY_ID;
  rtcIntersect1(scene,&rh);
  if(rh.hit.geomID==RTC_INVALID_GEOMETRY_ID){
   V c=d.z<-.05f?desk(p-d*(p.z/d.z)):sky(d);
   return accum+through*c;
  }
  p=p+d*rh.ray.tfar;
  auto& m=meshes[rh.hit.geomID];
  auto tri=m.idx[rh.hit.primID];
  V ng=V{rh.hit.Ng_x,rh.hit.Ng_y,rh.hit.Ng_z}.unit();
  V n=(m.ns[tri.a]*(1-rh.hit.u-rh.hit.v)+m.ns[tri.b]*rh.hit.u+m.ns[tri.c]*rh.hit.v).unit();
  if(n.dot(ng)<.48f)n=ng;
  int kind=m.type;
  if(kind==0)return accum+through*paper(p,n);
  bool outside=d.dot(ng)<0;
  if(!outside)n=n*(-1.f);
  if(n.dot(d)>0)n=ng*(outside?1.f:-1.f);
  float cosI=sat(-d.dot(n));
  if(kind==3 && p.z<4.43f)return accum+through*paper(p,V{0,0,1});
  if(kind==3 && p.z<5.1f){
   float f=smooth((p.z-4.4f)/.65f);
   n=(n*f+V{0,0,1.f-f}).unit();cosI=sat(-d.dot(n));
  }
  V reflected=d+n*(2*cosI);
  V environment=kind==3?ceiling(reflected):sky(reflected);
  if(kind==4)environment=environment*.80f+V{.19f,.21f,.23f};
  if(kind==2){
   float lit=.59f+.28f*n.z+.12f*n.y;
   return accum+through*(V{.30f,.044f,.34f}*lit+environment*.054f);
  }
  float ior=kind==1?1.55f:kind==5?1/1.333f:1.333f;
  float eta=outside?1.f/ior:ior;
  float k=1-eta*eta*(1-cosI*cosI);
  float r0=sq((1-ior)/(1+ior));
  float r=r0+(1-r0)*sq(sq(1-cosI))*(1-cosI);
  if(k<0){
    d=reflected;
    accum=accum+through*environment*.035f;through=through*.955f;
  }else{
    if(kind==1)r=min(.70f,r*1.34f);
    if(kind==4)r=min(.57f,r*.86f);
    if(kind==3)r=min(.76f,r*1.40f);
    accum=accum+through*environment*r;
    through=through*(1-r);
    if(kind==1)through=through*V{.926f,.944f,.981f};
    d=(d*eta+n*(eta*cosI-sqrtf(k))).unit();
  }
  if(through.y<.019f)break;
 }
 return accum+through*V{.20f,.215f,.265f};
}
extern "C" void begin_frame(){
 if(!dev)dev=rtcNewDevice("threads=1");
 scene=rtcNewScene(dev);rtcSetSceneBuildQuality(scene,RTC_BUILD_QUALITY_LOW);
}
extern "C" void add(int kind,int nv,V* v,int nt,Tri* f){
 RTCGeometry g=rtcNewGeometry(dev,RTC_GEOMETRY_TYPE_TRIANGLE);
 auto* verts=(V*)rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,sizeof(V),nv);
 auto* faces=(Tri*)rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,sizeof(Tri),nt);
 memcpy(verts,v,nv*sizeof(V));memcpy(faces,f,nt*sizeof(Tri));
 rtcCommitGeometry(g);auto id=rtcAttachGeometry(scene,g);rtcReleaseGeometry(g);
 auto& m=meshes[id];m.type=kind;m.idx=faces;m.ns.assign(nv,V{});
 for(int i=0;i<nt;++i){
  auto t=f[i];V n=(v[t.b]-v[t.a]).cross(v[t.c]-v[t.a]);
  for(int j:{t.a,t.b,t.c})m.ns[j]=m.ns[j]+n;
 }
 for(auto& n:m.ns)n=n.unit();
}
extern "C" void paint(int resolution,float* a,unsigned char* out){
 rtcCommitScene(scene);
 float S=a[0],C=sqrtf(1-S*S),distance=a[1];
 V front{0,-S,C},up{0,C,S},right{1,0,0};
 V eye=V{0,0,66}+front*distance;
 mouth={a[5],a[6],a[7]};axis={a[8],a[9],a[10]};
 for(int j=0;j<resolution;++j)for(int i=0;i<resolution;++i){
  float x=((i+.5f)/resolution-a[2])*a[4],y=((j+.5f)/resolution-a[3])*a[4];
  V d=(right*x-up*y-front*distance).unit();
  V color=ray(eye,d);
  for(float c:{color.x,color.y,color.z}){
   if(c>.78f)c=.78f+.22f*(1-expf(-4.55f*(c-.78f)));
   *out++=(unsigned char)(255*powf(sat(c),.454545f)+.5f);
  }
 }
 rtcReleaseScene(scene);
}
