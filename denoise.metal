#include <metal_stdlib>
using namespace metal;
constexpr sampler lin(coord::normalized, filter::linear,address::clamp_to_edge);
typedef texture2d<float> Read;
typedef texture2d<float,access::write> Write;
float2 sizeOf(Read t){return float2(t.get_width(),t.get_height());}
float2 sizeOfW(Write t){return float2(t.get_width(),t.get_height());}
float yval(Read t,float2 uv){return t.sample(lin,uv).x;}
float square(float a){return a*a;}
// Luma image pyramid for motion estimation, linear samples, no interpolation of output time.
kernel void reduceY(Read a[[texture(0)]], Write b[[texture(1)]],uint2 p[[thread_position_in_grid]]){
 float2 d=1.f/sizeOfW(b),uv=(float2(p)+.5f)*d;
 float2 u=float2(d.x*.25f,0.f),v=float2(0.f,d.y*.25f);
 float m=.25f*(yval(a,uv+u+v)+yval(a,uv-u-v)+yval(a,uv+u-v)+yval(a,uv-u+v));
 b.write(float4(m),p);
}
// Flow is expressed in pixels of the current pyramid level. Fit the displacement
// to a neighbourhood, allowing a strong line to constrain just its normal.
kernel void match(Read a[[texture(0)]], Read b[[texture(1)]], Read coarse[[texture(2)]],
  Write out[[texture(3)]], constant int &stage[[buffer(0)]],uint2 p[[thread_position_in_grid]]){
 float2 uv=(float2(p)+.5f)/sizeOfW(out),px=1.f/sizeOf(a);
 float2 d=stage==0?float2(0.f):2.f*coarse.sample(lin,uv).xy;
 if(stage==0){
  float best=1e6f;
  for(int y=-2;y<=2;++y)for(int x=-2;x<=2;++x){
   float2 trial=float2(x,y);float e=.000015f*dot(trial,trial);
   for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i){
    float2 z=uv+px*float2(i,j);
    e+=min(.025f,square(yval(a,z)-yval(b,z+trial*px)));
   }
   if(e<best){d=trial;best=e;}
  }
 }
 float2 seed=d;
 int passes=(stage<=2)?3:2;
 for(int it=0;it<passes;++it){
  float xx=0,xy=0,yy=0;float2 t=0;
  float2 u=float2(px.x*.56f,0),v=float2(0,px.y*.56f);
  for(int j=-2;j<=2;++j)for(int i=-2;i<=2;++i){
   float2 o=float2(i,j);
   float2 z=uv+px*o,w=z+px*d;
   float residual=yval(a,z)-yval(b,w);
   float2 g=float2(yval(b,w+u)-yval(b,w-u),yval(b,w+v)-yval(b,w-v))*(1.f/1.12f);
   float r=1.f/(1.f+square(residual*(it==0?8.f:14.f))+.08f*dot(o,o));
   xx+=r*g.x*g.x;yy+=r*g.y*g.y;xy+=r*g.y*g.x;t+=r*residual*g;
  }
  float reg=stage==4?.0020f:.00046f;
  xx+=reg;yy+=reg;t+=reg*(seed-d);
  float det=max(1.e-10f,xx*yy-xy*xy);
  float2 step=float2(yy*t.x-xy*t.y,xx*t.y-xy*t.x)/det;
  d+=step*min(.96f,.92f/(length(step)+.0001f));
 }
 out.write(float4(d,0,0),p);
}
// The two senses of motion must agree. Store a reliability value and the
// neighbourhood's luminance change, to suppress trails on newly revealed pixels.
kernel void checkFlow(Read a[[texture(0)]],Read b[[texture(1)]],Read ab[[texture(2)]],Read ba[[texture(3)]],
 Write out[[texture(4)]],constant float2 &toPixels[[buffer(0)]],uint2 p[[thread_position_in_grid]]){
 float2 uv=(float2(p)+.5f)/sizeOfW(out),px=1.f/sizeOf(a);
 float2 d=ab.read(p).xy;
 // Regularize small, noisy tangential motion along a rail. Do not share
 // information between different parallax layers.
 float2 axis=1.f/sizeOf(ab);
 float2 smooth=d;float norm=1.f;
 for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
  float2 f=ab.sample(lin,uv+axis*float2(i,j)).xy;
  float q=1.f-smoothstep(.31f,1.38f,length(d-f));norm+=q;smooth+=q*f;
 }
 d=mix(d,smooth/norm,.76f);
 float2 dest=uv+d*px;
 float err=length(d+ba.sample(lin,dest).xy);
 float m=0.f,absval=0.f,ymin=1.f,ymax=0.f;
 for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
  float2 q=float2(i,j)*px*1.55f;
  float sampleA=yval(a,uv+q);ymin=min(ymin,sampleA);ymax=max(ymax,sampleA);
  float delta=sampleA-yval(b,dest+q);
  m+=delta;absval+=abs(delta);
 }
 m/=9.f;absval/=9.f;
 float slim=smoothstep(.30f,.52f,ymax-ymin);
 float reliable=(1.f-smoothstep(.22f+.22f*slim,1.42f+.15f*slim,err))*(1.f-smoothstep(.023f+.013f*slim,.133f+.046f*slim,abs(m)))*(1.f-smoothstep(.062f+.035f*slim,.21f+.06f*slim,absval));
 out.write(float4(d*toPixels,reliable,absval),p);
}
// Per chroma site, follow three adjacent motion links in each direction.
// Give the central exposure priority at occlusions, flashes and disocclusions.
kernel void integrate(array<texture2d<float>,7> y[[texture(0)]],array<texture2d<float>,7> chroma[[texture(7)]],
 array<texture2d<float>,6> flow[[texture(14)]], Write lumaOut[[texture(20)]],Write chromaOut[[texture(21)]],
 constant float4 &limits[[buffer(0)]],uint2 p[[thread_position_in_grid]]){
 float2 px=1.f/sizeOf(y[3]);
 float2 uv=(float2(p)*2.f+1.f)*px;
 float2 u=float2(.5f*px.x,.5f*px.y),v=float2(-u.x,u.y);
 float4 mid=float4(yval(y[3],uv-u),yval(y[3],uv-v),yval(y[3],uv+v),yval(y[3],uv+u));
 float2 cc=chroma[3].sample(lin,uv).xy;
 float center=dot(mid,float4(.25f));
 float2 a=px*float2(2.55f,0),b=px*float2(0,2.55f);
 float4 around=float4(yval(y[3],uv+a),yval(y[3],uv-a),yval(y[3],uv+b),yval(y[3],uv-b));
 float span=max(max(max(around.x,around.y),max(around.z,around.w)),center)-min(min(min(around.x,around.y),min(around.z,around.w)),center);
 float4 sum=mid;float2 color=cc;float total=1.f;
 float instability=0.f;
 for(int step=-1;step<=1;step+=2){
  float2 pos=uv;float confidence=limits.z;
  for(int j=1;j<=3;j++){
   const int k=3+step*j;
   const int f=step<0?k:k-1;
   float4 path=flow[f].sample(lin,pos);
   pos+=path.xy*px;
   confidence*=path.z;
   float distWeight=j==1?.98f:(j==2?.83f:.64f);
   float valid=step<0?(float(j)<=limits.x?1.f:0.f):(float(j)<=limits.y?1.f:0.f);
   if(any(pos<=px)||any(pos>=1.f-px))confidence=0.f;
   float4 z=float4(yval(y[k],pos-u),yval(y[k],pos-v),yval(y[k],pos+v),yval(y[k],pos+u));
   float2 c=chroma[k].sample(lin,pos).xy;
   float diff=abs(dot(z,float4(.25f))-center);
   float hue=length(c-cc);
   float allowance=.041f+.35f*min(span,.59f)+.58f*min(.10f,path.w);
   float compatible=1.f-smoothstep(allowance*.57f,allowance*1.88f,diff);
   float fine=smoothstep(.26f,.62f,span);
   compatible=mix(compatible,1.f-smoothstep(.21f,.62f,diff),fine*.75f);
   compatible*=1.f-smoothstep(.031f+.025f*fine,.095f+.048f*fine,hue);
   float weight=valid*distWeight*compatible*confidence;
   instability+=weight*diff;
   sum+=weight*z;color+=weight*c;total+=weight;
  }
 }
 float4 result=sum/total;
 float variation=instability/max(1.f,total-1.f);
 float quality=(1.f-smoothstep(.013f,.047f,variation))*(.36f+.64f*smoothstep(1.f,3.35f,total));
 uint2 base=p*2;
 lumaOut.write(float4(result.x,quality,0,0),base);
 lumaOut.write(float4(result.y,quality,0,0),base+uint2(1,0));
 lumaOut.write(float4(result.z,quality,0,0),base+uint2(0,1));
 lumaOut.write(float4(result.w,quality,0,0),base+uint2(1,1));
 chromaOut.write(float4(color/total,0,0),p);
}
// Estimate structure orientation over a 13-pixel footprint. Pass the raw
// tensor, not an angle, so bilinear sampling has no wraparound seam.
kernel void tensor(Read a[[texture(0)]], Write t[[texture(1)]],uint2 p[[thread_position_in_grid]]){
 float2 px=1.f/sizeOf(a),uv=(float2(p)+.5f)/sizeOfW(t);
 float2 dx=float2(px.x*1.55f,0),dy=float2(0,px.y*1.55f);
 float3 g=0;
 for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
  float2 o=float2(i,j),z=uv+o*2.55f*px;
  float x=yval(a,z+dx)-yval(a,z-dx),h=yval(a,z+dy)-yval(a,z-dy);
  g+=float3(x*x,x*h,h*h)/(1.f+.24f*dot(o,o));
 }
 t.write(float4(g,0),p);
}
// Suppress broken edges only parallel to a locally coherent contour.
// Crossings and low-contrast areas receive a small or zero correction.
kernel void contour(Read a[[texture(0)]], Read t[[texture(1)]],Write z[[texture(2)]],uint2 p[[thread_position_in_grid]]){
 float2 px=1.f/sizeOf(a),uv=(float2(p)+.5f)*px;
 float3 g=t.sample(lin,uv).xyz;
 float power=g.x+g.z;
 float2 v=float2(g.x-g.z,2.f*g.y);
 float gap=length(v);
 float coherence=gap/(power+.0001f);
 float mask=smoothstep(.26f,.78f,coherence)*smoothstep(.047f,.45f,power);
 float2 normal=v.x>=0.f?float2(gap+v.x,v.y):float2(v.y,gap-v.x);
 normal/=max(.000001f,length(normal));
 float2 d=float2(-normal.y,normal.x)*px;
 float center=yval(a,uv);
 float left=yval(a,uv-d*1.55f),right=yval(a,uv+d*1.55f);
 float left2=yval(a,uv-d*3.23f),right2=yval(a,uv+d*3.23f);
 float left3=yval(a,uv-d*5.18f),right3=yval(a,uv+d*5.18f);
 float ends=abs((left+left2+left3)-(right+right2+right3))/3.f;
 float smoothed=center*.248f+(left+right)*.192f+(left2+right2)*.126f+(left3+right3)*.058f;
 float limit=.044f+.25f*smoothstep(.2f,1.4f,power);
 float amount=.98f*mask*(1.f-.75f*smoothstep(.18f,.54f,ends));
 z.write(float4(center+clamp(smoothed-center,-limit,limit)*amount),p);
}
// Residual noise removal after the seven-exposure motion estimate, before grading.
// One sample per 2x2 group. Store a signed Y correction and chroma, not a reduced picture.
kernel void quiet(Read y[[texture(0)]], Read uv[[texture(1)]], Write correction[[texture(2)]],
 constant float4& tuning[[buffer(0)]], uint2 p[[thread_position_in_grid]]){
 float2 px=1.f/sizeOf(y),z=(float2(p)*2.f+1.f)*px;
 float2 y0=y.sample(lin,z).xy;
 float3 center=float3(y0.x,uv.read(p).xy);
 float shaky=1.f-y0.y;
 float2 delta=px*2.75f;
 float4 nearSum=float4(0.f,0.f,0.f,1.f),farSum=nearSum;
 float eg=0.f,ec=0.f,wt=0.f;
 float2 slope=0.f;
 // On shaded foliage, move more of the unsteady, weak detail out of the chroma channels.
 float dark=1.f-smoothstep(.20f,.61f,center.x);
 float tol=(.018f+.005f*dark+.012f*shaky)*tuning.z;
 float ct=(.012f+.003f*dark+.006f*shaky)*tuning.z;
 for(int j=-2;j<=2;++j)for(int i=-2;i<=2;++i){
  if(i==0&&j==0)continue;
  float2 dir=float2(i,j);
  float2 at=z+delta*dir;
  float3 v=float3(yval(y,at),uv.sample(lin,at).xy)-center;
  float wc=dot(v.yz,v.yz);
  float l=dot(dir,dir);
  float w=exp2(-.50f*l);
  float nearW=w*exp2(-.72f*(square(v.x/tol)+wc/square(ct)));
  nearSum+=float4(v,1.f)*nearW;
  eg+=w*min(square(v.x),.012f);
  ec+=w*min(wc,.0036f);
  wt+=w;
  slope+=w*v.x*dir;
  // Use the intermediate sample as a guard against averaging across a fence or shoreline.
  at=z+px*6.35f*dir;
  float3 r=float3(yval(y,at),uv.sample(lin,at).xy)-center;
  float dist=square(r.x)+1.50f*dot(r.yz,r.yz)+.64f*(square(v.x)+wc);
  float farW=w*exp2(-.72f*dist/square(.69f*tol));
  farSum+=float4(r,1.f)*farW;
 }
 float g=sqrt(eg/wt),c=sqrt(ec/wt);
 float gradient=length(slope)/wt;
 float linearity=saturate(gradient/(g+.0004f));
 float edge=max(smoothstep(.009f,.041f,g),smoothstep(.006f,.022f,c));
 float ridge=smoothstep(.36f,.65f,linearity)*smoothstep(.0024f,.012f,g);
 float smoothArea=(1.f-smoothstep(.0036f,.014f,g))*(1.f-smoothstep(.003f,.012f,c));
 float3 nearD=nearSum.xyz/nearSum.w,farD=farSum.xyz/farSum.w;
 float a=saturate(tuning.x*mix(.86f,.19f+.25f*shaky,edge))*(1.f-.43f*ridge);
 float b=saturate(tuning.y*mix(.95f,.51f+.16f*shaky,edge))*(1.f-.25f*ridge);
 float3 d=mix(nearD,farD,float3(.53f,.63f,.63f)*smoothArea);
 // Look at the gradient field across the centre and both sides of a ripple.
 // The field can be very coherent even if the slope at its crest is zero.
 if(tuning.w>0.f) {
  float3 tensor=0.f;
  float2 dx=float2(delta.x,0), dy=float2(0,delta.y);
  for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
    float2 t=z+float2(i,j)*px*4.25f;
    float2 grad=float2(yval(y,t+dx)-yval(y,t-dx),yval(y,t+dy)-yval(y,t-dy));
    tensor+=float3(grad.x*grad.x-grad.y*grad.y,2.f*grad.x*grad.y,dot(grad,grad));
  }
  float strength=length(tensor.xy);
  float lineMask=smoothstep(.53f,.91f,strength/(tensor.z+.000009f))*smoothstep(.000074f,.00162f,tensor.z);
  float2 normal=tensor.x>=0.f?float2(strength+tensor.x,tensor.y):float2(tensor.y,strength-tensor.x);
  normal/=max(.00000001f,length(normal));
  float2 along=float2(-normal.y,normal.x)*px;
  float4 lineSum=float4(0.f,0.f,0.f,1.f);
  for(int j=-3;j<=3;j++){
   if(j==0)continue;
   float2 at=z+along*(float(j)*2.55f);
   float3 v=float3(yval(y,at),uv.sample(lin,at).xy)-center;
   float weight=exp2(-.30f*float(j*j)-.72f*(square(v.x/tol)+dot(v.yz,v.yz)/square(ct)));
   lineSum+=float4(v,1.f)*weight;
  }
  float3 parallel=lineSum.xyz/lineSum.w;
  d=mix(d,parallel,float3(.90f,.72f,.72f)*lineMask);
  a*=1.f-.29f*lineMask;
  b*=1.f-.12f*lineMask;
  // Keep a small tonal variation inside leaves, while reducing unstable colour.
  a*=1.f-.43f*smoothstep(.008f,.035f,g)*(1.f-.70f*shaky);
  b*=1.f-.18f*edge;
  if(tuning.w>1.5f){
    // Restore stable, weak ridges that can be mistaken for random grain.
    // Use contrast across the footprint rather than the brightness of one point.
    float footprint=sqrt(tensor.z/9.f);
    float fineStructure=smoothstep(.0045f,.0135f,max(g,.80f*footprint));
    float keep=fineStructure*(1.f-.80f*shaky)*(1.f-.78f*smoothstep(.026f,.062f,g));
    a*=1.f-.74f*keep;
    b*=1.f-.34f*keep;
  }
 }
 float dy=a*d.x;
 float2 color=center.yz+b*d.yz;
 // Reduce residual high frequencies mainly in low-contrast areas.
 float fine=a*(1.f-.77f*edge);
 correction.write(float4(dy,color,fine),p);
}
// Interpolate only the small corrections. Keep luma sample positions and the
// original motion confidence. Remove the sub-2px residual left between grid sites.
kernel void finishQuiet(Read y[[texture(0)]], Read correction[[texture(1)]], Write clean[[texture(2)]],
 uint2 p[[thread_position_in_grid]]){
 float2 px=1.f/sizeOf(y), z=(float2(p)+.5f)*px;
 float2 center=y.read(p).xy;
 float4 adjust=correction.sample(lin,z);
 float l=center.x;
 float2 ex=float2(px.x*1.14f,0.f),ey=float2(0.f,px.y*1.14f);
 float4 other=float4(yval(y,z+ex+ey),yval(y,z-ex+ey),yval(y,z+ex-ey),yval(y,z-ex-ey));
 float fine=l-dot(other,float4(.25f));
 float limit=1.f-smoothstep(.004f,.023f,abs(fine));
 float result=l+adjust.x-.71f*adjust.w*limit*fine;
 clean.write(float4(result,center.y*(1.f-.6f*adjust.w),0,0),p);
}

// Write video-range 10-bit bi-planar surfaces. The low six bits are padding.
kernel void packVideo(Read y[[texture(0)]], Read corrected[[texture(1)]],
                      Write luma[[texture(2)]], Write chroma[[texture(3)]],
                      uint2 p[[thread_position_in_grid]]) {
    for(uint j=0;j<4;j++) {
        uint2 z=2u*p+uint2(j%2u,j/2u);
        float code=clamp(round(y.read(z).x*(65535.f/64.f)),64.f,940.f);
        luma.write(float4(code*(64.f/65535.f)),z);
    }
    float2 uv=clamp(round(corrected.read(p).yz*(65535.f/64.f)),64.f,960.f);
    chroma.write(float4(uv*(64.f/65535.f),0.f,0.f),p);
}
