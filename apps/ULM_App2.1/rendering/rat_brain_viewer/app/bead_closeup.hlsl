// Microbubble close-up. The CPU reference is beads.py (RGB values are in 0..255).
struct TrailPoint {
    float3 world;
    float radius;
    float4 opacity;       // head, ink, whole-volume head factor, whole-volume ink factor
    float aligned;
    float code;
};
struct Head { float4 pos; float4 attr; };
StructuredBuffer<TrailPoint> observations : register(t0);
StructuredBuffer<Head> heads : register(t1);
StructuredBuffer<uint> starts : register(t2);
StructuredBuffer<uint> indices : register(t3);
RWStructuredBuffer<uint> history : register(u0);
RWStructuredBuffer<float4> area : register(u1);
RWStructuredBuffer<float4> horizontal : register(u2);
RWStructuredBuffer<float4> blurred : register(u3);
RWStructuredBuffer<uint> image : register(u4);

cbuffer View : register(b0) {
    uint W,H,tilesX,smallW;
    float4 eye;           // xyz, pixels per mm
    float4 rightAxis,upAxis,depthAxis;  // physical half bounds in w
    float4 centerResidual;
    float detail,scale,radiusCap,focusWidth;
    uint singleFile,smallH,reserved1,reserved2;
    float4 kernel;        // Gaussian weights at distances 1..4; centre from normalization
};
cbuffer Batch : register(b1) {
    uint count,groupsX;
    float ageWeight;
    uint reserved3;
};

float falloff(float2 uv) {
    float nz=sqrt(saturate(1.-dot(uv,uv)));
    return saturate(.105+.87*max(0.,dot(uv,float2(-.47,-.57))+.67*nz)+.075*nz);
}
#ifdef RASTER_TRAIL
Texture2D<float4> exposureTexture : register(t4);
float4 exposureAt(int2 p) { return exposureTexture.Load(int3(p,0)); }
struct Quad {
    float4 pos : SV_Position;
    nointerpolation float4 circle : TEXCOORD0;
    nointerpolation uint tag : TEXCOORD1;
};
Quad Project(uint vertex:SV_VertexID,uint id:SV_InstanceID) {
    Quad o=(Quad)0;
    o.pos=float4(-2,-2,0,1);
    TrailPoint pt=observations[id];
    precise float3 delta=(pt.world-eye.xyz)-centerResidual.xyz;
    float3 q=float3(dot(delta,rightAxis.xyz),dot(delta,upAxis.xyz),dot(delta,depthAxis.xyz));
    if(any(abs(q)>float3(rightAxis.w,upAxis.w,depthAxis.w)))return o;
    float u=q.z/focusWidth;
    float u2=u*u,focus=1./(1.+u2*u2);
    float radius=max(.68,min(pt.radius*scale,radiusCap))*(.82+.18*focus);
    float active=pt.opacity.x*(.065+.935*focus)*lerp(pt.opacity.z,1.,detail)*lerp(.12+.68*pt.aligned,1.,detail);
    float ink=pt.opacity.y*(.14+.86*focus)*lerp(pt.opacity.w,1.,detail)*lerp(.050+.43*pt.aligned,1.,detail);
    uint tag=(uint)pt.code,hue=tag&3;
    if(hue==2){radius*=.77;active*=.63;ink*=.48;}
    if(singleFile!=0) {
        radius=max(radius,(hue==2?2.1:2.6)*max(.8,H/720.));
        active=max(active,(hue==2?.72:.9)*(.85+.15*focus));
        ink=max(ink,(hue==2?.07:.14)*(.70+.30*focus));
    }
    if(max(active,ink)<.016)return o;
    float r=max(.63,.94*radius);
    float2 center=float2(.5*W+q.x*eye.w,.5*H-q.y*eye.w);
    float2 corner=float2(vertex&1,vertex>>1)*2.-1.;
    float2 pixel=center+corner*(r+.51);
    o.pos=float4((pixel/float2(W,H)*2.-1.)*float2(1,-1),0,1);
    o.circle=float4(center,r,ink*(hue==1?2.3:1.65)*ageWeight);
    o.tag=tag;
    return o;
}
float4 Deposit(Quad input):SV_Target0 {
    float2 d=input.pos.xy-input.circle.xy;
    float r=input.circle.z;
    float a=input.circle.w*saturate(r+.5-length(d));
    float l=.19+.79*falloff(d/max(r,.9));
    uint tag=input.tag,hue=tag&3;
    float3 pigment=tag>=4?speedDye((tag>>2)-1)*(.40+.70*l):lerp(inkDark[hue],inkLight[hue],l);
    return float4(a,a*pigment);
}
#else
// Compatibility with the original compute-only DLL. DX11 provides integer atomics. CAS adds in float32, preserving dim ink and
// avoiding a fixed-point saturation limit when many acquisitions overlap.
void addFloat(uint address,float value) {
    uint expected=history[address];
    [allow_uav_condition] for (;;) {
        uint previous;
        InterlockedCompareExchange(history[address],expected,asuint(asfloat(expected)+value),previous);
        if (previous==expected) break;
        expected=previous;
    }
}
float4 exposureAt(int2 p) {
    uint i=(p.y*W+p.x)*4;
    return asfloat(uint4(history[i],history[i+1],history[i+2],history[i+3]));
}

[numthreads(256,1,1)]
void Deposit(uint3 tid:SV_DispatchThreadID) {
    uint i=tid.x+tid.y*groupsX*256;
    if(i>=count)return;
    TrailPoint pt=observations[i];
    precise float3 delta=(pt.world-eye.xyz)-centerResidual.xyz;
    float3 q=float3(dot(delta,rightAxis.xyz),dot(delta,upAxis.xyz),dot(delta,depthAxis.xyz));
    if(any(abs(q)>float3(rightAxis.w,upAxis.w,depthAxis.w)))return;
    float u=q.z/focusWidth;
    float u2=u*u,focus=1./(1.+u2*u2);
    float radius=max(.68,min(pt.radius*scale,radiusCap))*(.82+.18*focus);
    float active=pt.opacity.x*(.065+.935*focus)*lerp(pt.opacity.z,1.,detail)*lerp(.12+.68*pt.aligned,1.,detail);
    float ink=pt.opacity.y*(.14+.86*focus)*lerp(pt.opacity.w,1.,detail)*lerp(.050+.43*pt.aligned,1.,detail);
    uint tag=(uint)pt.code,hue=tag&3;
    if(hue==2){radius*=.77;active*=.63;ink*=.48;}
    if(singleFile!=0) {
        radius=max(radius,(hue==2?2.1:2.6)*max(.8,H/720.));
        active=max(active,(hue==2?.72:.9)*(.85+.15*focus));
        ink=max(ink,(hue==2?.07:.14)*(.70+.30*focus));
    }
    if(max(active,ink)<.016)return;
    float r=max(.63,.94*radius);
    float2 center=float2(.5*W+q.x*eye.w,.5*H-q.y*eye.w);
    int2 lo=max(int2(0,0),(int2)ceil(center-r-1.));
    int2 hi=min(int2(W,H)-1,(int2)floor(center+r));
    float opacity=ink*(hue==1?2.3:1.65)*ageWeight;
    float3 tint=tag>=4?speedDye((tag>>2)-1):0;
    [loop] for(int y=lo.y;y<=hi.y;++y) {
        [loop] for(int x=lo.x;x<=hi.x;++x) {
            float2 d=float2(x,y)+.5-center;
            float a=opacity*saturate(r+.5-length(d));
            if(a==0.)continue;
            float l=.19+.79*falloff(d/max(r,.9));
            float3 pigment=tag>=4?tint*(.40+.70*l):lerp(inkDark[hue],inkLight[hue],l);
            uint at=(y*W+x)*4;
            addFloat(at,a);addFloat(at+1,a*pigment.x);addFloat(at+2,a*pigment.y);addFloat(at+3,a*pigment.z);
        }
    }
}

#endif

// OpenCV INTER_AREA includes fractional edge pixels when W/H are not multiples of four.
[numthreads(8,8,1)]
void Reduce(uint3 id:SV_DispatchThreadID) {
    if(id.x>=smallW||id.y>=smallH)return;
    float2 ratio=float2(W,H)/float2(smallW,smallH);
    float2 lo=float2(id.xy)*ratio,hi=min(float2(W,H),float2(id.xy+1)*ratio);
    float4 sum=0;
    [loop] for(int y=int(floor(lo.y));y<min((int)H,(int)ceil(hi.y));++y)
        [loop] for(int x=int(floor(lo.x));x<min((int)W,(int)ceil(hi.x));++x) {
            float2 overlap=saturate(min(hi,float2(x+1,y+1))-max(lo,float2(x,y)));
            sum+=exposureAt(int2(x,y))*(overlap.x*overlap.y);
        }
    area[id.y*smallW+id.x]=sum/(ratio.x*ratio.y);
}
float gaussian(int distance) {
    return distance==0?1.-2.*dot(kernel,float4(1,1,1,1)):kernel[max(0,abs(distance)-1)];
}
[numthreads(8,8,1)]
void BlurX(uint3 id:SV_DispatchThreadID) {
    if(id.x>=smallW||id.y>=smallH)return;
    float4 sum=0;
    [unroll] for(int k=-4;k<=4;k++){
        int x=int(id.x)+k;
        if(x>=0&&x<(int)smallW)sum+=gaussian(k)*area[id.y*smallW+x];
    }
    horizontal[id.y*smallW+id.x]=sum;
}
[numthreads(8,8,1)]
void BlurY(uint3 id:SV_DispatchThreadID) {
    if(id.x>=smallW||id.y>=smallH)return;
    float4 sum=0;
    [unroll] for(int k=-4;k<=4;k++){
        int y=int(id.y)+k;
        if(y>=0&&y<(int)smallH)sum+=gaussian(k)*horizontal[y*smallW+id.x];
    }
    blurred[id.y*smallW+id.x]=sum;
}
float4 coarseAt(int2 p) {
    p=clamp(p,int2(0,0),int2(smallW,smallH)-1);
    return blurred[p.y*smallW+p.x];
}
float3 byteRGB(float3 rgb) {return floor(clamp(rgb,0.,255.)+.001);}

[numthreads(8,8,1)]
void Compose(uint3 id:SV_DispatchThreadID) {
    if(id.x>=W||id.y>=H)return;
    float2 pos=float2(id.xy)+.5;
    float2 uv=2.*pos/float2(W,H)-1.;
    float2 src=pos*float2(smallW,smallH)/float2(W,H)-.5;
    int2 cell=(int2)floor(src);
    float2 part=frac(src);
    float4 ctx=lerp(lerp(coarseAt(cell),coarseAt(cell+int2(1,0)),part.x),
                    lerp(coarseAt(cell+int2(0,1)),coarseAt(cell+1),part.x),part.y);
    float4 h=exposureAt(id.xy);
    float3 rgb=lerp(float3(9,10,21),float3(17,15,31),detail)*(1.-.13*dot(uv,uv));
    if(ctx.x>.025)rgb=lerp(rgb,ctx.yzw/ctx.x,.75*(1.-exp(-2.3*ctx.x))*smoothstep(.025,.30,ctx.x));
    if(h.x>.0005)rgb=lerp(rgb,h.yzw/h.x,(1.-exp(-2.20*h.x))*lerp(.16+.84*smoothstep(.018,.42,h.x),1.,detail));
    rgb=byteRGB(rgb);
    uint tile=(id.y/8)*tilesX+id.x/8,end=starts[tile+1];
    [loop] for(uint i=starts[tile];i<end;++i) {
        Head p=heads[indices[i]];
        float2 d=pos-p.pos.xy;
        float r=p.pos.w;
        if(any(abs(d)>1.5*r+1.))continue;
        if(any(int2(id.xy)<(int2)(p.pos.xy-r-1.)) ||
           any(int2(id.xy)>=(int2)(p.pos.xy+r*float2(1.30,1.35)+2.)))continue;
        float face=p.attr.y*saturate(r+.5-length(d));
        float sd=length(d-r*float2(.19,.27))/max(.01,1.12*r);
        float shadow=.47*p.attr.y*p.attr.w*(1.-smoothstep(.66,1.08,sd))*(1.-face);
        if(face==0.&&shadow==0.)continue;
        float l=falloff(d/max(r,.83));
        uint tag=(uint)p.attr.z,hue=tag&3;
        float3 col=tag>=4?speedDye((tag>>2)-1)*(.47+.69*l):lerp(headDark[hue],headLight[hue],l);
        rgb-=shadow*max(0.,rgb-float3(17,15,31));
        rgb=byteRGB(lerp(rgb,col,face));
    }
    uint3 c=(uint3)rgb;
    image[id.y*W+id.x]=c.x|(c.y<<8)|(c.z<<16)|0xff000000;
}
