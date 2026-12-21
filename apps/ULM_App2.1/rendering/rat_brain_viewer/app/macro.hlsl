// Macro lighting in camera space. Positions and support are immutable across views.
// The projected y axis increases upwards because the display is shared with OpenGL.
struct Sample {
    float3 world; float radius;
    float3 normal; float visibility;
    float hue; float speed; float wide; float spare;
};
StructuredBuffer<Sample> points : register(t0);
cbuffer View : register(b0) {
    float4 target;       // focus centre, pixels/mm
    float4 residual;     // centre rounding error, depth scale
    float4 rightAxis;    // w = speed palette
    float4 upAxis;       // w = sparse selection
    float4 depthAxis;    // w = slice half-depth, zero for the whole observation volume
    float4 screen;       // output width and height, atlas width and height
    float4 material;     // detail weight, radius cap, single-file minimum radius, cutaway strength
    float4 windowMM;     // projected focus xy, inner radius and protected depth
    float4 tangent;      // projected unit tangent xy, inverse elongation and slope
    float4 background[3];
};
cbuffer Batch : register(b1) { float weight, head; };
float4 regionOf(int k) {
    if(k==0)return float4(0.,0.,screen.xy);
    if(k==1)return float4(screen.x,0.,floor(.5*screen.xy));
    return background[max(0,k-2)];
}
struct Quad {
    float4 pos : SV_Position;
    nointerpolation float4 disc : TEXCOORD0;
    nointerpolation float4 lit : TEXCOORD1;
    nointerpolation float3 shadow : TEXCOORD2;
    float4 clipDistance : SV_ClipDistance0;
};
static const float3 key[3]={float3(1.05,.835,.205),float3(.065,.73,1.07),float3(1.,.18,.79)};
static const float3 shift[3]={float3(1.,.083,.118),float3(.055,.316,1.14),float3(.90,.145,.84)};
static const float3 shade[3]={float3(.72,.39,.062),float3(.032,.22,.62),float3(.255,.032,.44)};
static const float gain[3]={.68,1.9,1.87};
Quad Project(uint vertex : SV_VertexID, uint id : SV_InstanceID) {
    Quad o=(Quad)0;
    o.pos=float4(-2,-2,0,1);
    Sample p=points[id>>1];
    precise float3 d=(p.world-target.xyz)-residual.xyz;
    float z=dot(d,depthAxis.xyz);
    if(depthAxis.w>0 && abs(z)>depthAxis.w)return o;
    float2 xy=float2(dot(d,rightAxis.xyz),dot(d,upAxis.xyz));
    float2 uv=.5+target.w*xy/screen.xy;
    if(any(uv<0) || any(uv>1))return o;
    // Fade only the line of sight to an explicit pick. Both layers of a
    // point receive the same factor before filtering, so no blurred ghost remains.
    float transmission=1.;
    if(material.w>0 && z>windowMM.w) {
        float2 delta=xy-windowMM.xy;
        float along=dot(delta,tangent.xy);
        float across=dot(delta,float2(-tangent.y,tangent.x));
        float dist=length(float2(along*tangent.z,across));
        float edge=windowMM.w+clamp(along*tangent.w,0.,2.*windowMM.w);
        float amount=(1.-smoothstep(windowMM.z,2.05*windowMM.z,dist))*smoothstep(edge,edge+.155,z);
        transmission=1.-material.w*amount;
        if(transmission<=.0001)return o;
    }
    // Positive z faces the eye. Zooming an orthographic camera must not
    // send a near vessel to the most defocused background layer.
    float depth=abs(z)*residual.w;
    // Blend near-side visibility in world mm, independent of magnification.
    // Only the background uses the zoom-dependent depth range.
    float nearLayer=smoothstep(.15,.62,z);
    float f=depth/.325; f=f*f*f;
    float focus=1./(1.+f*f);
    // Reserve zone 1 for near samples. Otherwise a blurred foreground
    // vessel is drawn underneath a bright, in-focus background crossing.
    float level=smoothstep(.16,.43,depth)+smoothstep(.43,.70,depth)+smoothstep(.70,1.09,depth);
    if(z>0)level=.75*nearLayer*material.x;
    int k=int(level)+int(id&1);
    float mixWeight=1.-abs(level-k);
    if(z<=0 && k>0)++k;
    if(k>4 || mixWeight<=.001)return o;
    float4 region=regionOf(k);
    float2 centre=region.xy+uv*region.zw;
    float r=max(.68,min(p.radius*target.w,material.y))*1.275*lerp(1.,1.14,head);
    r=max(material.z,r)*region.w/screen.y;
    float area=min(1.,r*r/(.56*.56));
    r=max(.56,r);
    float2 corner=float2(vertex&1,vertex>>1)*2.-1.;
    float2 pixel=centre+corner*(r+.51);
    o.pos=float4((pixel/screen.zw*2.-1.)*float2(1,-1),0,1);
    o.clipDistance=float4(pixel-region.xy,region.xy+region.zw-pixel);
    // Only resolved dots in the full-resolution layer need a narrower edge.
    // Use a screen-space limit so magnification cannot turn the rim into a haze.
    float rimPixels=k==0 ? max(1.25,.00105*screen.y) : 0.;
    o.disc=float4(centre,r,rimPixels);
    uint hue=uint(p.hue);
    float3 lightDir=-.515*rightAxis.xyz+.766*upAxis.xyz+.375*depthAxis.xyz;
    float L=clamp(.91+.405*dot(p.normal,lightDir),.55,1.19);
    float conf=smoothstep(.021,.701,p.visibility);
    float visibility=max(p.visibility,upAxis.w);
    float alpha=saturate((.054+.946*pow(visibility,.83))*weight*(1.38+.35*conf));
    alpha*=lerp(max(upAxis.w,p.wide),1.,material.x);
    bool speed=rightAxis.w>0;
    if(hue==2 && !speed)alpha*=.47;
    float signal=max(upAxis.w,smoothstep(.11,.64,p.wide));
    alpha*=lerp(1.,.62+.38*max(conf,upAxis.w),material.x);
    // Match _pick_weight in cinematic.py. Sparse acquisitions have no
    // requirement for repeated support from independent passes.
    float visibilityGain=z>0 ? lerp(1.,.145+.49*signal,nearLayer)
                             : lerp(speed?1.:gain[hue],1.,focus);
    alpha=saturate(alpha*visibilityGain)*transmission;
    if(z>0)focus=1.-.09*nearLayer;
    float3 colour=lerp(key[hue],shift[hue],saturate(.92*(1.-focus)+.15*(1.-conf)));
    float3 dark=shade[hue];
    if(speed) {
        colour=speedDye(uint(p.speed))/255.;
        dark=colour*.47;
    }
    o.lit=float4(colour*L,alpha*mixWeight*area);
    o.shadow=dark*L;
    return o;
}
float4 Deposit(Quad q) : SV_Target {
    float r=q.disc.z;
    float2 v=(q.pos.xy-q.disc.xy)*float2(1,-1)/r;
    float mag=dot(v,v);
    float u=saturate(1.-mag);
    float radius=sqrt(mag);
    float edge=saturate(.5+r*(1.-radius));
    float softness=smoothstep(.65,2.6,r);
    // Narrow the two sides equally around the original half-coverage radius.
    // Small dots and reduced layers retain the original antialiasing profile.
    float detail=q.disc.w>0. ? smoothstep(1.6,4.,r) : 0.;
    float inset=detail*max(0.,.345-q.disc.w/r);
    float profile=1.-smoothstep(.31+inset,1.-inset,radius);
    float coverage=lerp(edge,profile*(.82+.18*u),softness);
    // Broad diffuse shading separates touching bubbles without a glossy rim.
    float softLight=.57+.23*u-.082*v.x-.123*v.y;
    float matte=.425+.39*u-.125*v.x-.185*v.y;
    float light=saturate(lerp(softLight,matte,detail));
    float3 result=lerp(q.shadow,q.lit.rgb,light);
    float opacity=lerp(1.,lerp(.91,.955,detail),softness);
    return float4(result,coverage*q.lit.a*opacity);
}

Texture2D<float4> atlas : register(t1);
Texture2D<float4> reduced : register(t2);
SamplerState linearClamp : register(s0);
RWTexture2D<float4> outputImage : register(u0);

float4 filterAt(float2 p,float4 r,bool first) {
    float2 q=clamp(p,r.xy+.5,r.xy+r.zw-.5);
    if(first)return atlas.SampleLevel(linearClamp,q/screen.zw,0);
    return reduced.SampleLevel(linearClamp,(q-float2(screen.x,0))/(screen.zw-screen.xy*float2(1.,0.)),0);
}
float4 defocus(uint2 id,bool first) {
    float2 p=float2(id)+float2(screen.x+.5,.5);
    int i=1+int(p.y>=background[0].y)+int(p.y>=background[1].y)+int(p.y>=background[2].y);
    float4 r=regionOf(i);
    if(any(p>=r.xy+r.zw))return 0;
    float sigma=(i==1?.00069:i==2?.00205:i==3?.0056:.0108)*r.w;
    // Integrate every texel under a truncated Gaussian. Sampling two adjacent
    // taps at their weighted centroid avoids a grid in sparse, bright backgrounds.
    float2 axis=first?float2(1,0):float2(0,1);
    float4 sum=filterAt(p,r,first);
    float total=1.;
    float inv=-.5/max(.001,sigma*sigma);
    int reach=min(25,int(ceil(3.*sigma)));
    [loop] for(int tap=1; tap<=reach; tap+=2) {
        float a=exp(inv*tap*tap), b=exp(inv*(tap+1)*(tap+1));
        float w=a+b;
        float2 d=axis*(tap+b/max(w,1.e-12));
        sum+=w*(filterAt(p-d,r,first)+filterAt(p+d,r,first));
        total+=w*2.;
    }
    return sum/total;
}
[numthreads(16,16,1)]
void Horizontal(uint3 id : SV_DispatchThreadID) {
    if(id.x<screen.z-screen.x && id.y<screen.y)outputImage[id.xy]=defocus(id.xy,true);
}
[numthreads(16,16,1)]
void Vertical(uint3 id : SV_DispatchThreadID) {
    if(id.x<screen.z-screen.x && id.y<screen.y)outputImage[id.xy]=defocus(id.xy,false);
}
[numthreads(16,16,1)]
void Compose(uint3 id : SV_DispatchThreadID) {
    if(any(id.xy>=screen.xy))return;
    float2 pos=float2(id.xy)+.5;
    float2 uv=pos/screen.xy;
    float3 rgb=float3(.045,.021,.124);
    [unroll] for(int i=4;i>=2;--i) {
        float4 r=regionOf(i), v=filterAt(r.xy+r.zw*uv,r,false);
        float amount=i==4?1.:i==3?.62:.24;
        float boost=1.+amount*(i>=3?.84:.36);
        float opacity=1.-pow(saturate(1.-v.a),boost);
        rgb=rgb*(1.-opacity)+v.rgb*(opacity/max(.00001,v.a))*(1.+.20*amount);
    }
    float4 centre=atlas[id.xy];
    rgb=rgb*(1.-centre.a)+centre.rgb;
    float4 nearRegion=regionOf(1);
    float4 front=filterAt(nearRegion.xy+nearRegion.zw*uv,nearRegion,false);
    // Bounded optical coverage lets a selected plane remain visible at crossings.
    float transmission=1.-.82*front.a;
    rgb=rgb*transmission+.82*front.rgb;
    // A restrained soft reflection retains colour at the edges of the focal layer.
    float2 d=max(1.,.0026*screen.y)*float2(1,1);
    float4 full=regionOf(0);
    float4 glow=.25*(filterAt(pos+d,full,true)+filterAt(pos-d,full,true)+
                      filterAt(pos+d*float2(1,-1),full,true)+filterAt(pos+d*float2(-1,1),full,true));
    rgb=(rgb*(1.04-.055*glow.a)+.055*glow.rgb)*1.086;
    rgb=min(rgb,.902)+.098*(1.-exp(-max(0.,rgb-.902)/.112));
    outputImage[id.xy]=float4(saturate(rgb),1.);
}
