// One shader program for both Direct3D hardware and the WARP reference device.
struct Point { float4 pos; float4 attr; };
struct Accum { float4 ink; float4 moments; };
struct Surface { float4 hueAlpha; float4 normalZ; float4 properties; };
struct Local { float4 hueAlpha; float4 depth; };
StructuredBuffer<Point> points : register(t0);
StructuredBuffer<uint> starts : register(t1);
StructuredBuffer<uint> indices : register(t2);
#ifdef RESIDENT_TRAILS
Texture2D<float4> trailInk : register(t3);
Texture2D<float4> trailMoments : register(t4);
#else
RWStructuredBuffer<Accum> history : register(u0);
#endif
RWStructuredBuffer<Surface> surface : register(u1);
RWStructuredBuffer<Local> coarse : register(u2);
#ifdef RESIDENT_TRAILS
RWTexture2D<unorm float4> display : register(u3);
#else
RWStructuredBuffer<uint> outputRGB : register(u3);
#endif
cbuffer Params : register(b0) {
    uint W, H, tilesX, quarterWidthAndMode;
    float retain, ppm, detail, typicalRadius;
    float4 lamp;
};
#define quarterW (quarterWidthAndMode & 0x7fffffffu)
#define speedColour (quarterWidthAndMode >> 31)

float3 hue(int h) {
    return h==0 ? float3(1,0,0) : (h==1 ? float3(0,1,0) : float3(0,0,1));
}
float3 safeNormal(float3 n) {
    return n*rsqrt(max(.00001,dot(n,n)));
}

[numthreads(16,16,1)]
void Raster(uint3 id:SV_DispatchThreadID) {
    if (id.x>=W || id.y>=H) return;
    uint pixel=id.y*W+id.x, tile=(id.y/16)*tilesX+id.x/16;
    Accum h=(Accum)0;
#ifdef RESIDENT_TRAILS
    h.ink=trailInk.Load(int3(id.xy,0));
    h.moments=trailMoments.Load(int3(id.xy,0));
#else
    if (retain>0) {
        h=history[pixel];
        h.ink*=retain; h.moments*=retain;
    }
#endif
    float3 tones=0, normals=0;
    float headAlpha=0, front=-1e20, frontR=typicalRadius, frontFocus=0;
    float closeZ=-1e20, closeAlpha=0;
    float3 closeHue=0,closeNormal=0;
    float2 pos=float2(id.xy)+.5;
    uint end=starts[tile+1];
    [loop] for (uint i=starts[tile];i<end;++i) {
        Point p=points[indices[i]];
        bool current=p.attr.y>=0;
        float r=current ? p.pos.w : max(.63,.94*p.pos.w);
        float2 offset=pos-p.pos.xy;
        if (max(abs(offset.x),abs(offset.y))>r+.5) continue;
        float distance=length(offset);
        float coverage=saturate(r+.5-distance);
        if (coverage<=0) continue;
        float2 uv=offset/max(.83,r);
        float3 n=float3(uv,sqrt(saturate(1-dot(uv,uv))));
        float z=p.pos.z+n.z*r/ppm;
        uint tag=(uint)p.attr.z;
        float3 c=hue(tag&3);
        if (speedColour) {
            uint code=(tag>>2)-1;
            float t=code ? (code-1)/1000. : 0;
            c=code ? float3(1-t,t,0) : float3(0,0,1);
        }
        if (!current) {
            float weight=coverage*p.attr.x*((tag&3)==1 ? 2.3 : 1.65);
            h.ink+=float4(c,n.z)*weight;
            h.moments+=float4(n.xy,z,z*z)*weight;
        } else {
            float a=coverage*p.attr.y;
            // Current centres arrive in camera depth order. Retain the actual
            // front sphere surface for visibility and neighbouring-shadow tests.
            tones=lerp(tones,c,a); normals=lerp(normals,n,a);
            headAlpha=a+(1-a)*headAlpha;
            if (a>.12 && z>front) {
                front=z;frontR=r;frontFocus=p.attr.w;
            }
            if (lamp.w>0 && a>.32 && z>closeZ) {
                closeZ=z;closeAlpha=a;closeHue=c;closeNormal=n;
            }
        }
    }
#ifndef RESIDENT_TRAILS
    history[pixel]=h;
#endif
    float3 masses=max(h.ink.xyz,0);
    float mass=dot(masses,float3(1,1,1));
    float inv=1/max(mass,.00001);
    float oldAlpha=mass>.0005 ? (1-exp(-2.20*mass))*lerp(.16+.84*smoothstep(.018,.42,mass),1,detail) : 0;
    if (lamp.w>0) {
        // Depth-disperse old positions should not become a solid yellow sheet.
        float meanZ=h.moments.z*inv;
        float depthSpread=sqrt(max(0.,h.moments.w*inv-meanZ*meanZ));
        float coherent=1-smoothstep(.04,.15,depthSpread);
        float traceAlpha=(.69+.26*coherent)*(1-exp(-1.95*mass));
        oldAlpha=lerp(oldAlpha,min(oldAlpha,traceAlpha),lamp.w);
        float nearest=lamp.w*smoothstep(.32,.90,closeAlpha);
        tones=lerp(tones,headAlpha*closeHue,nearest);
        normals=lerp(normals,headAlpha*closeNormal,nearest);
    }
    float oldVisible=oldAlpha*(1-headAlpha);
    float combined=headAlpha+oldVisible;
    Surface s=(Surface)0;
    if (combined>.0001) {
        float z=h.moments.z*inv;
        float spread=sqrt(max(0,h.moments.w*inv-z*z))*ppm;
        float oldTrust=1-smoothstep(1.4*typicalRadius,4.5*typicalRadius,spread);
        s.hueAlpha=float4((tones+masses*(inv*oldVisible))/combined,combined);
        s.normalZ.xyz=safeNormal(normals+oldVisible*safeNormal(float3(h.moments.xy,h.ink.w)*inv));
        bool useHead=front>-1e19 && (headAlpha>.48 || oldVisible<.1);
        s.normalZ.w=useHead?front:z;
        s.properties=float4(useHead?frontR:typicalRadius,useHead?1:oldTrust,headAlpha,frontFocus);
    }
    surface[pixel]=s;
}

[numthreads(8,8,1)]
void Reduce(uint3 id:SV_DispatchThreadID) {
    if (4*id.x>=W || 4*id.y>=H) return;
    float mass=0, z=0, z2=0, trusted=0; float3 pigment=0;
    [unroll] for (uint dy=0;dy<4;++dy) [unroll] for (uint dx=0;dx<4;++dx) {
        uint2 p=id.xy*4+uint2(dx,dy);
        if (p.x>=W || p.y>=H) continue;
        Surface s=surface[p.y*W+p.x];
        float a=s.hueAlpha.w;
        mass+=a; pigment+=a*s.hueAlpha.xyz;
        float w=a*s.properties.y;
        trusted+=w; z+=w*s.normalZ.w;z2+=w*s.normalZ.w*s.normalZ.w;
    }
    Local l=(Local)0;
    l.hueAlpha=float4(pigment/max(mass,.0001),mass/16.);
    float d=z/max(trusted,.0001);
    l.depth=float4(d,sqrt(max(0,z2/max(trusted,.0001)-d*d))*ppm,trusted/max(mass,.0001),0);
    coarse[id.y*quarterW+id.x]=l;
}

Local nearby(float2 pos) {
    int2 p=clamp((int2)floor(pos*.25),int2(0,0),int2(quarterW-1,(H-1)/4));
    return coarse[p.y*quarterW+p.x];
}
float proximity(Local l,float z,float radius) {
    float dz=abs((l.depth.x-z)*ppm);
    return l.hueAlpha.w*l.depth.z*(1-smoothstep(1.6*radius,4.0*radius,dz))
           *(1-smoothstep(1.6*radius,4.0*radius,l.depth.y));
}
float2 softProbe(float2 pos,float z,float r,float horizon,float penumbra) {
    float2 coord=pos*.25-.5, part=frac(coord), tl=(floor(coord)+.5)*4;
    float2 result=0;
    [unroll] for (int y=0;y<2;y++) [unroll] for (int x=0;x<2;x++) {
        Local l=nearby(tl+4*float2(x,y));
        float w=(x?part.x:1.-part.x)*(y?part.y:1.-part.y)*proximity(l,z,r);
        float dz=(l.depth.x-z)*ppm;
        result+=w*float2(1,smoothstep(horizon-penumbra,horizon+penumbra,dz));
    }
    return result;
}
float3 dye(float3 h,float3 gold,float3 blue,float3 mauve) {
    return h.x*gold+h.y*blue+h.z*mauve;
}

[numthreads(16,16,1)]
void Light(uint3 id:SV_DispatchThreadID) {
    if (id.x>=W || id.y>=H) return;
    uint ix=id.y*W+id.x;
    float2 pos=id.xy+.5;
    float2 uv=2*pos/float2(W,H)-1;
    float3 bg=lerp(float3(9,10,21),float3(17,15,31),detail)*(1-.13*dot(uv,uv));
    Surface s=surface[ix];
    // This soft underlayer is reconstructed only from the finite recent trail.
    // Bilinear tent filtering avoids grid boundaries without touching head edges.
    float2 cell=pos*.25-.5;
    float2 fracCell=frac(cell), tl=(floor(cell)+.5)*4;
    float3 smoothHue=0;float fill=0;
    [unroll] for (int j=0;j<2;++j) [unroll] for (int k=0;k<2;++k) {
        Local l=nearby(tl+4*float2(k,j));
        float w=(k?fracCell.x:1-fracCell.x)*(j?fracCell.y:1-fracCell.y)*l.hueAlpha.w;
        smoothHue+=w*l.hueAlpha.xyz;fill+=w;
    }
    float3 underlayer=speedColour ? .67*pooledSpeed(smoothHue) :
        dye(smoothHue/max(.0001,fill),float3(175,101,18),float3(10,94,176),float3(89,66,110));
    bg=lerp(bg,underlayer,
            .39*(1-.48*lamp.w)*fill*smoothstep(.05,.48,fill));
    if (s.hueAlpha.w>.001) {
        float3 N=s.normalZ.xyz,L=lamp.xyz;
        float r=max(1.25,s.properties.x),z=s.normalZ.w;
        float2 along=normalize(L.xy+float2(.00001,0)), across=float2(-along.y,along.x);
        float occlusion=0, blocked=0, ridge=0;
#ifdef RESIDENT_TRAILS
        // Reuse the idle retention constant for the resident lighting preset.
        // Sample both sides and the light direction. Keep the depth test intact.
        [branch] if (retain > .5) {
            float2 side = across * max(2., 1.35*r);
            occlusion=3.*(softProbe(pos+side,z,r,.50*r,.60*r).y+
                          softProbe(pos-side,z,r,.50*r,.60*r).y);
            float d=2.03*r;
            float horizon=d*max(.14,L.z)/max(.45,length(L.xy));
            blocked=3.*softProbe(pos+d*along,z,r,horizon,.53*r).y;
        } else
#endif
        {
            float2 unit[6]={float2(1,0),float2(.5,.866),float2(-.5,.866),float2(-1,0),float2(-.5,-.866),float2(.5,-.866)};
            [unroll] for(int i=0;i<6;i++) {
                float2 offset=unit[i]*max(2.,1.35*r);
                occlusion+=softProbe(pos+offset,z,r,.50*r,.60*r).y;
            }
            [unroll] for(int j=0;j<3;j++) {
                float d=(1.25+.78*j)*r;
                float2 offset=d*along+(j-1)*.35*r*across;
                float horizon=d*max(.14,L.z)/max(.45,length(L.xy));
                blocked+=softProbe(pos+offset,z,r,horizon,.53*r).y;
            }
            ridge=softProbe(pos-along*max(3.,2.15*r),z,r,0,r).x-softProbe(pos+along*max(3.,2.15*r),z,r,0,r).x;
        }
        float trust=s.properties.y;
        float ao=1-.36*trust*occlusion/6;
        float keyVisibility=1-.55*trust*blocked/3;
        float diffuse=saturate((dot(N,L)+.14)/1.14);
        float bounced=saturate(dot(N,normalize(float3(-L.x*.8,-L.y*.55,.35))));
        float rough=saturate(dot(N,normalize(L+float3(0,0,1))));
        float spec=rough*rough;spec*=spec;spec*=spec;
        float backFill=.18*(1-smoothstep(-.35,.32,L.z))*(.35+.65*N.z);
        float micro=saturate(.075+.80*diffuse*keyVisibility+.13*N.z+.065*bounced+.10*trust*ridge+backFill);
        float3 pigment=s.hueAlpha.xyz;
        float3 dark=dye(pigment,float3(106,40,8),float3(10,43,118),float3(66,49,86));
        float3 light=dye(pigment,float3(255,215,45),float3(41,217,255),float3(180,146,184));
        float3 highlight=dye(pigment,float3(28,26,10),float3(17,26,20),float3(15,14,17));
        if (speedColour) {
            float3 tint=pooledSpeed(pigment);
            dark=.43*tint;light=1.12*tint;highlight=.083*tint+3.;
        }
        float3 col=lerp(dark,light,micro)*ao;
        col+=spec*keyVisibility*(.45+.55*s.properties.z)*highlight;
        bg=lerp(bg,col,s.hueAlpha.w);
    }
    uint3 c=(uint3)round(clamp(bg,0.,255.));
#ifdef RESIDENT_TRAILS
    // Store rows in OpenGL order for the viewer. CPU exports reverse them once.
    display[uint2(id.x,H-1-id.y)]=float4(float3(c)/255.,1.);
#else
    outputRGB[ix]=c.x|(c.y<<8)|(c.z<<16)|0xff000000;
#endif
}

