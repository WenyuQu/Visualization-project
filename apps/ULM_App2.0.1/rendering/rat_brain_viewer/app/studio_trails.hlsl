// The historical terms of the side-lighting material are additive. Draw a
// small quad at each real observation and blend its two full-precision moments.
// The sorted current heads and all lighting passes still use particle_light.hlsl.
struct Sample {
    float3 world;
    float radius;
    float4 opacity;
    float aligned;
    float code;
};
StructuredBuffer<Sample> observations : register(t0);
cbuffer View : register(b0) {
    float4 eye;             // centre and pixels per mm
    float4 residual;        // centre rounding residual and focal width
    float4 rightAxis, upAxis, depthAxis; // half extents in w
    float4 screen;          // width, height, detail, zoom
    float4 material;        // scale, radius cap, close focus width, single acquisition
    float4 closeView;       // radius correction and slab flag
};
cbuffer Batch : register(b1) { float ageWeight; };
struct Quad {
    float4 pos : SV_Position;
    nointerpolation float4 sphere : TEXCOORD0;
    nointerpolation float4 dye : TEXCOORD1;
};
Quad Project(uint vertex : SV_VertexID, uint id : SV_InstanceID) {
    Quad o=(Quad)0;
    o.pos=float4(-2,-2,0,1);
    Sample p=observations[id];
    precise float3 d=(p.world-eye.xyz)-residual.xyz;
    float3 q=float3(dot(d,rightAxis.xyz),dot(d,upAxis.xyz),dot(d,depthAxis.xyz));
    if(any(abs(q)>float3(rightAxis.w,upAxis.w,depthAxis.w))) return o;
    float u=q.z/residual.w;
    float f=1./(1.+u*u*u*u);
    float r=max(.68,min(p.radius*material.x,material.y))*(.82+.18*f);
    float active=p.opacity.x*(.065+.935*f)*lerp(p.opacity.z,1.,screen.z)*lerp(.12+.68*p.aligned,1.,screen.z);
    float ink=p.opacity.y*(.14+.86*f)*lerp(p.opacity.w,1.,screen.z)*lerp(.050+.43*p.aligned,1.,screen.z);
    uint tag=(uint)p.code, hue=tag&3;
    if (hue==2) { r*=.77; active*=.63; ink*=.48; }
    if (material.w>0) {
        r=max(r,(hue==2?2.1:2.6)*max(.80,screen.y/720.));
        active=max(active,(hue==2?.72:.90)*(.85+.15*f));
        ink=max(ink,(hue==2?.07:.14)*(.70+.30*f));
    }
    if(max(active,ink)<.016) return o;
    float zoom=screen.w;
    if(zoom>0) {
        float t=q.z/material.z;
        float sharp=closeView.y>0?lerp(f,1./(1.+t*t*t*t),zoom):f;
        float floorInk=.14-.055*zoom;
        ink*=(floorInk+(1.-floorInk)*sharp)/(.14+.86*f);
        r*=closeView.x*(.82+.18*sharp)/(.82+.18*f);
    }
    r=max(.63,.94*(1.-.16*zoom)*r);
    float2 center=screen.xy*.5+q.xy*float2(eye.w,-eye.w);
    float2 corner=float2(vertex&1,vertex>>1)*2.-1.;
    // Cover the entire analytic antialiasing rim, including raster grid rounding.
    float2 pixel=center+corner*(r+.51);
    o.pos=float4((pixel/screen.xy*2.-1.)*float2(1,-1),0,1);
    o.sphere=float4(center,q.z,r);
    float3 c=hue==0?float3(1,0,0):(hue==1?float3(0,1,0):float3(0,0,1));
    if(tag>=4) {
        uint code=(tag>>2)-1;
        float t=code?(code-1)/1000.:0;
        c=code?float3(1-t,t,0):float3(0,0,1);
    }
    o.dye=float4(c,ink*ageWeight*(hue==1?2.3:1.65));
    return o;
}
struct Contribution { float4 ink : SV_Target0; float4 moments : SV_Target1; };
Contribution Deposit(Quad input) {
    float2 offset=input.pos.xy-input.sphere.xy;
    float r=input.sphere.w;
    float weight=saturate(r+.5-length(offset))*input.dye.w;
    float2 uv=offset/max(.83,r);
    float nz=sqrt(saturate(1.-dot(uv,uv)));
    float z=input.sphere.z+nz*r/eye.w;
    Contribution c;
    c.ink=float4(input.dye.xyz,nz)*weight;
    c.moments=float4(uv,z,z*z)*weight;
    return c;
}
