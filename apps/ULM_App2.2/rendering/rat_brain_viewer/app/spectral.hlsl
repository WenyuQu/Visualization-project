// Match spectral_flow.project_sample. The target runs bottom to top for OpenGL.
struct Sample { float3 world; float detail_gain; float3 rgb; float wide_gain; };
StructuredBuffer<Sample> points : register(t0);
cbuffer View : register(b0) {
    float4 target;       // orbit centre and pixels per mm at that plane
    float4 residual;     // centre rounding error and optional focus width
    float4 rightAxis;    // w = eye distance
    float4 upAxis;       // w = signed offset of the focus and slice
    float4 depthAxis;    // points towards the eye, w = slice half-depth or zero
    float4 screen;       // width, height, radius at the target, radius limit
    float4 material;     // near, far, relative magnification, orthographic flag
};
cbuffer Batch : register(b1) { float weight,head; };
struct Quad {
    float4 pos : SV_Position;
    nointerpolation float3 disc : TEXCOORD0;
    nointerpolation float4 dye : TEXCOORD1;
};
Quad Project(uint vertex : SV_VertexID,uint id : SV_InstanceID) {
    Quad o=(Quad)0;
    o.pos=float4(-2,-2,0,1);
    Sample p=points[id];
    precise float3 d=(p.world-target.xyz)-residual.xyz;
    float z=dot(d,depthAxis.xyz);
    float depth=rightAxis.w-z;
    float offset=z-upAxis.w;
    bool parallelView = material.w > 0.;
    if ((!parallelView && (depth<=material.x || depth>=material.y)) ||
        (depthAxis.w>0 && abs(offset)>depthAxis.w)) return o;
    float ratio = parallelView ? 1. : rightAxis.w/depth;
    float2 center=.5*screen.xy+(target.w*ratio)*float2(dot(d,rightAxis.xyz),dot(d,upAxis.xyz));
    if(any(abs(center-.5*screen.xy)>.5*screen.xy+screen.w+.51))return o;
    float scale=.58+.43*p.wide_gain+.25*p.detail_gain;
    float raw=screen.z*ratio*scale*(1.+.25*head);
    float extra=max(0.,raw-.6*screen.w);
    float r=min(raw,.6*screen.w)+extra/(1.+extra/(.4*screen.w));
    float detail=smoothstep(1.,6.,material.z*ratio);
    float gain=lerp(p.wide_gain,p.detail_gain,detail);
    float focus=1.;
    if(residual.w>0) {
        float t=abs(offset)/residual.w;
        focus=1./(1.+t*t*t);
    }
    float opacity=weight*(.018+.982*pow(gain,1.32))*lerp(.12,1.,focus);
    float3 colour=lerp(p.rgb,1.,.10*head)*lerp(.72,1.,focus);
    float2 corner=float2(vertex&1,vertex>>1)*2.-1.;
    float2 pixel=center+corner*(r+.51);
    o.pos=float4((pixel/screen.xy*2.-1.)*float2(1,-1),0,1);
    o.disc=float3(center,r);
    o.dye=float4(colour,opacity);
    return o;
}
float4 Deposit(Quad q) : SV_Target {
    float r=q.disc.z;
    float a=saturate(r+.5-length(q.pos.xy-q.disc.xy));
    // Keep edges soft over one pixel and attenuate subpixel discs.
    a=a*a*(3.-2.*a);
    if(r<.5)a*=4.*r*r;
    return float4(q.dye.rgb,q.dye.a*a);
}
