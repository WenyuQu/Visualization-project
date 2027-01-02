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
    float4 screen;       // width, height, depth effect strength, performance preview
    float4 material;     // detail weight, radius cap, single-file minimum radius, cutaway strength
    float4 windowMM;     // projected focus xy, inner radius and protected depth
    float4 tangent;      // projected unit tangent xy, inverse elongation and slope
};
cbuffer Batch : register(b1) { float weight, head; uint firstPoint, frameCount; };
#ifdef SORTED_EXPOSURE
StructuredBuffer<uint2> drawOrder : register(t4);
#endif
struct Quad {
    float4 pos : SV_Position;
    nointerpolation float4 disc : TEXCOORD0;
    nointerpolation float4 lit : TEXCOORD1;
    nointerpolation float3 shadow : TEXCOORD2;
    nointerpolation float3 layers : TEXCOORD3;
    nointerpolation float softness : TEXCOORD4;
};
static const float3 key[3]={float3(1.05,.835,.205),float3(.065,.73,1.07),float3(.745,.647,.780)};
static const float3 shade[3]={float3(.72,.39,.062),float3(.032,.22,.62),float3(.35,.30,.39)};
static const float gain[3]={.82,1.38,1.32};
Quad Project(uint vertex : SV_VertexID, uint id : SV_InstanceID) {
    Quad o=(Quad)0;
    o.pos=float4(-2,-2,0,1);
    // The optical response may be flat after Esc. The physical order still
    // comes from the original camera-space depths of all 28 frames.
#ifdef SORTED_EXPOSURE
    Sample p=points[drawOrder[id].y];
    float fade=abs(p.spare);
    float current=p.spare<0.?1.:0.;
#else
    // The preceding DLL can still be resident in an open viewer during an update.
    Sample p=points[id];
    float fade=weight, current=head;
#endif
    precise float3 d=(p.world-target.xyz)-residual.xyz;
    float z=dot(d,depthAxis.xyz);
    if(depthAxis.w>0 && abs(z)>depthAxis.w)return o;
    float2 xy=float2(dot(d,rightAxis.xyz),dot(d,upAxis.xyz));
    float2 uv=.5+target.w*xy/screen.xy;
    // A blurred footprint may overlap the viewport even if its centre is outside.
    // Cull only beyond the largest possible close-up quad so panning stays smooth.
    // Limit the footprint of distant defocused dots only in a live preview.
    float limit=(screen.w > .5 ? .018 : .029)*screen.y;
    float margin=material.x>0. ? max(1.46*material.y,material.z)+limit+2. : 0.;
    if(any(uv*screen.xy < -margin) || any((uv-1.)*screen.xy > margin))return o;
    // Remove a hidden foreground sample before it reaches any layer.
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
    // Keep the physical depth for slicing and the local cutaway above.
    // With focus cleared, all visible samples get the same sharp response.
#ifdef CLEAR_LENS
    z=0.;
#else
    z *= screen.z;
#endif
    // Resolve every layer at display resolution. Positive z faces the eye.
    // A blend in world depth keeps the layers continuous as the camera turns.
    float depth=abs(z)*residual.w;
    float nearLayer=smoothstep(.15,.62,z);
    float back=smoothstep(.20,.66,-z*residual.w);
    float front=.87*nearLayer*material.x;
    o.layers=float3(1.-front-back,front,back);
    float f=depth/.38; f=f*f*f;
    float focus=1./(1.+f*f);
    float2 centre=uv*screen.xy;
    float r=max(.68,min(p.radius*target.w,material.y))*1.275*lerp(1.,1.14,current);
    r=max(material.z,r);
    // Keep subpixel dots visible. Resolved trails sit just inside the head.
    float detail=smoothstep(1.15,3.25,r);
    float zoom=max(0.,r-1.)/1.38;
    float radius=r*lerp(1.,lerp(.5,.56,current),zoom*zoom/(1.+zoom*zoom));
    float feather=lerp(.72,max(.98,.00048*screen.y),detail);
    // Leave a sharp band around the selected depth. Outside it, the circle of
    // confusion grows with axial distance and magnification in the current view.
    // Below a 4 mm field height the sharp band is +/-0.13 mm. The overview
    // keeps its original feather and fades in the aperture as the field narrows.
    float rim=clamp(.68*radius,feather,max(1.95,.00165*screen.y));
    feather=lerp(feather,rim,back*(1.-material.x));
    float flux=1.;
    if(material.x>0. && depth>.13) {
        float gap=depth-.13;
        float magnification=target.w/screen.y;
        float aperture=lerp(.025,.046,smoothstep(.25,.94,magnification))*target.w;
        float defocus=gap*rsqrt(.90+gap*gap)*material.x;
        float blur=defocus*aperture*limit*rsqrt(aperture*aperture+limit*limit);
        float base=feather;
        feather=sqrt(base*base+blur*blur);
        float inner=max(0.,radius-feather);
        float outer=radius+feather;
        // The integral of the cubic coverage is pi times (midpoint^2 + width^2/20).
        // Spread the light of a defocused sample without turning dense trails opaque.
        float area=.25*(inner+outer)*(inner+outer)+.05*(outer-inner)*(outer-inner);
        float ratio=saturate((radius*radius+.2*base*base)/area);
        // Keep isolated samples legible in single-file and sparse selections.
        flux=lerp(ratio,max(.5,ratio),upAxis.w);
        o.softness=blur*blur/(radius*radius+blur*blur);
    }
    float2 corner=float2(vertex&1,vertex>>1)*2.-1.;
    float2 pixel=centre+corner*(radius+feather);
    o.pos=float4((pixel/screen.xy*2.-1.)*float2(1,-1),0,1);
    o.disc=float4(centre,radius,feather);
    uint hue=uint(p.hue);
    float3 lightDir=-.515*rightAxis.xyz+.766*upAxis.xyz+.375*depthAxis.xyz;
    float L=clamp(.92+.52*dot(p.normal,lightDir),.48,1.21);
    float conf=smoothstep(.021,.701,p.visibility);
    float visibility=max(p.visibility,upAxis.w);
    float alpha=saturate((.054+.946*pow(visibility,.83))*fade*(1.38+.35*conf));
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
    // Only the direction or branch label selects the pigment. Depth and support affect visibility.
    float3 colour=key[hue];
    float3 dark=shade[hue];
    if(speed) {
        colour=speedDye(uint(p.speed))/255.;
        dark=colour*.47;
    }
    o.lit=float4(colour*L,alpha*flux*lerp(1.,lerp(.8,1.,current),detail));
    o.shadow=dark*L;
    return o;
}
struct Layers {
    float4 main : SV_Target0;
#ifndef CLEAR_LENS
    float4 front : SV_Target1;
    float4 back : SV_Target2;
#endif
};
Layers Deposit(Quad q) {
    float2 delta=(q.pos.xy-q.disc.xy)*float2(1,-1);
    float d=length(delta);
    float r=q.disc.z;
    clip(r+q.disc.w-d);
    float coverage=1.-smoothstep(max(0.,r-q.disc.w),r+q.disc.w,d);
    float2 v=delta/r;
    float mag=saturate(dot(v,v));
    // A broad diffuse gradient gives each dot a readable edge without a glint.
    float diffuse=saturate(.84-.285*mag-.10*v.x-.15*v.y);
    float3 rgb=lerp(q.shadow,q.lit.rgb,lerp(diffuse,.705,q.softness));
    float3 alpha=q.layers*(coverage*q.lit.a);
    Layers o;
    o.main=float4(rgb,alpha.x);
#ifndef CLEAR_LENS
    o.front=float4(rgb,alpha.y);
    o.back=float4(rgb,alpha.z);
#endif
    return o;
}

Texture2D<float4> focalImage : register(t1);
Texture2D<float4> foreground : register(t2);
Texture2D<float4> background : register(t3);
RWTexture2D<float4> outputImage : register(u0);

[numthreads(16,16,1)]
void Compose(uint3 id : SV_DispatchThreadID) {
    if(any(id.xy>=screen.xy))return;
    float3 rgb=float3(.045,.021,.124);
    // Composite premultiplied colour at the same pixel in all three planes.
    float4 centre=focalImage[id.xy];
#ifndef CLEAR_LENS
    float4 back=background[id.xy];
    float4 front=foreground[id.xy];
    rgb=rgb*(1.-.64*back.a)+.64*back.rgb;
#endif
    rgb=rgb*(1.-centre.a)+centre.rgb;
#ifndef CLEAR_LENS
    rgb=rgb*(1.-.82*front.a)+.82*front.rgb;
#endif
    rgb*=1.14;
    rgb=min(rgb,.902)+.098*(1.-exp(-max(0.,rgb-.902)/.112));
    outputImage[id.xy]=float4(saturate(rgb),1.);
}
