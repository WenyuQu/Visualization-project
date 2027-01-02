// Optical history for Original soft light, Vessel focus and Crisp. Each stored row is a measured
// observation, except for the temporary interpolated heads of the current frame.
struct Observation {
    float3 position;
    float strength;
    float3 previous;
    float farStrength;
    float visibility;
    float tag;
    float speedFraction;
};
StructuredBuffer<Observation> observations : register(t6);
StructuredBuffer<uint2> selected : register(t7);
cbuffer Camera : register(b1) {
    float4 eye, residual;
    float4 rightAxis, upAxis, depthAxis;  // w holds the physical half-extent
    float focusWidth;
    float3 cameraPadding;
};
cbuffer Frame : register(b2) {
    uint count, groupsX;
    float frameWeight;
    uint indexed;
};

float3 projectWorld(float3 p) {
    precise float3 delta=(p-eye.xyz)-residual.xyz;
    return float3(dot(delta,rightAxis.xyz),dot(delta,upAxis.xyz),dot(delta,depthAxis.xyz));
}
void addExposure(uint address,float value) {
    if (value==0) return;
    uint expected=exposure[address];
    [allow_uav_condition] for (;;) {
        uint old;
        InterlockedCompareExchange(exposure[address],expected,asuint(asfloat(expected)+value),old);
        if (old==expected) break;
        expected=old;
    }
}
void splat(uint plane,float2 xy,uint hue,float fraction,float mass) {
    int2 lo=(int2)floor(xy);
    float2 t=xy-lo;
    [unroll] for(int y=0;y<2;y++) {
        [unroll] for(int x=0;x<2;x++) {
            int2 p=lo+int2(x,y);
            if (any(p<0) || p.x>=(int)NX || p.y>=(int)NY) continue;
            uint idx=3*((plane*NY+p.y)*NX+p.x);
            float amount=mass*(y?t.y:1-t.y)*(x?t.x:1-t.x);
            if (!speedColour) addExposure(idx+hue,amount);
            else if (fraction<0) addExposure(idx+2,amount);
            else {
                addExposure(idx,amount*(1-fraction));
                addExposure(idx+1,amount*fraction);
            }
        }
    }
}

[numthreads(256,1,1)]
void DepositLayer(uint3 tid:SV_DispatchThreadID) {
    uint i=tid.x+tid.y*groupsX*256;
    if (i>=count) return;
    uint2 item=uint2(i,1);
    if(indexed) item=selected[i];
    Observation pt=observations[item.x];
    float3 q=projectWorld(pt.position);
    float3 bounds=float3(rightAxis.w,upAxis.w,depthAxis.w);
    if (!indexed && any(abs(q)>bounds)) return;
    uint tag=(uint)pt.tag,hue=tag&3;
    float mass=pt.strength*lerp(pt.farStrength,1,detail)*frameWeight;
    if (focusLook) {
        if (pt.visibility<.014) return;
        float offset=q.z/focusWidth, square=offset*offset;
        mass*=pt.visibility*(.15+.85/(1+square*square));
    }
    if (speedColour) mass*=hue==1 ? 1.45 : (hue==2 ? .43 : 1);
    uint plane=item.y>>3;
    if (!indexed) {
        [unroll] for(uint k=0;k<6;k++) if(q.z/bounds.z>=depthEdges[k]) plane++;
    }
    float2 scale=float2(NX,-(float)NY)/(2*bounds.xy);
    float2 xy=float2(NX,NY)*.5+q.xy*scale-.5;
    uint steps=item.y&7u;
    if (steps>1) {
        float2 shift=(q.xy-projectWorld(pt.previous).xy)*scale;
        float shutter=clearLook ? min(.20,2/max(.01,length(shift))) : min(.58,6.25/max(.01,length(shift)));
        [loop] for(uint j=0;j<steps;j++)
            splat(plane,xy-shift*(j*shutter/(steps-1)),hue,pt.speedFraction,mass/steps);
        return;
    }
    splat(plane,xy,hue,pt.speedFraction,mass);
}
