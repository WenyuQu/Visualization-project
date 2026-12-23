// Original soft-light transfer function. The input is the same measured optical
// history, depth palette, Gaussian weights and ordered grains as the CPU path.
cbuffer View : register(b0) {
    uint W,H,NX,NY;
    float detail,gain;
    uint tilesX,modeFlags;
};
// Bit 0 selects trajectory speed. Bits 1 and 2 select Crisp and Vessel focus.
#define speedColour (modeFlags & 1u)
#define clearLook (modeFlags & 6u)
#define focusLook (modeFlags & 4u)
#ifdef GPU_EXPOSURE
RWStructuredBuffer<uint> exposure : register(u6);
#endif
struct Grain { float4 shape; float4 pigment; };
StructuredBuffer<float3> optical : register(t0);
StructuredBuffer<float> weights : register(t1); // radius, then centre and positive half-kernel
StructuredBuffer<Grain> grains : register(t2);
StructuredBuffer<uint> bins : register(t3);
StructuredBuffer<uint> indices : register(t4);
StructuredBuffer<float3> palette : register(t5);

RWStructuredBuffer<float3> raw : register(u0);        // 7 layers and their sum
RWStructuredBuffer<float3> horizontal : register(u1);
RWStructuredBuffer<float3> blurred : register(u2);    // 7 fine, 7 broad, one fog
RWStructuredBuffer<float3> baseRGB : register(u3);
RWStructuredBuffer<float> reach : register(u4);
RWStructuredBuffer<uint> outputRGB : register(u5);

#ifdef SPARSE_LAYERS
// A tile flag records any nonzero input, with no intensity threshold. The two
// strip tables follow it. Each pass writes every flag before the next pass reads
// it, so an empty strip can leave its old pixels untouched, even after a pan.
RWStructuredBuffer<uint> occupied : register(u7);
groupshared uint layers;
uint tileCols() {return (NX+15)/16;}
uint rowCols() {return (NX+63)/64;}
uint rowCount() {return (NY+3)/4;}
uint colCols() {return (NX+3)/4;}
uint colCount() {return (NY+63)/64;}
uint rowFlag(uint k,uint x,uint y) {
    return tileCols()*((NY+15)/16)+(k*rowCount()+y)*rowCols()+x;
}
uint colFlag(uint k,uint x,uint y) {
    return rowFlag(15,0,0)+(k*colCount()+y)*colCols()+x;
}
float3 measured(uint k,uint i) {
    uint a=3*(k*NX*NY+i);
    return asfloat(uint3(exposure[a],exposure[a+1],exposure[a+2]))*gain;
}
[numthreads(16,16,1)]
void Prepare(uint3 p:SV_DispatchThreadID,uint3 g:SV_GroupID,uint t:SV_GroupIndex) {
    if (!t) layers=0;
    GroupMemoryBarrierWithGroupSync();
    if (p.x<NX && p.y<NY) {
        uint i=p.y*NX+p.x, bits=0;
        float3 sum=0;
        [unroll] for(uint k=0;k<7;k++) {
            float3 val=measured(k,i);
            if (any(val!=0)) bits|=1u<<k;
            sum+=val;
        }
        raw[i]=sum;
        if (bits) InterlockedOr(layers,bits|128u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (!t) occupied[g.y*tileCols()+g.x]=layers;
}
#else
[numthreads(16,16,1)]
void Prepare(uint3 p:SV_DispatchThreadID) {
    if (p.x>=NX || p.y>=NY) return;
    uint cells=NX*NY, index=p.y*NX+p.x; float3 sum=0;
    [unroll] for(uint k=0;k<7;k++) {
#ifdef GPU_EXPOSURE
        uint i=3*(k*cells+index);
        float3 val=asfloat(uint3(exposure[i],exposure[i+1],exposure[i+2]))*gain;
#else
        float3 val=max(0,optical[k*cells+index])*gain;
#endif
        raw[k*cells+index]=val;sum+=val;
    }
    raw[7*cells+index]=sum;
}

#endif

// A strip per workgroup. The original widest kernel has radius 112.
// Loading the halo once per strip also gives exact zero padding at the borders.
groupshared float3 strip[4*(64+224)];

[numthreads(64,4,1)]
void Horizontal(uint3 p:SV_DispatchThreadID,uint3 t:SV_GroupThreadID,uint3 g:SV_GroupID) {
    uint plane=g.z, start=plane*114, radius=(uint)weights[start], length=64+2*radius;
    uint original=(plane==14?7:plane%7), row=t.y*length;
#ifdef SPARSE_LAYERS
    // Include the entire Gaussian halo on both sides, also at partial edge tiles.
    uint left=(uint)max(0,(int)(g.x*64)-(int)radius)/16;
    uint right=min(NX-1,g.x*64+63+radius)/16;
    uint mask=0;
    for(uint tx=left;tx<=right;tx++) mask|=occupied[(g.y/4)*tileCols()+tx];
    bool live=(mask&(1u<<original))!=0;
    if (!t.x && !t.y) occupied[rowFlag(plane,g.x,g.y)]=live;
    if (!live) length=0;
#endif
    for(uint k=t.x;k<length;k+=64) {
        int x=(int)(g.x*64+k)-(int)radius;
#ifdef SPARSE_LAYERS
        float3 value=0;
        if (x>=0 && x<(int)NX && p.y<NY) {
            uint i=p.y*NX+x;
            [branch] if (original==7) value=raw[i];
            else value=measured(original,i);
        }
        strip[row+k]=value;
#else
        strip[row+k]=(x>=0 && x<(int)NX && p.y<NY) ? raw[(original*NY+p.y)*NX+x] : 0;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if (!length || p.x>=NX || p.y>=NY) return;
    uint middle=row+radius+t.x;
    float3 sum=weights[start+1]*strip[middle];
    [loop] for(uint j=1;j<=radius;j++)
        sum+=weights[start+1+j]*(strip[middle-j]+strip[middle+j]);
    horizontal[(plane*NY+p.y)*NX+p.x]=sum;
}

[numthreads(4,64,1)]
void Vertical(uint3 p:SV_DispatchThreadID,uint3 t:SV_GroupThreadID,uint3 g:SV_GroupID) {
    uint plane=g.z,start=plane*114,radius=(uint)weights[start],length=64+2*radius,row=t.x*length;
#ifdef SPARSE_LAYERS
    // Each lane checks only the rows it loads. The shared flag includes the
    // halo, even when only its very last input touches a nonempty strip.
    if (!t.x && !t.y) layers=0;
    GroupMemoryBarrierWithGroupSync();
    bool hit=false;
#endif
    for(uint k=t.y;k<length;k+=64) {
        int y=(int)(g.y*64+k)-(int)radius;
        bool valid=y>=0 && y<(int)NY && p.x<NX;
#ifdef SPARSE_LAYERS
        if (valid) valid=occupied[rowFlag(plane,g.x/16,(uint)y/4)]!=0;
        hit=hit || valid;
#endif
        float3 value=0;
        [branch] if (valid) value=horizontal[(plane*NY+y)*NX+p.x];
        strip[row+k]=value;
    }
#ifdef SPARSE_LAYERS
    if (hit) InterlockedOr(layers,1u);
#endif
    GroupMemoryBarrierWithGroupSync();
#ifdef SPARSE_LAYERS
    if (!t.x && !t.y) occupied[colFlag(plane,g.x,g.y)]=layers;
    if (!layers) return;
#endif
    if (!length || p.x>=NX || p.y>=NY) return;
    uint middle=row+radius+t.y;
    float3 sum=weights[start+1]*strip[middle];
    [loop] for(uint j=1;j<=radius;j++)
        sum+=weights[start+1+j]*(strip[middle-j]+strip[middle+j]);
    blurred[(plane*NY+p.y)*NX+p.x]=sum;
}

float3 channelWeights() {
    return speedColour ? float3(1,1,1) : float3(1,1.45,.43);
}
float3 sampleLayer(uint plane,uint i) {
#ifdef SPARSE_LAYERS
    [branch] if (!occupied[colFlag(plane,(i%NX)/4,(i/NX)/64)]) return 0;
#endif
    return blurred[plane*NX*NY+i];
}
float gradient(uint plane,uint left,uint right,uint above,uint below) {
    float3 changes=.6*(sampleLayer(plane,right)-sampleLayer(plane,left))+
                   .8*(sampleLayer(plane,below)-sampleLayer(plane,above));
    return dot(changes,channelWeights());
}
float3 mixture(float3 weights3,uint start) {
    return weights3.x*palette[start]+weights3.y*palette[start+1]+weights3.z*palette[start+2];
}

[numthreads(16,16,1)]
void Material(uint3 p:SV_DispatchThreadID) {
    if (p.x>=NX || p.y>=NY) return;
    uint cells=NX*NY, idx=p.y*NX+p.x;
    uint left=idx-(p.x>0?1:0),right=idx+(p.x+1<NX?1:0);
    uint above=idx-(p.y>0?NX:0),below=idx+(p.y+1<NY?NX:0);
    float3 fog=1-exp(-float3(35,45,35)*sampleLayer(14,idx));
    float2 uv=2*(p.xy+.5)/float2(NX,NY)-1;
    float vignette=1-.12*dot(uv,uv);
    float ambience=clearLook ? .055+.075*detail : .48+.52*detail;
    float3 background=focusLook ? float3(9,10,21)+detail*float3(10,4,13)
                                : float3(12,9,27)+detail*float3(21,8,37);
    float3 haze=focusLook ? float3(5*fog.x+3*fog.z,3*fog.y,6*fog.y+5*fog.z)
                          : ambience*(fog.x*float3(102,34,84)+fog.y*float3(40,46,125)+fog.z*float3(63,27,73));
    float3 rgb=(background+haze)*vignette;
    if (speedColour) {
        float3 moments=sampleLayer(14,idx);
        float amount=1-exp(-35*dot(moments,float3(1,1,1)));
        rgb=(background+(focusLook?.03:.42*ambience)*pooledSpeed(moments)*amount)*vignette;
    }
    float3 channelWeight=channelWeights();
    float trans[7];
    [loop] for(uint k=0;k<7;k++) {
        uint finePlane=k, broadPlane=k+7;
        float3 m=sampleLayer(broadPlane,idx)*channelWeight;
        float mass=dot(m,float3(1,1,1)), fm=dot(sampleLayer(finePlane,idx),channelWeight);
        float3 planeLens=palette[15+k];
        float2 lens=float2(planeLens.x,clearLook ? planeLens.z : planeLens.y);
        float broadWeight=clearLook ? .44 : .66;
        float alpha=(1-exp(-29*(broadWeight*mass+(1-broadWeight)*fm)))*(.72+.27*lens.x);
        if (focusLook) {
            float density=26*(.49*mass+.51*fm);
            alpha=(1-exp(-density))*(.14+.86*density/(density+.22))*(.71+.29*lens.x);
        }
        trans[k]=1-alpha;
        if (alpha<.0001) continue;
        float ridge=tanh(85*gradient(broadPlane,left,right,above,below)/(1+31*mass));
        float bumps=tanh(29*gradient(finePlane,left,right,above,below)/(1+24*fm));
        float contrast=clamp((fm-mass)/(mass+.014),-.8,1.6);
        float shade=clamp(.45+.30*ridge+.20*(1-exp(-18*mass))+lens.x*(.15*contrast+.27*bumps),.05,1.);
        if (focusLook)
            shade=clamp(.58+.23*ridge+.13*(1-exp(-18*mass))+lens.x*(.12*contrast+.21*bumps),.10,1.);
        if (clearLook) m=.40*m+.60*sampleLayer(finePlane,idx)*channelWeight;
        float3 value;
        if (speedColour) {
            float3 pigment=pooledSpeed(m);
            value=lerp(pigment*(.42+.71*shade),pigment*.84+float3(8,8,13),lens.y);
        } else {
            m*=sqrt(m);
            if (detail<.95) m*=detail+(1-detail)*m/max(1.e-15,max(m.x,max(m.y,m.z)));
            m/=max(1.e-15,dot(m,float3(1,1,1)));
            value=lerp(lerp(mixture(m,0),mixture(m,3),shade),mixture(m,6),lens.y);
        }
        rgb=lerp(rgb,value,alpha);
    }
    baseRGB[idx]=rgb;
    float remaining=1;
    [unroll] for(int k=6;k>=0;k--) {
        reach[k*cells+idx]=remaining;
        remaining*=trans[k];
    }
}

[numthreads(16,16,1)]
void Composite(uint3 p:SV_DispatchThreadID) {
    if (p.x>=W || p.y>=H) return;
    float2 pixel=p.xy+.5;
    float2 samplePos=clamp(pixel*float2(NX,NY)/float2(W,H)-.5,0,float2(NX-1,NY-1));
    uint2 tl=(uint2)samplePos,br=min(tl+1,uint2(NX-1,NY-1));
    float2 fracPos=samplePos-tl;
    float3 rgb=lerp(lerp(baseRGB[tl.y*NX+tl.x],baseRGB[tl.y*NX+br.x],fracPos.x),
                    lerp(baseRGB[br.y*NX+tl.x],baseRGB[br.y*NX+br.x],fracPos.x),fracPos.y);
    uint tile=(p.y/16)*tilesX+p.x/16;
    [loop] for(uint i=bins[tile];i<bins[tile+1];i++) {
        Grain grain=grains[indices[i]];
        float blur=grain.shape.z, radius=grain.shape.w;
        float2 uv=(pixel-grain.shape.xy)/radius;
        float q=dot(uv,uv);
        if(q>=1) continue;
        uint tag=(uint)grain.pigment.y,layer=(tag>>2)&7,hue=tag&3;
        float alpha=max(grain.pigment.w,grain.pigment.x*reach[layer*NX*NY+(uint)grain.pigment.z]);
        if(alpha<.014) continue;
        float nz=sqrt(1-q);
        float shade=.10+.89*max(0,dot(float3(uv,nz),float3(-.47,-.58,.61)));
        alpha*=min(1,(1-sqrt(q))*radius/(.65+radius*blur*.46))*(1-blur*q*.63);
        if(tag&32) alpha*=.67+.33*nz;
        float3 value=lerp(lerp(palette[9+hue],palette[12+hue],shade),palette[6+hue],.32*blur);
        if (speedColour) {
#ifdef GPU_EXPOSURE
            float fraction=2*frac(grain.pigment.y);
            float3 pigment=clearLook ? (fraction>1 ? unknownRGB : speedRamp(fraction)) : speedDye(tag>>6);
#else
            float3 pigment=speedDye(tag>>6);
#endif
            value=lerp(pigment*(.47+.69*shade),pigment*.84+float3(8,8,13),.32*blur);
        }
        rgb=lerp(rgb,value,alpha);
    }
    uint3 color=(uint3)clamp(rgb,0,255);
    outputRGB[p.y*W+p.x]=color.x|(color.y<<8)|(color.z<<16)|0xff000000;
}
