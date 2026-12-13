// Stable, least-significant-digit radix sort for the full transparent exposure.
// Only the key and point index move between passes. A 256-lane block contains
// eight 32-bit masks per digit, so ranks do not depend on wave size or scheduling.
cbuffer SortPass : register(b2) {
    uint pointCount, blockCount, shiftBits, blocksPerRow;
};
StructuredBuffer<uint2> inputKeys : register(t5);
RWStructuredBuffer<uint2> outputKeys : register(u1);
RWStructuredBuffer<Sample> exposure : register(u2);
RWStructuredBuffer<uint> offsets : register(u3);

// Positive camera depth faces the eye. Flip the IEEE sign order and reverse
// negative magnitudes to obtain unsigned keys increasing from far to near.
[numthreads(256,1,1)]
void MakeKeys(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint i=(group.x+blocksPerRow*group.y)*256+lane;
    if(i>=frameCount)return;
    Sample p=points[i];
    uint id=firstPoint+i;
    precise float3 d=(p.world-target.xyz)-residual.xyz;
    float z=dot(d,depthAxis.xyz);
    uint bits=z==0.?0u:asuint(z);
    uint key=bits^((bits>>31)!=0?0xffffffffu:0x80000000u);
    outputKeys[id]=uint2(key,id);
    p.spare=head>0.?-weight:weight;
    exposure[id]=p;
}

groupshared uint scratch[256];
[numthreads(256,1,1)]
void CountDigits(uint3 group : SV_GroupID,uint lane : SV_GroupIndex) {
    uint block=group.x+blocksPerRow*group.y;
    if(lane<16)scratch[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    uint i=block*256+lane;
    if(i<pointCount)InterlockedAdd(scratch[(inputKeys[i].x>>shiftBits)&15],1);
    GroupMemoryBarrierWithGroupSync();
    if(lane<16 && block<blockCount)offsets[lane*blockCount+block]=scratch[lane];
}

// One group per digit. Each thread scans a contiguous range of block counts.
// Prefix the range totals in shared memory, then offset each local scan.
[numthreads(256,1,1)]
void PrefixDigits(uint3 group : SV_GroupID,uint lane : SV_GroupIndex) {
    uint start=group.x*blockCount;
    uint lo=start+(lane*blockCount)/256;
    uint hi=start+((lane+1)*blockCount)/256;
    uint sum=0;
    for(uint i=lo;i<hi;++i)sum+=offsets[i];
    scratch[lane]=sum;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint stride=1;stride<256;stride*=2) {
        uint prior=scratch[lane>=stride?lane-stride:0];
        GroupMemoryBarrierWithGroupSync();
        if(lane>=stride)scratch[lane]+=prior;
        GroupMemoryBarrierWithGroupSync();
    }
    uint base=scratch[lane]-sum;
    if(lane==255)offsets[16*blockCount+group.x]=scratch[lane];
    for(uint j=lo;j<hi;++j) {
        uint count=offsets[j];
        offsets[j]=base;
        base+=count;
    }
}

[numthreads(256,1,1)]
void ScatterDigits(uint3 group : SV_GroupID,uint lane : SV_GroupIndex) {
    uint block=group.x+blocksPerRow*group.y;
    uint i=block*256+lane;
    uint2 item=i<pointCount?inputKeys[i]:uint2(0,0);
    uint digit=(item.x>>shiftBits)&15;
    uint word=lane/32;
    uint bit=1u<<(lane%32);
    if(lane<128)scratch[lane]=0;
    if(lane<16 && block<blockCount) {
        uint base=offsets[lane*blockCount+block];
        [unroll] for(uint d=0;d<16;++d)
            if(d<lane)base+=offsets[16*blockCount+d];
        scratch[128+lane]=base;
    }
    GroupMemoryBarrierWithGroupSync();
    if(i<pointCount)InterlockedOr(scratch[8*digit+word],bit);
    GroupMemoryBarrierWithGroupSync();
    if(i>=pointCount)return;
    uint rank=countbits(scratch[8*digit+word]&(bit-1u));
    [unroll] for(uint j=0;j<8;++j)
        if(j<word)rank+=countbits(scratch[8*digit+j]);
    outputKeys[scratch[128+digit]+rank]=item;
}
