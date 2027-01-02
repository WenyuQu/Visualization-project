float3 speedRamp(float t) {
    [unroll] for (uint i=1;i<5;i++) {
        if (t<=speedStops[i]) return lerp(speedRGB[i-1],speedRGB[i],
            saturate((t-speedStops[i-1])/(speedStops[i]-speedStops[i-1])));
    }
    return speedRGB[4];
}
float3 speedDye(uint code) {
    return code ? speedRamp((code-1)/1000.) : unknownRGB;
}
// The three channels hold complementary speed weights and separate unknown mass.
float3 pooledSpeed(float3 m) {
    float known=m.x+m.y;
    return lerp(speedRamp(m.y/max(1.e-12,known)),unknownRGB,m.z/max(1.e-12,known+m.z));
}
