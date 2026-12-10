// Thin Windows D3D11 compute host. Both adapters execute the identical HLSL.
#include "compute_d3d11.h"

struct Params {
    UINT w,h,tilesX,quarterW;
    float retain,ppm,detail,radius,light[4];
};
static_assert(sizeof(Params)==48,"constant buffer layout");

class Lights : private ComputeDevice {
    ComPtr<ID3D11ComputeShader> raster,reduce,shade;
    ComPtr<ID3D11Buffer> params,staging;
    std::array<Storage,3> input;
    std::array<Storage,4> output;
    UINT width=0,height=0;
    void resize(UINT w,UINT h) {
        if (width==w&&height==h)return;
        if (!w||!h||w>8192||h>8192)throw std::runtime_error("Unsupported target dimensions");
        UINT cells=w*h;
        output[0].allocate(dev.Get(),cells,32,false);
        output[1].allocate(dev.Get(),cells,48,false);
        output[2].allocate(dev.Get(),((w+3)/4)*((h+3)/4),32,false);
        output[3].allocate(dev.Get(),cells,4,false);
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth=cells*4;desc.Usage=D3D11_USAGE_STAGING;desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        check(dev->CreateBuffer(&desc,nullptr,staging.ReleaseAndGetAddressOf()),"allocate readback");
        width=w;height=h;
    }
public:
    using ComputeDevice::label;
    Lights(bool warp,const char* source) {
        bindDevice(warp);
        compile(source,"Raster",raster);compile(source,"Reduce",reduce);compile(source,"Light",shade);
        D3D11_BUFFER_DESC d{};d.ByteWidth=sizeof(Params);d.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        check(dev->CreateBuffer(&d,nullptr,&params),"allocate view constants");
    }
    void render(const Params& c,bool geometry,const float* pts,UINT np,const UINT* bins,const UINT* ids,
                UINT ni,UINT* rgba) {
        resize(c.w,c.h);
        if (geometry) {
            upload(input[0],np,32,pts);
            upload(input[1],c.tilesX*((c.h+15)/16)+1,4,bins);
            upload(input[2],ni,4,ids);
        }
        ctx->UpdateSubresource(params.Get(),0,nullptr,&c,0,0);
        ID3D11Buffer* cb[]={params.Get()};ctx->CSSetConstantBuffers(0,1,cb);
        ID3D11ShaderResourceView* ins[]={input[0].srv.Get(),input[1].srv.Get(),input[2].srv.Get()};
        ID3D11UnorderedAccessView* outs[]={output[0].uav.Get(),output[1].uav.Get(),output[2].uav.Get(),output[3].uav.Get()};
        ctx->CSSetShaderResources(0,3,ins);ctx->CSSetUnorderedAccessViews(0,4,outs,nullptr);
        if (geometry) {
            ctx->CSSetShader(raster.Get(),nullptr,0);ctx->Dispatch(c.tilesX,(c.h+15)/16,1);
            ctx->CSSetShader(reduce.Get(),nullptr,0);ctx->Dispatch((c.w+31)/32,(c.h+31)/32,1);
        }
        ctx->CSSetShader(shade.Get(),nullptr,0);ctx->Dispatch(c.tilesX,(c.h+15)/16,1);
        ID3D11UnorderedAccessView* emptyOut[4]={};ID3D11ShaderResourceView* emptyIn[3]={};
        ctx->CSSetUnorderedAccessViews(0,4,emptyOut,nullptr);ctx->CSSetShaderResources(0,3,emptyIn);
        ctx->CopyResource(staging.Get(),output[3].buf.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        check(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map),"read completed lighting frame");
        std::memcpy(rgba,map.pData,size_t(c.w)*c.h*4);
        ctx->Unmap(staging.Get(),0);
    }
};

#define API extern "C" __declspec(dllexport)
API void* lighting_open(int warp,const char* source,char* name,unsigned nameSize,char* error,unsigned errorSize) {
    try {
        auto engine=std::make_unique<Lights>(warp!=0,source);
        std::snprintf(name,nameSize,"%s",engine->label.c_str());
        return engine.release();
    } catch(const std::exception& e) {std::snprintf(error,errorSize,"%s",e.what());return nullptr;}
}
API int lighting_draw(void* ptr,const Params* c,int geometry,const float* pts,unsigned np,
                      const unsigned* bins,const unsigned* ids,unsigned ni,unsigned* rgba,char* error,unsigned errorSize) {
    try {static_cast<Lights*>(ptr)->render(*c,geometry!=0,pts,np,bins,ids,ni,rgba);return 1;}
    catch(const std::exception& e) {std::snprintf(error,errorSize,"%s",e.what());return 0;}
}
API void lighting_close(void* ptr){delete static_cast<Lights*>(ptr);}

