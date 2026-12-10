#pragma once
#include "studio_interop.h"

// The existing close-up and layer compositors produce top-down packed RGBA
// buffers. Convert only the layout on the GPU. The material and resolution stay
// identical to the image returned to the film writer or a non-sharing driver.
class PackedDisplay {
    SharedDisplay shared;
    ComPtr<ID3D11ComputeShader> convert;
    ComPtr<ID3D11Texture2D> texture;
    ComPtr<ID3D11UnorderedAccessView> target;
    UINT width=0,height=0;
public:
    void release(){shared.reset();}
    void present(ID3D11Device* dev,ID3D11DeviceContext* ctx,ID3D11UnorderedAccessView* src,
                 UINT w,UINT h,UINT dst) {
        if(!convert) {
            const char* code=R"(
                RWStructuredBuffer<uint> pixels : register(u0);
                RWTexture2D<unorm float4> image : register(u1);
                [numthreads(16,16,1)]
                void Copy(uint3 p : SV_DispatchThreadID) {
                    uint w,h;image.GetDimensions(w,h);
                    if(p.x>=w||p.y>=h)return;
                    uint c=pixels[p.y*w+p.x];
                    image[uint2(p.x,h-1-p.y)]=float4(c&255,(c>>8)&255,(c>>16)&255,255)/255.;
                })";
            ComPtr<ID3DBlob> shader,log;
            check(D3DCompile(code,strlen(code),"display",nullptr,nullptr,"Copy","cs_5_0",0,0,&shader,&log),"compile display copy");
            check(dev->CreateComputeShader(shader->GetBufferPointer(),shader->GetBufferSize(),nullptr,&convert),"display copy");
        }
        if(width!=w||height!=h||!target) {
            shared.reset();target.Reset();texture.Reset();
            D3D11_TEXTURE2D_DESC d{};
            d.Width=w;d.Height=h;d.MipLevels=d.ArraySize=d.SampleDesc.Count=1;
            d.Format=DXGI_FORMAT_R8G8B8A8_UNORM;
            d.BindFlags=D3D11_BIND_UNORDERED_ACCESS|D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_RENDER_TARGET;
            check(dev->CreateTexture2D(&d,nullptr,&texture),"allocate display");
            check(dev->CreateUnorderedAccessView(texture.Get(),nullptr,&target),"display view");
            width=w;height=h;
        }
        ID3D11UnorderedAccessView* views[]={src,target.Get()};
        ctx->CSSetUnorderedAccessViews(0,2,views,nullptr);
        ctx->CSSetShader(convert.Get(),nullptr,0);ctx->Dispatch((w+15)/16,(h+15)/16,1);
        ID3D11UnorderedAccessView* empty[2]={};
        ctx->CSSetUnorderedAccessViews(0,2,empty,nullptr);
        shared.present(dev,texture.Get(),dst,w,h);
    }
};

// Existing draw functions retain their ABI. A null pixel destination opts into
// deferred output and is used only after checking these exports are present.
#define DISPLAY_API(Engine, Prefix) \
API int Prefix##_present(Engine* p,UINT texture,char* err,UINT len) { \
    try {p->present(texture);return 1;} \
    catch(const std::exception& e){std::snprintf(err,len,"%s",e.what());return 0;} \
} \
API int Prefix##_read(Engine* p,UINT* pixels,char* err,UINT len) { \
    try {p->read(pixels);return 1;} \
    catch(const std::exception& e){std::snprintf(err,len,"%s",e.what());return 0;} \
} \
API void Prefix##_release(Engine* p){p->release();}
