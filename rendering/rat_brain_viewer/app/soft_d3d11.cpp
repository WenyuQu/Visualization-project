// DirectCompute passes for the viewer's original seven-layer soft lighting.
#include "compute_d3d11.h"

struct SoftParams {
    UINT width, height, lowWidth, lowHeight;
    float detail, gain;
    UINT tileColumns, speedColour;
};
static_assert(sizeof(SoftParams)==32,"constant buffer layout");

class SoftLight : private ComputeDevice {
    enum Pass { Prepare, Across, Down, Material, Composite, PassCount };
    std::array<ComPtr<ID3D11ComputeShader>,PassCount> shaders;
    std::array<Storage,6> inputs;
    std::array<Storage,6> outputs;
    ComPtr<ID3D11Buffer> constants,readback;
    UINT width=0,height=0,lowWidth=0,lowHeight=0;

    void resize(const SoftParams& p) {
        if (width==p.width && height==p.height && lowWidth==p.lowWidth && lowHeight==p.lowHeight) return;
        if (!p.width || !p.height || !p.lowWidth || !p.lowHeight || p.width>8192 || p.height>8192 ||
            p.lowWidth>p.width || p.lowHeight>p.height || p.tileColumns!=(p.width+15)/16)
            throw std::runtime_error("Unsupported soft-light target dimensions");
        const UINT cells=p.lowWidth*p.lowHeight;
        outputs[0].allocate(dev.Get(),8*cells,12,false);
        outputs[1].allocate(dev.Get(),15*cells,12,false);
        outputs[2].allocate(dev.Get(),15*cells,12,false);
        outputs[3].allocate(dev.Get(),cells,12,false);
        outputs[4].allocate(dev.Get(),7*cells,4,false);
        outputs[5].allocate(dev.Get(),p.width*p.height,4,false);
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth=p.width*p.height*4;desc.Usage=D3D11_USAGE_STAGING;
        desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        check(dev->CreateBuffer(&desc,nullptr,readback.ReleaseAndGetAddressOf()),"allocate soft-light readback");
        width=p.width;height=p.height;lowWidth=p.lowWidth;lowHeight=p.lowHeight;
    }
    void dispatch(Pass pass,UINT x,UINT y,UINT z=1) {
        ctx->CSSetShader(shaders[pass].Get(),nullptr,0);
        ctx->Dispatch(x,y,z);
    }
public:
    using ComputeDevice::label;
    SoftLight(const char* source,const float* palette) {
        bindDevice(false);
        const char* names[]={"Prepare","Horizontal","Vertical","Material","Composite"};
        for (int i=0;i<PassCount;i++) compile(source,names[i],shaders[i],"soft_light.hlsl");
        D3D11_BUFFER_DESC desc{};desc.ByteWidth=sizeof(SoftParams);desc.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        check(dev->CreateBuffer(&desc,nullptr,&constants),"allocate soft-light constants");
        upload(inputs[5],22,12,palette);
    }
    void draw(const SoftParams& p,const float* optical,const float* weights,const float* points,UINT pointCount,
              const UINT* bins,const UINT* ids,UINT idCount,UINT* rgba) {
        resize(p);
        upload(inputs[0],7*lowWidth*lowHeight,12,optical);
        upload(inputs[1],15*114,4,weights);
        upload(inputs[2],pointCount,32,points);
        upload(inputs[3],p.tileColumns*((height+15)/16)+1,4,bins);
        upload(inputs[4],idCount,4,ids);
        ID3D11ShaderResourceView* srvs[6];
        ID3D11UnorderedAccessView* uavs[6];
        for (int i=0;i<6;i++) {srvs[i]=inputs[i].srv.Get();uavs[i]=outputs[i].uav.Get();}
        ctx->UpdateSubresource(constants.Get(),0,nullptr,&p,0,0);
        ID3D11Buffer* cb[]={constants.Get()};ctx->CSSetConstantBuffers(0,1,cb);
        ctx->CSSetShaderResources(0,6,srvs);ctx->CSSetUnorderedAccessViews(0,6,uavs,nullptr);
        dispatch(Prepare,(lowWidth+15)/16,(lowHeight+15)/16);
        dispatch(Across,(lowWidth+63)/64,(lowHeight+3)/4,15);
        dispatch(Down,(lowWidth+3)/4,(lowHeight+63)/64,15);
        dispatch(Material,(lowWidth+15)/16,(lowHeight+15)/16);
        dispatch(Composite,p.tileColumns,(height+15)/16);
        ID3D11ShaderResourceView* emptyIn[6]={};
        ID3D11UnorderedAccessView* emptyOut[6]={};
        ctx->CSSetShaderResources(0,6,emptyIn);ctx->CSSetUnorderedAccessViews(0,6,emptyOut,nullptr);
        ctx->CopyResource(readback.Get(),outputs[5].buf.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        check(ctx->Map(readback.Get(),0,D3D11_MAP_READ,0,&map),"read completed soft-light frame");
        std::memcpy(rgba,map.pData,size_t(width)*height*4);
        ctx->Unmap(readback.Get(),0);
    }
};

#define API extern "C" __declspec(dllexport)
API void* soft_open(const char* source,const float* palette,char* name,unsigned nameSize,char* error,unsigned errorSize) {
    try {
        auto light=std::make_unique<SoftLight>(source,palette);
        std::snprintf(name,nameSize,"%s",light->label.c_str());
        return light.release();
    } catch(const std::exception& e) {std::snprintf(error,errorSize,"%s",e.what());return nullptr;}
}
API int soft_draw(void* handle,const SoftParams* p,const float* optical,const float* weights,
                  const float* points,unsigned pointCount,const unsigned* bins,const unsigned* ids,unsigned idCount,
                  unsigned* rgba,char* error,unsigned errorSize) {
    try {
        static_cast<SoftLight*>(handle)->draw(*p,optical,weights,points,pointCount,bins,ids,idCount,rgba);
        return 1;
    } catch(const std::exception& e) {std::snprintf(error,errorSize,"%s",e.what());return 0;}
}
API void soft_close(void* handle) {delete static_cast<SoftLight*>(handle);}
