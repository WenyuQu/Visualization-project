// GPU-resident measured history for the three seven-layer looks.
#define LAYER_DISPLAY
#include "layer_compositor.h"

struct CameraParams {
    float eye[4],residual[4],right[4],up[4],depth[4];
    float focusWidth,padding[3];
};
struct BatchParams { UINT count,groupsX; float weight; UINT padding; };
static_assert(sizeof(CameraParams)==96 && sizeof(BatchParams)==16,"camera and frame constants");

static constexpr UINT MaxHistory=48;  // longest exposure: Original soft light

class MeasuredLayers : public LayerCompositor {
    std::array<Storage,MaxHistory+1> frames,indices;
    std::array<UINT,MaxHistory+1> sizes{},visible{};
    Storage past,exposure;
    ComPtr<ID3D11ComputeShader> deposit;
    ComPtr<ID3D11Buffer> camera,batch;

    void makeConstants(UINT size,bool dynamic,ComPtr<ID3D11Buffer>& buffer) {
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth=size;desc.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        if(dynamic){desc.Usage=D3D11_USAGE_DYNAMIC;desc.CPUAccessFlags=D3D11_CPU_ACCESS_WRITE;}
        check(dev->CreateBuffer(&desc,nullptr,&buffer),"allocate exposure constants");
    }
    void add(UINT slot,float weight,bool indexed) {
        if(slot>=frames.size())throw std::runtime_error("Invalid exposure frame slot");
        UINT n=indexed?visible[slot]:sizes[slot];
        if(!n)return;
        UINT groups=(n+255)/256,columns=std::min(groups,65535u);
        BatchParams value{n,columns,weight,indexed?1u:0u};
        D3D11_MAPPED_SUBRESOURCE update{};
        check(ctx->Map(batch.Get(),0,D3D11_MAP_WRITE_DISCARD,0,&update),"map exposure constants");
        std::memcpy(update.pData,&value,sizeof(value));ctx->Unmap(batch.Get(),0);
        ID3D11ShaderResourceView* input[]={frames[slot].srv.Get(),indexed?indices[slot].srv.Get():nullptr};
        ctx->CSSetShaderResources(6,2,input);
        ctx->Dispatch(columns,(groups+columns-1)/columns,1);
    }
public:
    MeasuredLayers(const char* source,const float* palette,bool warp):LayerCompositor(source,palette,warp) {
        compile(source,"DepositLayer",deposit,"layer_exposure.hlsl");
        makeConstants(sizeof(CameraParams),false,camera);
        makeConstants(sizeof(BatchParams),true,batch);
    }
    void cache(UINT slot,UINT n,const void* rows) {
        if(slot>=frames.size() || n>UINT_MAX/56)throw std::runtime_error("Invalid exposure frame size");
        upload(frames[slot],n,44,rows);
        sizes[slot]=n;
    }
    void cacheIndices(UINT slot,UINT n,const void* selection) {
        if(slot>=frames.size() || n>sizes[slot])throw std::runtime_error("Invalid shutter selection");
        upload(indices[slot],n,8,selection);
        visible[slot]=n;
    }
    void submit(){ctx->Flush();}
    void prepare(const SoftParams& p,const CameraParams& cam,bool rebuild,UINT batches,
                const UINT* slots,const float* weights,UINT headSlot,const float* kernels) {
        resize(p);
        const UINT values=21*lowWidth*lowHeight;
        if(!past.buf || past.capacity!=values) {
            past.allocate(dev.Get(),values,4,false);
            exposure.allocate(dev.Get(),values,4,false);
            rebuild=true;
        }
        ctx->UpdateSubresource(constants.Get(),0,nullptr,&p,0,0);
        ctx->UpdateSubresource(camera.Get(),0,nullptr,&cam,0,0);
        ID3D11Buffer* params[]={constants.Get(),camera.Get(),batch.Get()};
        ctx->CSSetConstantBuffers(0,3,params);
        ctx->CSSetShader(deposit.Get(),nullptr,0);
        ID3D11UnorderedAccessView* unbound=nullptr;
        if(rebuild) {
            const UINT zero[4]={};
            ctx->ClearUnorderedAccessViewUint(past.uav.Get(),zero);
            ID3D11UnorderedAccessView* saved=past.uav.Get();
            ctx->CSSetUnorderedAccessViews(6,1,&saved,nullptr);
            for(UINT i=0;i<batches;++i)add(slots[i],weights[i],(p.speedColour&8u)!=0);
            ctx->CSSetUnorderedAccessViews(6,1,&unbound,nullptr);
        }
        // A fractional head replaces the measured head only for this presentation.
        ctx->CopyResource(exposure.buf.Get(),past.buf.Get());
        ID3D11UnorderedAccessView* current=exposure.uav.Get();
        ctx->CSSetUnorderedAccessViews(6,1,&current,nullptr);
        add(headSlot,1,(p.speedColour&8u)!=0);
        ID3D11ShaderResourceView* noInput[2]={};
        ctx->CSSetShaderResources(6,2,noInput);
        illuminate(p,nullptr,kernels);
        ctx->CSSetUnorderedAccessViews(6,1,&unbound,nullptr);
    }
};

#define API extern "C" __declspec(dllexport)
API UINT layers_history_capacity(){return MaxHistory;}
API void* layers_open(const char* shader,const float* palette,int warp,char* label,UINT labelSize,char* error,UINT len) {
    try {
        auto device=std::make_unique<MeasuredLayers>(shader,palette,warp!=0);
        std::snprintf(label,labelSize,"%s",device->label.c_str());
        return device.release();
    } catch(const std::exception& e) {std::snprintf(error,len,"%s",e.what());return nullptr;}
}
API int layers_cache(void* handle,UINT slot,UINT count,const void* rows,char* error,UINT len) {
    try {static_cast<MeasuredLayers*>(handle)->cache(slot,count,rows);return 1;}
    catch(const std::exception& e){std::snprintf(error,len,"%s",e.what());return 0;}
}
API int layers_indices(void* handle,UINT slot,UINT count,const void* rows,char* error,UINT len) {
    try {static_cast<MeasuredLayers*>(handle)->cacheIndices(slot,count,rows);return 1;}
    catch(const std::exception& e){std::snprintf(error,len,"%s",e.what());return 0;}
}
// Submit lighting before the CPU projects this same frame's foreground grains.
// Flush starts the GPU work without waiting for it. No frame is displayed early.
API int layers_prepare(void* handle,const SoftParams* p,const CameraParams* cam,int rebuild,UINT batches,
                       const UINT* slots,const float* weights,UINT headSlot,const float* kernels,char* error,UINT len) {
    try {
        auto device=static_cast<MeasuredLayers*>(handle);
        device->prepare(*p,*cam,rebuild!=0,batches,slots,weights,headSlot,kernels);
        device->submit();
        return 1;
    } catch(const std::exception& e){std::snprintf(error,len,"%s",e.what());return 0;}
}
API int layers_finish(void* handle,const SoftParams* p,const float* points,UINT count,const UINT* bins,
                      const UINT* ids,UINT idCount,UINT* pixels,char* error,UINT len) {
    try {
        static_cast<MeasuredLayers*>(handle)->composite(*p,points,count,bins,ids,idCount,pixels);
        return 1;
    } catch(const std::exception& e){std::snprintf(error,len,"%s",e.what());return 0;}
}
API int layers_draw(void* handle,const SoftParams* p,const CameraParams* cam,int rebuild,UINT batches,
                    const UINT* slots,const float* weights,UINT headSlot,const float* kernels,
                    const float* points,UINT count,const UINT* bins,const UINT* ids,UINT idCount,UINT* pixels,char* error,UINT len) {
    try {
        auto device=static_cast<MeasuredLayers*>(handle);
        device->prepare(*p,*cam,rebuild!=0,batches,slots,weights,headSlot,kernels);
        device->composite(*p,points,count,bins,ids,idCount,pixels);
        return 1;
    } catch(const std::exception& e){std::snprintf(error,len,"%s",e.what());return 0;}
}
API void layers_close(void* handle){delete static_cast<MeasuredLayers*>(handle);}

DISPLAY_API(MeasuredLayers,layers)
