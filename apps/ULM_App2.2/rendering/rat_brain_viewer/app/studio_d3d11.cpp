// Build from a VS x64 tools prompt with build_studio.cmd.
#include "compute_d3d11.h"
#include "studio_interop.h"
#include "trail_raster.h"

struct Params { UINT w,h,tiles,mode; float retain,ppm,detail,radius,light[4]; };
struct View { float values[8][4]; };
struct Batch { float weight,pad[3]; };
static_assert(sizeof(Params)==48 && sizeof(View)==128,"shader constants");
struct Frame { Storage points; UINT count=0; };
class Studio : private ComputeDevice {
    TrailRaster<2> history;
    ComPtr<ID3D11ComputeShader> raster,reduce,shade;
    ComPtr<ID3D11Buffer> view,params;
    // Each draw gets a distinct age weight until the entire exposure has been submitted.
    std::vector<ComPtr<ID3D11Buffer>> batches;
    std::vector<Frame> frames;
    std::array<Storage,3> heads;
    Storage surface,coarse;
    ComPtr<ID3D11Texture2D> display,staging;
    ComPtr<ID3D11UnorderedAccessView> output;
    SharedDisplay shared;
    UINT width=0,height=0;
    void constants(UINT bytes,ComPtr<ID3D11Buffer>& out) {
        D3D11_BUFFER_DESC b{};
        b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;b.ByteWidth=bytes;
        check(dev->CreateBuffer(&b,nullptr,&out),"create constants");
    }
    void resize(UINT w,UINT h) {
        if(w==width&&h==height)return;
        if(!w||!h||w>8192||h>8192)throw std::runtime_error("Unsupported target dimensions");
        width=height=0;
        shared.reset(); staging.Reset(); output.Reset(); display.Reset();
        surface=Storage{};coarse=Storage{};
        surface.allocate(dev.Get(),w*h,48,false);
        coarse.allocate(dev.Get(),((w+3)/4)*((h+3)/4),32,false);
        D3D11_TEXTURE2D_DESC d{};
        d.Width=w;d.Height=h;d.MipLevels=d.ArraySize=d.SampleDesc.Count=1;
        history.resize(dev.Get(),w,h);
        d.Format=DXGI_FORMAT_R8G8B8A8_UNORM;
        d.BindFlags=D3D11_BIND_UNORDERED_ACCESS|D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_RENDER_TARGET;
        check(dev->CreateTexture2D(&d,nullptr,&display),"allocate display");
        check(dev->CreateUnorderedAccessView(display.Get(),nullptr,&output),"create display view");
        width=w;height=h;
    }
    void trails(const View& camera,UINT n,const UINT* slots,const float* weights) {
        ctx->UpdateSubresource(view.Get(),0,nullptr,&camera,0,0);
        history.begin(ctx.Get(),width,height,view.Get(),batches.at(0).Get());
        // Submit the clears separately from the additive trail draws. On a
        // shared device, repeated style changes can otherwise leave stale
        // pixels in the close-up history. Flush does not wait for GPU idle.
        ctx->Flush();
        for(UINT i=0;i<n;i++) {
            const auto& f=frames.at(slots[i]);
            if(!f.count)continue;
            Batch b{weights[i]};
            auto* batch=batches.at(i).Get();
            ctx->UpdateSubresource(batch,0,nullptr,&b,0,0);
            ctx->VSSetConstantBuffers(1,1,&batch);
            history.add(ctx.Get(),f.points.srv.Get(),f.count);
        }
        history.end(ctx.Get());
    }
public:
    using ComputeDevice::label;
    Studio(const char* light,const char* trail,UINT capacity,bool warp):batches(capacity),frames(capacity) {
        bindDevice(warp);
        history.init(dev.Get(),trail);
        compile(light,"Raster",raster);compile(light,"Reduce",reduce);compile(light,"Light",shade);
        constants(sizeof(View),view);
        for(auto& batch:batches) constants(sizeof(Batch),batch);
        constants(sizeof(Params),params);
    }
    void cache(UINT slot,UINT n,const float* p) {
        Frame& f=frames.at(slot);
        upload(f.points,n,40,p);f.count=n;
    }
    void draw(const Params& c,const View& v,bool rebuild,UINT n,const UINT* slots,const float* weights,
              UINT np,const float* pts,const UINT* bins,UINT ni,const UINT* ids) {
        rebuild|=c.w!=width||c.h!=height;
        resize(c.w,c.h);
        if(rebuild)trails(v,n,slots,weights);
        upload(heads[0],np,32,pts);
        upload(heads[1],c.tiles*((height+15)/16)+1,4,bins);
        upload(heads[2],ni,4,ids);
        ctx->UpdateSubresource(params.Get(),0,nullptr,&c,0,0);
        ID3D11Buffer* cb=params.Get();ctx->CSSetConstantBuffers(0,1,&cb);
        ID3D11ShaderResourceView* ins[]={heads[0].srv.Get(),heads[1].srv.Get(),heads[2].srv.Get(),
                                        history.view(0),history.view(1)};
        ID3D11UnorderedAccessView* outs[]={surface.uav.Get(),coarse.uav.Get(),output.Get()};
        ctx->CSSetShaderResources(0,5,ins);ctx->CSSetUnorderedAccessViews(1,3,outs,nullptr);
        ctx->CSSetShader(raster.Get(),nullptr,0);ctx->Dispatch(c.tiles,(height+15)/16,1);
        ctx->CSSetShader(reduce.Get(),nullptr,0);ctx->Dispatch((width+31)/32,(height+31)/32,1);
        ctx->CSSetShader(shade.Get(),nullptr,0);ctx->Dispatch(c.tiles,(height+15)/16,1);
        ID3D11ShaderResourceView* noIn[5]={};
        ID3D11UnorderedAccessView* noOut[3]={};
        ctx->CSSetShaderResources(0,5,noIn);ctx->CSSetUnorderedAccessViews(1,3,noOut,nullptr);
    }
    void present(UINT dst) {shared.present(dev.Get(),display.Get(),dst,width,height);}
    void release(){shared.reset();}
    // Read only on an explicit image request, a mouse press or a non-sharing driver.
    void read(BYTE* dst) {
        if(!staging) {
            D3D11_TEXTURE2D_DESC d{};display->GetDesc(&d);
            d.BindFlags=d.MiscFlags=0;d.Usage=D3D11_USAGE_STAGING;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
            check(dev->CreateTexture2D(&d,nullptr,&staging),"create readback");
        }
        ctx->CopyResource(staging.Get(),display.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        check(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map),"read display");
        for(UINT y=0;y<height;++y)
            std::memcpy(dst+size_t(y)*width*4,(BYTE*)map.pData+size_t(height-1-y)*map.RowPitch,width*4);
        ctx->Unmap(staging.Get(),0);
    }
};

#define API extern "C" __declspec(dllexport)
template<class F> int guarded(char* err,UINT size,F call) {
    try {call();return 1;}
    catch(const std::exception& e){std::snprintf(err,size,"%s",e.what());return 0;}
}
API Studio* studio_open(const char* light,const char* trail,UINT capacity,int warp,char* name,UINT len,char* err,UINT size) {
    try {
        auto p=std::make_unique<Studio>(light,trail,capacity,warp!=0);
        std::snprintf(name,len,"%s",p->label.c_str());
        return p.release();
    } catch(const std::exception& e){std::snprintf(err,size,"%s",e.what());return nullptr;}
}
API int studio_cache(Studio* p,UINT slot,UINT n,const float* pts,char* err,UINT size) {
    return guarded(err,size,[&]{p->cache(slot,n,pts);});
}
API int studio_draw(Studio* p,const Params* c,const View* v,int rebuild,UINT n,const UINT* slots,
                    const float* weights,UINT np,const float* pts,const UINT* bins,UINT ni,const UINT* ids,
                    char* err,UINT size) {
    return guarded(err,size,[&]{p->draw(*c,*v,rebuild!=0,n,slots,weights,np,pts,bins,ni,ids);});
}
API int studio_read(Studio* p,BYTE* dst,char* err,UINT size) {
    return guarded(err,size,[&]{p->read(dst);});
}
API int studio_present(Studio* p,UINT texture,char* err,UINT size) {
    return guarded(err,size,[&]{p->present(texture);});
}
API void studio_release(Studio* p){p->release();}
API void studio_close(Studio* p){delete p;}
