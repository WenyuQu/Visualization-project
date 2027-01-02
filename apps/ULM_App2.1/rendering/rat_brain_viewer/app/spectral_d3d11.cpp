// Spectral flow renders measured samples into the final image, oldest first.
// Alpha blending keeps overlapping colours saturated. Camera motion changes
// the projection constants only, so all history stays available while moving.
#include "trail_raster.h"
#include "packed_display.h"

namespace {
struct Frame { Storage points; UINT count=0; };
class Spectral : public ComputeDevice {
    TrailRaster<1> raster;
    std::vector<Frame> frames;
    ComPtr<ID3D11Buffer> view,batch;
    ComPtr<ID3D11Texture2D> display,staging;
    ComPtr<ID3D11RenderTargetView> target;
    SharedDisplay shared;
    UINT width=0,height=0;

    void constants(UINT bytes,ComPtr<ID3D11Buffer>& buffer) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth=bytes;d.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        check(dev->CreateBuffer(&d,nullptr,&buffer),"create view constants");
    }
    void resize(UINT w,UINT h) {
        if(w==width && h==height && target)return;
        shared.reset();staging.Reset();target.Reset();display.Reset();
        D3D11_TEXTURE2D_DESC d{};
        d.Width=w;d.Height=h;d.MipLevels=d.ArraySize=d.SampleDesc.Count=1;
        d.Format=DXGI_FORMAT_R8G8B8A8_UNORM;
        d.BindFlags=D3D11_BIND_RENDER_TARGET|D3D11_BIND_SHADER_RESOURCE;
        check(dev->CreateTexture2D(&d,nullptr,&display),"allocate spectral image");
        check(dev->CreateRenderTargetView(display.Get(),nullptr,&target),"create spectral target");
        width=w;height=h;
    }
public:
    Spectral(const char* shader,UINT capacity,bool warp):frames(capacity) {
        bindDevice(warp);
        raster.init(dev.Get(),shader,true);
        constants(7*16,view);constants(16,batch);
    }
    void cache(UINT slot,UINT n,const float* pts) {
        auto& f=frames.at(slot);
        upload(f.points,n,32,pts);f.count=n;
    }
    void draw(UINT w,UINT h,const float* camera,UINT n,const UINT* slots,const float* weights) {
        resize(w,h);
        ctx->UpdateSubresource(view.Get(),0,nullptr,camera,0,0);
        const float bg[]={10.f/255,11.f/255,14.f/255,1.f};
        ctx->ClearRenderTargetView(target.Get(),bg);
        raster.bind(ctx.Get(),w,h,view.Get(),batch.Get(),target.GetAddressOf());
        for(UINT i=0;i<n;++i) {
            const auto& f=frames.at(slots[i]);
            if(!f.count)continue;
            const float layer[]={weights[i],i+1==n?1.f:0.f,0,0};
            ctx->UpdateSubresource(batch.Get(),0,nullptr,layer,0,0);
            raster.add(ctx.Get(),f.points.srv.Get(),f.count);
        }
        raster.end(ctx.Get());
    }
    void present(UINT dst){shared.present(dev.Get(),display.Get(),dst,width,height);}
    void release(){shared.reset();}
    void read(UINT* dst) {
        if(!staging) {
            D3D11_TEXTURE2D_DESC d{};display->GetDesc(&d);
            d.BindFlags=d.MiscFlags=0;d.Usage=D3D11_USAGE_STAGING;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
            check(dev->CreateTexture2D(&d,nullptr,&staging),"create readback");
        }
        ctx->CopyResource(staging.Get(),display.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        check(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map),"read spectral image");
        for(UINT y=0;y<height;++y)
            std::memcpy(dst+size_t(y)*width,(BYTE*)map.pData+size_t(height-1-y)*map.RowPitch,width*4);
        ctx->Unmap(staging.Get(),0);
    }
};
template<class F> int guarded(char* err,UINT size,F call) {
    try {call();return 1;}
    catch(const std::exception& e){std::snprintf(err,size,"%s",e.what());return 0;}
}
}

#define API extern "C" __declspec(dllexport)
API Spectral* spectral_open(const char* shader,UINT capacity,int warp,char* name,UINT len,char* err,UINT size) {
    try {
        auto p=std::make_unique<Spectral>(shader,capacity,warp!=0);
        std::snprintf(name,len,"%s",p->label.c_str());
        return p.release();
    } catch(const std::exception& e){std::snprintf(err,size,"%s",e.what());return nullptr;}
}
API int spectral_cache(Spectral* p,UINT slot,UINT n,const float* pts,char* err,UINT size) {
    return guarded(err,size,[&]{p->cache(slot,n,pts);});
}
API int spectral_draw(Spectral* p,UINT w,UINT h,const float* view,UINT n,const UINT* slots,
                      const float* weights,char* err,UINT size) {
    return guarded(err,size,[&]{p->draw(w,h,view,n,slots,weights);});
}
DISPLAY_API(Spectral,spectral)
API void spectral_close(Spectral* p){delete p;}
