// Full-resolution foreground, focus and background with one projection per sample.
// Sort all trail samples by camera depth before optical blending.
#include <cmath>
#include "trail_raster.h"
#include "packed_display.h"

namespace {
using Sample = std::array<float,12>;
struct Frame { Storage points; UINT count=0; std::vector<Sample> host; };
class Macro : public ComputeDevice {
    static constexpr UINT layers=3;
    TrailRaster<layers> raster;
    TrailRaster<1> sharp;
    ComPtr<ID3D11ComputeShader> composeSharp;
    std::vector<Frame> frames;
    ComPtr<ID3D11Buffer> view,batch;
    ComPtr<ID3D11Texture2D> display,staging;
    ComPtr<ID3D11UnorderedAccessView> result;
    ComPtr<ID3D11ComputeShader> compose;
    std::array<Target,layers> planes;
    SharedDisplay shared;
    UINT width=0,height=0;
    static constexpr UINT constantsSize=9*16;

    // Shader-readable scratch storage stays on the adapter between redraws.
    Storage exposure,keys[2],offsets;
    ComPtr<ID3D11Buffer> sortParams;
    ComPtr<ID3D11ComputeShader> makeKeys,countDigits,prefixDigits,scatterDigits;

    void reserve(Storage& s,UINT items,UINT stride) {
        if(s.capacity>=items)return;
        if(items>UINT_MAX/stride)throw std::runtime_error("Macro exposure exceeds the buffer size limit.");
        Storage tmp;
        tmp.capacity=items+std::min(items/8,UINT_MAX/stride-items);
        D3D11_BUFFER_DESC d{};
        d.ByteWidth=tmp.capacity*stride;
        d.StructureByteStride=stride;
        d.BindFlags=D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_UNORDERED_ACCESS;
        d.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        check(dev->CreateBuffer(&d,nullptr,&tmp.buf),"allocate macro depth buffer");
        check(dev->CreateShaderResourceView(tmp.buf.Get(),nullptr,&tmp.srv),"read depth buffer");
        check(dev->CreateUnorderedAccessView(tmp.buf.Get(),nullptr,&tmp.uav),"write depth buffer");
        s=std::move(tmp);
    }

    // The sort includes every age and every acquisition. The frame cache is
    // immutable. A moving camera only changes the keys and their permutation.
    UINT order(UINT n,const UINT* slots,const float* weights) {
        UINT total=0;
        for(UINT i=0;i<n;++i) {
            UINT count=frames.at(slots[i]).count;
            if(count>UINT_MAX/48-total)throw std::runtime_error("Macro exposure is too large.");
            total+=count;
        }
        if(!total)return 0;
        const UINT groups=(total+255)/256;
        const UINT row=std::min(groups,65535u);
        reserve(exposure,total,48);
        for(auto& k:keys)reserve(k,total,8);
        reserve(offsets,16*(groups+1),4);

        ID3D11Buffer* cb[]={view.Get(),batch.Get(),sortParams.Get()};
        ctx->CSSetConstantBuffers(0,3,cb);
        ID3D11ShaderResourceView* none=nullptr;
        ID3D11UnorderedAccessView* blank[3]={};
        ID3D11UnorderedAccessView* initial[]={keys[0].uav.Get(),exposure.uav.Get()};
        ctx->CSSetUnorderedAccessViews(1,2,initial,nullptr);
        ctx->CSSetShader(makeKeys.Get(),nullptr,0);
        UINT params[]={total,groups,0,row};
        ctx->UpdateSubresource(sortParams.Get(),0,nullptr,params,0,0);
        UINT base=0;
        for(UINT i=0;i<n;++i) {
            const auto& f=frames.at(slots[i]);
            if(!f.count)continue;
            struct {float weight,head; UINT first,count;} info{weights[i],i+1==n?1.f:0.f,base,f.count};
            ctx->UpdateSubresource(batch.Get(),0,nullptr,&info,0,0);
            ctx->CSSetShaderResources(0,1,f.points.srv.GetAddressOf());
            const UINT blocks=(f.count+255)/256;
            ctx->Dispatch(std::min(blocks,row),(blocks+row-1)/row,1);
            base+=f.count;
        }
        ctx->CSSetShaderResources(0,1,&none);
        ctx->CSSetUnorderedAccessViews(1,2,blank,nullptr);
        ctx->CSSetUnorderedAccessViews(3,1,offsets.uav.GetAddressOf(),nullptr);
        const UINT rows=(groups+row-1)/row;
        for(UINT pass=0;pass<8;++pass) {
            params[2]=4*pass;
            ctx->UpdateSubresource(sortParams.Get(),0,nullptr,params,0,0);
            ctx->CSSetShaderResources(5,1,keys[pass%2].srv.GetAddressOf());
            ctx->CSSetUnorderedAccessViews(1,1,keys[1-pass%2].uav.GetAddressOf(),nullptr);
            ctx->CSSetShader(countDigits.Get(),nullptr,0);
            ctx->Dispatch(row,rows,1);
            ctx->CSSetShader(prefixDigits.Get(),nullptr,0);
            ctx->Dispatch(16,1,1);
            ctx->CSSetShader(scatterDigits.Get(),nullptr,0);
            ctx->Dispatch(row,rows,1);
            ctx->CSSetShaderResources(5,1,&none);
            ctx->CSSetUnorderedAccessViews(1,1,blank,nullptr);
        }
        ctx->CSSetUnorderedAccessViews(3,1,blank,nullptr);
        return total;
    }
    struct Key {UINT bits, index;};
    std::vector<Key> rank, scratch;
    std::vector<Sample> visible;

    // WARP runs the compute shaders on the CPU. Replace the 24 GPU radix
    // dispatches by three stable CPU passes over the same 32-bit depth key.
    // Only cull quads beyond the maximum possible lens footprint.
    UINT softwareOrder(const float* c,UINT n,const UINT* slots,const float* weights) {
        validOrder=false;
        visible.clear();
        rank.clear();
        const float margin=std::max(1.46f*c[25],c[26])+.018f*c[21]+4.f;
        const float halfX=.5f*c[20]+margin, halfY=.5f*c[21]+margin;
        const bool crop=c[24]>0.f || c[19]>0.f;
        for(UINT i=0;i<n;++i) {
            const auto& frame=frames.at(slots[i]);
            if(frame.host.size()!=frame.count)
                throw std::runtime_error("Missing software preview observations.");
            const float fade=i+1==n ? -weights[i] : weights[i];
            for(const auto& p:frame.host) {
                const float x=(p[0]-c[0])-c[4], y=(p[1]-c[1])-c[5], z=(p[2]-c[2])-c[6];
                auto dot=[&](UINT k){return x*c[k]+y*c[k+1]+z*c[k+2];};
                const float depth=dot(16);
                if(crop && (std::abs(dot(8)*c[3])>halfX || std::abs(dot(12)*c[3])>halfY ||
                            (c[19]>0.f && std::abs(depth)>c[19]+.00001f)))continue;
                if(visible.size()>=UINT_MAX/sizeof(Sample))
                    throw std::runtime_error("Macro preview exceeds the buffer size limit.");
                UINT bits=0;
                if(depth!=0.f)std::memcpy(&bits,&depth,sizeof(bits));
                bits^=(bits>>31)?0xffffffffu:0x80000000u;
                rank.push_back({bits,static_cast<UINT>(visible.size())});
                visible.push_back(p);
                visible.back()[11]=fade;
            }
        }
        const UINT total=static_cast<UINT>(visible.size());
        if(!total)return 0;
        scratch.resize(total);
        for(UINT shift=0;shift<32;shift+=11) {
            UINT bins[2048]={};
            for(const auto& k:rank)++bins[(k.bits>>shift)&2047u];
            UINT sum=0;
            for(auto& b:bins){UINT count=b;b=sum;sum+=count;}
            for(const auto& k:rank)scratch[bins[(k.bits>>shift)&2047u]++]=k;
            rank.swap(scratch);
        }
        reserve(exposure,total,sizeof(Sample));
        reserve(keys[0],total,sizeof(Key));
        upload(exposure,total,sizeof(Sample),visible.data());
        upload(keys[0],total,sizeof(Key),rank.data());
        return total;
    }

    // Exposure order survives optical changes such as focus strength and zoom.
    // An upload invalidates it even if interpolation reuses the same slot.
    bool validOrder=false;
    UINT orderedCount=0;
    std::vector<UINT> orderedSlots;
    std::vector<float> orderedWeights;
    std::array<float,9> orderedView{};

    UINT prepareOrder(const float* camera,UINT n,const UINT* slots,const float* weights) {
        const std::array<float,9> pose={
            camera[0],camera[1],camera[2],camera[4],camera[5],camera[6],
            camera[16],camera[17],camera[18]
        };
        if(!n)return 0;
        if(validOrder && pose==orderedView && n==orderedSlots.size()
           && std::equal(orderedSlots.begin(),orderedSlots.end(),slots)
           && std::equal(orderedWeights.begin(),orderedWeights.end(),weights))return orderedCount;
        validOrder=false;
        orderedCount=order(n,slots,weights);
        orderedSlots.assign(slots,slots+n);
        orderedWeights.assign(weights,weights+n);
        orderedView=pose;
        validOrder=true;
        return orderedCount;
    }

    void constants(UINT bytes,ComPtr<ID3D11Buffer>& buffer) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth=bytes;d.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        check(dev->CreateBuffer(&d,nullptr,&buffer),"create view constants");
    }

    void resize(UINT w,UINT h) {
        if(w==width && h==height && result)return;
        shared.reset();staging.Reset();display.Reset();result.Reset();
        width=height=0;
        planes={};
        D3D11_TEXTURE2D_DESC d{};
        d.Width=w;d.Height=h;d.MipLevels=d.ArraySize=d.SampleDesc.Count=1;
        d.Format=DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.BindFlags=D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_RENDER_TARGET;
        for(auto& plane:planes) {
            check(dev->CreateTexture2D(&d,nullptr,&plane.texture),"allocate macro layer");
            check(dev->CreateRenderTargetView(plane.texture.Get(),nullptr,&plane.rtv),"bind macro layer");
            check(dev->CreateShaderResourceView(plane.texture.Get(),nullptr,&plane.srv),"read macro layer");
        }
        d.Format=DXGI_FORMAT_R8G8B8A8_UNORM;
        d.BindFlags=D3D11_BIND_UNORDERED_ACCESS|D3D11_BIND_SHADER_RESOURCE;
        check(dev->CreateTexture2D(&d,nullptr,&display),"allocate macro display");
        check(dev->CreateUnorderedAccessView(display.Get(),nullptr,&result),"write macro display");
        width=w;height=h;
    }
public:
    Macro(const char* shader,UINT capacity,bool warp):frames(capacity) {
        bindDevice(warp);
        raster.init(dev.Get(),shader,true);
        // With no lens depth effect, foreground and background are identically
        // transparent. The same physical sort feeds a single colour target.
        const std::string clear=std::string("#define CLEAR_LENS 1\n")+shader;
        sharp.init(dev.Get(),clear.c_str(),true);
        compile(clear.c_str(),"Compose",composeSharp,"macro_layers.hlsl");
        compile(shader,"Compose",compose,"macro_layers.hlsl");
        compile(shader,"MakeKeys",makeKeys,"macro_order.hlsl");
        compile(shader,"CountDigits",countDigits,"macro_order.hlsl");
        compile(shader,"PrefixDigits",prefixDigits,"macro_order.hlsl");
        compile(shader,"ScatterDigits",scatterDigits,"macro_order.hlsl");
        constants(constantsSize,view);constants(16,batch);constants(16,sortParams);
    }
    void cache(UINT slot,UINT n,const float* pts,bool local=false) {
        validOrder=false;
        auto& f=frames.at(slot);
        if(n>(UINT_MAX/sizeof(Sample))*4/5)throw std::runtime_error("Macro frame is too large.");
        if(local) {
            f.host.resize(n);
            if(n)std::memcpy(f.host.data(),pts,n*sizeof(Sample));
        } else {
            upload(f.points,n,sizeof(Sample),pts);
        }
        f.count=n;
    }
    void draw(UINT w,UINT h,const float* camera,UINT n,const UINT* slots,const float* weights,bool local=false) {
        resize(w,h);
        ctx->UpdateSubresource(view.Get(),0,nullptr,camera,0,0);
        const float zero[4]={};
        ID3D11RenderTargetView* targets[layers];
        ID3D11ShaderResourceView* inputs[layers];
        const bool flat=camera[23]>.5f && camera[22]==0.f;
        const UINT active=flat ? 1u : layers;
        for(UINT i=0;i<active;++i) {
            targets[i]=planes[i].rtv.Get();
            inputs[i]=planes[i].srv.Get();
            ctx->ClearRenderTargetView(targets[i],zero);
        }
        if(UINT count=local ? softwareOrder(camera,n,slots,weights) : prepareOrder(camera,n,slots,weights)) {
            if(flat)sharp.bind(ctx.Get(),w,h,view.Get(),batch.Get(),targets);
            else raster.bind(ctx.Get(),w,h,view.Get(),batch.Get(),targets);
            ctx->VSSetShaderResources(4,1,keys[0].srv.GetAddressOf());
            raster.add(ctx.Get(),exposure.srv.Get(),count);
            raster.end(ctx.Get());
            ID3D11ShaderResourceView* unbound=nullptr;
            ctx->VSSetShaderResources(4,1,&unbound);
        }
        ctx->CSSetConstantBuffers(0,1,view.GetAddressOf());
        ctx->CSSetShaderResources(1,active,inputs);
        ctx->CSSetUnorderedAccessViews(0,1,result.GetAddressOf(),nullptr);
        ctx->CSSetShader(flat ? composeSharp.Get() : compose.Get(),nullptr,0);
        ctx->Dispatch((w+15)/16,(h+15)/16,1);
        ID3D11ShaderResourceView* none[layers]={};
        ID3D11UnorderedAccessView* empty=nullptr;
        ctx->CSSetShaderResources(1,layers,none);
        ctx->CSSetUnorderedAccessViews(0,1,&empty,nullptr);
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
        check(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map),"read macro image");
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
API Macro* macro_open(const char* shader,UINT capacity,int warp,char* name,UINT len,char* err,UINT size) {
    try {
        auto p=std::make_unique<Macro>(shader,capacity,warp!=0);
        std::snprintf(name,len,"%s",p->label.c_str());
        return p.release();
    } catch(const std::exception& e){std::snprintf(err,size,"%s",e.what());return nullptr;}
}
API int macro_cache(Macro* p,UINT slot,UINT n,const float* pts,char* err,UINT size) {
    return guarded(err,size,[&]{p->cache(slot,n,pts);});
}
API int macro_draw(Macro* p,UINT w,UINT h,const float* view,UINT n,const UINT* slots,
                      const float* weights,char* err,UINT size) {
    return guarded(err,size,[&]{p->draw(w,h,view,n,slots,weights);});
}
API int macro_cache_preview(Macro* p,UINT slot,UINT n,const float* pts,char* err,UINT size) {
    return guarded(err,size,[&]{p->cache(slot,n,pts,true);});
}
API int macro_draw_preview(Macro* p,UINT w,UINT h,const float* view,UINT n,const UINT* slots,
                           const float* weights,char* err,UINT size) {
    return guarded(err,size,[&]{p->draw(w,h,view,n,slots,weights,true);});
}
DISPLAY_API(Macro,macro)
API void macro_close(Macro* p){delete p;}
