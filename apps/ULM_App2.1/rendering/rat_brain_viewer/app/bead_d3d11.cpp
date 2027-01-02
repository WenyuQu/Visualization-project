#include "compute_d3d11.h"
#include "packed_display.h"
#include "trail_raster.h"

struct ViewParams {
    UINT w,h,tilesX,smallW;
    float eye[4],right[4],up[4],depth[4],centerResidual[4];
    float detail,scale,radiusCap,focusWidth;
    UINT singleFile,smallH,padding[2];
    float kernel[4];
};
struct FrameParams { UINT count,groupsX; float weight; UINT padding; };
static_assert(sizeof(ViewParams)==144 && sizeof(FrameParams)==16,"HLSL constant layout");

class Closeup : private ComputeDevice {
    std::vector<Storage> frames;
    std::vector<UINT> sizes;
    std::array<Storage,3> headInput;
    std::array<Storage,5> output;
    TrailRaster<1> history;
    ComPtr<ID3D11ComputeShader> reduce,blurX,blurY,compose;
    ComPtr<ID3D11Buffer> viewBuffer,frameBuffer,staging;
    UINT width=0,height=0;
    PackedDisplay display;

    void constants(UINT bytes,bool dynamic,ComPtr<ID3D11Buffer>& dst) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth=bytes;d.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        if(dynamic){d.Usage=D3D11_USAGE_DYNAMIC;d.CPUAccessFlags=D3D11_CPU_ACCESS_WRITE;}
        check(dev->CreateBuffer(&d,nullptr,&dst),"allocate close-up constants");
    }
    void resize(const ViewParams& c) {
        if(width==c.w&&height==c.h)return;
        if(!c.w||!c.h||c.w>8192||c.h>8192)throw std::runtime_error("Unsupported close-up size");
        UINT pixels=c.w*c.h,coarseCells=c.smallW*c.smallH;
        width=height=0;
        history.resize(dev.Get(),c.w,c.h);
        for(UINT i=1;i<=3;++i)output[i].allocate(dev.Get(),coarseCells,16,false);
        output[4].allocate(dev.Get(),pixels,4,false);
        D3D11_BUFFER_DESC d{};
        d.ByteWidth=pixels*4;d.Usage=D3D11_USAGE_STAGING;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        check(dev->CreateBuffer(&d,nullptr,staging.ReleaseAndGetAddressOf()),"allocate close-up readback");
        width=c.w;height=c.h;
    }
    void stage(ID3D11ComputeShader* shader,UINT x,UINT y) {
        ctx->CSSetShader(shader,nullptr,0);
        ctx->Dispatch(x,y,1);
    }
public:
    using ComputeDevice::label;
    Closeup(const char* program,UINT slots,bool warp):frames(slots),sizes(slots,0) {
        if(!slots)throw std::runtime_error("No trail frame slots");
        bindDevice(warp);
        const std::string source=std::string("#define RASTER_TRAIL 1\n")+program;
        program=source.c_str();
        history.init(dev.Get(),program);
        compile(program,"Reduce",reduce,"bead_closeup.hlsl");
        compile(program,"BlurX",blurX,"bead_closeup.hlsl");
        compile(program,"BlurY",blurY,"bead_closeup.hlsl");
        compile(program,"Compose",compose,"bead_closeup.hlsl");
        constants(sizeof(ViewParams),false,viewBuffer);constants(sizeof(FrameParams),true,frameBuffer);
    }
    void cache(UINT slot,UINT n,const void* data) {
        if(slot>=frames.size() || n>UINT_MAX/50)throw std::runtime_error("Trail frame exceeds device buffer");
        upload(frames[slot],n,40,data);
        sizes[slot]=n;
    }
    void render(const ViewParams& c,bool rebuild,UINT samples,const UINT* slots,const float* weights,
                UINT nHeads,const void* heads,const UINT* bins,UINT nIds,const UINT* ids,void* pixels) {
        resize(c);
        upload(headInput[0],nHeads,32,heads);
        upload(headInput[1],c.tilesX*((c.h+7)/8)+1,4,bins);
        upload(headInput[2],nIds,4,ids);
        ctx->UpdateSubresource(viewBuffer.Get(),0,nullptr,&c,0,0);
        ID3D11Buffer* cb[]={viewBuffer.Get(),frameBuffer.Get()};
        ctx->CSSetConstantBuffers(0,2,cb);
        ID3D11UnorderedAccessView* dst[5];
        for(UINT i=0;i<5;++i)dst[i]=output[i].uav.Get();
        ctx->CSSetUnorderedAccessViews(0,5,dst,nullptr);
        if(rebuild) {
            history.begin(ctx.Get(),width,height,viewBuffer.Get(),frameBuffer.Get());
            for(UINT i=0;i<samples;++i) {
                const UINT slot=slots[i];
                if(slot>=sizes.size())throw std::runtime_error("Invalid trail frame slot");
                UINT n=sizes[slot];
                if(!n)continue;
                UINT groups=(n+255)/256,gx=std::min(groups,65535u);
                FrameParams frame{n,gx,weights[i],0};
                D3D11_MAPPED_SUBRESOURCE block{};
                check(ctx->Map(frameBuffer.Get(),0,D3D11_MAP_WRITE_DISCARD,0,&block),"map trail constants");
                std::memcpy(block.pData,&frame,sizeof(frame));ctx->Unmap(frameBuffer.Get(),0);
                history.add(ctx.Get(),frames[slot].srv.Get(),n);
            }
            history.end(ctx.Get());
        }
        ID3D11ShaderResourceView* trail=history.view(0);
        ctx->CSSetShaderResources(4,1,&trail);
        if(rebuild) {
            UINT x=(c.smallW+7)/8,y=(c.smallH+7)/8;
            stage(reduce.Get(),x,y);stage(blurX.Get(),x,y);stage(blurY.Get(),x,y);
        }
        ID3D11ShaderResourceView* in[]={nullptr,headInput[0].srv.Get(),headInput[1].srv.Get(),headInput[2].srv.Get()};
        ctx->CSSetShaderResources(0,4,in);
        stage(compose.Get(),c.tilesX,(c.h+7)/8);
        ID3D11ShaderResourceView* emptyIn[5]={};
        ID3D11UnorderedAccessView* emptyOut[5]={};
        ctx->CSSetShaderResources(0,5,emptyIn);ctx->CSSetUnorderedAccessViews(0,5,emptyOut,nullptr);
        if(pixels)read(pixels);
    }
    void release(){display.release();}
    void present(UINT dst){display.present(dev.Get(),ctx.Get(),output[4].uav.Get(),width,height,dst);}
    void read(void* pixels) {
        ctx->CopyResource(staging.Get(),output[4].buf.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        check(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map),"read close-up frame");
        std::memcpy(pixels,map.pData,size_t(width)*height*4);ctx->Unmap(staging.Get(),0);
    }
};

#define API extern "C" __declspec(dllexport)
API void* closeup_open(const char* source,unsigned slots,int warp,char* label,unsigned nl,char* error,unsigned ne) {
    try {
        auto p=std::make_unique<Closeup>(source,slots,warp!=0);
        std::snprintf(label,nl,"%s",p->label.c_str());return p.release();
    } catch(const std::exception& ex){std::snprintf(error,ne,"%s",ex.what());return nullptr;}
}
API int closeup_cache(void* ptr,unsigned slot,unsigned n,const void* points,char* error,unsigned ne) {
    try {static_cast<Closeup*>(ptr)->cache(slot,n,points);return 1;}
    catch(const std::exception& ex){std::snprintf(error,ne,"%s",ex.what());return 0;}
}
API int closeup_draw(void* ptr,const ViewParams* view,int rebuild,unsigned n,const unsigned* slots,
                     const float* weights,unsigned nh,const void* points,const unsigned* bins,unsigned ni,
                     const unsigned* indices,void* rgb,char* error,unsigned ne) {
    try {static_cast<Closeup*>(ptr)->render(*view,rebuild!=0,n,slots,weights,nh,points,bins,ni,indices,rgb);return 1;}
    catch(const std::exception& ex){std::snprintf(error,ne,"%s",ex.what());return 0;}
}
API void closeup_close(void* ptr){delete static_cast<Closeup*>(ptr);}

DISPLAY_API(Closeup,closeup)
