#pragma once
#include "compute_d3d11.h"

// Draw complete measured trails with hardware blending. The additive floating-point
// targets preserve overlapping, subpixel contributions without a per-pixel CAS loop.
struct Target {
    ComPtr<ID3D11Texture2D> texture;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11ShaderResourceView> srv;
};

template<size_t N>
class TrailRaster {
    ComPtr<ID3D11VertexShader> project;
    ComPtr<ID3D11PixelShader> deposit;
    ComPtr<ID3D11BlendState> blend;
    ComPtr<ID3D11RasterizerState> rasterState;
    std::array<Target,N> history;
    ComPtr<ID3DBlob> graphics(const char* src,const char* entry,const char* profile) {
        ComPtr<ID3DBlob> code,log;
        HRESULT hr=D3DCompile(src,strlen(src),"studio_trails.hlsl",nullptr,nullptr,entry,profile,
                             D3DCOMPILE_ENABLE_STRICTNESS|D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&code,&log);
        if(FAILED(hr)&&log)throw std::runtime_error((char*)log->GetBufferPointer());
        check(hr,entry);
        return code;
    }

public:
    void init(ID3D11Device* dev,const char* source,bool alpha=false) {
        auto vs=graphics(source,"Project","vs_5_0"),ps=graphics(source,"Deposit","ps_5_0");
        check(dev->CreateVertexShader(vs->GetBufferPointer(),vs->GetBufferSize(),nullptr,&project),"project");
        check(dev->CreatePixelShader(ps->GetBufferPointer(),ps->GetBufferSize(),nullptr,&deposit),"deposit");
        D3D11_BLEND_DESC b{};
        auto& t=b.RenderTarget[0];t.BlendEnable=TRUE;
        t.SrcBlend=t.SrcBlendAlpha=t.DestBlend=t.DestBlendAlpha=D3D11_BLEND_ONE;
        if(alpha) {
            t.SrcBlend=D3D11_BLEND_SRC_ALPHA;
            t.DestBlend=t.DestBlendAlpha=D3D11_BLEND_INV_SRC_ALPHA;
        }
        t.BlendOp=t.BlendOpAlpha=D3D11_BLEND_OP_ADD;
        t.RenderTargetWriteMask=D3D11_COLOR_WRITE_ENABLE_ALL;
        check(dev->CreateBlendState(&b,&blend),"add measured exposure");
        D3D11_RASTERIZER_DESC r{};
        r.FillMode=D3D11_FILL_SOLID;r.CullMode=D3D11_CULL_NONE;r.DepthClipEnable=TRUE;
        check(dev->CreateRasterizerState(&r,&rasterState),"set coverage");
    }
    void resize(ID3D11Device* dev,UINT w,UINT h) {
        D3D11_TEXTURE2D_DESC d{};
        d.Width=w;d.Height=h;d.MipLevels=d.ArraySize=d.SampleDesc.Count=1;
        d.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;
        d.BindFlags=D3D11_BIND_RENDER_TARGET|D3D11_BIND_SHADER_RESOURCE;
        for(auto& t:history) {
            t=Target{};
            check(dev->CreateTexture2D(&d,nullptr,&t.texture),"allocate trail texture");
            check(dev->CreateRenderTargetView(t.texture.Get(),nullptr,&t.rtv),"create trail target");
            check(dev->CreateShaderResourceView(t.texture.Get(),nullptr,&t.srv),"create trail view");
        }
    }
    ID3D11ShaderResourceView* view(size_t i) const {return history.at(i).srv.Get();}
    void begin(ID3D11DeviceContext* ctx,UINT width,UINT height,ID3D11Buffer* camera,ID3D11Buffer* batch) {
        const float zero[4]={};
        ID3D11RenderTargetView* targets[N];
        for(size_t i=0;i<N;i++){
            targets[i]=history[i].rtv.Get();
            ctx->ClearRenderTargetView(targets[i],zero);
        }
        bind(ctx,width,height,camera,batch,targets);
    }
    void bind(ID3D11DeviceContext* ctx,UINT width,UINT height,ID3D11Buffer* camera,ID3D11Buffer* batch,
              ID3D11RenderTargetView* const* targets) {
        ctx->OMSetRenderTargets(UINT(N),targets,nullptr);
        ctx->OMSetBlendState(blend.Get(),nullptr,0xffffffff);
        D3D11_VIEWPORT viewport={0,0,float(width),float(height),0,1};
        ctx->RSSetViewports(1,&viewport);ctx->RSSetState(rasterState.Get());
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        ctx->VSSetShader(project.Get(),nullptr,0);ctx->PSSetShader(deposit.Get(),nullptr,0);
        ID3D11Buffer* cb[]={camera,batch};
        ctx->VSSetConstantBuffers(0,2,cb);ctx->PSSetConstantBuffers(0,1,cb);
    }
    void add(ID3D11DeviceContext* ctx,ID3D11ShaderResourceView* points,UINT n) {
        ctx->VSSetShaderResources(0,1,&points);
        ctx->DrawInstanced(4,n,0,0);
    }
    void end(ID3D11DeviceContext* ctx) {
        ID3D11ShaderResourceView* empty=nullptr;
        ctx->VSSetShaderResources(0,1,&empty);
        ctx->OMSetRenderTargets(0,nullptr,nullptr);
    }
};
