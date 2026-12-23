#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

static void check(HRESULT hr, const char* stage) {
    if (FAILED(hr)) {
        char message[240];
        std::snprintf(message,sizeof(message),"%s (HRESULT 0x%08lx)",stage,static_cast<unsigned long>(hr));
        throw std::runtime_error(message);
    }
}

struct Storage {
    ComPtr<ID3D11Buffer> buf;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    UINT capacity=0;
    void allocate(ID3D11Device* dev, UINT items, UINT stride, bool input) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth=std::max(1u,items)*stride;
        d.BindFlags=input?D3D11_BIND_SHADER_RESOURCE:D3D11_BIND_UNORDERED_ACCESS;
        d.StructureByteStride=stride;
        d.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        Storage tmp;
        check(dev->CreateBuffer(&d,nullptr,&tmp.buf),"create structured buffer");
        if (input) check(dev->CreateShaderResourceView(tmp.buf.Get(),nullptr,&tmp.srv),"create read view");
        else check(dev->CreateUnorderedAccessView(tmp.buf.Get(),nullptr,&tmp.uav),"create write view");
        tmp.capacity=items;
        *this=std::move(tmp);
    }
};

#ifdef ULM_STYLE_BANK
bool reuseDevice(ComPtr<ID3D11Device>&, ComPtr<ID3D11DeviceContext>&, std::string&);
void rememberDevice(ID3D11Device*, IDXGIAdapter1*, const std::string&);
HRESULT styleCompile(const char*,const char*,const char*,const char*,ID3DBlob**,ID3DBlob**);
#else
inline HRESULT styleCompile(const char* source,const char* name,const char* entry,const char* profile,
                            ID3DBlob** out,ID3DBlob** error) {
    return D3DCompile(source,std::strlen(source),name,nullptr,nullptr,entry,profile,
        D3DCOMPILE_ENABLE_STRICTNESS|D3DCOMPILE_OPTIMIZATION_LEVEL3,0,out,error);
}
#endif

class ComputeDevice {
protected:
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    void bindDevice(bool warp) {
        D3D_FEATURE_LEVEL levels[]={D3D_FEATURE_LEVEL_11_0}, actual;
        ComPtr<IDXGIAdapter1> selected;
        if (!warp) {
#ifdef ULM_STYLE_BANK
            if (reuseDevice(dev,ctx,label)) return;
#endif
            ComPtr<IDXGIFactory1> factory;
            check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"find graphics adapters");
            std::vector<std::pair<SIZE_T,ComPtr<IDXGIAdapter1>>> adapters;
            for (UINT i=0;;++i) {
                ComPtr<IDXGIAdapter1> a;
                HRESULT hr=factory->EnumAdapters1(i,&a);
                if (hr==DXGI_ERROR_NOT_FOUND) break;
                check(hr,"enumerate adapter");
                DXGI_ADAPTER_DESC1 desc{};
                check(a->GetDesc1(&desc),"adapter description");
                if (!(desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)) adapters.emplace_back(desc.DedicatedVideoMemory,a);
            }
            std::stable_sort(adapters.begin(),adapters.end(),[](auto& a,auto& b){return a.first>b.first;});
            for (auto& entry:adapters)
                if(SUCCEEDED(D3D11CreateDevice(entry.second.Get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,0,levels,1,
                    D3D11_SDK_VERSION,&dev,&actual,&ctx))) {selected=entry.second;break;}
            if (!selected) throw std::runtime_error("No hardware adapter supports D3D11 compute");
            DXGI_ADAPTER_DESC1 desc{};check(selected->GetDesc1(&desc),"identify active adapter");
            char model[512]{};
            WideCharToMultiByte(CP_UTF8,0,desc.Description,-1,model,sizeof(model),nullptr,nullptr);
            label=model;
#ifdef ULM_STYLE_BANK
            rememberDevice(dev.Get(),selected.Get(),label);
#endif
        } else {
            check(D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_WARP,nullptr,0,levels,1,D3D11_SDK_VERSION,
                &dev,&actual,&ctx),"create WARP software device");
            label="Microsoft WARP (CPU)";
        }
    }
    void compile(const char* source,const char* entry,ComPtr<ID3D11ComputeShader>& shader, const char* sourceName="particle_light.hlsl") {
        ComPtr<ID3DBlob> code,log;
        HRESULT hr=styleCompile(source,sourceName,entry,"cs_5_0",&code,&log);
        if (FAILED(hr)&&log) throw std::runtime_error(std::string(entry)+": "+(char*)log->GetBufferPointer());
        check(hr,entry);
        check(dev->CreateComputeShader(code->GetBufferPointer(),code->GetBufferSize(),nullptr,&shader),entry);
    }
    void upload(Storage& s,UINT items,UINT bytes,const void* src) {
        if(s.capacity<items||!s.buf)s.allocate(dev.Get(),std::max(32u,items+items/4),bytes,true);
        if(items) {
            D3D11_BOX region{0,0,0,items*bytes,1,1};
            ctx->UpdateSubresource(s.buf.Get(),0,&region,src,0,0);
        }
    }
public:
    std::string label;
#ifdef ULM_STYLE_BANK
    ~ComputeDevice() {
        // No stale input or output bindings may hold a discarded material alive.
        if (ctx) {ctx->ClearState();ctx->Flush();}
    }
#endif
};
