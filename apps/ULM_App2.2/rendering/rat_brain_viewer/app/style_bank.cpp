// One device per interactive viewer. Large textures and trails remain owned by
// individual styles, so Lite can release them without rebuilding the device.
#include "compute_d3d11.h"
#include <dxgi1_4.h>

namespace {
struct ShaderEntry {
    const unsigned char* src;
    size_t length;
    const char *name, *entry, *profile;
    const unsigned char* bytes;
    size_t size;
};
#include "style_bytecode.inc"

struct Bank {
    ComPtr<ID3D11Device> device;
    ComPtr<IDXGIAdapter3> adapter;
    std::string label;
    UINT hits=0, misses=0, opens=0;
};
thread_local Bank* current=nullptr;
}

#define API extern "C" __declspec(dllexport)
API void* styles_create() noexcept { return new(std::nothrow) Bank(); }
API void styles_destroy(void* handle) noexcept { delete static_cast<Bank*>(handle); }
// The host restores the previous binding on every return, including failure.
API void* styles_bind(void* handle) noexcept {
    auto prior=current;
    current=static_cast<Bank*>(handle);
    return prior;
}
API int styles_usage(void* handle, UINT64* used, UINT64* budget) noexcept {
    auto b=static_cast<Bank*>(handle);
    if(!b || !b->adapter) return 0;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if(FAILED(b->adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&info))) return 0;
    *used=info.CurrentUsage;
    *budget=info.Budget;
    return info.Budget!=0;
}
// WDDM drivers may keep freed intermediate allocations alive on a shared
// device. Drop their caches between large Lite materials, never during playback.
API void styles_trim(void* handle) noexcept {
    auto b=static_cast<Bank*>(handle);
    if(!b || !b->device) return;
    ComPtr<IDXGIDevice3> dxgi;
    if(SUCCEEDED(b->device.As(&dxgi))) dxgi->Trim();
}
API void styles_stats(void* handle, UINT* stats) noexcept {
    auto b=static_cast<Bank*>(handle);
    if(b) {stats[0]=b->hits;stats[1]=b->misses;stats[2]=b->opens;}
}

bool reuseDevice(ComPtr<ID3D11Device>& device, ComPtr<ID3D11DeviceContext>& context,
                 std::string& label) {
    if(!current || !current->device) return false;
    if(FAILED(current->device->GetDeviceRemovedReason())) {
        current->adapter.Reset();
        current->device.Reset();
        return false;
    }
    device=current->device;
    device->GetImmediateContext(context.ReleaseAndGetAddressOf());
    label=current->label;
    return true;
}

void rememberDevice(ID3D11Device* device, IDXGIAdapter1* adapter, const std::string& label) {
    if(!current) return;
    current->device=device;
    current->label=label;
    ++current->opens;
    current->adapter.Reset();
    adapter->QueryInterface(IID_PPV_ARGS(&current->adapter));
}

HRESULT styleCompile(const char* source, const char* name, const char* entry, const char* profile,
                     ID3DBlob** out, ID3DBlob** error) {
    const size_t length=std::strlen(source);
    for(const auto& item:programs) {
        if(length!=item.length || std::strcmp(name,item.name) || std::strcmp(entry,item.entry)
                || std::strcmp(profile,item.profile) || std::memcmp(source,item.src,length)) continue;
        if(current) ++current->hits;
        HRESULT hr=D3DCreateBlob(item.size,out);
        if(SUCCEEDED(hr)) std::memcpy((*out)->GetBufferPointer(),item.bytes,item.size);
        return hr;
    }
    // Never serve stale shaders after a local edit or a palette change.
    if(current) ++current->misses;
    return D3DCompile(source,length,name,nullptr,nullptr,entry,profile,
        D3DCOMPILE_ENABLE_STRICTNESS|D3DCOMPILE_OPTIMIZATION_LEVEL3,0,out,error);
}
