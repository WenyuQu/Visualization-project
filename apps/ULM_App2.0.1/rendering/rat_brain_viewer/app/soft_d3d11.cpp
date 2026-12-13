// Original soft light accepts an optical history prepared on the CPU.
#include "layer_compositor.h"

#define API extern "C" __declspec(dllexport)
API void* soft_open(const char* source,const float* palette,char* name,unsigned nameSize,char* error,unsigned errorSize) {
    try {
        auto light=std::make_unique<LayerCompositor>(source,palette);
        std::snprintf(name,nameSize,"%s",light->label.c_str());
        return light.release();
    } catch(const std::exception& e) {std::snprintf(error,errorSize,"%s",e.what());return nullptr;}
}
API int soft_draw(void* handle,const SoftParams* p,const float* optical,const float* weights,
                  const float* points,unsigned pointCount,const unsigned* bins,const unsigned* ids,unsigned idCount,
                  unsigned* rgba,char* error,unsigned errorSize) {
    try {
        static_cast<LayerCompositor*>(handle)->draw(*p,optical,weights,points,pointCount,bins,ids,idCount,rgba);
        return 1;
    } catch(const std::exception& e) {std::snprintf(error,errorSize,"%s",e.what());return 0;}
}
API void soft_close(void* handle) {delete static_cast<LayerCompositor*>(handle);}
