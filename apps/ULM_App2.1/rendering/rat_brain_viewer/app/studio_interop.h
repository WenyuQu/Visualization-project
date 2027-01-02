#pragma once
#include <GL/gl.h>

// WGL_NV_DX_interop2 is optional. Copy into a texture owned by VTK so VTK
// can redraw, save screenshots and overlay the mesh after the lock is released.
// The D3D device owns the source. Neither API ever samples it while the other writes.
class SharedDisplay {
    using Open=HANDLE (WINAPI*)(void*);
    using Close=BOOL (WINAPI*)(HANDLE);
    using Register=HANDLE (WINAPI*)(HANDLE,void*,GLuint,GLenum,GLenum);
    using Unregister=BOOL (WINAPI*)(HANDLE,HANDLE);
    using Lock=BOOL (WINAPI*)(HANDLE,GLint,HANDLE*);
    using Copy=void (APIENTRY*)(GLuint,GLenum,GLint,GLint,GLint,GLint,
                                GLuint,GLenum,GLint,GLint,GLint,GLint,GLsizei,GLsizei,GLsizei);
    Close close=nullptr;
    Unregister unregisterObject=nullptr;
    Lock lock=nullptr,unlock=nullptr;
    Copy copy=nullptr;
    HGLRC context=nullptr;
    HANDLE device=nullptr,object=nullptr;
    GLuint texture=0;
    template<class F> static F proc(const char* name) {
        auto p=wglGetProcAddress(name);
        if(reinterpret_cast<uintptr_t>(p)<=3 || reinterpret_cast<intptr_t>(p)==-1)
            throw std::runtime_error(std::string("Missing OpenGL extension: ")+name);
        return reinterpret_cast<F>(p);
    }
public:
    void reset() {
        if(object)unregisterObject(device,object);
        if(device)close(device);
        if(texture && wglGetCurrentContext()==context)glDeleteTextures(1,&texture);
        object=nullptr; device=nullptr; texture=0; context=nullptr;
    }
    ~SharedDisplay(){reset();}
    void present(ID3D11Device* dev,ID3D11Texture2D* src,GLuint dst,UINT w,UINT h) {
        HGLRC active=wglGetCurrentContext();
        if(!active || !dst || !glIsTexture(dst))throw std::runtime_error("No active VTK texture");
        if(active!=context || !object) {
            reset();
            auto open=proc<Open>("wglDXOpenDeviceNV");
            close=proc<Close>("wglDXCloseDeviceNV");
            auto reg=proc<Register>("wglDXRegisterObjectNV");
            unregisterObject=proc<Unregister>("wglDXUnregisterObjectNV");
            lock=proc<Lock>("wglDXLockObjectsNV");
            unlock=proc<Lock>("wglDXUnlockObjectsNV");
            copy=proc<Copy>("glCopyImageSubData");
            context=active;
            device=open(dev);
            if(!device)throw std::runtime_error("OpenGL and Direct3D cannot share this device");
            glGenTextures(1,&texture);
            object=reg(device,src,texture,GL_TEXTURE_2D,0); // WGL_ACCESS_READ_ONLY_NV
            if(!object)throw std::runtime_error("Cannot register the Direct3D display texture");
        }
        if(!lock(device,1,&object))throw std::runtime_error("Cannot lock the display texture");
        copy(texture,GL_TEXTURE_2D,0,0,0,0,dst,GL_TEXTURE_2D,0,0,0,0,w,h,1);
        GLenum err=glGetError();
        if(!unlock(device,1,&object))throw std::runtime_error("Cannot unlock the display texture");
        if(err!=GL_NO_ERROR)throw std::runtime_error("OpenGL texture copy failed");
    }
};
