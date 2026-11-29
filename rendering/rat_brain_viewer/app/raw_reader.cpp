// Read the four measured fields from MATLAB v7.3 SL_linked through the bundled HDF5.
// h5py owns the open file (including its Unicode path). All object IDs below are local.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using Id = int64_t;
using Ref = uint64_t;
using Close = int (*)(Id);

struct Object {
    Id id;
    Close close;
    Object(Id value, Close fn): id(value), close(fn) {
        if (id < 0) throw std::runtime_error("HDF5 object could not be opened");
    }
    Object(const Object&) = delete;
    ~Object() { close(id); }
};

template<class T> T read_value(const unsigned char* p) {
    T result;
    std::memcpy(&result, p, sizeof(result));
    return result;
}

// The source files have little-endian, compact scalar doubles. Use ordinary
// H5Dread for all other layouts. Expected file SHA-256 is checked before entry.
bool compact_double(const unsigned char* file, size_t size, size_t base, Ref ref, double& value) {
    if (base > size || size-base < 136 || ref > size-base-136) return false;
    const auto p=file+base+ref;
    if (p[0]!=1 || read_value<uint16_t>(p+64)!=3 || read_value<uint32_t>(p+72)!=0x003f2011 ||
        read_value<uint16_t>(p+112)!=8 || read_value<uint32_t>(p+120)!=0x00080003) return false;
    value=read_value<double>(p+124);
    return true;
}

extern "C" __declspec(dllexport) int read_tracks(HMODULE library, Id file,
    const unsigned char* mapped, size_t size, size_t base, int cells, int rows,
    int64_t* offsets, double* xyzt, char* message, size_t message_size) {
    try {
        auto symbol=[&](const char* name) {
            auto addr=GetProcAddress(library,name);
            if (!addr) throw std::runtime_error(name);
            return addr;
        };
        #define FN(name,ret,...) auto name=reinterpret_cast<ret(*)(__VA_ARGS__)>(symbol(#name))
        FN(H5Dopen2,Id,Id,const char*,Id); FN(H5Dclose,int,Id); FN(H5Gclose,int,Id);
        FN(H5Rdereference2,Id,Id,Id,int,const void*); FN(H5Dread,int,Id,Id,Id,Id,Id,void*);
        FN(H5Dget_type,Id,Id); FN(H5Tget_class,int,Id); FN(H5Tclose,int,Id);
        FN(H5Dget_space,Id,Id); FN(H5Sget_simple_extent_npoints,int64_t,Id); FN(H5Sclose,int,Id);
        const Id number=*reinterpret_cast<const Id*>(symbol("H5T_NATIVE_DOUBLE_g"));
        const Id reference=*reinterpret_cast<const Id*>(symbol("H5T_STD_REF_OBJ_g"));
        auto count=[&](Id dataset) {
            Object space(H5Dget_space(dataset),H5Sclose);
            return H5Sget_simple_extent_npoints(space.id);
        };
        auto read=[&](Id dataset, Id type, void* buffer) {
            if (H5Dread(dataset,type,0,0,0,buffer)<0) throw std::runtime_error("HDF5 read failed");
        };
        Object linked(H5Dopen2(file,"SL_linked",0),H5Dclose);
        if (cells<=0 || rows<cells || count(linked.id)!=cells) throw std::runtime_error("Cell count mismatch");
        std::vector<Ref> groups(cells), refs;
        read(linked.id,reference,groups.data());
        const char* fields[]={"centroid_x","centroid_y","centroid_z","frame"};
        offsets[0]=0;
        for (int i=0;i<cells;i++) {
            Object group(H5Rdereference2(file,0,0,&groups[i]),H5Gclose);
            for (int axis=0;axis<4;axis++) {
                Object field(H5Dopen2(group.id,fields[axis],0),H5Dclose);
                auto n=count(field.id);
                if (n<1 || n>400 || offsets[i]+n>rows) throw std::runtime_error("Invalid track length");
                if (!axis) offsets[i+1]=offsets[i]+n;
                if (offsets[i+1]!=offsets[i]+n) throw std::runtime_error("Mismatched field lengths");
                Object type(H5Dget_type(field.id),H5Tclose);
                const bool indirect=H5Tget_class(type.id)==7; // H5T_REFERENCE
                if (indirect) { refs.resize(static_cast<size_t>(n)); read(field.id,reference,refs.data()); }
                else if (n!=1) throw std::runtime_error("Unexpected MATLAB scalar layout");
                for (int k=0;k<n;k++) {
                    double& val=xyzt[4*(offsets[i]+k)+axis];
                    if (!indirect) read(field.id,number,&val);
                    else if (!compact_double(mapped,size,base,refs[k],val)) {
                        Object scalar(H5Rdereference2(file,0,0,&refs[k]),H5Dclose);
                        if (count(scalar.id)!=1) throw std::runtime_error("Expected one scalar per reference");
                        read(scalar.id,number,&val);
                    }
                }
            }
        }
        if (offsets[cells]!=rows) throw std::runtime_error("Observation count mismatch");
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(message,message_size,"%s",e.what());
        return 1;
    }
}
