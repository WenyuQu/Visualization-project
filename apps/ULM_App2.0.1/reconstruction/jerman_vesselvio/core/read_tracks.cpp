// Optional Windows accelerator for MATLAB v7.3 cell arrays of tracker states.
// Use the HDF5 DLL that owns the caller's open file. Never parse MATLAB bytes
// or infer object offsets from a particular acquisition.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdint>
#include <vector>

using Id = std::int64_t;
using Ref = std::uint64_t;
using Consume = int (*)(const double*, std::int64_t, const std::int64_t*, std::int64_t);

namespace {
struct Unsupported {};

void require(bool ok) {
    if (!ok) throw Unsupported{};
}

struct Handle {
    Id id;
    int (*close)(Id);
    Handle(Id value, int (*cleanup)(Id)) : id(value), close(cleanup) { require(id >= 0); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { close(id); }
};

FARPROC symbol(HMODULE library, const char* name) {
    auto address = GetProcAddress(library, name);
    require(address != nullptr);
    return address;
}

// HDF5's public C ABI on Win64. Resolve at run time so a different or missing
// library can use the Python reader without a compiler or a second HDF5 install.
struct Reader {
    HMODULE library;
#define FUNCTION(name, result, ...) \
    using name##Type = result (*)(__VA_ARGS__); \
    name##Type name = reinterpret_cast<name##Type>(symbol(library, #name))
    FUNCTION(H5Iis_valid, int, Id);
    FUNCTION(H5Dopen2, Id, Id, const char*, Id);
    FUNCTION(H5Oclose, int, Id);
    FUNCTION(H5Aexists, int, Id, const char*);
    FUNCTION(H5Rdereference2, Id, Id, Id, int, const void*);
    FUNCTION(H5Dread, int, Id, Id, Id, Id, Id, void*);
    FUNCTION(H5Dget_type, Id, Id);
    FUNCTION(H5Tequal, int, Id, Id);
    FUNCTION(H5Tget_size, std::size_t, Id);
    FUNCTION(H5Tget_class, int, Id);
    FUNCTION(H5Tclose, int, Id);
    FUNCTION(H5Dget_space, Id, Id);
    FUNCTION(H5Sget_simple_extent_npoints, std::int64_t, Id);
    FUNCTION(H5Sget_simple_extent_ndims, int, Id);
    FUNCTION(H5Sget_simple_extent_dims, int, Id, std::uint64_t*, std::uint64_t*);
    FUNCTION(H5Sclose, int, Id);
#undef FUNCTION
    Id number = *reinterpret_cast<const Id*>(symbol(library, "H5T_NATIVE_DOUBLE_g"));
    Id reference = *reinterpret_cast<const Id*>(symbol(library, "H5T_STD_REF_OBJ_g"));

    std::size_t count(Id dataset) {
        Handle space(H5Dget_space(dataset), H5Sclose);
        auto size = H5Sget_simple_extent_npoints(space.id);
        require(size > 0);
        return static_cast<std::size_t>(size);
    }

    bool is_reference(Id dataset) {
        Handle type(H5Dget_type(dataset), H5Tclose);
        if (H5Tequal(type.id, reference) > 0) return true;
        // IEEE floating point and integers up to 32 bits convert exactly to double.
        // Leave wider integers, compound records and other types to NumPy.
        constexpr int integer_type = 0, float_type = 1;
        int kind = H5Tget_class(type.id);
        auto bytes = H5Tget_size(type.id);
        require((kind == integer_type && bytes > 0 && bytes <= 4) ||
                (kind == float_type && (bytes == 4 || bytes == 8)));
        return false;
    }

    void references(Id dataset, std::vector<Ref>& refs) {
        refs.resize(count(dataset));
        require(H5Dread(dataset, reference, 0, 0, 0, refs.data()) >= 0);
    }

    std::size_t direct_rows(Id dataset, bool state) {
        const auto size = count(dataset);
        if (!state) return size;
        if (size == 6) return 1;
        // MATLAB's N-by-6 numeric matrix appears as 6-by-N in HDF5.
        Handle space(H5Dget_space(dataset), H5Sclose);
        require(H5Sget_simple_extent_ndims(space.id) == 2);
        std::uint64_t dims[2];
        require(H5Sget_simple_extent_dims(space.id, dims, nullptr) == 2);
        require(dims[0] == 6 && dims[1] == size / 6);
        return static_cast<std::size_t>(dims[1]);
    }

    void read_numbers(Id dataset, double* dest) {
        require(H5Dread(dataset, number, 0, 0, 0, dest) >= 0);
    }

    void field(Id group, const char* name, int column, bool state, std::vector<Ref>& refs, std::vector<double>& values,
               std::int64_t& length) {
        Handle dataset(H5Dopen2(group, name, 0), H5Oclose);
        bool indirect = is_reference(dataset.id);
        if (indirect) references(dataset.id, refs);
        std::size_t rows = indirect ? refs.size() : direct_rows(dataset.id, state);
        if (column == 0) {
            require(rows <= (values.max_size() - values.size()) / 4);
            length = static_cast<std::int64_t>(rows);
            values.resize(values.size() + 4 * rows);
        } else {
            require(rows == static_cast<std::size_t>(length));
        }
        double* dest = values.data() + values.size() - 4 * rows;
        if (!indirect && rows > 1) {
            std::vector<double> matrix(count(dataset.id));
            read_numbers(dataset.id, matrix.data());
            for (std::size_t i = 0; i < rows; ++i, dest += 4) {
                if (state) {
                    dest[0] = matrix[i];
                    dest[1] = matrix[2 * rows + i];
                    dest[2] = matrix[4 * rows + i];
                } else {
                    dest[column] = matrix[i];
                }
            }
            return;
        }
        for (std::size_t i = 0; i < rows; ++i, dest += 4) {
            double raw[6];
            if (indirect) {
                Handle item(H5Rdereference2(group, 0, 0, &refs[i]), H5Oclose);
                require(!is_reference(item.id) && count(item.id) == (state ? 6 : 1));
                read_numbers(item.id, raw);
            } else {
                read_numbers(dataset.id, raw);
            }
            if (state) {
                dest[0] = raw[0];
                dest[1] = raw[2];
                dest[2] = raw[4];
            } else {
                dest[column] = raw[0];
            }
        }
    }

    void read(Id file, Consume consume, bool centroids = false) {
        require(H5Iis_valid(file) > 0 && H5Tget_size(reference) == sizeof(Ref));
        Handle linked(H5Dopen2(file, "SL_linked", 0), H5Oclose);
        require(is_reference(linked.id));
        std::vector<Ref> groups, refs;
        references(linked.id, groups);
        std::vector<double> values;
        std::vector<std::int64_t> lengths;
        auto flush = [&]() {
            require(consume(values.data(), values.size() / 4, lengths.data(), lengths.size()) == 0);
            values.clear();
            lengths.clear();
        };
        for (const auto& ref : groups) {
            Handle group(H5Rdereference2(file, 0, 0, &ref), H5Oclose);
            require(H5Aexists(group.id, "MATLAB_empty") == 0);
            std::int64_t length = 0;
            // The viewer displays centroids. Vessel votes use the tracker's state instead.
            if (centroids) {
                field(group.id, "centroid_x", 0, false, refs, values, length);
                field(group.id, "centroid_y", 1, false, refs, values, length);
                field(group.id, "centroid_z", 2, false, refs, values, length);
            } else {
                field(group.id, "x_upd", 0, true, refs, values, length);
            }
            field(group.id, "frame", 3, false, refs, values, length);
            lengths.push_back(length);
            // Keep whole trajectories together so each trajectory votes once per voxel.
            if (values.size() / 4 >= 160000 || lengths.size() >= 32000) flush();
        }
        if (!lengths.empty()) flush();
    }
};
}  // namespace

extern "C" __declspec(dllexport) int read_tracks(HMODULE library, Id file, Consume consume) noexcept {
    try {
        Reader reader{library};
        reader.read(file, consume);
        return 0;
    } catch (...) {
        // The caller discards every partial batch before using the general reader.
        return 1;
    }
}

extern "C" __declspec(dllexport) int read_centroids(HMODULE library, Id file, Consume consume) noexcept {
    try {
        Reader reader{library};
        reader.read(file, consume, true);
        return 0;
    } catch (...) {
        return 1;
    }
}
