"""Build the viewer's Direct3D shader table using the same inputs as runtime."""
import ctypes as C
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from style_sources import studio_sources, layer_source, macro_source, flow_source


def entries():
    light, trail = studio_sources()
    layer = layer_source()
    macro = macro_source()
    sharp = b"#define CLEAR_LENS 1\n" + macro
    for code in (trail, flow_source(), macro, sharp):
        yield code, "studio_trails.hlsl", "Project", "vs_5_0"
        yield code, "studio_trails.hlsl", "Deposit", "ps_5_0"
    for entry in ("Raster", "Reduce", "Light"):
        yield light, "particle_light.hlsl", entry, "cs_5_0"
    for entry in ("Prepare", "Horizontal", "Vertical", "Material", "Composite"):
        yield b"#define SPARSE_LAYERS 1\n"+layer, "soft_light.hlsl", entry, "cs_5_0"
    yield layer, "layer_exposure.hlsl", "DepositLayer", "cs_5_0"
    for code in (macro, sharp):
        yield code, "macro_layers.hlsl", "Compose", "cs_5_0"
    for entry in ("MakeKeys", "CountDigits", "PrefixDigits", "ScatterDigits"):
        yield macro, "macro_order.hlsl", entry, "cs_5_0"


def compile_shader(source, name, entry, profile):
    dll = C.WinDLL("d3dcompiler_47.dll")
    p, s, u = C.c_void_p, C.c_char_p, C.c_uint
    compile_fn = dll.D3DCompile
    compile_fn.argtypes = (s, C.c_size_t, s, p, p, s, s, u, u, C.POINTER(p), C.POINTER(p))
    compile_fn.restype = C.c_long
    obj, log = p(), p()
    # D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3
    result = compile_fn(source, len(source), name.encode(), None, None, entry.encode(), profile.encode(),
                        (1 << 11) | (1 << 15), 0, C.byref(obj), C.byref(log))

    def method(blob, slot, output):
        table = C.cast(blob, C.POINTER(C.POINTER(p)))[0]
        return C.WINFUNCTYPE(output, p)(table[slot])(blob)

    def contents(blob):
        return C.string_at(method(blob, 3, p), method(blob, 4, C.c_size_t))

    try:
        if result < 0:
            message = contents(log).decode(errors="replace") if log else str(result)
            raise RuntimeError(f"{name} {entry} {message}")
        return contents(obj)
    finally:
        for blob in (obj, log):
            if blob:
                method(blob, 2, u)


def build(destination):
    sources = {}
    records = []
    with destination.open("w", encoding="ascii") as f:
        def emit(label, data):
            f.write(f"static const unsigned char {label}[] = {{\n")
            for offset in range(0, len(data), 48):
                f.write(",".join(map(str, data[offset:offset+48])) + ",\n")
            f.write("};\n")

        for i, (source, name, entry, profile) in enumerate(entries()):
            if source not in sources:
                sources[source] = f"source{len(sources)}"
                emit(sources[source], source)
            blob = compile_shader(source, name, entry, profile)
            emit(f"code{i}", blob)
            src = sources[source]
            records.append(f'{{{src},sizeof({src}),"{name}","{entry}","{profile}",code{i},sizeof(code{i})}},\n')
        f.write("static const ShaderEntry programs[] = {\n")
        f.writelines(records)
        f.write("};\n")
    print(f"Compiled {len(records)} shader entry points.")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
