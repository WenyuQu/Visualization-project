"""One source of truth for offline compilation and dynamic material overrides."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def studio_sources():
    from speed_colour import shader_source
    return (b"#define RESIDENT_TRAILS 1\n" + shader_source(HERE / "particle_light.hlsl"),
            (HERE / "studio_trails.hlsl").read_bytes())


def layer_source():
    from renderer import DEPTH
    from speed_colour import shader_source
    edges = ",".join(f"{x:.12f}" for x in DEPTH[1:-1])
    return (f"#define GPU_EXPOSURE 1\nstatic const float depthEdges[6]={{{edges}}};\n".encode("ascii")
            + shader_source(HERE / "soft_light.hlsl") + b"\n" + (HERE / "layer_exposure.hlsl").read_bytes())


def macro_source():
    from speed_colour import shader_source
    return (b"#define SORTED_EXPOSURE 1\n" + shader_source(HERE / "macro_layers.hlsl")
            + b"\n" + (HERE / "macro_order.hlsl").read_bytes())


def flow_source():
    return (HERE / "spectral.hlsl").read_bytes()
