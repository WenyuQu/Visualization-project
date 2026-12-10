"""Generate a small deterministic MATLAB file of synthetic 3D microbubble trajectories."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import savemat


def write_tracks(output):
    rng = np.random.default_rng(407)
    cells = np.empty((1, 96), dtype=object)
    x = np.linspace(-0.55, 0.60, 95)
    for i in range(cells.size):
        sign = 1 if i % 2 else -1
        radius = np.sqrt(rng.uniform()) * .047
        angle = rng.uniform(0, 2*np.pi)
        y = sign * .60 * np.maximum(x, 0.) + radius * np.cos(angle)
        z = .9 + .15 * x + radius * np.sin(angle)
        cells[0, i] = np.column_stack((z, x, y, 2.*np.arange(len(x))))
    with output.open("xb") as file:
        savemat(file, {"tracks": cells}, do_compression=True)
    print(f"Generated {cells.size} synthetic trajectories: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_tracks(parser.parse_args().output)
