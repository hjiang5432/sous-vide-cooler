"""Write a ParaView time series of dye leaving the AN525 at 8 L/min.

Four lid-hole positions sit side by side, left to right:
corner, short end, long side, center. Press Play in ParaView.
"""

import os
import struct

import numpy as np

from bath import JET_WIDTH, LENGTH, POSITIONS, SKIRT_RADIUS, aim_vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VTK_DIR = os.path.join(ROOT, "results", "vtk")
OUT = os.path.join(ROOT, "results", "paraview")
NU = 2.0e-5
DURATION = 10.0
FRAME_DT = 0.25
GAP = 24


def load_case(name):
    path = os.path.join(VTK_DIR, f"{name}_8lpm.vtk")
    with open(path, encoding="ascii") as handle:
        lines = handle.readlines()
    nx, ny, _nz = (int(v) for v in lines[4].split()[1:])
    origin = [float(v) for v in lines[5].split()[1:]]
    spacing = [float(v) for v in lines[6].split()[1:]]
    vel = np.zeros((ny, nx, 3), dtype=np.float64)
    start = next(i for i, line in enumerate(lines) if line.startswith("VECTORS")) + 1
    for n, line in enumerate(lines[start : start + nx * ny]):
        j, i = divmod(n, nx)
        vel[j, i] = [float(v) for v in line.split()]
    return vel, origin, spacing


def jet_mask(x, y, cx, cy, aim):
    radius = np.hypot(x - cx, y - cy)
    cosine = ((x - cx) * aim[0] + (y - cy) * aim[1]) / np.maximum(radius, 1.0e-8)
    half = (JET_WIDTH / SKIRT_RADIUS) / 2.0
    return (radius > SKIRT_RADIUS) & (radius < SKIRT_RADIUS + 0.022) & (cosine >= np.cos(half))


def advect(dye, ux, uy, jet, dx, dt):
    east = np.zeros_like(dye)
    east[:, :-1] = dye[:, 1:]
    west = np.zeros_like(dye)
    west[:, 1:] = dye[:, :-1]
    north = np.zeros_like(dye)
    north[:-1, :] = dye[1:, :]
    south = np.zeros_like(dye)
    south[1:, :] = dye[:-1, :]
    flux_e = np.where(ux >= 0.0, ux * dye, ux * east)
    flux_w = np.where(ux >= 0.0, ux * west, ux * dye)
    flux_n = np.where(uy >= 0.0, uy * dye, uy * north)
    flux_s = np.where(uy >= 0.0, uy * south, uy * dye)
    dye = dye - dt * ((flux_e - flux_w) + (flux_n - flux_s)) / dx
    dye += dt * NU * ((west - 2.0 * dye + east) + (south - 2.0 * dye + north)) / dx**2
    dye = np.clip(dye, 0.0, 1.0)
    dye[jet] = 1.0
    return dye


def write_vti(path, origin, spacing, arrays):
    """arrays is a list of (name, numpy array, ncomponents)."""
    packed = []
    for _name, values, ncomp in arrays:
        block = np.ascontiguousarray(values, dtype="<f4")
        packed.append((ncomp, block))
    ny, nx = packed[0][1].shape[:2]
    pieces = []
    offset = 0
    payload = b""
    for (name, _values, ncomp), (_nc, block) in zip(arrays, packed):
        extra = f' NumberOfComponents="{ncomp}"' if ncomp > 1 else ""
        pieces.append(
            f'        <DataArray type="Float32" Name="{name}"{extra} format="appended" offset="{offset}"/>'
        )
        payload += struct.pack("<I", block.nbytes) + block.tobytes()
        offset += 4 + block.nbytes
    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian" header_type="UInt32">\n'
        f'  <ImageData WholeExtent="0 {nx - 1} 0 {ny - 1} 0 0" '
        f'Origin="{origin[0]:.8e} {origin[1]:.8e} 0" '
        f'Spacing="{spacing[0]:.8e} {spacing[1]:.8e} 1">\n'
        f'    <Piece Extent="0 {nx - 1} 0 {ny - 1} 0 0">\n'
        '      <PointData Scalars="speed" Vectors="velocity">\n'
        + "\n".join(pieces)
        + "\n      </PointData>\n"
        "    </Piece>\n"
        "  </ImageData>\n"
        '  <AppendedData encoding="raw">\n_'
    ).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(payload)
        handle.write(b"\n  </AppendedData>\n</VTKFile>\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = []
    for name, cx, cy, _label in POSITIONS:
        vel, origin, spacing = load_case(name)
        ny, nx, _ = vel.shape
        x = origin[0] + np.arange(nx) * spacing[0]
        y = origin[1] + np.arange(ny) * spacing[1]
        xx, yy = np.meshgrid(x, y)
        aim = aim_vector(cx, cy)
        jet = jet_mask(xx, yy, cx, cy, aim)
        solid = (xx - cx) ** 2 + (yy - cy) ** 2 <= SKIRT_RADIUS**2
        cases.append((vel[:, :, 0], vel[:, :, 1], jet, solid))
    ny, nx = cases[0][0].shape
    dx = float(load_case(POSITIONS[0][0])[2][0])
    peak = max(float(np.max(np.hypot(ux, uy))) for ux, uy, _jet, _solid in cases)
    sub_dt = 0.3 * dx / max(peak, 1.0e-3)
    steps_per_frame = max(int(round(FRAME_DT / sub_dt)), 1)
    sub_dt = FRAME_DT / steps_per_frame
    nframes = int(round(DURATION / FRAME_DT)) + 1

    dyes = []
    for _ux, _uy, jet, solid in cases:
        dye0 = np.zeros((ny, nx))
        dye0[jet] = 1.0
        dye0[solid] = 0.0
        dyes.append(dye0)

    # 2 x 2: top row is corner and short end, bottom row is long side and center.
    slots = ((0, 1), (1, 1), (0, 0), (1, 0))
    big_nx = 2 * nx + GAP
    big_ny = 2 * ny + GAP
    origin = [float(load_case(POSITIONS[0][0])[1][0]), float(load_case(POSITIONS[0][0])[1][1])]
    spacing = [dx, dx]
    pvd = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1">',
        "  <Collection>",
    ]
    for frame in range(nframes):
        if frame:
            for _step in range(steps_per_frame):
                for index, (ux, uy, jet, solid) in enumerate(cases):
                    dyes[index] = advect(dyes[index], ux, uy, jet, dx, sub_dt)
                    dyes[index][solid] = 0.0
        dye = np.zeros((big_ny, big_nx), dtype=np.float32)
        speed = np.zeros((big_ny, big_nx), dtype=np.float32)
        fluid = np.zeros((big_ny, big_nx), dtype=np.float32)
        velocity = np.zeros((big_ny, big_nx, 3), dtype=np.float32)
        for index, ((ux, uy, _jet, solid), (col, row)) in enumerate(zip(cases, slots)):
            x0 = col * (nx + GAP)
            y0 = row * (ny + GAP)
            block_speed = np.hypot(ux, uy).astype(np.float32)
            block_speed[solid] = 0.0
            block_fluid = np.ones((ny, nx), dtype=np.float32)
            block_fluid[solid] = 0.0
            dye[y0 : y0 + ny, x0 : x0 + nx] = dyes[index]
            speed[y0 : y0 + ny, x0 : x0 + nx] = block_speed
            fluid[y0 : y0 + ny, x0 : x0 + nx] = block_fluid
            velocity[y0 : y0 + ny, x0 : x0 + nx, 0] = ux
            velocity[y0 : y0 + ny, x0 : x0 + nx, 1] = uy
            velocity[y0 : y0 + ny, x0 : x0 + nx, 0][solid] = 0.0
            velocity[y0 : y0 + ny, x0 : x0 + nx, 1][solid] = 0.0
        name = f"flow_{frame:03d}.vti"
        write_vti(
            os.path.join(OUT, name),
            origin,
            spacing,
            [
                ("dye", dye, 1),
                ("speed", speed, 1),
                ("fluid", fluid, 1),
                ("velocity", velocity, 3),
            ],
        )
        pvd.append(f'    <DataSet timestep="{frame * FRAME_DT:.2f}" file="{name}"/>')
        print(f"frame {frame} t={frame * FRAME_DT:.2f}s", flush=True)
    pvd.extend(["  </Collection>", "</VTKFile>", ""])
    pvd_path = os.path.join(OUT, "flow.pvd")
    with open(pvd_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(pvd))
    print("WROTE", pvd_path, flush=True)


if __name__ == "__main__":
    main()
