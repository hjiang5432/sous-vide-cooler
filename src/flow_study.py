"""Plan-view circulation at 8 L/min for four AN525 lid-hole positions.

The lid hole sits in air. It only changes the flow by deciding where the
cooker hangs. The skirt is a round blockage. The side jet is held at the
8 L/min slot speed. Salome 9.16 on Windows has geometry and meshing, not a
Navier-Stokes solver, so the water motion is computed here and written as
VTK for ParaVis.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from bath import (
    JET_WIDTH,
    LENGTH,
    POSITIONS,
    SKIRT_RADIUS,
    WATER_DEPTH,
    WIDTH,
    aim_vector,
    jet_speed,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")

# D2Q9 lattice. Lattice jet speed stays well below the speed of sound.
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int32)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int32)
W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int32)
TAU = 0.65
U_LU = 0.06
NX = 150
DEAD_MPS = 0.02
SPIN_S = 12.0
DYE_S = 10.0
FLOW_LPM = 8.0


def equilibrium(rho, ux, uy):
    usq = ux * ux + uy * uy
    out = np.empty((9,) + rho.shape)
    for i in range(9):
        cu = CX[i] * ux + CY[i] * uy
        out[i] = W[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
    return out


def macro(f):
    rho = np.sum(f, axis=0)
    rho = np.maximum(rho, 1.0e-6)
    ux = (f[1] + f[5] + f[8] - f[3] - f[6] - f[7]) / rho
    uy = (f[2] + f[5] + f[6] - f[4] - f[7] - f[8]) / rho
    return rho, ux, uy


def stream(f):
    g = np.empty_like(f)
    for i in range(9):
        g[i] = np.roll(np.roll(f[i], int(CX[i]), axis=1), int(CY[i]), axis=0)
    return g


def bounce_walls(f):
    # Bottom and top: reflect populations that point back into the bath.
    f[2, 0, :] = f[4, 0, :]
    f[5, 0, :] = f[7, 0, :]
    f[6, 0, :] = f[8, 0, :]
    f[4, -1, :] = f[2, -1, :]
    f[7, -1, :] = f[5, -1, :]
    f[8, -1, :] = f[6, -1, :]
    # Left and right.
    f[1, :, 0] = f[3, :, 0]
    f[5, :, 0] = f[7, :, 0]
    f[8, :, 0] = f[6, :, 0]
    f[3, :, -1] = f[1, :, -1]
    f[6, :, -1] = f[8, :, -1]
    f[7, :, -1] = f[5, :, -1]


class Case:
    def __init__(self, name, cx, cy):
        self.name = name
        self.cx = cx
        self.cy = cy
        self.v_target = jet_speed(FLOW_LPM)
        self.aim = np.array(aim_vector(cx, cy))
        self.dx = LENGTH / NX
        self.ny = int(round(WIDTH / self.dx))
        self.ly = self.ny * self.dx
        self.dt = U_LU * self.dx / self.v_target
        nu_lu = (TAU - 0.5) / 3.0
        self.nu_phys = nu_lu * self.dx * self.dx / self.dt
        x = (np.arange(NX) + 0.5) * self.dx
        y = (np.arange(self.ny) + 0.5) * self.dx
        self.x_c = x
        self.y_c = y
        xx, yy = np.meshgrid(x, y)
        self.solid = (xx - cx) ** 2 + (yy - cy) ** 2 <= SKIRT_RADIUS**2
        radius = np.hypot(xx - cx, yy - cy)
        cosine = ((xx - cx) * self.aim[0] + (yy - cy) * self.aim[1]) / np.maximum(radius, 1.0e-8)
        half = (JET_WIDTH / SKIRT_RADIUS) / 2.0
        self.jet = (radius > SKIRT_RADIUS) & (radius < SKIRT_RADIUS + 0.022) & (cosine >= np.cos(half))
        self.jet &= ~self.solid
        self.ux_lu = np.float64(U_LU * self.aim[0])
        self.uy_lu = np.float64(U_LU * self.aim[1])
        self.f = equilibrium(np.ones((self.ny, NX)), np.zeros((self.ny, NX)), np.zeros((self.ny, NX)))
        self.speed_mps = np.zeros((self.ny, NX))
        self.ux_mps = np.zeros((self.ny, NX))
        self.uy_mps = np.zeros((self.ny, NX))

    def step(self):
        rho, ux, uy = macro(self.f)
        self.f += -(1.0 / TAU) * (self.f - equilibrium(rho, ux, uy))
        self.f = stream(self.f)
        bounce_walls(self.f)
        rho, ux, uy = macro(self.f)
        if np.any(self.solid):
            self.f[:, self.solid] = equilibrium(rho[self.solid], np.zeros(np.count_nonzero(self.solid)), 0.0)
        if np.any(self.jet):
            self.f[:, self.jet] = equilibrium(
                rho[self.jet],
                np.full(np.count_nonzero(self.jet), self.ux_lu),
                np.full(np.count_nonzero(self.jet), self.uy_lu),
            )

    def run(self, seconds):
        steps = int(round(seconds / self.dt))
        report = max(steps // 4, 1)
        for n in range(steps):
            self.step()
            if n % report == 0:
                rho, ux, uy = macro(self.f)
                peak = float(np.max(np.hypot(ux, uy)))
                if not np.isfinite(peak) or peak > 0.4:
                    raise RuntimeError(f"{self.name} lattice speed {peak} at step {n}")
        self._store_speed()

    def _store_speed(self):
        _rho, ux, uy = macro(self.f)
        scale = self.dx / self.dt
        self.ux_mps = ux * scale
        self.uy_mps = uy * scale
        self.speed_mps = np.hypot(self.ux_mps, self.uy_mps)
        self.speed_mps[self.solid] = np.nan
        self.ux_mps[self.solid] = 0.0
        self.uy_mps[self.solid] = 0.0

    def mix_fraction(self, seconds):
        dye = np.zeros((self.ny, NX))
        dye[self.jet] = 1.0
        ux = np.nan_to_num(self.ux_mps)
        uy = np.nan_to_num(self.uy_mps)
        peak = max(float(np.max(np.hypot(ux, uy))), 1.0e-3)
        dt = 0.35 * self.dx / peak
        steps = int(round(seconds / dt))
        dx = self.dx
        for _ in range(steps):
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
            dye += dt * self.nu_phys * (
                (west - 2.0 * dye + east) + (south - 2.0 * dye + north)
            ) / dx**2
            dye[self.solid] = 0.0
            dye = np.maximum(dye, 0.0)
        fluid = dye[~self.solid]
        level = float(fluid.mean())
        if level <= 0.0:
            return 1.0
        return float(np.mean(fluid < 0.25 * level))


def write_vtk(path, case):
    speed = np.where(np.isfinite(case.speed_mps), case.speed_mps, 0.0)
    with open(path, "w", encoding="ascii") as handle:
        handle.write("# vtk DataFile Version 3.0\n")
        handle.write(f"AN525 8 L/min {case.name}\n")
        handle.write("ASCII\n")
        handle.write("DATASET STRUCTURED_POINTS\n")
        handle.write(f"DIMENSIONS {NX} {case.ny} 1\n")
        handle.write(f"ORIGIN {case.dx / 2:.6e} {case.dx / 2:.6e} 0\n")
        handle.write(f"SPACING {case.dx:.6e} {case.dx:.6e} 1\n")
        handle.write(f"POINT_DATA {NX * case.ny}\n")
        handle.write("VECTORS velocity float\n")
        for j in range(case.ny):
            for i in range(NX):
                handle.write(f"{case.ux_mps[j, i]:.5e} {case.uy_mps[j, i]:.5e} 0\n")
        handle.write("SCALARS speed float 1\n")
        handle.write("LOOKUP_TABLE default\n")
        for j in range(case.ny):
            for i in range(NX):
                handle.write(f"{speed[j, i]:.5e}\n")


def draw_panel(ax, case, vmax):
    extent = [0.0, LENGTH / 0.0254, 0.0, case.ly / 0.0254]
    image = ax.imshow(
        case.speed_mps * 100.0,
        origin="lower",
        extent=extent,
        vmin=0.0,
        vmax=vmax,
        cmap="viridis",
        interpolation="bilinear",
        aspect="equal",
    )
    step = 3
    ax.streamplot(
        case.x_c[::step] / 0.0254,
        case.y_c[::step] / 0.0254,
        np.nan_to_num(case.ux_mps)[::step, ::step],
        np.nan_to_num(case.uy_mps)[::step, ::step],
        color="white",
        density=0.85,
        linewidth=0.6,
        arrowsize=0.7,
    )
    ax.add_patch(
        Circle(
            (case.cx / 0.0254, case.cy / 0.0254),
            SKIRT_RADIUS / 0.0254,
            facecolor="0.12",
            edgecolor="white",
            lw=0.8,
            zorder=4,
        )
    )
    ax.annotate(
        "",
        xy=((case.cx + case.aim[0] * 0.09) / 0.0254, (case.cy + case.aim[1] * 0.09) / 0.0254),
        xytext=(case.cx / 0.0254, case.cy / 0.0254),
        arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.2},
        zorder=5,
    )
    fluid = case.speed_mps[~case.solid]
    dead = float(np.mean(fluid < DEAD_MPS))
    ax.set_title(f"{case.name.replace('_', ' ')}\n{dead * 100:.0f}% of bath under 2 cm/s", fontsize=10)
    ax.set_xlabel("From left wall (in)")
    ax.set_ylabel("From front wall (in)")
    return image, dead


def metrics_of(case, unmixed):
    fluid = case.speed_mps[~case.solid]
    fluid = fluid[np.isfinite(fluid)]
    jet_speed_now = case.speed_mps[case.jet]
    jet_speed_now = jet_speed_now[np.isfinite(jet_speed_now)]
    return {
        "position": case.name,
        "flow_lpm": FLOW_LPM,
        "hole_x_in": round(case.cx / 0.0254, 2),
        "hole_y_in": round(case.cy / 0.0254, 2),
        "target_jet_cm_s": round(case.v_target * 100.0, 1),
        "achieved_jet_cm_s": round(float(np.percentile(jet_speed_now, 90)) * 100.0, 1),
        "mean_cm_s": round(float(np.mean(fluid) * 100.0), 2),
        "p10_cm_s": round(float(np.percentile(fluid, 10) * 100.0), 2),
        "dead_fraction_under_2cm_s": round(float(np.mean(fluid < DEAD_MPS)), 4),
        "unmixed_fraction_after_10s": round(unmixed, 4),
        "eddy_viscosity_m2_s": case.nu_phys,
        "aim_x": round(float(case.aim[0]), 3),
        "aim_y": round(float(case.aim[1]), 3),
    }


def plot_flow(cases, path):
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.3), constrained_layout=True)
    finite = np.concatenate([c.speed_mps[~c.solid] for c in cases])
    finite = finite[np.isfinite(finite)]
    vmax = max(8.0, float(np.percentile(finite, 96) * 100.0))
    image = None
    for ax, case in zip(axes, cases):
        image, _dead = draw_panel(ax, case, vmax)
    fig.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label="Speed (cm/s)")
    fig.suptitle(
        "Anova AN525-US00 at 8 L/min. White lines show where the water goes. Arrow is the jet.",
        fontsize=12,
    )
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_bars(records, path):
    labels = [name.replace("_", " ") for name, *_rest in POSITIONS]
    order = [name for name, *_rest in POSITIONS]
    dead = [next(r["dead_fraction_under_2cm_s"] for r in records if r["position"] == name) for name in order]
    unmixed = [next(r["unmixed_fraction_after_10s"] for r in records if r["position"] == name) for name in order]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    x = np.arange(len(labels))
    axes[0].bar(x, dead, color="#4c78a8")
    axes[0].set_xticks(x, labels, rotation=15)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Share of bath under 2 cm/s")
    axes[0].set_title("Slow water after 12 s at 8 L/min")
    axes[1].bar(x, unmixed, color="#f58518")
    axes[1].set_xticks(x, labels, rotation=15)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Share still under 25% of mixed dye")
    axes[1].set_title("Dye left behind 10 s after it leaves the jet")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    os.makedirs(os.path.join(OUT, "vtk"), exist_ok=True)
    for old in os.listdir(os.path.join(OUT, "vtk")):
        if old.endswith(".vtk"):
            os.remove(os.path.join(OUT, "vtk", old))
    records = []
    cases = []
    for name, cx, cy, _label in POSITIONS:
        case = Case(name, cx, cy)
        print(
            f"run {name}: dt={case.dt:.3e}s steps={int(SPIN_S / case.dt)} nu={case.nu_phys:.2e}",
            flush=True,
        )
        case.run(SPIN_S)
        unmixed = case.mix_fraction(DYE_S)
        record = metrics_of(case, unmixed)
        records.append(record)
        cases.append(case)
        write_vtk(os.path.join(OUT, "vtk", f"{name}_8lpm.vtk"), case)
        print(
            f"8 L/min {name}: jet {record['achieved_jet_cm_s']} cm/s, "
            f"mean {record['mean_cm_s']} cm/s, "
            f"dead {record['dead_fraction_under_2cm_s']:.0%}, "
            f"unmixed {record['unmixed_fraction_after_10s']:.0%}",
            flush=True,
        )
    plot_flow(cases, os.path.join(OUT, "speed_8lpm.png"))
    plot_bars(records, os.path.join(OUT, "deadzone_comparison.png"))
    payload = {
        "cooker": "Anova Precision Cooker 3.0 AN525-US00",
        "flow_lpm": FLOW_LPM,
        "cooler": "Coleman 48-quart chest, interior 19.75 x 9.50 x 11.375 in",
        "water_depth_in": round(WATER_DEPTH / 0.0254, 2),
        "skirt_diameter_mm": 78,
        "lid_hole_diameter_mm": 82,
        "jet_slot_mm": [20, 15],
        "model": "2D lattice Boltzmann, horizontal slice through the side jet",
        "eddy_viscosity_m2_s": records[0]["eddy_viscosity_m2_s"],
        "dead_threshold_cm_s": DEAD_MPS * 100.0,
        "cases": records,
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
