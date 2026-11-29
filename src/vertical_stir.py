"""Side view through the long-side hole, with the AN525 collar stopped on the lid.

The cooker can wet only its bottom 6.02 in. In an 11.375 in cavity that leaves the
pump about 5.4 in above the floor. This slice is the jet plane: front wall to
back wall, floor to lid.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from bath import HEIGHT, JET_HEIGHT, SKIRT_DIAMETER, WIDTH, jet_speed
from flow_study import TAU, U_LU, bounce_walls, equilibrium, macro, stream

INCH = 0.0254
MAX_IMMERSION = 6.02 * INCH
SKIRT_BOTTOM = HEIGHT - MAX_IMMERSION
DEAD = 0.02
SPIN_S = 10.0
# Cooker center is 2.0 in from the front wall, the long-side hole.
CENTER_X = 0.050


def main():
    v_jet = jet_speed(8.0)
    dx = 0.0034
    nx = int(round(WIDTH / dx))
    nz = int(round(HEIGHT / dx))
    dx = WIDTH / nx
    dz = HEIGHT / nz
    dt = U_LU * dx / v_jet
    x = (np.arange(nx) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dz
    xx, zz = np.meshgrid(x, z)
    half = SKIRT_DIAMETER / 2.0
    solid = (np.abs(xx - CENTER_X) <= half) & (zz >= SKIRT_BOTTOM)
    jet = (
        (xx > CENTER_X + half)
        & (xx < CENTER_X + half + 0.012)
        & (zz >= SKIRT_BOTTOM)
        & (zz < SKIRT_BOTTOM + JET_HEIGHT)
    )
    suction = (
        (np.abs(xx - CENTER_X) <= half)
        & (zz < SKIRT_BOTTOM)
        & (zz > SKIRT_BOTTOM - 0.012)
    )
    suction_lu = U_LU * (JET_HEIGHT / SKIRT_DIAMETER)
    f = equilibrium(np.ones((nz, nx)), np.zeros((nz, nx)), np.zeros((nz, nx)))
    steps = int(round(SPIN_S / dt))
    report = max(steps // 4, 1)
    for n in range(steps):
        rho, ux, uz = macro(f)
        f += -(1.0 / TAU) * (f - equilibrium(rho, ux, uz))
        f = stream(f)
        bounce_walls(f)
        rho, ux, uz = macro(f)
        if np.any(solid):
            f[:, solid] = equilibrium(rho[solid], np.zeros(np.count_nonzero(solid)), 0.0)
        if np.any(jet):
            f[:, jet] = equilibrium(rho[jet], np.full(np.count_nonzero(jet), U_LU), 0.0)
        if np.any(suction):
            f[:, suction] = equilibrium(rho[suction], 0.0, np.full(np.count_nonzero(suction), suction_lu))
        if n % report == 0:
            peak = float(np.max(np.hypot(*macro(f)[1:])))
            print(f"step {n} lattice peak {peak:.3f}", flush=True)
            if not np.isfinite(peak) or peak > 0.45:
                raise RuntimeError(f"unstable at step {n}: {peak}")

    _rho, ux, uz = macro(f)
    scale = dx / dt
    speed = np.hypot(ux, uz) * scale
    speed[solid] = np.nan
    below = (zz < SKIRT_BOTTOM) & ~solid
    above = (zz >= SKIRT_BOTTOM) & ~solid
    water = ~solid
    below_dead = float(np.mean(speed[below] < DEAD))
    above_dead = float(np.mean(speed[above] < DEAD))
    all_dead = float(np.mean(speed[water] < DEAD))
    print(
        f"skirt bottom {SKIRT_BOTTOM / INCH:.1f} in off the floor; "
        f"below it {below_dead:.0%} under 2 cm/s; "
        f"beside the stick {above_dead:.0%}; whole bath {all_dead:.0%}",
        flush=True,
    )

    fig, ax = plt.subplots(figsize=(6.2, 7.2), constrained_layout=True)
    image = ax.imshow(
        np.nan_to_num(speed) * 100.0,
        origin="lower",
        extent=[0.0, WIDTH / INCH, 0.0, HEIGHT / INCH],
        vmin=0.0,
        vmax=8.0,
        cmap="viridis",
        aspect="equal",
    )
    step = 3
    ax.streamplot(
        x[::step] / INCH,
        z[::step] / INCH,
        np.nan_to_num(ux * scale)[::step, ::step],
        np.nan_to_num(uz * scale)[::step, ::step],
        color="white",
        density=0.9,
        linewidth=0.6,
        arrowsize=0.7,
    )
    ax.add_patch(
        Rectangle(
            ((CENTER_X - half) / INCH, SKIRT_BOTTOM / INCH),
            SKIRT_DIAMETER / INCH,
            (HEIGHT - SKIRT_BOTTOM) / INCH,
            facecolor="0.12",
            edgecolor="white",
            lw=0.8,
            zorder=4,
        )
    )
    ax.axhline(SKIRT_BOTTOM / INCH, color="white", lw=0.6, ls="--")
    ax.set_xlabel("From front wall (in)")
    ax.set_ylabel("Height off the floor (in)")
    ax.set_title(
        f"Collar on the lid. {below_dead * 100:.0f}% of the water under the stick is slower than 2 cm/s."
    )
    fig.colorbar(image, ax=ax, label="Speed (cm/s)")
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "vertical_long_side.png")
    fig.savefig(out, dpi=140)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
