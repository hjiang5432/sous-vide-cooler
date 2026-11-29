# Sous-vide cooler

Where to cut the lid hole for an [Anova Precision Cooker 3.0 (AN525-US00)](https://anovaculinary.com/) in a Coleman 48-quart chest cooler, judged by how well the side jet moves the water.

The study compares four hole positions at the cooker's 8 L/min nameplate flow: corner, middle of a short end, middle of the front long side (opposite the hinge), and the center of the lid. The hole only matters because it decides where the cooker hangs. The 78 mm skirt is a round blockage, and a 20 mm by 15 mm side slot points toward the open water.

## Result

At 8 L/min, the front long side is the only position that keeps most of the bath moving. After 12 seconds, about a third of that bath is still under 2 cm/s, and after 10 seconds of dye leaving the jet only about 18% of the water is still poorly mixed. The other three positions leave roughly 60% of the bath slow and leave a similar share of the dye behind.

| Position | Hole from left, front (in) | Mean speed (cm/s) | Bath under 2 cm/s | Still under-mixed after 10 s |
| --- | --- | --- | --- | --- |
| Corner | 1.97, 1.97 | 3.85 | 59% | 66% |
| Short end | 1.97, 4.75 | 4.11 | 61% | 59% |
| Long side | 9.87, 1.97 | 6.21 | 33% | 18% |
| Center | 9.87, 4.75 | 4.01 | 62% | 61% |

Plan-view speed and streamlines are in `results/speed_8lpm.png`. The bar comparison is `results/deadzone_comparison.png`. Numbers are in `results/metrics.json`.

![Speed at 8 L/min for the four lid holes](results/speed_8lpm.png)

The jet speed is 44.4 cm/s, from 8 L/min through the 20 mm by 15 mm slot.

## What is modeled

The cooler interior is the rectangle Coleman publishes: 19.75 × 9.50 × 11.375 in. A straight-wall box of that size is about 37 quarts; 48 quarts is the manufacturer's capacity claim. Water is filled to 8 in so it covers the AN525 max water line (6.02 in) with the skirt 15 mm off the floor. The lid hole is 82 mm, 4 mm larger than the 78 mm body. Wall holes are inset 50 mm, which leaves about 11 mm between the body and the wall.

Circulation is a 2D lattice-Boltzmann slice through the side jet, not a 3D Navier-Stokes solution. Salome 9.16 builds the bath, the four lid holes, and the water meshes. It does not solve the flow. The lattice viscosity is an eddy viscosity of about 1.2×10⁻³ m²/s, far above water's molecular viscosity, so the pictures show bulk circulation and dead water, not a resolved boundary layer.

## Layout

| Path | Role |
| --- | --- |
| `src/bath.py` | Shared dimensions, hole positions, jet speed, and aim |
| `src/build_cooler.py` | Salome 9.16 geometry and tetrahedral water meshes |
| `src/flow_study.py` | 2D circulation at 8 L/min, plots, VTK, and metrics |
| `src/export_paraview.py` | 10-second dye time series for the four baths |
| `results/paraview/open_flow.py` | ParaView state: dye color and streamlines |
| `geometry/` | STEP water volumes, MED meshes, and the Salome study |

## Run

The flow study needs NumPy and Matplotlib:

```text
python src/flow_study.py
python src/export_paraview.py
```

`flow_study.py` writes `results/speed_8lpm.png`, `results/deadzone_comparison.png`, `results/metrics.json`, and one VTK file per position under `results/vtk/`. `export_paraview.py` reads those VTK files and writes `results/paraview/flow.pvd` plus frames `flow_000.vti` through `flow_040.vti`. Open `flow.pvd` in ParaView, or run `results/paraview/open_flow.py` from ParaView's Python shell. Press Play. Top row is corner and short end; bottom row is long side and center.

Geometry is built inside Salome 9.16, not plain Python:

```text
C:\SALOME-9.16.0\run_salome.bat -t src\build_cooler.py
```

That writes `geometry/water_<position>.step`, `geometry/water_<position>.med`, and `geometry/coleman_48qt_an525.hdf`. Four setups sit side by side in the study. Mesh groups are `cooler_inside_wall`, `water_surface`, and `cooker`.
