"""Build the Coleman bath and four AN525 lid holes in Salome 9.16.

Run from the Salome launcher, not a plain Python:

    C:\\SALOME-9.16.0\\run_salome.bat -t C:\\Users\\haoji\\Projects\\sous-vide-cooler\\src\\build_cooler.py

Units in the study are millimeters. Four setups sit side by side:
corner, short end, front long side, and center.
"""

import inspect
import os
import sys

SCRIPT_FILE = globals().get("__file__") or inspect.getfile(inspect.currentframe())
SRC_DIR = os.path.dirname(os.path.abspath(SCRIPT_FILE))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import salome

salome.salome_init()

import GEOM
import SMESH
from salome.geom import geomBuilder
from salome.smesh import smeshBuilder

from bath import (
    HEIGHT,
    HOLE_RADIUS,
    LENGTH,
    POSITIONS,
    SKIRT_CLEARANCE,
    SKIRT_RADIUS,
    WATER_DEPTH,
    WIDTH,
    aim_vector,
)

MM = 1000.0
ROOT = os.path.dirname(SRC_DIR)
GEOM_DIR = os.path.join(ROOT, "geometry")
os.makedirs(GEOM_DIR, exist_ok=True)

geompy = geomBuilder.New()
smesh = smeshBuilder.New()
axis_z = geompy.MakeVectorDXDYDZ(0, 0, 1)

L = LENGTH * MM
W = WIDTH * MM
H = HEIGHT * MM
WATER = WATER_DEPTH * MM
SKIRT_R = SKIRT_RADIUS * MM
HOLE_R = HOLE_RADIUS * MM
LID_T = 25.0
PITCH = 700.0
SKIRT_Z0 = SKIRT_CLEARANCE * MM


def vertex(x, y, z):
    return geompy.MakeVertex(x, y, z)


def box(x0, y0, z0, x1, y1, z1, name=None):
    return geompy.MakeBoxTwoPnt(vertex(x0, y0, z0), vertex(x1, y1, z1), name)


def cylinder(x, y, z0, radius, height, name=None):
    return geompy.MakeCylinder(vertex(x, y, z0), axis_z, radius, height, name)


def boundary_groups(fluid, ox, oy, name):
    """The cooler inside wall is the water's outer boundary.

    Bottom and four sides lie on that wall. The top is the free surface.
    The hole in the water is the cooker skirt, not the cooler.
    """
    wall_ids = []
    surface_ids = []
    cooker_ids = []
    eps = 1.5
    for face in geompy.ExtractShapes(fluid, geompy.ShapeType["FACE"], True):
        x, y, z = geompy.PointCoordinates(geompy.MakeCDG(face))
        face_id = geompy.GetSubShapeID(fluid, face)
        on_side = (
            abs(x - ox) < eps
            or abs(x - (ox + L)) < eps
            or abs(y - oy) < eps
            or abs(y - (oy + W)) < eps
        )
        if abs(z) < eps or on_side:
            wall_ids.append(face_id)
        elif abs(z - WATER) < eps:
            surface_ids.append(face_id)
        else:
            cooker_ids.append(face_id)
    if not wall_ids or not surface_ids or not cooker_ids:
        raise RuntimeError(
            f"boundary split failed: wall={len(wall_ids)} "
            f"surface={len(surface_ids)} cooker={len(cooker_ids)}"
        )

    def make_group(ids, group_name):
        group = geompy.CreateGroup(fluid, geompy.ShapeType["FACE"])
        geompy.UnionIDs(group, ids)
        geompy.addToStudyInFather(fluid, group, group_name)
        return group

    print(
        f"BOUNDARY {name} wall_faces={len(wall_ids)} "
        f"surface_faces={len(surface_ids)} cooker_faces={len(cooker_ids)}",
        flush=True,
    )
    return (
        make_group(wall_ids, "cooler_inside_wall"),
        make_group(surface_ids, "water_surface"),
        make_group(cooker_ids, "cooker"),
    )


def mesh_water(fluid, groups, name):
    """Tetrahedral mesh of the water. The cooler itself is not meshed."""
    mesh = smesh.Mesh(fluid, f"water_mesh_{name}")
    algo = mesh.Tetrahedron(algo=smeshBuilder.NETGEN_1D2D3D)
    params = algo.Parameters()
    params.SetMaxSize(12.0)
    params.SetMinSize(2.0)
    params.SetSecondOrder(0)
    params.SetOptimize(1)
    params.SetFineness(2)
    params.SetUseSurfaceCurvature(1)
    params.SetQuadAllowed(0)
    for geom_group, group_name in (
        (groups[0], "cooler_inside_wall"),
        (groups[1], "water_surface"),
        (groups[2], "cooker"),
    ):
        mesh.GroupOnGeom(geom_group, group_name, SMESH.FACE)
    ok = mesh.Compute()
    tetras = mesh.GetMesh().NbTetras()
    group_sizes = ", ".join(f"{group.GetName()}={group.Size()}" for group in mesh.GetGroups())
    print(f"WATER_MESH {name} ok={ok} tetras={tetras} {group_sizes}", flush=True)
    if not ok or tetras < 1:
        raise RuntimeError(f"water mesh failed for {name}")
    med_path = os.path.join(GEOM_DIR, f"water_{name}.med")
    mesh.ExportMED(med_path, 0, 41, 1, mesh, 1, [], "", -1, 1)
    print("MED", med_path, flush=True)


def build_one(index, name, hx_m, hy_m):
    ox = index * PITCH
    oy = 0.0
    hx = hx_m * MM
    hy = hy_m * MM
    aim = aim_vector(hx_m, hy_m)

    box(ox, oy, 0.0, ox + L, oy + W, H, f"cooler_inside_{name}")
    water = box(ox, oy, 0.0, ox + L, oy + W, WATER)
    skirt_tool = cylinder(ox + hx, oy + hy, SKIRT_Z0, SKIRT_R, WATER - SKIRT_Z0 + 2.0)
    fluid = geompy.MakeCut(water, skirt_tool, True, f"water_{name}")
    groups = boundary_groups(fluid, ox, oy, name)

    lid_solid = box(ox, oy, H, ox + L, oy + W, H + LID_T)
    hole_tool = cylinder(ox + hx, oy + hy, H - 5.0, HOLE_R, LID_T + 10.0)
    geompy.MakeCut(lid_solid, hole_tool, True, f"lid_{name}")

    cylinder(ox + hx, oy + hy, SKIRT_Z0, SKIRT_R, H + LID_T - SKIRT_Z0, f"skirt_{name}")
    box(
        ox + hx - 39.0,
        oy + hy - 39.0,
        H + LID_T,
        ox + hx + 39.0,
        oy + hy + 39.0,
        H + LID_T + 80.0,
        f"head_{name}",
    )
    jet_start_x = ox + hx + aim[0] * SKIRT_R
    jet_start_y = oy + hy + aim[1] * SKIRT_R
    jet_axis = geompy.MakeVectorDXDYDZ(aim[0], aim[1], 0.0)
    geompy.MakeCylinder(
        vertex(jet_start_x, jet_start_y, 40.0),
        jet_axis,
        4.0,
        55.0,
        f"jet_{name}",
    )

    step_path = os.path.join(GEOM_DIR, f"water_{name}.step")
    geompy.ExportSTEP(fluid, step_path, GEOM.LU_MILLIMETER)
    print("STEP", step_path, flush=True)
    mesh_water(fluid, groups, name)
    return fluid


def main():
    for old in os.listdir(GEOM_DIR):
        if old.startswith("surface_"):
            os.remove(os.path.join(GEOM_DIR, old))
    for index, (name, hx, hy, _label) in enumerate(POSITIONS):
        print(f"BUILD {name}", flush=True)
        build_one(index, name, hx, hy)

    hdf = os.path.join(GEOM_DIR, "coleman_48qt_an525.hdf")
    if os.path.exists(hdf):
        os.remove(hdf)
    salome.myStudy.SaveAs(hdf, 0, 0)
    print("SAVED", hdf, flush=True)


main()
