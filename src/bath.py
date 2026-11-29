"""Shared geometry for the Coleman 48-quart bath and the Anova AN525-US00.

Lengths are meters. The cooler interior is the rectangle Coleman publishes for
the 48-quart chest: 19.75 x 9.50 x 11.375 in. A straight-wall box of that size
is about 37 quarts; the quart rating is the manufacturer's capacity claim.
"""

# Interior, from Coleman's 48-quart chest listing.
LENGTH_IN = 19.75
WIDTH_IN = 9.50
HEIGHT_IN = 11.375
INCH = 0.0254

LENGTH = LENGTH_IN * INCH
WIDTH = WIDTH_IN * INCH
HEIGHT = HEIGHT_IN * INCH

# Fill depth covers the AN525 max water line (6.02 in) with the skirt off the floor.
WATER_DEPTH = 8.0 * INCH

# AN525-US00 body is 78 mm wide. The clamp is removable and stays above the lid.
SKIRT_DIAMETER = 0.078
SKIRT_RADIUS = SKIRT_DIAMETER / 2.0
# Lid hole is 4 mm larger than the body so the column can pass.
HOLE_DIAMETER = 0.082
HOLE_RADIUS = HOLE_DIAMETER / 2.0

# Skirt stops 15 mm above the floor. Jet slot is on the side of the skirt.
SKIRT_CLEARANCE = 0.015
JET_WIDTH = 0.020
JET_HEIGHT = 0.015

# AN525-US00 nameplate flow. The lid-hole study uses this rate only.
FLOW_LPM = (8.0,)

# Centers, meters from the front-left interior corner. X runs along the length.
# Inset keeps an 11 mm gap between the 78 mm body and the wall.
_INSET = 0.050
POSITIONS = (
    ("corner", _INSET, _INSET, "Corner, 2.0 in from the left and front walls"),
    ("short_end", _INSET, WIDTH / 2.0, "Middle of a short end, 2.0 in from the left wall"),
    ("long_side", LENGTH / 2.0, _INSET, "Middle of the front long side, opposite the hinge"),
    ("center", LENGTH / 2.0, WIDTH / 2.0, "Center of the lid"),
)


def jet_speed(flow_lpm):
    """Nozzle speed for a 20 mm by 15 mm side slot, meters per second."""
    cubic_m_per_s = flow_lpm / 1000.0 / 60.0
    return cubic_m_per_s / (JET_WIDTH * JET_HEIGHT)


def aim_vector(cx, cy):
    """Point the rotatable outlet at the open water, toward the bath center."""
    import math

    ax = LENGTH / 2.0 - cx
    ay = WIDTH / 2.0 - cy
    norm = math.hypot(ax, ay)
    if norm < 1.0e-6:
        return (1.0, 0.0)
    return (ax / norm, ay / norm)
