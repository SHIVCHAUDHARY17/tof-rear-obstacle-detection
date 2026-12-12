"""Sensor concepts for a rear lamp. Each rig is a list of sensors on the vehicle.

Rear-lamp geometry of a mid-size car: lamps at y = +/-0.72 m, z = 0.85 m, bumper at x = 0.
The protected corridor is the area the car is about to reverse into.
"""
from __future__ import annotations

from .sensor import IRTriangulation, MultizoneToF

LAMP_Y = 0.72
LAMP_Z = 0.85
CENTRE_Z = 0.95

CORRIDOR_X = (0.0, 3.0)      # metres behind the bumper
CORRIDOR_HALF_WIDTH = 1.0    # car is 1.85 m wide plus a margin
MIN_OBSTACLE_HEIGHT = 0.10   # anything lower is drivable


def lamp_8x8_wide():
    """Recommended concept: one wide-FoV (60 deg) 8x8 multizone dToF in each rear lamp, toed in 12 deg."""
    return [MultizoneToF("left", (0.0, LAMP_Y, LAMP_Z), yaw_deg=-12, pitch_deg=20, fov_h_deg=60, fov_v_deg=60),
            MultizoneToF("right", (0.0, -LAMP_Y, LAMP_Z), yaw_deg=12, pitch_deg=20, fov_h_deg=60, fov_v_deg=60)]


def lamp_8x8():
    """Same idea with the standard 45 deg field of view."""
    return [MultizoneToF("left", (0.0, LAMP_Y, LAMP_Z), yaw_deg=-12, pitch_deg=20),
            MultizoneToF("right", (0.0, -LAMP_Y, LAMP_Z), yaw_deg=12, pitch_deg=20)]


def centre_8x8():
    return [MultizoneToF("centre", (0.0, 0.0, CENTRE_Z), yaw_deg=0, pitch_deg=20)]


def lamp_4x4():
    return [MultizoneToF("left", (0.0, LAMP_Y, LAMP_Z), yaw_deg=-12, pitch_deg=20, rows=4, cols=4, sub=10),
            MultizoneToF("right", (0.0, -LAMP_Y, LAMP_Z), yaw_deg=12, pitch_deg=20, rows=4, cols=4, sub=10)]


def lamp_single_zone():
    """Two single-zone ToF rangers (27 deg FoV), aimed level so the road is not seen."""
    return [MultizoneToF("left", (0.0, LAMP_Y, LAMP_Z), yaw_deg=-10, pitch_deg=0,
                         fov_h_deg=27, fov_v_deg=27, rows=1, cols=1, sub=24, max_targets=1),
            MultizoneToF("right", (0.0, -LAMP_Y, LAMP_Z), yaw_deg=10, pitch_deg=0,
                         fov_h_deg=27, fov_v_deg=27, rows=1, cols=1, sub=24, max_targets=1)]


def lamp_ir_triangulation():
    return [IRTriangulation("left", (0.0, LAMP_Y, LAMP_Z), yaw_deg=-8),
            IRTriangulation("right", (0.0, -LAMP_Y, LAMP_Z), yaw_deg=8)]


MAIN = lamp_8x8_wide

CONCEPTS = {
    "2x 8x8 dToF 60deg (lamps)": lamp_8x8_wide,
    "2x 8x8 dToF 45deg (lamps)": lamp_8x8,
    "1x 8x8 dToF (centre)": centre_8x8,
    "2x 4x4 dToF (lamps)": lamp_4x4,
    "2x single-zone ToF": lamp_single_zone,
    "2x IR triangulation": lamp_ir_triangulation,
}

# Indicative, relative figures for the trade-off table (not quotes).
CONCEPT_NOTES = {
    "2x 8x8 dToF 60deg (lamps)": dict(cost="medium", complexity="medium", data="2 x 64 zones @ 15 Hz, I2C"),
    "2x 8x8 dToF 45deg (lamps)": dict(cost="medium", complexity="medium", data="2 x 64 zones @ 15 Hz, I2C"),
    "1x 8x8 dToF (centre)": dict(cost="low-medium", complexity="medium", data="64 zones @ 15 Hz, I2C"),
    "2x 4x4 dToF (lamps)": dict(cost="medium", complexity="medium", data="2 x 16 zones @ 60 Hz, I2C"),
    "2x single-zone ToF": dict(cost="low", complexity="low", data="2 distances, I2C"),
    "2x IR triangulation": dict(cost="very low", complexity="very low", data="2 analog voltages"),
}
