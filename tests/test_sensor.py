import numpy as np

from tofrear.geometry import Ground, cast
from tofrear.rigs import MAIN
from tofrear.scenarios import CONDITIONS, ground_truth, make_target
from tofrear.sensor import STATUS_VALID, MultizoneToF


def test_ray_hits_flat_road_at_expected_range():
    o = np.array([0.0, 0.0, 1.0])
    d = np.array([[np.cos(np.radians(30)), 0.0, -np.sin(np.radians(30))]])
    hit = cast(o, d, [], Ground())
    assert np.isclose(hit.t[0], 2.0, atol=1e-9)


def test_ray_hits_box_face_first():
    o = np.array([0.0, 0.0, 0.5])
    d = np.array([[1.0, 0.0, 0.0]])
    hit = cast(o, d, [make_target("wall", 1.5, 0.0)], Ground())
    assert np.isclose(hit.t[0], 1.5) and hit.obj[0] == 0


def test_wall_range_is_measured_accurately():
    s = MultizoneToF("t", (0.0, 0.0, 0.8), pitch_deg=0)
    rng = np.random.default_rng(0)
    m = s.measure([make_target("wall", 2.0, 0.0)], Ground(), CONDITIONS["night"], rng)
    centre = m.distance_m[3:5, 3:5, 0]
    # zone centres are off-axis by a few degrees, so the slant range is a little longer
    assert np.all(np.abs(centre - 2.0) < 0.05)
    assert np.all(m.status[3:5, 3:5, 0] == STATUS_VALID)


def test_sunlight_reduces_detections_of_dark_target():
    s = MultizoneToF("t", (0.0, 0.0, 0.8), pitch_deg=0)
    obj = [make_target("wall", 3.0, 0.0, "dark_cloth")]
    n = {}
    for cond in ("night", "direct sun"):
        rng = np.random.default_rng(1)
        m = s.measure(obj, Ground(), CONDITIONS[cond], rng)
        n[cond] = int((m.status[..., 0] == STATUS_VALID).sum())
    assert n["direct sun"] < n["night"]


def test_ground_truth_corridor():
    assert abs(ground_truth([make_target("child", 1.0, 0.0)]) - 1.0) < 1e-9
    assert ground_truth([make_target("child", 1.0, 2.0)]) is None          # beside the car
    assert ground_truth([make_target("wall", 3.5, 0.0)]) is None           # too far
    assert ground_truth([]) is None


def test_main_rig_is_two_lamp_sensors():
    rig = MAIN()
    assert len(rig) == 2 and rig[0].position[1] > 0 > rig[1].position[1]
