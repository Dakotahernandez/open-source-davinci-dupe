"""Transfer functions and matrices against numbers the makers and standards bodies publish."""

import numpy as np
import pytest

from parity import check_parity
from splicewell.color import spaces
from splicewell.color.spaces import TRANSFERS, decode, encode, rgb_to_rgb, rgb_to_xyz

# Code for 18% grey. Where the paper gives a 10-bit code it is written over 1023.
GREY = {
    "slog3": (420 / 1023, 1e-6), "slog2": (347 / 1023, 5e-4), "clog": (0.3434, 2e-4), "clog2": (0.3983, 2e-4), "clog3": (0.3435, 2e-4),
    "logc3": (0.391007, 1e-6), "logc4": (0.278396, 1e-6), "log3g10": (1 / 3, 1e-6), "vlog": (433 / 1023, 5e-4), "dlog": (0.3988, 2e-4),
    "flog2": (400 / 1023, 5e-4), "acescct": (0.4135884, 1e-6), "acescc": (0.4135884, 1e-6), "rec709": (0.408848, 1e-5), "srgb": (0.461356, 1e-5),
}
OTHER = [
    ("slog3", 0.0, 95 / 1023, 1e-6), ("slog3", 0.9, 598 / 1023, 5e-4), ("slog2", 0.0, 90 / 1023, 5e-4), ("slog2", 0.9, 582 / 1023, 5e-4),
    ("logc3", 0.0, 0.092809, 1e-6), ("logc4", 0.0, 95 / 1023, 1e-6), ("log3g10", 0.0, 0.091551, 1e-6), ("log3g10", 184.322, 1.0, 1e-5),
    ("log3g10", -0.01, 0.0, 1e-9), ("vlog", 0.0, 128 / 1023, 2e-4), ("vlog", 0.9, 602 / 1023, 1.1e-3), ("clog", 0.0, 0.12512248, 1e-8),
    ("clog2", 0.0, 0.092864125, 1e-8), ("clog3", 0.0, 0.12512219, 1e-8), ("flog2", 0.0, 95 / 1023, 1e-5), ("dlog", 0.0, 95 / 1023, 1e-4),
    ("acescct", 1.0, 9.72 / 17.52, 1e-9), ("acescct", 0.0, 0.0729055, 1e-6), ("acescc", 0.0, -0.358447, 1e-6), ("rec709", 1.0, 1.0, 1e-9),
    ("srgb", 1.0, 1.0, 1e-9), ("srgb", 0.5, 0.735357, 1e-6), ("gamma24", 0.5, 0.749154, 1e-6),
    # PQ: 100 and 1000 cd/m2 code to 0.508 and 0.752 (BT.2100). 203 cd/m2 is 58%, and 75% HLG (BT.2408).
    ("pq", 100 / 203, 0.508078, 1e-5), ("pq", 1000 / 203, 0.751827, 1e-5), ("pq", 10000 / 203, 1.0, 1e-7), ("pq", 1.0, 0.58, 1e-3),
    ("hlg", 1.0, 0.75, 1e-9), ("hlg", 1 / spaces.HLG_WHITE, 1.0, 1e-6), ("hlg", 1 / 12 / spaces.HLG_WHITE, 0.5, 1e-9),
]


@pytest.mark.parametrize("name", GREY)
def test_mid_grey(name):
    want, tol = GREY[name]
    assert float(encode(name, np.float64(0.18))) == pytest.approx(want, abs=tol)


@pytest.mark.parametrize("name, x, want, tol", OTHER)
def test_published_points(name, x, want, tol):
    assert float(encode(name, np.float64(x))) == pytest.approx(want, abs=tol)


@pytest.mark.parametrize("name", TRANSFERS)
def test_round_trip_and_order(name):
    low = 0.0 if name in ("pq", "acescc") else -0.02
    x = np.concatenate([np.linspace(low, 0.05, 4001), np.geomspace(0.05, 30, 4001)])
    y = encode(name, x)
    assert np.isfinite(y).all() and (np.diff(y) > -1e-6).all()  # always rising, no step at the joins
    # The makers print their constants to a few digits, which leaves joins open by about 1e-5.
    assert np.abs(np.diff(y))[:4000].max() < 0.13
    assert np.allclose(decode(name, y), x, rtol=2e-4, atol=6e-5)
    codes = np.linspace(0, 1, 1024)
    assert np.allclose(encode(name, decode(name, codes)), codes, atol=2e-4 if name != "log3g10" else 1e-6)


@pytest.mark.parametrize("name", TRANSFERS)
def test_wild_values_stay_finite_in_float32(name):
    v = np.float32([-1e6, -1, -1e-9, 0, 1e-9, 0.5, 2, 50, 1e6])
    for f in (encode, decode):
        out = f(name, v)
        assert out.dtype == np.float32 and np.isfinite(out).all(), out


XYZ = {  # published RGB to XYZ, rows
    "rec709": [[0.4123908, 0.3575843, 0.1804808], [0.2126390, 0.7151687, 0.0721923], [0.0193308, 0.1191948, 0.9505322]],
    "rec2020": [[0.6369580, 0.1446169, 0.1688810], [0.2627002, 0.6779981, 0.0593017], [0.0, 0.0280727, 1.0609851]],
    "p3d65": [[0.4865709, 0.2656677, 0.1982173], [0.2289746, 0.6917385, 0.0792869], [0.0, 0.0451134, 1.0439444]],
    "aces_ap0": [[0.9525524, 0.0, 0.0000937], [0.3439664, 0.7281661, -0.0721325], [0.0, 0.0, 1.0088252]],
    "aces_ap1": [[0.6624542, 0.1340042, 0.1561877], [0.2722287, 0.6740818, 0.0536895], [-0.0055746, 0.0040607, 1.0103391]],
    "arri_wg3": [[0.638008, 0.214704, 0.097744], [0.291954, 0.823841, -0.115795], [0.002798, -0.067034, 1.153294]],
    "sgamut3": [[0.7064827, 0.1288010, 0.1151722], [0.2709797, 0.7866064, -0.0575861], [-0.0096778, 0.0046000, 1.0941356]],
    "red_wide": [[0.735275, 0.068609, 0.146571], [0.286694, 0.842979, -0.129673], [-0.079681, -0.347343, 1.516082]],
    "vgamut": [[0.679644, 0.152211, 0.118600], [0.260686, 0.774894, -0.035580], [-0.009310, -0.004612, 1.102980]],
}


@pytest.mark.parametrize("name", XYZ)
def test_primary_matrices(name):
    assert np.allclose(rgb_to_xyz(name), XYZ[name], atol=2e-4)


def test_conversions():
    # Rec.709 to ACES AP1 with Bradford, as in the ACES documents.
    assert np.allclose(rgb_to_rgb("rec709", "aces_ap1"), [[0.613097, 0.339523, 0.047379], [0.070194, 0.916354, 0.013452], [0.020616, 0.109570, 0.869815]], atol=2e-5)
    assert np.allclose(rgb_to_rgb("aces_ap1", "aces_ap0")[0], [0.6954522, 0.1406787, 0.1638691], atol=1e-6)
    # Rec.2020 to Rec.709 (BT.2087 and BT.2407).
    assert np.allclose(rgb_to_rgb("rec2020", "rec709")[0], [1.6605, -0.5876, -0.0728], atol=1e-4)
    for a in spaces.PRIMARIES:
        for b in spaces.PRIMARIES:
            m = rgb_to_rgb(a, b)
            assert np.allclose(m.sum(1), 1, atol=1e-9)  # white stays white
            assert np.allclose(m @ rgb_to_rgb(b, a), np.eye(3), atol=1e-9)


@pytest.mark.gpu
@pytest.mark.parametrize("name", TRANSFERS)
def test_wgsl_transfer_matches(name):
    here = {"in_primaries": "rec709", "out_primaries": "rec709", "tone_map": "off"}
    check_parity("color.space_transform", here | {"in_transfer": name, "out_transfer": "gamma24"})
    check_parity("color.space_transform", here | {"in_transfer": "gamma24", "out_transfer": name})


@pytest.mark.gpu
def test_wgsl_transform_matches():
    log = {"in_primaries": "sgamut3cine", "in_transfer": "slog3"}
    check_parity("color.space_transform", log)
    check_parity("color.space_transform", log | {"tone_map": "off", "compress_gamut": False})
    check_parity("color.space_transform", log | {"tone_map": "channels", "white": 6.0, "exposure": 0.7})
    check_parity("color.space_transform", {"out_primaries": "rec2020", "out_transfer": "pq", "tone_map": "off"})
