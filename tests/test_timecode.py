from fractions import Fraction

import pytest

from splicewell.model.timecode import (
    COMMON_RATES,
    can_drop,
    exact_fps,
    format_clock,
    format_tc,
    frames_to_seconds,
    nominal,
    parse_tc,
    rate_label,
    seconds_to_frames,
)

F2997, F5994 = Fraction(30000, 1001), Fraction(60000, 1001)


def test_known_values():
    assert format_tc(0, 24) == "00:00:00:00"
    assert format_tc(86400, Fraction(24000, 1001)) == "01:00:00:00"
    assert format_tc(107892, F2997, True) == "01:00:00;00"
    assert format_tc(1799, F2997, True) == "00:00:59;29"
    assert format_tc(1800, F2997, True) == "00:01:00;02"
    assert format_tc(17982, F2997, True) == "00:10:00;00"
    assert format_tc(3599, F5994, True) == "00:00:59;59"
    assert format_tc(3600, F5994, True) == "00:01:00;04"
    assert format_tc(215784, F5994, True) == "01:00:00;00"
    assert format_tc(24, 24, True) == "00:00:01:00"  # no drop frame at 24


@pytest.mark.parametrize("fps", [r for _, r in COMMON_RATES])
@pytest.mark.parametrize("drop", [False, True])
def test_round_trip(fps, drop):
    n = nominal(fps)
    near = [m * 60 * n + k for m in (0, 1, 2, 9, 10, 11, 20, 59, 60, 61, 599, 1439) for k in range(-12, 13)]
    for f in {*near, *(-x for x in near), *range(-50, 400), *range(0, 200000, 997)}:
        assert parse_tc(format_tc(f, fps, drop), fps, drop) == f


def test_every_label_in_order():
    """Over ten minutes the labels go up by one with only the promised ones missing."""
    labels = [format_tc(f, F2997, True) for f in range(17982 * 2)]
    assert labels == sorted(set(labels))
    assert not [x for x in labels if x[6:] in ("00;00", "00;01") and int(x[3:5]) % 10]


def test_drop_frame_keeps_up_with_the_clock():
    for fps in (F2997, F5994):
        f = seconds_to_frames(24 * 3600, fps)
        assert abs(f - parse_tc("24:00:00;00", fps)) <= 3 * nominal(fps) // 30


def test_parsing():
    assert parse_tc("1:12", 24) == 36
    assert parse_tc("1234", 30) == 12 * 30 + 34
    assert parse_tc("-1:00", 25) == -25
    assert parse_tc("+10", 25) == 10
    assert parse_tc("01000000", 24) == 86400
    assert parse_tc("90:00", 24) == 90 * 24
    assert parse_tc("00:01:00;00", F2997) == parse_tc("00:01:00;02", F2997) == 1800
    assert parse_tc("00:01:00;00", F2997) + 1 == parse_tc("00:01:00;03", F2997)
    assert parse_tc("01:00:00:00", F2997) == 108000 and parse_tc("01:00:00:00", F2997, True) == 107892
    for bad in ("", "abc", "1:2:3:4:5", "00:00:00:24", "00:61:00:00", "::"):
        with pytest.raises(ValueError):
            parse_tc(bad, 24)


def test_seconds_and_rates():
    assert frames_to_seconds(30, F2997) == Fraction(1001, 1000)
    for _, fps in COMMON_RATES:
        assert all(seconds_to_frames(frames_to_seconds(f, fps), fps) == f for f in (-7, 0, 1, 999, 86401))
    assert exact_fps(23.976) == Fraction(24000, 1001) and exact_fps("29.97") == F2997 and exact_fps(15) == 15
    assert rate_label(F5994) == "59.94" and rate_label(Fraction(25, 2)) == "12.5"
    assert can_drop(F2997) and not can_drop(30) and not can_drop(Fraction(24000, 1001))
    assert format_clock(Fraction(3723456, 1000)) == "01:02:03.456"
    assert format_clock(Fraction(1, 2), ",") == "00:00:00,500"
