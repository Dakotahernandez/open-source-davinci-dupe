import numpy as np
import pytest

from parity import check_parity
from splicewell.color import lut

HEAD = 'TITLE "Test look"\n# made here\n'


def cube_text(n=2, fn=lambda x: x, extra=""):
    return HEAD + f"LUT_3D_SIZE {n}\n{extra}" + "\n".join(" ".join(f"{v:.6f}" for v in fn(c)) for c in lut.identity_cube(n).reshape(-1, 3))


def test_identity_and_order():
    x = np.random.default_rng(1).random((50, 3), np.float32)
    assert np.allclose(lut.parse_cube(cube_text(5)).apply(x), x, atol=1e-6)
    swap = lut.parse_cube(cube_text(2, lambda c: (c[2], c[1], 0)))
    assert np.allclose(swap.apply(np.float32([[1, 0.25, 0.5]])), [[0.5, 0.25, 0]])
    assert swap.title == "Test look" and swap.comments == ("made here",)


def test_tetrahedral_against_scipy_on_the_axes_and_diagonal():
    rng = np.random.default_rng(2)
    cube = rng.random((4, 4, 4, 3), np.float32)
    t = np.linspace(0, 1, 31, dtype=np.float32)
    got = lut.tetrahedral(cube, np.repeat(t[:, None], 3, 1))
    diag = cube[range(4), range(4), range(4)]
    want = np.stack([np.interp(t * 3, range(4), diag[:, k]) for k in range(3)], -1)
    assert np.allclose(got, want, atol=1e-5)  # greys read the grey diagonal only
    for r, g, b in ((2, 1, 3), (3, 3, 3), (0, 0, 0)):  # exact at the points
        assert np.allclose(lut.tetrahedral(cube, np.float32([[r, g, b]]) / 3), cube[b, g, r], atol=1e-6)


def test_domain_1d_and_both(tmp_path):
    one = lut.parse_cube("LUT_1D_SIZE 3\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n0 0 0\n0.25 0.5 0.5\n1 1 1\n")
    assert np.allclose(one.apply(np.float32([[1, 1, 1.5]])), [[0.25, 0.5, 0.75]])
    assert np.allclose(one.apply(np.float32([[9, -9, 2]])), [[1, 0, 1]])
    both = lut.Lut("both", one.shaper, lut.identity_cube(4) ** 2, (0.0,) * 3, (2.0,) * 3)
    lut.write_cube(both, tmp_path / "b.cube")
    again = lut.read(tmp_path / "b.cube")
    x = np.random.default_rng(3).random((99, 3), np.float32) * 2
    assert np.allclose(again.apply(x), both.apply(x), atol=1e-5) and again.title == "both"
    ranged = lut.parse_cube(cube_text(2, extra="LUT_3D_INPUT_RANGE 0.0 4.0\n"))
    assert np.allclose(ranged.apply(np.float32([[4, 2, 1]])), [[1, 0.5, 0.25]])


def test_3dl_runs_blue_fastest():
    grid = [(r, g, b) for r in (0, 4095) for g in (0, 4095) for b in (0, 4095)]
    t = lut.parse_3dl("3DMESH\nMesh 1 12\n0 1023\n" + "\n".join(f"{r} {g} {b}" for r, g, b in grid) + "\nLUT8\ngamma 1.0\n")
    x = np.random.default_rng(1).random((50, 3), np.float32)
    assert np.allclose(t.apply(x), x, atol=1e-5)


def test_hald_picture(tmp_path):
    from PIL import Image

    level = 4
    n = level * level
    a = (lut.identity_cube(n).reshape(level**3, level**3, 3) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(255 - a).save(tmp_path / "h.png")
    x = np.random.default_rng(1).random((50, 3), np.float32)
    assert np.allclose(lut.read(tmp_path / "h.png").apply(x), 1 - x, atol=0.004)
    Image.fromarray(a[:60]).save(tmp_path / "bad.png")
    with pytest.raises(lut.LutError, match="square"):
        lut.read(tmp_path / "bad.png")


@pytest.mark.parametrize("text, says", [
    ("", "LUT_1D_SIZE"), ("LUT_3D_SIZE 2\n0 0 0\n", "cut short"), ("LUT_3D_SIZE x\n", "line 1"), ("LUT_3D_SIZE 900\n", "900"),
    ("LUT_1D_SIZE 2\n0 0 0\n1 1 one\n", "line 3"), ("LUT_1D_SIZE 2\n0 0 0\n1 1\n", "line 3"),
    ("LUT_1D_SIZE 2\nDOMAIN_MIN 1 1 1\nDOMAIN_MAX 1 1 1\n0 0 0\n1 1 1\n", "input range"),
    ("LUT_1D_SIZE 2\nnan 0 0\n0 0 0\n1 1 1\n", "not a number"),
])
def test_bad_files_are_explained(text, says):
    with pytest.raises(lut.LutError, match=says):
        lut.parse_cube(text, "look.cube")


def test_load_keeps_and_refreshes(tmp_path):
    f = tmp_path / "a.cube"
    assert lut.load(str(f)) is None and "missing" in lut.problem(str(f)) and lut.problem("") == ""
    f.write_text(cube_text(2))
    a = lut.load(str(f))
    assert a is lut.load(str(f)) and lut.problem(str(f)) == ""
    f.write_text(cube_text(3))
    assert lut.load(str(f)).size == 3
    f.write_text("LUT_3D_SIZE 3\n")
    assert lut.load(str(f)) is None and "cut short" in lut.problem(str(f))
    (tmp_path / "x.txt").write_text("")
    assert "not a LUT" in lut.problem(str(tmp_path / "x.txt"))


@pytest.mark.gpu
def test_wgsl_matches_numpy(tmp_path):
    f = str(tmp_path / "g.cube")
    lut.write_cube(lut.bake(lambda x: np.stack([x[..., 0] ** 0.7, x[..., 2] * 0.8, 1 - x[..., 1]], -1), 17), f)
    check_parity("color.lut", {"file": f})
    check_parity("color.lut", {"file": f, "intensity": 0.4})
    check_parity("color.lut", {"file": f + ".missing"})
    shaped = lut.Lut("", np.linspace(0, 1, 64, dtype=np.float32)[:, None].repeat(3, 1) ** 0.5, lut.identity_cube(9), (-0.5,) * 3, (1.5,) * 3)
    lut.write_cube(shaped, f)
    check_parity("color.lut", {"file": f})
