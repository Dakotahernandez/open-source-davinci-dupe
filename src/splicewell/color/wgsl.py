"""WGSL twins of the helpers in ops.py and curves.py. Put the ones an effect needs before its code."""

LUMA = "fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }\n"

SPOW = "fn spow(x: vec3f, g: f32) -> vec3f { return sign(x) * pow(max(abs(x), vec3f(1e-20)), vec3f(g)); }\n"

# smoothstep() in WGSL is undefined when the edges meet, this one is not.
SSTEP = """fn sstep(a: f32, b: f32, x: f32) -> f32 {
  let t = clamp((x - a) / max(b - a, 1e-6), 0.0, 1.0); return t * t * (3.0 - 2.0 * t);
}
"""

HUE = """fn hue_chroma(c: vec3f) -> vec3f {
  let mx = max(max(c.r, c.g), c.b); let d = mx - min(min(c.r, c.g), c.b);
  if (d <= 1e-6) { return vec3f(0.0, d, mx); }
  var h = 0.0;
  if (mx == c.r) { h = (c.g - c.b) / d; } else if (mx == c.g) { h = 2.0 + (c.b - c.r) / d; } else { h = 4.0 + (c.r - c.g) / d; }
  return vec3f(fract(h / 6.0), d, mx);
}
fn saturation(d: f32, mx: f32) -> f32 { return clamp(d / max(mx, 0.1), 0.0, 1.0); }
"""

# Rows of a 3x3 matrix kept as nine uniforms m0..m8 (see matrix_uniforms).
MATRIX = """fn mat_mul(c: vec3f) -> vec3f {
  return vec3f(dot(c, vec3f(p.m0, p.m1, p.m2)), dot(c, vec3f(p.m3, p.m4, p.m5)), dot(c, vec3f(p.m6, p.m7, p.m8)));
}
"""


def matrix_uniforms(m, prefix: str = "m") -> dict[str, float]:
    return {f"{prefix}{i}": float(v) for i, v in enumerate(m.reshape(-1))}


def matrix_names(prefix: str = "m") -> tuple[str, ...]:
    return tuple(f"{prefix}{i}" for i in range(9))


def lut_reader(table: str) -> str:
    """``read_<table>(x)``: apply_lut() on a table, with the straight line beyond its ends."""
    return f"""fn read_{table}(x: f32) -> f32 {{
  let n = i32(arrayLength(&b_{table})); let t = x * f32(n - 1); let i = i32(clamp(t, 0.0, f32(n - 2)));
  return mix(tab_{table}(i), tab_{table}(i + 1), t - f32(i));
}}
"""
