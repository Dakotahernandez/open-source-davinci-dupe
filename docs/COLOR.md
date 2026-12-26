# Colour in Splicewell

Pictures are float32 RGBA in the timeline's space: Rec.709 primaries, D65 white, coded for a gamma 2.4
screen (BT.1886 with a black of zero). 0 is black, 1 is white. Values outside 0 to 1 are kept from one
effect to the next, so a highlight pushed above 1 by one node can be brought back by a later one. They are
limited only when a frame is shown or written.

Alpha is never changed by a colour effect. Every effect has a numpy version, which is the reference, and a
WGSL version that must agree with it (`tests/test_color_effects.py`, `tests/test_color_spaces.py`).

Luma is `Y = 0.2126 R + 0.7152 G + 0.0722 B` on the coded signal. "Linear light" means `sign(x) |x|^2.4`.

## Primaries

`color.primaries` works in this order. Each wheel is (red, green, blue, master).

| Step | Formula |
|---|---|
| Balance | linear light, 3 x 3 matrix, back to coded. See below |
| Lift, gain, offset | `x = (x + L (1 - x)) G + O`, with `L = lift + master`, `G = gain x master`, `O = offset + master` |
| Gamma | `x = x^(1 / g)` for x above 0, unchanged below, `g = gamma x master` |
| Contrast | `x = (x - pivot) contrast + pivot`. The pivot starts at 0.41, which is 18% grey through the Rec.709 camera curve |
| Shadows | `x = x (1 + k (1 - Y)^3)`, k is 1.8 s for s above 0 and 0.9 s below, s from -1 to 1 |
| Highlights | `x = x (1 + 0.22 h S(0.4, 1, Y) / Y)`, S is a smooth step. -1 brings 1.2 down to 0.98 |
| Hue, saturation | turn and scale of Cb and Cr. Luma stays |
| Colour boost | saturation times `1 + b (1 - c)^2`, c is the largest channel minus the smallest |
| Midtone detail | adds `d 4Y (1 - Y)` times the luma minus its blur (12 pixels, one sigma, at timeline size) |

The shadow and highlight sliders together never turn a tone order round, a test runs their extremes.

Lift, gain, offset and gamma are the same as an ASC CDL with `slope = G (1 - L)`, `offset = G L + O` and
`power = 1 / g`. `color.cdl.from_primaries` does that conversion and names what a CDL can't hold.

### Temperature and tint

Temperature is in mireds (1,000,000 over kelvin). White moves along the black body line, shifted so that it
passes through D65. The picture is adapted with the Bradford matrix in linear light. Plus warms a neutral
picture. Minus is the exact inverse of the plus matrix, so -158 makes a scene lit at 3200 K and shot as
daylight neutral. Tint moves white at a right angle to that line, 0.0003 in CIE 1960 (u, v) a step, minus is
green and plus magenta.

- Black body line in (u, v): M. Krystek, "An algorithm to calculate correlated colour temperature", 1985.
- Bradford matrix: as in the ICC specification, annex E.

## Tone range wheels

`color.log_wheels` picks tones by luma. The shadow weight is `1 - S(low - w, low + w, Y)`, the highlight
weight `S(high - w, high + w, Y)`, and the midtone weight is what is left, so the three always add up to 1.
Each wheel adds its colour times its weight.

## Curves

Monotone cubic (Fritsch and Butland, 1984), so a curve never swings past its points. Before the first
point and after the last it is flat. Beyond 0 and 1 it goes on in a straight line at its end slope. The
three curves by hue wrap round. For those and for the two by brightness and saturation, 0.5 is no change.
Saturation and brightness run from 0 to double, and hue 90 degrees either way.

## LUT files

`.cube` with a 1D table, a 3D table or both, `DOMAIN_MIN` and `DOMAIN_MAX`, and the `LUT_1D_INPUT_RANGE` and
`LUT_3D_INPUT_RANGE` lines some programs write. `.3dl` with whole numbers. Hald pictures of level 4 to 11 as
PNG or TIFF. 3D tables use tetrahedral interpolation. Input outside the table's range is held at its edge.
Format: "Cube LUT Specification 1.0" (Adobe, 2013).

A grade can be written as a 3D table. What needs neighbouring pixels or a place in the picture is left out
and named (`color.bake.bake_grade`).

## Colour space change

`color.space_transform` does: decode, exposure in linear light, primaries matrix with Bradford adaptation
where the whites differ, gamut compression, tone curve, encode.

- **Gamut compression** is the curve of the ACES reference gamut compression (threshold 0.8, power 1.2). The
  limit of each channel is worked out from the two gamuts, so the purest source colour lands on the edge.
- **Tone curve** is only used from a log, linear or HDR curve to a screen curve. Linear up to 0.5, then a
  rational bend that puts the chosen level on 1. Mid grey stays at 18%.
- **PQ and HLG** are tied to a reference white of 203 cd/m2 (BT.2408): linear 1.0 is 58% PQ and 75% HLG. HLG
  is the camera side, scene light, with no system gamma.
- Coded values are full range RGB. A camera's 10-bit code value from its paper is divided by 1023.

### Where the formulas come from

| Curve | Source | Points tested |
|---|---|---|
| sRGB | IEC 61966-2-1 | 0.5 gives 0.7354, 18% gives 0.4614 |
| Rec.709 camera | ITU-R BT.709, with the longer constants of BT.2020 | 18% gives 0.4088 |
| Sony S-Log3 | Sony, Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3 | codes 95, 420, 598 for 0, 18, 90% |
| Sony S-Log2 | Sony, S-Log2 formula as in the ACES input transforms | codes 90, 347, 582 |
| Canon Log, Log 2, Log 3 | Canon, Canon Log Gamma Curves, version 1.2 | 18% gives 34.3, 39.8 and 34.3% |
| ARRI LogC3, EI 800 | ARRI, ALEXA Log C Curve: Usage in VFX | 18% gives 0.391007 |
| ARRI LogC4 | ARRI, LogC4 Logarithmic Color Space Specification | 18% gives 0.278396, 0 gives code 95 |
| RED Log3G10 | RED, White Paper on REDWideGamutRGB and Log3G10 | 18% gives one third, 184.322 gives 1 |
| Panasonic V-Log | Panasonic, V-Log/V-Gamut Reference Manual | codes 128, 433, 602 |
| DJI D-Log | DJI, White Paper on D-Log and D-Gamut | 18% gives 39.9% |
| Fujifilm F-Log2 | Fujifilm, F-Log2 Data Sheet | codes 95, 400 |
| PQ | SMPTE ST 2084, ITU-R BT.2100 | 100 and 1000 cd/m2 give 0.508 and 0.752 |
| HLG | ITU-R BT.2100, BT.2408 | 1/12 gives 0.5 |
| ACEScc, ACEScct | Academy S-2014-003, S-2016-001 | 18% gives 0.4136 |

| Primaries | Source |
|---|---|
| Rec.709, Rec.2020, P3-D65 | ITU-R BT.709 and BT.2020, SMPTE EG 432-1 |
| ACES AP0, AP1 | SMPTE ST 2065-1, Academy S-2014-004 |
| Camera gamuts | The maker's paper in the table above. V-Gamut, D-Gamut and the ARRI, Canon, RED and Sony gamuts have D65 white |

RGB to XYZ matrices follow SMPTE RP 177. The tests compare nine of them with published matrices, and check
that every pair of gamuts converts white to white and back again. A maker can revise a curve. Check its
current paper before you rely on one of these for delivery.

## Matching and automatic values

`color/match.py` gives values for the primaries, never a hidden correction.

- **Levels** puts the 0.2% and 99.8% points of the luma on 0.02 and 0.95, with at most four times the contrast.
- **Balance** starts from shades of grey (Finlayson and Trezzi, 2004), then averages what looks nearly grey
  under that light until it settles, and solves for temperature and tint.
- **Match** compares two pictures in Oklab (B. Ottosson, 2020): the spread of lightness, and the average and
  strength of colour in the dark, middle and bright thirds. It solves for lift, gamma, gain and saturation.

## Tracking

`color/track.py` follows corners inside a shape with pyramidal Lucas-Kanade matching and fits one movement,
turn and size to them. Patches are compared with an anchor frame so errors do not add up. It does not follow
perspective or bending shapes.
