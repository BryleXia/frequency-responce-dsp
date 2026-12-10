# Speaker Auto DSP

[![License: MIT](https://img.shields.io/github/license/BryleXia/speaker-auto-dsp)](LICENSE)
![Python 3](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![DSP: minimum phase](https://img.shields.io/badge/DSP-minimum--phase-5C6B7A)
![Room target](https://img.shields.io/badge/room%20target-adapted%20Harman--nearfield-C37D4B)

[简体中文](README.zh-CN.md)

A small toolchain that turns [REW](https://www.roomeqwizard.com/) frequency-response
measurements into correction filters for [Equalizer APO](https://sourceforge.net/projects/equalizerapo/)
on Windows. Two independent pipelines are provided: one for stereo desktop/room
speakers, one for car audio.

| Before | After |
| --- | --- |
| ![Before](校准前.png) | ![After](校准后.jpg) |

## Background

A loudspeaker's anechoic response is not what reaches the listener. Below roughly
200–300 Hz the room's modes dominate: standing waves add several dB at some
frequencies and cancel at others, and the pattern changes with position. Above
that region, boundary reflections and the speaker's own directivity shape the
response more gently but still measurably. A car cabin is the extreme case —
small volume, hard surfaces, and drivers mounted off-axis at unequal distances.

Three consequences drive the design of this tool:

- **A single measurement describes a single point in space.** Averaging several
  microphone positions around the head gives a response that is representative of
  listening rather than of one spot. The averaging is done on energy (power), not
  on dB values, which is what corresponds to summing acoustic power.
- **Not every dip should be filled.** A modal cancellation is a property of the
  sound field at that one position: a filter applies everywhere, so boosting
  overshoots at positions that do not have the null and barely changes the null
  itself, while consuming amplifier and driver headroom. A dip that appears
  consistently at every measured position is more likely a property of the
  speaker and can be corrected. This tool tells the two apart by the spread
  across positions, and limits boost accordingly.
- **The target is not a flat line.** A perceptually neutral steady-state in-room
  response carries a slight bass lift and a gentle downward tilt at high
  frequencies. The room pipeline uses a Harman-style nearfield target: a +3 dB
  low shelf at 105 Hz and −0.5 dB/octave above 1 kHz.

The shelf and tilt figures above are one adaptation, not a published standard
curve: the shape restates the general findings of listening-position preference
research, while the parameters were set for the nearfield desktop monitors this
tool was built around. If you are correcting a different kind of speaker in a
different kind of room — bookshelf speakers at a greater distance, floorstanders,
home theatre — substitute a target suited to that application. The curve lives
in a single function, `harman_nearfield_target` (in `eq_dsp/correction.py`,
re-exported by `eq_common.py`), used by `eq_make.py` — swap it there. The bass
boost ceilings in `eq_make.py` likewise encode the limits of a small 3.5-inch
woofer, not a general rule.

Correction is applied as a **minimum-phase** filter, so the group delay stays low
and no pre-ringing is introduced.

## Requirements

```
pip install numpy matplotlib
```

REW for the measurements, Equalizer APO on the playback device.

## Room EQ

### 1. Measure

With APO bypassed, sweep each channel in REW at several microphone positions
around the listening spot. Export each sweep as a `.txt` file into `原始数据/`,
named `L …` for the left channel and `R …` for the right.

The pipeline accepts exactly one export format — REW's defaults: raw
resolution ("use native resolution"), no smoothing. Fractional-octave (ppo)
exports are rejected outright: the per-octave resample is this pipeline's
job, done once and deterministically, not delegated to the export dialog.

### 2. Generate

```
python eq_make.py
```

Optional flags:

```
python eq_make.py --data-dir path/to/batch --out-dir path/to/out
python eq_make.py --spread-ref path/to/wider_batch   # reuse spread prior across sessions
python eq_make.py --no-sum                           # skip L+R interference veto check
```

Outputs land in `output/`:

| File | Purpose |
| --- | --- |
| `room_eq_48000Hz.wav`, `room_eq_44100Hz.wav` | Stereo minimum-phase FIR kernels (131072 taps) — the recommended output |
| `left_eq.txt`, `right_eq.txt` | GraphicEQ text, for setups where convolution is unavailable |
| `15…19_*.png` | Predicted before/after response, residual against target, and the boost-ceiling curves |
| `20…21_*.png` | L+R sum diagnostics — only when `L+R合成数据/` is present (see below) |

An explicit cut-only L/R balance layer (`lr_balance_trim`, 1/3-octave smoothed,
capped at 6 dB over 40 Hz–6 kHz) runs after per-channel clamping so boost
ceilings cannot drag the phantom centre off-axis. The script then reads each
generated `.wav` back and verifies its magnitude response against the intended
correction (warning above 1.0 dB, aborting above 3.0 dB).

### 3. Apply

In the Equalizer APO configuration, one line:

```
Convolution: E:\…\output\room_eq_48000Hz.wav
```

The kernel's sample rate must match the playback device's sample rate, otherwise
APO will not load it — hence the two variants.

No `Preamp:` line is written. Overall gain and headroom are left to the user; the
script prints the largest boost it applied so an appropriate attenuation can be
chosen.

### 4. Optional: check what the two speakers do together

Everything above equalises each speaker flat *on its own*, which says nothing
about the sum. Two channels can each measure flat and still cancel at the
listening position, because cancellation depends on the relative phase the two
paths arrive with — and no per-channel magnitude filter controls that. Boosting
such a null spends amplifier headroom and driver excursion without filling it.

To see it, measure both channels playing **together** at the same head
positions, same levels, same 90° mic orientation, and export exactly like the
other batches into `L+R合成数据/`:

```
L+R合成数据/
  L+R 90-1 ….txt
  L+R 90-2 ….txt
  ...
```

```
python eq_sum_check.py
```

The script reports `sum_gain` — the measured L+R response minus the incoherent
power sum of the two channels, which reads +3 dB when the speakers add fully in
phase, 0 dB when they add with random relative phase, and negative where they
cancel. It also sanity-checks that the L+R sweep drove the two channels at the
same level as the individual sweeps (the 2–8 kHz sum gain must come out near
0 dB) and refuses to draw conclusions if it did not.

When that directory is present, `eq_make.py` consumes the result automatically
and forbids boost wherever the two channels measurably cancel below 250 Hz;
cuts are never restricted. Without the directory the pipeline behaves exactly
as before.

## Car EQ

Car head units apply one shared curve rather than separate left and right
channels, so this pipeline averages all measurements together. Place the sweeps
for one vehicle in a directory named after it:

```
MyCar/
  L+R MyCar-1.txt
  L+R MyCar-2.txt
  ...
```

```
python car_eq.py --car MyCar                # → output/MyCar_shared_eq.txt
python car_eq.py --car MyCar --slug mycar   # custom output prefix
python car_eq.py --car MyCar --n 4          # use only the first 4 files
python car_eq.py --car MyCar --bass-trim 0  # disable the bass trim (default -5 dB @ 75 Hz)
```

The target is the official Audiofrog in-car curve (shipped as
`audiofrog_target_curve.csv`, with a built-in approximation as fallback), and
the output is written on a fixed grid of 127 integer frequencies for
compatibility with wavelet-style head units. A personal-preference bass trim
(a −5 dB shelf at 75 Hz) is applied on top; `--bass-trim` / `--bass-trim-fc`
tune it, `--bass-trim 0` disables. Vehicle directories are meant to be listed
in `.gitignore`.

## License

[MIT](LICENSE) © 2026 BryleXia
