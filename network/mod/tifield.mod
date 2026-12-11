TITLE Spatially uniform TI electric field (two parallel sinusoidal fields)

COMMENT
Added 2026-10-13 (not part of ModelDB 141273). Inserted together with the
built-in extracellular mechanism; ex points to e_extracellular of the segment.

  phi(t) = -(1e-3) * pos * E(t)                     (mV; pos in um, E in V/m)
  E(t)   = g(t) * [amp1*sin(2*pi*freq1*(t-ton)) + amp2*sin(2*pi*freq2*(t-ton))]
           for ton <= t < toff, E = 0 otherwise    (t in ms, freq in Hz)
  g(t)   = linear ramp of length tramp (ms) at onset and offset (g = 1 if tramp = 0)

pos is the segment position (um) projected on the field axis; the network code
sets it with the axis along the apical (long) axis of the pyramidal cells (+y in
the original model coordinates), so both TI fields are parallel to that axis.
ex is updated in BEFORE BREAKPOINT and AFTER SOLVE, as in xtra.mod
(Carnevale, ModelDB 114022).
ENDCOMMENT

NEURON {
    SUFFIX tifield
    RANGE pos
    GLOBAL amp1, amp2, freq1, freq2, ton, toff, tramp
    POINTER ex
}

UNITS {
    (mV) = (millivolt)
    (um) = (micron)
    PI = (pi) (1)
}

PARAMETER {
    pos = 0 (um)
    amp1 = 0 (1)
    amp2 = 0 (1)
    freq1 = 0 (1)
    freq2 = 0 (1)
    ton = 0 (ms)
    toff = 1e9 (ms)
    tramp = 0 (ms)
}

ASSIGNED {
    ex (mV)
}

INITIAL {
    ex = phi(t)
}

BEFORE BREAKPOINT {
    ex = phi(t)
}

AFTER SOLVE {
    ex = phi(t)
}

UNITSOFF
FUNCTION phi(tt) {
    phi = -0.001 * pos * efield(tt)
}

FUNCTION efield(tt) {
    LOCAL s, g
    if (tt < ton || tt >= toff) {
        efield = 0
    } else {
        s = 0.001 * (tt - ton)
        g = 1
        if (tramp > 0) {
            if (tt - ton < tramp) {
                g = (tt - ton) / tramp
            }
            if (toff - tt < tramp && (toff - tt) / tramp < g) {
                g = (toff - tt) / tramp
            }
        }
        efield = g * (amp1 * sin(2 * PI * freq1 * s) + amp2 * sin(2 * PI * freq2 * s))
    }
}
UNITSON
