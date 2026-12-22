"""Geometry of the published injected-delay grids only.

The pit label scans grounded positions. An enqueued jump can still execute
on tick 107 (x=10.06): episode.c applies it after movement but before the
fall check. X_HI is a numerical cutoff between samples, not a measurement
of a continuous physical limit. Never extrapolate it to a new speed.
"""
V = 0.07
W_LO, W_HI = 8.921, 9.999
W = W_HI - W_LO
X_HI = 10.065
LAST_EXECUTABLE_X = 10.06
PIT_DELAYS = [0, 4, 8, 12, 14, 15, 16, 17, 18, 20, 24, 31]


def PIT_X(t):
    return 2.5 + V * (t + 1)


def PIT_IN(t):
    return W_LO <= PIT_X(t) <= W_HI


def PIT_HIT(t, d):
    return W_LO <= PIT_X(t + d) <= X_HI


def aim_window(first, last):
    def inside(t):
        return first <= t <= last

    return lambda t, d: inside(t + d), inside


AIM_HIT, AIM_IN = aim_window(45, 55)
AIM_W2_HIT, AIM_W2_IN = aim_window(39, 61)
AIM_W3_HIT, AIM_W3_IN = aim_window(33, 67)
