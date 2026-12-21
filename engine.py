"""ГЛЮКОФОН 2: движок трёх приборов (FM / сэмплер / суперсо). Только numpy.

Потокобезопасность: UI-поток ничего не меняет в состоянии напрямую, а кладёт команды
в очередь (Engine.post). Аудиопоток разбирает очередь в начале каждого блока.
"""
import copy
import math
import os
import random
import struct
import threading
import time
import wave
from collections import deque

import numpy as np

SR = 22050
BLK = 768
F32 = np.float32
TAU = 2 * math.pi
A64 = np.arange(BLK * 2, dtype=np.float64)
A32i = np.arange(BLK * 2, dtype=np.int32)
A32f = np.arange(BLK * 2, dtype=F32)
NOISE = np.random.RandomState(5).uniform(-1, 1, SR).astype(F32)
XF = 128  # кроссфейд при перезапуске голоса, сэмплов


def noise(off, m):
    return NOISE[(off + A32i[:m]) % SR]


def ramp(a, b, n):
    if abs(a - b) < 1e-5:
        return F32(b)
    return (a + (b - a) * A32f[:n] / n).astype(F32)


NOTE_N = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(m):
    return f"{NOTE_N[m % 12]}{m // 12 - 1}"


# ======================================================================
# БЫСТРЫЙ ФИЛЬТР (замкнутая форма рекурсии, без циклов по сэмплам и без scipy)
# 2-полюсной НЧ = комплексный однополюсник + FIR-числитель. Блоки по CH сэмплов.
# ======================================================================
CH = 128
_N1 = np.arange(1, CH + 1, dtype=np.float64)
_LP = {}
_OP = {}


def _lp_coef(fc, res):
    fc = min(max(fc, 20.0), SR * .42)
    key = (int(round(math.log2(fc) * 12)), int(min(res, 1.0) * 40))
    e = _LP.get(key)
    if e is not None:
        return e
    fc = 2 ** (key[0] / 12)
    res = key[1] / 40
    w0 = TAU * fc / SR
    cw, sw = math.cos(w0), math.sin(w0)
    if res < .92:
        q = .6 + (res / .92) ** 3 * 40
        al = sw / (2 * q)
        a0 = 1 + al
        r = min(math.sqrt((1 - al) / (1 + al)), .9995)
        th = math.acos(max(-1.0, min(1.0, (2 * cw / a0) / (2 * r))))
        th = max(th, w0 * .7, 2e-3)
        b0 = (1 - cw) / 2 / a0
        so = False
    else:  # самовозбуждение: полюса чуть снаружи круга, амплитуду держит ограничитель
        r = 1 + (res - .92) / .08 * .004
        th = w0
        b0 = (1 - cw) / 2
        so = True
    r = max(r, .35)
    lr = math.log(r)
    pw = np.exp(_N1 * (lr + 1j * th))
    ipw = np.exp(-_N1 * (lr + 1j * th))
    p = r * complex(math.cos(th), math.sin(th))
    c = p / (r * math.sin(th))
    lim = .3 / max(math.sin(th), 1e-3)
    e = (pw, ipw, c, b0, so, lim)
    if len(_LP) > 2500:
        _LP.clear()
    _LP[key] = e
    return e


class LP2:
    """Резонансный НЧ 12 дБ/окт, на высокой резонансе самовозбуждается."""

    def __init__(s):
        s.v = 0j
        s.w1 = s.w2 = 0.0

    def run(s, x, fcs, res):
        m = len(x)
        out = np.empty(m, F32)
        x64 = x.astype(np.float64)
        k = 0
        for a in range(0, m, CH):
            b = min(m, a + CH)
            B = b - a
            fc = float(fcs[k]) if hasattr(fcs, "__len__") else float(fcs)
            k += 1
            pw, ipw, c, b0, so, lim = _lp_coef(fc, res)
            xs = x64[a:b]
            if so and s.v == 0j:
                xs = xs.copy()
                xs[0] += 1e-4
            v = pw[:B] * (s.v + np.cumsum(xs * ipw[:B]))
            sv = v[-1]
            if so:
                mag = abs(sv)
                if mag > lim:
                    sv = sv * (lim / mag)
            s.v = sv
            w = (c * v).imag
            wx = np.empty(B + 2)
            wx[0], wx[1], wx[2:] = s.w2, s.w1, w
            s.w2, s.w1 = wx[-2], wx[-1]
            y = b0 * (wx[2:] + 2 * wx[1:-1] + wx[:-2])
            if so:
                np.clip(y, -.9, .9, out=y)
            out[a:b] = y
        return out


def _op_coef(fc):
    fc = min(max(fc, 15.0), SR * .3)
    key = int(round(math.log2(fc) * 12))
    e = _OP.get(key)
    if e is None:
        a = math.exp(-TAU * 2 ** (key / 12) / SR)
        a = max(a, .35)
        e = (a, a ** _N1, a ** -_N1)
        if len(_OP) > 600:
            _OP.clear()
        _OP[key] = e
    return e


class OnePole:
    """Однополюсный фильтр: mode 'lp' или 'hp' (замкнутая форма)."""

    def __init__(s, mode):
        s.hp = mode == "hp"
        s.y = 0.0
        s.xl = 0.0

    def run(s, x, fc):
        m = len(x)
        out = np.empty(m, F32)
        x64 = x.astype(np.float64)
        for a in range(0, m, CH):
            b = min(m, a + CH)
            B = b - a
            f = float(fc[a // CH]) if hasattr(fc, "__len__") else float(fc)
            al, pw, ipw = _op_coef(f)
            xs = x64[a:b]
            if s.hp:
                d = np.empty(B)
                d[0] = xs[0] - s.xl
                d[1:] = xs[1:] - xs[:-1]
                d *= al
                y = pw[:B] * (s.y + np.cumsum(d * ipw[:B]))
            else:
                y = pw[:B] * (s.y + np.cumsum((1 - al) * xs * ipw[:B]))
            s.y = float(y[-1])
            s.xl = float(xs[-1])
            out[a:b] = y
        return out


# ======================================================================
# Моно-голос с кроссфейдом при перезапуске
# ======================================================================
class Mono:
    def __init__(s):
        s.v = None
        s.dy = []  # [голос, сделано сэмплов, смещение старта в блоке]

    def replace(s, newv, off):
        old = s.v
        if old is not None and old.alive():
            s.dy.append([old, 0, off])
        s.v = newv

    def render(s, n, evs, handle, kenv=None):
        out = None
        pos = 0

        def run(a, b):
            nonlocal out
            v = s.v
            if v is None:
                return
            y = v.seg(b - a, None if kenv is None else kenv[a:b])
            if y is None:
                s.v = None
                return
            if out is None:
                out = np.zeros(n, F32)
            out[a:b] += y

        for off, ev in evs:
            if off > pos:
                run(pos, off)
                pos = off
            handle(s, ev, off)
        if pos < n:
            run(pos, n)
        keep = []
        for d in s.dy:
            c, done, st = d
            m = min(n - st, XF - done)
            y = c.seg(m, None) if m > 0 else None
            if y is not None:
                if out is None:
                    out = np.zeros(n, F32)
                out[st:st + m] += y * (1 - (done + A32f[:m]) / XF)
                d[1] = done + m
                d[2] = 0
                if d[1] < XF:
                    keep.append(d)
        s.dy = keep
        return out


# ======================================================================
# Описания параметров (общие для движка и интерфейса)
# kind: c — ручка 0..1, d — выбор из списка, s — тумблер
# ======================================================================
def P_(v):
    return str(int(v * 100))


def _d(names):
    return lambda v: names[min(len(names) - 1, int(v * len(names)))]


def _sg(v):
    return f"{int((v - .5) * 200):+d}"


MACH = ["KICK", "SNARE", "HAT", "PERC", "TONE", "CHORD"]
CHORDS = [("MAJ", [0, 4, 7]), ("MIN", [0, 3, 7]), ("SUS4", [0, 5, 7]),
          ("MAJ7", [0, 4, 11]), ("MIN7", [0, 3, 10]), ("OCT", [0, 12, 19])]
LFO_DEST = ["PTCH", "MOD", "CUT", "AMP", "RATI"]
LFO_WAVE = ["SIN", "TRI", "SAW", "SQR"]
DIVS = [.25, .5, .75, 1.0, 1.5, 2.0]
DIV_N = ["1/16", "1/8", "3/16", "1/4", "3/8", "1/2"]
SAW_CH = [("1", [0]), ("OCT", [0, 12]), ("5TH", [0, 7]), ("MIN", [0, 3, 7]), ("MAJ", [0, 4, 7])]
BIND_N = ["FREE", "DUCK", "HIT"]

FM_PAGES = {
    "TRIG": [("note", "NOTE", .5, "c", lambda v: note_name(24 + int(round(v * 72)))),
             ("vel", "VEL", .8, "c", lambda v: str(1 + int(round(v * 126)))),
             ("prob", "PROB", 1.0, "c", lambda v: f"{int(round(v * 100))}%"),
             ("nud", "NUDGE", .5, "c", _sg),
             ("plen", "LEN", 1.0, "c", lambda v: str(1 + int(round(v * 15)))),
             ("swing", "SWING", .0, "c", P_)],
    "SRC1": [("ptch", "PTCH", .5, "c", lambda v: f"{(v - .5) * 48:+.1f}"),
             ("rati", "RATIO", .3, "c", lambda v: f"{.5 + v * 7.5:.2f}"),
             ("mod", "MOD", .4, "c", P_),
             ("fdbk", "FDBK", .0, "c", P_),
             ("mdec", "MDEC", .3, "c", lambda v: f"{int((.005 + v * v * 1.2) * 1000)}ms"),
             ("pbnd", "PBND", .3, "c", P_)],
    "SRC2": [("mach", "MACH", .0, "d", _d(MACH)),
             ("harm", "HARM", .0, "d", _d([c[0] for c in CHORDS])),
             ("nois", "NOIS", .1, "c", P_),
             ("driv", "DRIV", .0, "c", P_),
             ("crsh", "CRSH", .0, "c", P_),
             ("fine", "FINE", .5, "c", _sg)],
    "FLTR": [("base", "BASE", .0, "c", lambda v: f"{int(20 * 2 ** (v * 8))}"),
             ("wdth", "WDTH", 1.0, "c", P_),
             ("q", "Q", .1, "c", P_),
             ("fenv", "ENV", .0, "c", P_),
             ("fdec", "FDEC", .3, "c", lambda v: f"{int((.01 + v * v * 1.5) * 1000)}ms"),
             ("keyt", "KEYT", .0, "c", P_)],
    "AMP": [("atk", "ATK", .0, "c", lambda v: f"{int((.0005 + v * v * .3) * 1000)}ms"),
            ("dec", "DEC", .35, "c", lambda v: f"{int((.01 + v * v * 1.6) * 1000)}ms"),
            ("vol", "VOL", .8, "c", P_),
            ("pan", "PAN", .5, "c", _sg),
            ("dly", "DLY", .0, "c", P_),
            ("rev", "REV", .0, "c", P_)],
    "LFO": [("spd", "SPD", .3, "c", lambda v: f"{.1 + v * v * 40:.1f}Hz"),
            ("dep", "DEPTH", .0, "c", P_),
            ("dest", "DEST", .0, "d", _d(LFO_DEST)),
            ("wave", "WAVE", .0, "d", _d(LFO_WAVE)),
            ("fade", "FADE", .0, "c", P_),
            ("trg", "TRIG", 1.0, "s", lambda v: "ON" if v > .5 else "OFF")],
}
FM_ORDER = ["TRIG", "SRC1", "SRC2", "FLTR", "AMP", "LFO"]
STEP_KEYS = ("note", "vel", "prob", "nud", "swing")

FM_DEF = [
    dict(mach=.0, mod=.25, pbnd=.6, dec=.38, nois=.15, rati=.1, vol=.9),
    dict(mach=.2, mod=.5, pbnd=.25, dec=.28, nois=.6, rati=.25, wdth=.9, vol=.75),
    dict(mach=.4, mod=.8, rati=.5, dec=.1, nois=.5, base=.55, pbnd=0, vol=.55, dly=.25),
    dict(mach=.6, mod=.55, rati=.2, pbnd=.3, dec=.3, nois=.0, vol=.7, rev=.2),
    dict(mach=.8, mod=.4, rati=.2, dec=.45, vol=.7, dly=.2, rev=.15),
    dict(mach=.99, mod=.3, rati=.15, dec=.7, atk=.2, wdth=.8, vol=.6, rev=.35),
]
MACH_F0 = [55.0, 190.0, 330.0, 220.0, 261.63, 130.81]
MACH_PB = [5.0, 1.2, .0, 1.5, .0, .0]
MACH_PK = [28.0, 45.0, 1.0, 20.0, 1.0, 1.0]

SMP_SPECS = [
    ("level", "LEVEL", .8, "c", P_), ("pan", "PAN", .5, "c", _sg),
    ("pitch", "PITCH", .5, "c", lambda v: f"{(v - .5) * 48:+.1f}"),
    ("start", "START", .0, "c", P_), ("len", "LENGTH", 1.0, "c", P_),
    ("hicut", "HI CUT", 1.0, "c", lambda v: f"{int(300 * 2 ** (v * 5.2))}"),
    ("speed", "SPEED", .5, "c", lambda v: f"x{2 ** ((v - .5) * 2):.2f}"),
    ("atk", "ATTACK", .0, "c", lambda v: f"{int(v * v * 800)}ms"),
    ("dec", "DECAY", 1.0, "c", lambda v: "HOLD" if v > .97 else f"{int((.02 + v * v * 2) * 1000)}ms"),
]
SMP_SW = [("rev", "REVERSE"), ("loop", "LOOP"), ("kick", "KICK"), ("rsnd", "REV SEND")]

SAW_SPECS = [
    ("det", "DETUNE", .45, "c", P_), ("mix", "MIX", .6, "c", P_),
    ("cut", "CUTOFF", .45, "c", lambda v: f"{int(60 * 2 ** (v * 7))}"),
    ("res", "RESO", .35, "c", P_), ("env", "ENV", .5, "c", P_),
    ("dec", "DECAY", .35, "c", lambda v: f"{int((.05 + v * v * 1.5) * 1000)}ms"),
    ("glide", "GLIDE", .2, "c", lambda v: f"{int(20 + v * 300)}ms"),
    ("fx", "FX SEND", .2, "c", P_), ("vol", "VOL", .75, "c", P_),
]
SAW_DISC = [("chord", "CHORD", .0, "d", _d([c[0] for c in SAW_CH])),
            ("oct", "OCT", .375, "d", lambda v: f"{min(3, int(v * 4)) - 1:+d}")]
SAW_SW = [("hpf", "HPF", 0.0), ("sub", "SUB", 0.0), ("p4", "24dB", 1.0), ("on", "OSC", 1.0)]

MST_SPECS = [
    ("lvl_fm", "FM", .8, "c", P_), ("lvl_smp", "SMP", .8, "c", P_), ("lvl_saw", "SAW", .65, "c", P_),
    ("rev", "REV", .3, "c", P_), ("dly", "DLY", .3, "c", P_),
    ("dtime", "TIME", .5, "d", _d(DIV_N)), ("dfb", "FB", .45, "c", P_),
    ("drive", "DRIVE", .2, "c", P_), ("sag", "SAG", .35, "c", P_), ("pwr", "POWER", 1.0, "c", P_),
    ("duck", "DUCK", .5, "c", P_), ("pump", "PUMP", .3, "c", P_),
    ("brev", "REV<K", .0, "d", _d(BIND_N)), ("bdly", "DLY<K", .0, "d", _d(BIND_N)),
    ("bpm", "BPM", .45, "c", lambda v: str(int(70 + v * 230))),
    ("rsize", "SIZE", .5, "c", P_),
]


def defaults(specs):
    return {k: d for k, _, d, _, _ in specs}


def new_trk(kind):
    t = dict(on=[0] * 16, pl=[None] * 16)
    if kind == "fm":
        t.update(note=[60] * 16, vel=[100] * 16, prob=[100] * 16, nud=[0] * 16)
    elif kind == "smp":
        t.update(vel=[100] * 16)
    else:
        t.update(note=[0] * 16, acc=[0] * 16, sld=[0] * 16)
    return t


# ======================================================================
# FM-прибор (Model:Cycles): 6 треков, p-lock, паттерны
# ======================================================================
class FMVoice:
    def __init__(s, eng, pe, note, vel):
        s.e, s.pp, s.vel = eng, pe, vel
        mach = min(5, int(pe["mach"] * 6))
        s.mach = mach
        semis = note - 60 + (pe["ptch"] - .5) * 48 + (pe["fine"] - .5)
        s.f0 = min(MACH_F0[mach] * 2 ** (semis / 12), 6000.0)
        if mach == 5:
            s.cr = np.array([2 ** (i / 12) for i in CHORDS[min(5, int(pe["harm"] * 6))][1]], F32)
        elif mach == 2:
            s.cr = np.array([1.0, 1.4471, 1.9265], F32)
        else:
            s.cr = np.ones(1, F32)
        s.pc = np.zeros(len(s.cr), F32)
        s.pm = 0.0
        s.age = 0
        s.dec = .01 + pe["dec"] ** 2 * 1.6
        s.atk = .0005 + pe["atk"] ** 2 * .3
        s.lp, s.hp = LP2(), OnePole("hp")
        s.lph = random.random() if pe["trg"] < .5 else 0.0
        s.lim = (s.dec * 6 + s.atk + .03) * SR

    def alive(s):
        return s.age < s.lim

    def seg(s, m, ks=None):
        if s.age >= s.lim:
            return None
        pp, e = s.pp, s.e
        eco = e.eco
        t = (s.age + A32f[:m]) * F32(1 / SR)
        s.age += m
        mach = s.mach
        env = np.exp(t * F32(-1 / s.dec))
        env *= np.minimum(F32(1), t * F32(1 / s.atk))
        env *= F32(s.vel)
        R = .5 + pp["rati"] * 7.5
        idx = pp["mod"] * 8
        dep = pp["dep"]
        lf = None
        pb = pp["pbnd"] * MACH_PB[mach]
        f0 = s.f0 * e.pitch_mod
        fenv = None
        if dep > .02 and eco < 1:
            ph = s.lph + (.1 + pp["spd"] ** 2 * 40) * t
            wv = min(3, int(pp["wave"] * 4))
            fr = ph % 1.0
            lf = (np.sin(TAU * fr) if wv == 0 else (4 * np.abs(fr - .5) - 1) if wv == 1
                  else (2 * fr - 1) if wv == 2 else np.where(fr < .5, F32(1), F32(-1))).astype(F32)
            lf = lf * F32(dep) * np.minimum(F32(1), t * F32(1 / (.01 + pp["fade"] * 2)))
            d = min(4, int(pp["dest"] * 5))
            if d == 0:
                fenv = 2 ** (lf * F32(.5))
            elif d == 1:
                idx = idx * (1 + lf)
            elif d == 3:
                env = env * (1 - F32(.5 * dep) + F32(.5) * lf)
            elif d == 4:
                R = R * (1 + F32(.3) * lf)
        if pb > .01 or fenv is not None:
            f = f0 * (1 + pb * np.exp(t * F32(-MACH_PK[mach]))) if pb > .01 else np.full(m, f0, F32)
            if fenv is not None:
                f = f * fenv
            cum = np.cumsum(f.astype(F32)) * F32(1 / SR)
        else:
            cum = A32f[1:m + 1] * F32(f0 / SR)
        ph = s.pc[:, None] + s.cr[:, None] * cum[None, :]
        s.pc = ((s.pc + s.cr * cum[-1]) % 1.0).astype(F32)
        ph %= F32(1.0)
        arg = F32(TAU) * ph
        if pp["mod"] > .02:
            rc = F32(R) * cum if np.isscalar(R) else R * cum
            pm = s.pm + rc
            s.pm = float(pm[-1] % 1.0)
            th = F32(TAU) * (pm % F32(1.0))
            sn = np.sin(th)
            mod = sn if pp["fdbk"] < .02 else np.sin(th + F32(pp["fdbk"] * 3) * sn)
            menv = np.exp(t * F32(-1 / (.005 + pp["mdec"] ** 2 * 1.2)))
            arg = arg + (np.asarray(idx * menv, F32) * mod)[None, :]
        y = np.sin(arg)
        if mach == 2:
            y = np.sign(y)
        y = y[0] if len(s.cr) == 1 else y.sum(0) * F32(1 / math.sqrt(len(s.cr)))
        y = y * env
        nz = pp["nois"]
        if nz > .01 and eco < 2:
            ntau = (.004, s.dec * .7, s.dec, .01, .01, .01)[mach]
            n_ = noise(int(s.age) - m, m)
            if mach in (1, 2):
                n_ = np.concatenate(([F32(0)], np.diff(n_)))[:m] * F32(.7)
            y = y + n_ * F32(nz * s.vel) * np.exp(t * F32(-1 / ntau))
        hpf = 20 * 2 ** (pp["base"] * 8)
        lpf = hpf * 2 ** (pp["wdth"] * 8)
        if pp["base"] > .02 and eco < 1:
            y = s.hp.run(y, hpf)
        q = pp["q"]
        fe = pp["fenv"]
        if lpf < SR * .4 or q > .25 or fe > .02:
            fcv = lpf * e.cut_mod * (s.f0 / 261.6) ** pp["keyt"]
            if fe > .02:
                fcv = fcv * 2 ** (fe * 5 * np.exp(t * F32(-1 / (.01 + pp["fdec"] ** 2 * 1.5))))
            else:
                fcv = np.full(m, fcv, F32)
            if lf is not None and min(4, int(pp["dest"] * 5)) == 2:
                fcv = fcv * 2 ** (lf * 2)
            y = s.lp.run(y, np.minimum(fcv, SR * .42)[::CH], q)
        if pp["driv"] > .01:
            y = np.tanh(y * F32(1 + pp["driv"] * 8))
        if pp["crsh"] > .02 and eco < 1:
            lv = 2 ** (int(3 + (1 - pp["crsh"]) * 10) - 1)
            y = np.round(y * lv) / lv
        return (y * F32(.8)).astype(F32)


class FMDev:
    def __init__(s, eng):
        s.e = eng
        s.P = []
        for t in range(6):
            p = {k: d for pg in FM_ORDER for k, _, d, _, _ in FM_PAGES[pg] if k not in STEP_KEYS}
            p.update(FM_DEF[t])
            s.P.append(p)
        s.pat = [[new_trk("fm") for _ in range(6)] for _ in range(8)]
        s.cp, s.pend = 0, None
        s.mute = [False] * 6
        s.cur = [-1] * 6
        s.mono = [Mono() for _ in range(6)]
        s.q = [[] for _ in range(6)]
        s.rec = False
        s.rec_step = 0
        s.demo()

    def demo(s):
        p = s.pat[0]
        for i in range(16):
            p[0]["on"][i] = 1 if i % 4 == 0 else 0
            p[1]["on"][i] = 1 if i % 8 == 4 else 0
            p[2]["on"][i] = 1 if i % 2 == 0 else 0
            p[2]["vel"][i] = 110 if i % 4 == 2 else 70
        for i, n in ((0, 60), (3, 63), (6, 67), (10, 58), (13, 65)):
            p[4]["on"][i] = 1
            p[4]["note"][i] = n
        p[5]["on"][0] = p[5]["on"][8] = 1
        p[5]["note"][8] = 58
        p[3]["on"][7] = p[3]["on"][15] = 1

    def bar(s):
        if s.pend is not None:
            s.cp, s.pend = s.pend, None

    def tick(s, tk, at, dur):
        for t in range(6):
            L = 1 + int(round(s.P[t]["plen"] * 15))
            i = tk % L
            s.cur[t] = i
            trk = s.pat[s.cp][t]
            if not trk["on"][i] or s.mute[t]:
                continue
            if random.random() * 100 >= trk["prob"][i]:
                continue
            pe = dict(s.P[t])
            if trk["pl"][i]:
                pe.update(trk["pl"][i])
            a = at + int(trk["nud"][i] / 100.0 * dur * .5)
            s.fire(t, trk["note"][i], trk["vel"][i] / 127.0, pe, max(a, s.e.pos))

    def fire(s, t, note, vel, pe, at):
        s.q[t].append((at, (note, vel, pe)))
        if min(5, int(pe["mach"] * 6)) == 0:
            s.e.kicks.append(at)

    def _handle(s, mono, ev, off):
        note, vel, pe = ev
        mono.replace(FMVoice(s.e, pe, note, vel), off)

    def render(s, n, end, eb, rb):
        L = np.zeros(n, F32)
        R = np.zeros(n, F32)
        e = s.e
        for t in range(6):
            q = s.q[t]
            evs = []
            if q:
                now = [x for x in q if x[0] < end]
                if now:
                    s.q[t] = [x for x in q if x[0] >= end]
                    now.sort(key=lambda x: x[0])
                    evs = [(max(0, x[0] - e.pos), x[1]) for x in now]
            y = s.mono[t].render(n, evs, s._handle)
            if y is None:
                continue
            p = s.P[t]
            vol = p["vol"]
            th = p["pan"] * math.pi / 2
            L += y * F32(vol * math.cos(th) * 1.414)
            R += y * F32(vol * math.sin(th) * 1.414)
            if p["dly"] > .01:
                eb += y * F32(vol * p["dly"])
            if p["rev"] > .01:
                rb += y * F32(vol * p["rev"])
        return L, R


# ======================================================================
# Сэмплер (Volca Sample 2): 10 партий, 100 ячеек, 16 шагов, motion = p-lock
# ======================================================================
def _gen_defaults():
    rng = np.random.RandomState(11)
    T = np.arange(SR * 2) / SR

    def env(d, ln):
        return np.exp(-np.arange(ln) / SR / d)

    out = []
    ln = int(.5 * SR); t = T[:ln]
    out.append(("kick", np.sin(TAU * np.cumsum(50 * (1 + 5 * np.exp(-t * 30))) / SR) * env(.12, ln)))
    ln = int(.35 * SR); t = T[:ln]
    out.append(("snare", np.sin(TAU * 190 * t) * env(.05, ln) * .6 + np.diff(rng.uniform(-1, 1, ln + 1)) * env(.07, ln)))
    ln = int(.12 * SR)
    out.append(("hat", np.diff(rng.uniform(-1, 1, ln + 1)) * env(.02, ln)))
    ln = int(.5 * SR)
    out.append(("open", np.diff(rng.uniform(-1, 1, ln + 1)) * env(.15, ln)))
    ln = int(.3 * SR)
    ce = sum(np.where(np.arange(ln) / SR >= k * .011, env(.004, ln)[np.maximum(0, np.arange(ln) - int(k * .011 * SR))], 0) for k in range(3))
    out.append(("clap", np.diff(rng.uniform(-1, 1, ln + 1)) * (ce + env(.06, ln) * .5)))
    ln = int(.4 * SR); t = T[:ln]
    out.append(("tom", np.sin(TAU * np.cumsum(110 * (1 + 1.5 * np.exp(-t * 18))) / SR) * env(.14, ln)))
    ln = int(.06 * SR); t = T[:ln]
    out.append(("rim", np.sin(TAU * 1700 * t) * env(.006, ln) + np.sin(TAU * 800 * t) * env(.01, ln)))
    ln = int(.8 * SR); t = T[:ln]
    out.append(("bass", np.tanh(2.5 * np.sin(TAU * 55 * t)) * env(.25, ln)))
    ln = int(.9 * SR); t = T[:ln]
    out.append(("stab", sum(np.sin(TAU * f * t + 2 * np.sin(TAU * f * .5 * t) * env(.2, ln)) for f in (220, 261.6, 329.6, 392)) * env(.28, ln) * .3))
    ln = int(1.2 * SR); t = T[:ln]
    out.append(("sweep", np.diff(rng.uniform(-1, 1, ln + 1)) * np.sin(math.pi * t / 1.2) ** 2))
    res = []
    for nm, a in out:
        a = np.asarray(a, np.float64)
        res.append((nm, (a / max(1e-6, np.abs(a).max()) * .9).astype(F32)))
    return res


class SmpVoice:
    def __init__(s, buf, s0, sl, rate, vel, pe):
        s.buf, s.s0, s.sl, s.rate, s.vel = buf, s0, sl, rate, vel
        s.rev, s.loop = pe["rev"] > .5, pe["loop"] > .5
        s.atk = pe["atk"] ** 2 * .8 * SR
        s.dec = None if pe["dec"] > .97 else (.02 + pe["dec"] ** 2 * 2) * SR
        s.hc = 300 * 2 ** (pe["hicut"] * 5.2)
        s.lp = OnePole("lp") if pe["hicut"] < .98 else None
        s.pos = 0.0
        s.age = 0
        s.done = False

    def alive(s):
        return not s.done

    def seg(s, m, ks=None):
        if s.done:
            return None
        a = A64[:m]
        p = s.pos + a * s.rate
        sl = s.sl
        N = len(s.buf)
        if s.loop:
            p = p % sl
            ok = 1.0
        else:
            ok = (p < sl - 1).astype(F32)
            if p[0] >= sl - 1:
                s.done = True
                return None
        j = (s.s0 + sl - 1 - p) if s.rev else (s.s0 + p)
        j = np.clip(j, 0, N - 2)
        i0 = j.astype(np.int32)
        fr = (j - i0).astype(F32)
        y = s.buf[i0] * (1 - fr) + s.buf[i0 + 1] * fr
        if s.loop and sl > 4 * XF:  # кроссфейд шва лупа
            zone = np.maximum(0.0, p - (sl - XF)) / XF
            if zone.max() > 0:
                j2 = np.clip(s.s0 + (sl - 1 - (p - sl)) if s.rev else (s.s0 + p - sl), 0, N - 2)
                i2 = j2.astype(np.int32)
                y2 = s.buf[i2] * (1 - (j2 - i2).astype(F32)) + s.buf[i2 + 1] * (j2 - i2).astype(F32)
                z = zone.astype(F32)
                y = y * (1 - z) + y2 * z
        age = s.age + a
        env = np.ones(m)
        if s.atk > 1:
            env = np.minimum(1.0, age / s.atk)
        if s.dec:
            env = env * np.exp(-age / s.dec)
        if not s.loop:
            env = env * np.minimum(1.0, np.maximum(sl - 1 - p, 0) / XF)
        env = env.astype(F32) * F32(s.vel) * ok
        s.pos += m * s.rate
        if s.loop:
            s.pos %= sl
        elif s.pos >= sl - 1:
            s.done = True
        s.age += m
        if s.dec and s.age > s.dec * 8:
            s.done = True
        y = y * env
        if s.lp is not None:
            y = s.lp.run(y, s.hc)
        return y.astype(F32)


class SmpDev:
    def __init__(s, eng):
        s.e = eng
        s.slots = [None] * 100
        for i, (nm, a) in enumerate(_gen_defaults()):
            s.slots[i] = (nm, a)
        s.P = []
        for i in range(10):
            p = defaults(SMP_SPECS)
            p.update(rev=0.0, loop=0.0, kick=1.0 if i == 0 else 0.0, rsnd=0.0, mute=0.0, slot=i)
            s.P.append(p)
        s.P[1]["rsnd"] = 1.0
        s.P[4]["rsnd"] = 1.0
        s.pat = [[new_trk("smp") for _ in range(10)] for _ in range(8)]
        s.cp, s.pend = 0, None
        s.cur = -1
        s.mono = [Mono() for _ in range(10)]
        s.q = [[] for _ in range(10)]
        s.demo()

    def demo(s):
        p = s.pat[0]
        for i in range(16):
            p[0]["on"][i] = 1 if i % 4 == 0 else 0
            p[1]["on"][i] = 1 if i % 8 == 4 else 0
            p[2]["on"][i] = 1 if i % 2 == 1 else 0
        p[3]["on"][14] = 1
        p[7]["on"][0] = p[7]["on"][6] = 1

    def bar(s):
        if s.pend is not None:
            s.cp, s.pend = s.pend, None

    def tick(s, tk, at, dur):
        i = tk % 16
        s.cur = i
        for part in range(10):
            trk = s.pat[s.cp][part]
            if not trk["on"][i] or s.P[part]["mute"] > .5:
                continue
            pe = dict(s.P[part])
            if trk["pl"][i]:
                pe.update(trk["pl"][i])
            s.fire(part, trk["vel"][i] / 127.0, pe, at)

    def fire(s, part, vel, pe, at):
        s.q[part].append((at, (vel, pe)))
        if pe["kick"] > .5:
            s.e.kicks.append(at)

    def _handle(s, mono, ev, off):
        vel, pe = ev
        sl_ = s.slots[int(pe["slot"]) % 100]
        if sl_ is None:
            return
        buf = sl_[1]
        N = len(buf)
        s0 = min(int(pe["start"] * (N - 1)), N - 300)
        sl = max(256, min(int(pe["len"] * N), N - s0 - 1))
        rate = 2 ** ((pe["pitch"] - .5) * 4) * 2 ** ((pe["speed"] - .5) * 2) * s.e.pitch_mod
        mono.replace(SmpVoice(buf, s0, sl, rate, vel, pe), off)

    def render(s, n, end, eb, rb):
        L = np.zeros(n, F32)
        R = np.zeros(n, F32)
        e = s.e
        for part in range(10):
            q = s.q[part]
            evs = []
            if q:
                now = [x for x in q if x[0] < end]
                if now:
                    s.q[part] = [x for x in q if x[0] >= end]
                    now.sort(key=lambda x: x[0])
                    evs = [(max(0, x[0] - e.pos), x[1]) for x in now]
            y = s.mono[part].render(n, evs, s._handle)
            if y is None:
                continue
            p = s.P[part]
            lv = p["level"]
            th = p["pan"] * math.pi / 2
            L += y * F32(lv * math.cos(th) * 1.414)
            R += y * F32(lv * math.sin(th) * 1.414)
            if p["rsnd"] > .5:
                rb += y * F32(lv * .8)
        return L, R


# ======================================================================
# Super Saw (JP-8000): 7 пил, кривая детюна, моно-секвенсор с акцентом и слайдом
# ======================================================================
SAW_OFF = np.array([-.11002313, -.06288439, -.01952356, 0.0, .01991221, .06216538, .10745242])
_DC = [10028.7312891634, -50818.8652045924, 111363.4808729368, -138150.6761080548, 106649.6679158292,
       -53046.9642751875, 17019.9518580080, -3425.0836591318, 404.2703938388, -24.1878824391,
       .6717417634, .0030115596]


def det_curve(x):
    return float(np.polyval(_DC, x))


class SawVoice:
    def __init__(s, eng, P, midi, acc, gate):
        s.e, s.P = eng, P
        s.f = s.ft = 440.0 * 2 ** ((midi - 69) / 12)
        s.acc, s.gate = acc, gate
        s.age = 0
        s.ph = np.random.rand(7)
        s.sph = 0.0
        s.lp1, s.lp2, s.hp = LP2(), LP2(), OnePole("hp")
        s.glide_to_t = .0

    def alive(s):
        return s.age < s.gate + .2 * SR

    def slide(s, midi, gate):
        s.ft = 440.0 * 2 ** ((midi - 69) / 12)
        s.gate = s.age + gate
        s.glide_to_t = 20 + s.P["glide"] * 300

    def seg(s, m, ks=None):
        if not s.alive():
            return None
        P, e = s.P, s.e
        t = (s.age + A64[:m]) / SR
        a = A64[:m]
        if abs(s.ft - s.f) > .01:
            tau = max(5.0, s.glide_to_t) / 1000 * SR / 3
            fv = s.ft + (s.f - s.ft) * np.exp(-a / tau)
            s.f = float(fv[-1])
        else:
            fv = np.full(m, s.ft)
        fv = fv * e.pitch_mod
        cum = np.cumsum(fv) / SR
        ch = SAW_CH[min(4, int(P["chord"] * 5))][1] if e.eco < 2 else [0]
        cr = np.array([2 ** (i / 12) for i in ch])
        det = det_curve(P["det"])
        rat = (cr[:, None] * (1 + det * SAW_OFF[None, :])).ravel()
        mix = P["mix"]
        gc = -.55366 * mix + .99785
        gs = -.73764 * mix * mix + 1.2841 * mix + .044372
        g = np.tile(np.array([gs, gs, gs, gc, gs, gs, gs]), len(cr))
        if len(s.ph) != len(rat):
            s.ph = np.random.rand(len(rat))
        x = (s.ph[:, None] + rat[:, None] * cum[None, :]) % 1.0
        s.ph = (s.ph + rat * cum[-1]) % 1.0
        y = ((2 * x - 1) * g[:, None]).sum(0) * (1 / math.sqrt(len(rat)) * 1.2)
        y = y.astype(F32)
        if P["sub"] > .5:
            ps = s.sph + .5 * cum
            s.sph = float(ps[-1] % 1.0)
            y = y + F32(.5) * np.sin(TAU * (ps % 1.0)).astype(F32)
        if P["hpf"] > .5:
            y = s.hp.run(y, float(np.minimum(fv[0] * .7, 2500)))
        gs_ = s.gate / SR
        tt = t
        env = (1 - np.exp(-tt / .004)) * np.exp(-np.maximum(tt - gs_, 0) / .015)
        env = env * (1 + .45 * s.acc)
        base = 60 * 2 ** (P["cut"] * 7)
        fe = np.exp(-tt / (.05 + P["dec"] ** 2 * 1.5))
        fc = base * 2 ** (P["env"] * 4 * (1 + .7 * s.acc) * fe) * e.cut_mod
        if ks is not None and e.M["pump"] > .01:
            fc = fc * 2 ** (-e.M["pump"] * 3 * ks)
        fcs = np.minimum(fc, SR * .42)[::CH]
        y = s.lp1.run(y, fcs, P["res"])
        if P["p4"] > .5 and e.eco < 1:
            y = s.lp2.run(y, fcs, .05)
        s.age += m
        return (y * env.astype(F32) * F32(P["vol"] * .45)).astype(F32)


class SawDev:
    def __init__(s, eng):
        s.e = eng
        s.P = defaults(SAW_SPECS)
        s.P.update({k: d for k, _, d, _, _ in SAW_DISC})
        s.P.update({k: d for k, _, d in SAW_SW})
        s.pat = [new_trk("saw") for _ in range(8)]
        s.cp, s.pend = 0, None
        s.cur = -1
        s.mono = Mono()
        s.q = []
        s.last_on = False
        s.demo()

    def demo(s):
        p = s.pat[0]
        for i, n in ((0, 0), (2, 0), (3, 7), (4, 0), (6, 12), (8, 0), (10, 3), (11, 5), (12, 0), (14, 7)):
            p["on"][i] = 1
            p["note"][i] = n
        p["acc"][3] = p["acc"][10] = 1
        p["sld"][4] = p["sld"][11] = 1

    def bar(s):
        if s.pend is not None:
            s.cp, s.pend = s.pend, None

    def tick(s, tk, at, dur):
        i = tk % 16
        s.cur = i
        p = s.pat[s.cp]
        if p["on"][i] and s.P["on"] > .5:
            midi = 36 + (min(3, int(s.P["oct"] * 4)) - 1) * 12 + p["note"][i]
            s.q.append((at, (midi, p["acc"][i], p["sld"][i], int(dur * .72))))

    def _handle(s, mono, ev, off):
        midi, acc, sld, gate = ev
        v = mono.v
        if sld and v is not None and v.alive():
            v.slide(midi, gate)
        else:
            mono.replace(SawVoice(s.e, s.P, midi, acc, gate), off)

    def render(s, n, end, kenv):
        e = s.e
        evs = []
        if s.q:
            now = [x for x in s.q if x[0] < end]
            if now:
                s.q = [x for x in s.q if x[0] >= end]
                now.sort(key=lambda x: x[0])
                evs = [(max(0, x[0] - e.pos), x[1]) for x in now]
        return s.mono.render(n, evs, s._handle, kenv)


# ======================================================================
# Эффекты
# ======================================================================
DLN = SR * 3


class Echo:
    def __init__(s):
        s.L = np.zeros(DLN, F32)
        s.R = np.zeros(DLN, F32)
        s.w = 0

    def process(s, x, d, fb):
        n = len(x)
        idx = (s.w + A32i[:n]) % DLN
        rd = (idx - d) % DLN
        l, r = s.L[rd], s.R[rd]
        s.L[idx] = np.tanh(x + F32(fb * .92) * r)
        s.R[idx] = l * F32(.9)
        s.w = (s.w + n) % DLN
        return l, r


RDEL = np.array([1013, 1229, 1427, 1613, 1801, 2039])
RN = 4096


class Reverb:
    def __init__(s):
        s.b = np.zeros((6, RN), F32)
        s.w = 0
        s.ar = np.arange(6)[:, None]

    def process(s, x, size):
        n = len(x)
        iw = (s.w + A32i[:n])[None, :] % RN
        d = np.clip((RDEL * (.6 + size * .8)).astype(np.int64), BLK + 16, 3800)[:, None]
        rd0 = s.b[s.ar, (iw - d) % RN]
        rd1 = s.b[s.ar, (iw - d - 1) % RN]
        s.b[s.ar, iw] = x[None, :] * F32(.5) + (rd0 + rd1) * F32(.5) * F32(.55 + size * .4)
        s.w = (s.w + n) % RN
        return (rd0[0] + rd0[2] + rd0[4]) * F32(.3), (rd0[1] + rd0[3] + rd0[5]) * F32(.3)


# ======================================================================
# WAV: загрузка / сохранение / обзор папок
# ======================================================================
def load_wav(path, max_sec=8.0):
    with open(path, "rb") as f:
        data = f.read(60_000_000)
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("не WAV")
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        sz = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + sz]
        if cid == b"fmt ":
            tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and len(body) >= 26:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            raw = body
            break
        pos += 8 + sz + (sz & 1)
    if fmt is None or raw is None:
        raise ValueError("битый WAV")
    tag, ch, sr, bits = fmt
    if tag == 1 and bits == 8:
        a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif tag == 1 and bits == 16:
        a = np.frombuffer(raw[:len(raw) // 2 * 2], "<i2").astype(np.float32) / 32768
    elif tag == 1 and bits == 24:
        b = np.frombuffer(raw[:len(raw) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
        a = (((b[:, 0] << 8) | (b[:, 1] << 16) | (b[:, 2] << 24)) >> 8).astype(np.float32) / 8388608
    elif tag == 1 and bits == 32:
        a = np.frombuffer(raw[:len(raw) // 4 * 4], "<i4").astype(np.float32) / 2147483648
    elif tag == 3 and bits == 32:
        a = np.frombuffer(raw[:len(raw) // 4 * 4], "<f4").astype(np.float32)
    elif tag == 3 and bits == 64:
        a = np.frombuffer(raw[:len(raw) // 8 * 8], "<f8").astype(np.float32)
    else:
        raise ValueError(f"формат {tag}/{bits} не поддержан")
    if ch > 1:
        a = a[:len(a) // ch * ch].reshape(-1, ch).mean(1)
    if sr != SR and len(a) > 1:
        n = int(len(a) * SR / sr)
        a = np.interp(np.arange(n) * (sr / SR), np.arange(len(a)), a).astype(np.float32)
    a = a[:int(max_sec * SR)]
    if len(a) < 300:
        raise ValueError("слишком короткий")
    return a.astype(F32)


def save_wav(path, a):
    d = (np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(d)


def list_dir(path):
    dirs, files = [], []
    try:
        for nm in sorted(os.listdir(path), key=str.lower):
            if nm.startswith("."):
                continue
            fp = os.path.join(path, nm)
            if os.path.isdir(fp):
                dirs.append(nm)
            elif nm.lower().endswith(".wav"):
                files.append(nm)
    except Exception:
        pass
    return dirs, files


# ======================================================================
# Движок
# ======================================================================
class Engine:
    def __init__(s):
        s.cmds = deque()
        s.M = defaults(MST_SPECS)
        s.M["swing"] = 0.0
        s.playing, s.alive = False, True
        s.pos, s.tick, s.next_tick = 0, 0, 0.0
        s.kicks = []
        s.klast = None
        s.ktau = .22
        s.V = 1.0
        s.pitch_mod = 1.0
        s.cut_mod = 1.0
        s.err = 0
        s.eco = 0
        s._slow = s._fast = 0
        s.last_err = ""
        s.load = 0.0
        s.meter = 0.0
        s.fm, s.smp, s.saw = FMDev(s), SmpDev(s), SawDev(s)
        s.ech, s.rev = Echo(), Reverb()
        s.ring = np.zeros(SR * 8, F32)
        s.rw = 0
        s._g = {}
        s.rev_ch = 0.0

    # ---------- потокобезопасный вход
    def post(s, fn, *a):
        s.cmds.append((fn, a))

    def _drain(s):
        for _ in range(512):
            try:
                fn, a = s.cmds.popleft()
            except IndexError:
                return
            try:
                fn(*a)
            except Exception as ex:  # аудио-поток не должен падать
                s.err += 1
                s.last_err = repr(ex)

    def call(s, fn, *a, timeout=1.0):
        """Выполнить в аудио-потоке и дождаться результата (для сохранения)."""
        box, ev = {}, threading.Event()

        def f():
            box["r"] = fn(*a)
            ev.set()
        s.post(f)
        if not ev.wait(timeout):
            box["r"] = fn(*a)
        return box.get("r")

    # ---------- команды (вызываются в аудио-потоке через post)
    def set_param(s, dev, trk, key, val):
        if dev == "fm":
            s.fm.P[trk][key] = val
        elif dev == "smp":
            s.smp.P[trk][key] = val
        elif dev == "saw":
            s.saw.P[key] = val
        else:
            s.M[key] = val

    def set_step(s, dev, trk, i, key, val):
        d = s.fm if dev == "fm" else s.smp if dev == "smp" else s.saw
        t = d.pat[d.cp] if dev == "saw" else d.pat[d.cp][trk]
        t[key][i] = val

    def set_plock(s, dev, trk, i, key, val):
        d = s.fm if dev == "fm" else s.smp
        t = d.pat[d.cp][trk]
        if t["pl"][i] is None:
            t["pl"][i] = {}
        t["pl"][i][key] = val

    def clear_plock(s, dev, trk, i):
        d = s.fm if dev == "fm" else s.smp
        d.pat[d.cp][trk]["pl"][i] = None

    def select_pattern(s, dev, p):
        d = {"fm": s.fm, "smp": s.smp, "saw": s.saw}[dev]
        if s.playing:
            d.pend = p if p != d.cp else None
        else:
            d.cp, d.pend = p, None

    def copy_pattern(s, dev, a, b):
        d = {"fm": s.fm, "smp": s.smp, "saw": s.saw}[dev]
        d.pat[b] = copy.deepcopy(d.pat[a])

    def clear_pattern(s, dev, trk=None):
        d = {"fm": s.fm, "smp": s.smp, "saw": s.saw}[dev]
        if dev == "saw":
            d.pat[d.cp] = new_trk("saw")
        else:
            d.pat[d.cp][trk] = new_trk(dev)

    def set_mute(s, trk, v):
        s.fm.mute[trk] = bool(v)

    def start(s):
        s.tick, s.next_tick = 0, float(s.pos)
        for d in (s.fm, s.smp):
            d.pend = None
        s.playing = True

    def stop(s):
        s.playing = False
        s.fm.cur = [-1] * 6
        s.smp.cur = s.saw.cur = -1

    def audition_fm(s, trk, note, vel=.9):
        pe = dict(s.fm.P[trk])
        s.fm.fire(trk, note, vel, pe, s.pos)
        if s.fm.rec:
            i = s.fm.cur[trk] if s.playing and s.fm.cur[trk] >= 0 else s.fm.rec_step
            t = s.fm.pat[s.fm.cp][trk]
            t["on"][i], t["note"][i] = 1, note
            if not s.playing:
                s.fm.rec_step = (s.fm.rec_step + 1) % 16

    def audition_smp(s, part):
        s.smp.fire(part, .9, dict(s.smp.P[part]), s.pos)

    def audition_saw(s, note):
        s.saw.q.append((s.pos, (36 + (min(3, int(s.saw.P["oct"] * 4)) - 1) * 12 + note, 0, 0, int(SR * .25))))

    def set_slot(s, idx, name, buf):
        a = np.asarray(buf, F32)
        pk = float(np.max(np.abs(a))) if len(a) else 0
        if len(a) >= 300 and pk > 1e-5:
            s.smp.slots[idx % 100] = (name, (a / pk * .9).astype(F32))

    def clear_slot(s, idx):
        s.smp.slots[idx % 100] = None

    def capture(s, sec=4.0):
        n = int(sec * SR)
        return s.ring[(s.rw - n + np.arange(n)) % len(s.ring)].copy()

    # ---------- сохранение
    def dump(s):
        return copy.deepcopy(dict(
            v=2, M=s.M,
            fm=dict(P=s.fm.P, pat=s.fm.pat, cp=s.fm.cp, mute=s.fm.mute),
            smp=dict(P=s.smp.P, pat=s.smp.pat, cp=s.smp.cp),
            saw=dict(P=s.saw.P, pat=s.saw.pat, cp=s.saw.cp)))

    def snapshot(s):
        return s.call(s.dump)

    def _load(s, d):
        def upd(dst, src):
            if isinstance(dst, dict) and isinstance(src, dict):
                for k in dst:
                    if k in src and isinstance(src[k], (int, float)):
                        dst[k] = src[k]

        def ok(b, kind):
            ref = new_trk(kind)
            return isinstance(b, dict) and all(isinstance(b.get(k), list) and len(b[k]) == 16 for k in ref)
        upd(s.M, d.get("M"))
        f, m, w = d.get("fm", {}), d.get("smp", {}), d.get("saw", {})
        for t in range(6):
            upd(s.fm.P[t], (f.get("P") or [{}] * 6)[t])
        for i in range(10):
            upd(s.smp.P[i], (m.get("P") or [{}] * 10)[i])
        upd(s.saw.P, w.get("P"))
        try:
            for p in range(8):
                for t in range(6):
                    if ok(f["pat"][p][t], "fm"):
                        s.fm.pat[p][t] = f["pat"][p][t]
                for t in range(10):
                    if ok(m["pat"][p][t], "smp"):
                        s.smp.pat[p][t] = m["pat"][p][t]
                if ok(w["pat"][p], "saw"):
                    s.saw.pat[p] = w["pat"][p]
        except (KeyError, IndexError, TypeError):
            pass
        s.fm.cp = int(f.get("cp", 0)) % 8
        s.smp.cp = int(m.get("cp", 0)) % 8
        s.saw.cp = int(w.get("cp", 0)) % 8
        s.fm.mute = list(f.get("mute", [False] * 6))[:6]

    def load_state(s, d):
        s.post(s._load, d)

    # ---------- такт
    def _tick(s):
        tk, M = s.tick, s.M
        bpm = 70 + M["bpm"] * 230
        base = SR * 60 / bpm / 4
        sw = M["swing"] * .34
        dur = base * (1 + sw if tk % 2 == 0 else 1 - sw)
        at = int(s.next_tick)
        if tk % 16 == 0:
            s.fm.bar()
            s.smp.bar()
            s.saw.bar()
        s.fm.tick(tk, at, dur)
        s.smp.tick(tk, at, dur)
        s.saw.tick(tk, at, dur)
        s.tick += 1
        s.next_tick += dur

    def _kenv(s, n, end):
        ks = sorted(k for k in s.kicks if k < end)
        s.kicks = [k for k in s.kicks if k >= end]
        env = np.zeros(n, F32)
        last, cur, pos = s.klast, 0, s.pos
        tau = s.ktau * SR

        def shape(t):
            return np.minimum(1.0, 1.35 * (1 - np.exp(-t / (.003 * SR))) * np.exp(-t / tau)).astype(F32)
        for k in ks:
            o = max(0, k - pos)
            if last is not None and o > cur:
                env[cur:o] = shape(pos + cur - last + A64[:o - cur])
            cur, last = o, max(k, pos)
        if last is not None and cur < n:
            env[cur:] = shape(pos + cur - last + A64[:n - cur])
        s.klast = last
        return env

    def _g_ramp(s, key, val, n):
        p = s._g.get(key, val)
        s._g[key] = val
        return ramp(p, val, n)

    # ---------- рендер блока
    def render(s, n=BLK):
        try:
            return s._render(n)
        except Exception as ex:  # ни при каких условиях не роняем аудиопоток
            s.err += 1
            s.last_err = "render: " + repr(ex)
            for d in (s.fm.mono, s.smp.mono, [s.saw.mono]):
                for m in d:
                    m.v, m.dy = None, []
            s.pos += n
            return bytes(n * 4)

    def _render(s, n=BLK):
        t0 = time.perf_counter()
        s._drain()
        M = s.M
        end = s.pos + n
        if s.playing:
            while s.next_tick < end:
                s._tick()
        kenv = s._kenv(n, end)
        eb = np.zeros(n, F32)
        rb = np.zeros(n, F32)
        fL, fR = s.fm.render(n, end, eb, rb)
        mL, mR = s.smp.render(n, end, eb, rb)
        sw = s.saw.render(n, end, kenv)
        gf = s._g_ramp("fm", M["lvl_fm"], n)
        gm = s._g_ramp("smp", M["lvl_smp"], n)
        L = fL * gf + mL * gm
        R = fR * gf + mR * gm
        if sw is not None:
            duck = 1 - M["duck"] * kenv
            sm = sw * duck * s._g_ramp("saw", M["lvl_saw"], n)
            L += sm
            R += sm
            fx = s.saw.P["fx"]
            if fx > .01:
                eb += sm * F32(fx)
                rb += sm * F32(fx)
        # эффекты, привязанные к кику
        def bind(mode_v):
            mode = int(mode_v * 2 + .5)
            if mode == 1:
                return 1 - M["duck"] * kenv
            if mode == 2:
                return (1 - M["duck"]) + M["duck"] * kenv
            return None
        gb = bind(M["brev"])
        if gb is not None:
            rb = rb * gb
        gb = bind(M["bdly"])
        if gb is not None:
            eb = eb * gb
        bpm = 70 + M["bpm"] * 230
        d = max(BLK + 8, int(SR * 60 / bpm * DIVS[min(5, int(M["dtime"] * 6))]))
        eL, eR = s.ech.process(eb, min(d, DLN - 1), M["dfb"])
        rL, rR = s.rev.process(rb, M["rsize"])
        L = L + eL * F32(M["dly"] * 1.3) + rL * F32(M["rev"] * 1.5)
        R = R + eR * F32(M["dly"] * 1.3) + rR * F32(M["rev"] * 1.5)
        # просадка питания
        ld = float(np.sqrt(np.mean((L + R) ** 2))) * .5
        depth = M["sag"] * (1 + 2 * (1 - M["pwr"]))
        target = min(.8, depth * min(1.0, ld * 3.0 + .5 * float(kenv.mean())) * .55)
        V0 = s.V
        s.V = V0 + (1 - target - V0) * (.5 if (1 - target) < V0 else .06)
        g = ramp(1 - .5 * (1 - V0), 1 - .5 * (1 - s.V), n)
        s.pitch_mod = 1 - .025 * (1 - s.V)
        s.cut_mod = 1 - .35 * (1 - s.V)
        pre = (1 + M["drive"] * 6) * (.75 + .25 * M["pwr"])
        L = np.tanh(L * g * F32(pre)) * F32(.9)
        R = np.tanh(R * g * F32(pre)) * F32(.9)
        idx = (s.rw + A32i[:n]) % len(s.ring)
        s.ring[idx] = (L + R) * F32(.5)
        s.rw = (s.rw + n) % len(s.ring)
        s.pos = end
        s.meter = s.meter * .8 + float(np.max(np.abs(L))) * .2
        out = np.empty((n, 2), "<i2")
        out[:, 0] = np.clip(L, -1, 1) * 32767
        out[:, 1] = np.clip(R, -1, 1) * 32767
        s.load = s.load * .9 + (time.perf_counter() - t0) / (n / SR) * .1
        if s.load > .8:
            s._slow += 1
            s._fast = 0
            if s._slow > 8 and s.eco < 2:
                s.eco += 1
                s._slow = 0
        elif s.load < .45:
            s._fast += 1
            s._slow = 0
            if s._fast > 400 and s.eco > 0:
                s.eco -= 1
                s._fast = 0
        return out.tobytes()
