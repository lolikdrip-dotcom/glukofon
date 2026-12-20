"""ГЛЮКОФОН: аудиодвижок. Только numpy, без kivy (можно тестировать на ПК)."""
import math
import random
import time

import numpy as np

SR = 22050
BLK = 512
NSTEP = 64
NPAT = 8
F32 = np.float32
TAU = 2 * math.pi

A64 = np.arange(BLK * 2, dtype=np.float64)
A32i = np.arange(BLK * 2, dtype=np.int32)
TT = np.arange(SR * 2, dtype=np.float64) / SR

TRACKS = ["S1", "S2", "S3", "S4", "ДР", "СЭМ", "ГЛ"]
KIND = ["syn", "syn", "syn", "syn", "drum", "samp", "glit"]
LANES = [1, 1, 1, 1, 6, 1, 1]
NT = 7
LANE_NAMES = ["КИК", "СНЕЙР", "ХЭТ", "ОТКР", "КЛЭП", "ТОМ"]
GL_NAMES = ["", "СТАТ", "РЕВ", "ФРИЗ", "ТЕЙП", "КРАШ", "ЧОП", "СКРМ", "ПИТЧ"]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

SCALES = [
    ("ХРОМАТ", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    ("МАЖОР", [0, 2, 4, 5, 7, 9, 11]),
    ("МИНОР", [0, 2, 3, 5, 7, 8, 10]),
    ("ДОРИЙ", [0, 2, 3, 5, 7, 9, 10]),
    ("ФРИГИЙ", [0, 1, 3, 5, 7, 8, 10]),
    ("ПЕНТ-МИН", [0, 3, 5, 7, 10]),
    ("ПЕНТ-МАЖ", [0, 2, 4, 7, 9]),
    ("ГАРМ-МИН", [0, 2, 3, 5, 7, 8, 11]),
    ("БЛЮЗ", [0, 3, 5, 6, 7, 10]),
    ("ЦЕЛОТОН", [0, 2, 4, 6, 8, 10]),
    ("ХИРАДЗЁШИ", [0, 2, 3, 7, 8]),
    ("ЛОКРИЙ", [0, 1, 3, 5, 6, 8, 10]),
    ("ИН", [0, 1, 5, 7, 8]),
    ("ДИМИНУЭНД", [0, 2, 3, 5, 6, 8, 9, 11]),
    ("СТРАННЫЙ", [0, 1, 4, 6, 7, 10]),
]

CHORDS = [
    ("ОДИН", [0]), ("КВИНТА", [0, 7]), ("ОКТАВА", [0, 12]),
    ("МИН", [0, 3, 7]), ("МАЖ", [0, 4, 7]), ("СУС", [0, 5, 7]),
    ("МИН7", [0, 3, 7, 10]), ("МАЖ7", [0, 4, 7, 11]),
    ("КВАРТЫ", [0, 5, 10]), ("ТРИТОН", [0, 6, 12]),
    ("КЛАСТЕР", [0, 1, 3]), ("ШИРОКИЙ", [0, 7, 16]),
]

WAVE_NAMES = ["СИН", "ТРЕУГ", "ПИЛА", "ПУЛЬС", "ОРГАН", "СТУП", "ФОРМ", "КЛИП", "ШУМ", "БАЙТ"]
NW = len(WAVE_NAMES)
ECHO_DIV = [.25, .5, .75, 1.0, 1.5, 2.0]
ECHO_NAMES = ["1/16", "1/8", "3/16", "1/4", "3/8", "1/2"]
DIRN = [">>", "<<", "<>", "??", "~~"]


def pct(v):
    return str(int(v * 100))


def _ms(v):
    return f"{int((.02 + v * v * 1.2) * 1000)}мс"


def _hz(v):
    return f"{int(80 * 2 ** (v * 6))}"


# key, label, default, formatter
SYN_KNOBS = [
    ("wave", "ВОЛНА", .22, lambda v: WAVE_NAMES[int(v * (NW - 1) + .5)]),
    ("warp", "ФОРМА", .5, lambda v: f"{int((v - .5) * 200):+d}"),
    ("fm", "ЧМ", .0, pct),
    ("ratio", "ЧМ-ВЕС", .35, lambda v: f"{.5 + v * 7:.2f}"),
    ("fold", "ФОЛД", .15, pct),
    ("sync", "СИНК", .0, pct),
    ("sub", "САБ", .0, pct),
    ("atk", "АТАКА", .0, lambda v: f"{int((.0008 + v * v * .25) * 1000)}мс"),
    ("voices", "ГОЛОСА", .0, lambda v: str(1 + int(v * 3.99))),
    ("detune", "ДЕТЮН", .2, lambda v: f"{int(v * v * 150)}ц"),
    ("chord", "АККОРД", .0, lambda v: CHORDS[min(len(CHORDS) - 1, int(v * len(CHORDS)))][0]),
    ("drop", "ПАДЕНИЕ", .2, pct),
    ("cut", "СРЕЗ", .6, _hz),
    ("res", "РЕЗ", .3, pct),
    ("env", "ЭНВ>СРЕЗ", .4, pct),
    ("decay", "ДЕКЕЙ", .35, _ms),
]
SYN_PATCH = [
    dict(wave=.22, cut=.38, res=.45, env=.55, decay=.30, drop=.35, sub=.5, fold=.1, detune=.1),
    dict(wave=.33, warp=.58, fm=.15, voices=.4, detune=.3, cut=.68, res=.3, decay=.28, drop=.1),
    dict(wave=.11, voices=.7, detune=.45, chord=.3, atk=.3, decay=.7, cut=.5, env=.2, res=.15, drop=0),
    dict(wave=.0, fm=.55, ratio=.5, fold=.5, decay=.25, drop=.5, cut=.8, res=.2, voices=.0),
]

DRUM_KNOBS = [
    ("tune", "ТОН", .4, pct),
    ("decay", "ДЕКЕЙ", .4, pct),
    ("tone", "ТЕМБР", .4, pct),
    ("punch", "ПУНЧ", .5, pct),
    ("vol", "УРОВЕНЬ", .8, pct),
]
DRUM_PATCH = [
    dict(tune=.35, decay=.45, tone=.3, punch=.55),
    dict(tune=.4, decay=.4, tone=.6, punch=.5),
    dict(tune=.5, decay=.2, tone=.5, vol=.6),
    dict(tune=.5, decay=.5, tone=.5, vol=.6),
    dict(tune=.5, decay=.45, tone=.5, vol=.75),
    dict(tune=.4, decay=.5, tone=.4, punch=.5, vol=.7),
]

SAMP_KNOBS = [
    ("start", "СТАРТ", .0, pct),
    ("len", "ДЛИНА", .6, pct),
    ("tune", "ТОН", .5, lambda v: f"{(v - .5) * 48:+.0f}"),
    ("decay", "ДЕКЕЙ", .7, lambda v: "держать" if v > .97 else f"{int((.03 + v * v * 2) * 1000)}мс"),
    ("rev", "РЕВЕРС", .0, lambda v: "вкл" if v > .5 else "выкл"),
    ("gran", "ГРАНУЛА", .0, pct),
    ("scrub", "СКРУБ", .0, pct),
    ("jit", "РАЗБРОС", .0, pct),
]

GLIT_KNOBS = [
    ("size", "РАЗМЕР", .4, lambda v: ["1/8", "1/4", "1/2", "1", "2", "4"][min(5, int(v * 5.99))]),
    ("hold", "ДЛИНА", .3, lambda v: f"{1 + int(v * 7.99)}ш"),
    ("mix", "МИКС", .9, pct),
    ("rand", "СЛУЧ", .0, pct),
]

SEQ_KNOBS = [
    ("len", "ДЛИНА", 1.0, lambda v: str(int(round(v * 63)) + 1)),
    ("dir", "НАПР", .0, lambda v: DIRN[min(4, int(v * 4.99))]),
    ("prob", "ВЕРОЯТ", 1.0, pct),
    ("oct", "ОКТАВА", .5, lambda v: f"{int(round(v * 6)) - 3:+d}"),
    ("mut", "МУТАЦИЯ", .0, pct),
]
SEQ_OCT = [.5, .833, .667, .667, .5, .5, .5]

FX_KNOBS = [
    ("vol", "ГРОМК", .75, pct),
    ("pan", "ПАН", .5, lambda v: f"{int((v - .5) * 200):+d}"),
    ("drive", "ДРАЙВ", .0, pct),
    ("bits", "БИТЫ", 1.0, lambda v: str(int(3 + v * 13))),
    ("rate", "ДЕЦИМ", .0, lambda v: str(2 ** int(round(v * 5)))),
    ("pain", "PAIN", .0, pct),
    ("echo", "ЭХО", .1, pct),
    ("rev", "РЕВЕРБ", .1, pct),
    ("gl", "ГЛИТЧ-ШИНА", .0, pct),
]
FX_PATCH = [
    dict(vol=.8, pan=.5, echo=.05, rev=.05),
    dict(vol=.6, pan=.38, echo=.3, rev=.2),
    dict(vol=.5, pan=.62, echo=.2, rev=.4),
    dict(vol=.55, pan=.5, echo=.25, rev=.15),
    dict(vol=.85, pan=.5, echo=.0, rev=.05),
    dict(vol=.7, pan=.5, echo=.2, rev=.2),
    dict(),
]

MASTER_KNOBS = [
    ("tempo", "ТЕМП", .45, lambda v: str(int(70 + v * 230))),
    ("swing", "СВИНГ", .0, pct),
    ("chaos", "ХАОС", .15, pct),
    ("drift", "ДРЕЙФ", .1, pct),
    ("edo", "СТРОЙ", .37, lambda v: f"{int(5 + v * 19)}-эдо"),
    ("vol", "ГРОМК", .8, pct),
    ("drive", "ДРАЙВ", .2, pct),
    ("width", "ШИРИНА", .6, pct),
    ("etime", "ЭХО ТАКТ", .5, lambda v: ECHO_NAMES[min(5, int(v * 5.99))]),
    ("efb", "ЭХО ОБР", .45, pct),
    ("rsize", "РЕВ РАЗМ", .5, pct),
    ("rfb", "РЕВ ХВОСТ", .5, pct),
]


# ---------------------------------------------------------------- музыка
def scale_semi(d, sc):
    o, i = divmod(d, len(sc))
    return o * 12 + sc[i]


def snap(s, sc):
    o, pc = divmod(s, 12)
    best = min((abs(c - pc), c) for c in [p + 12 * k for p in sc for k in (-1, 0, 1)])[1]
    return o * 12 + best


def euclid(k, n, rot=0):
    if k <= 0:
        return [0] * n
    return [1 if ((i + rot) * k) % n < k else 0 for i in range(n)]


def midi_name(m):
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


# ---------------------------------------------------------------- волны
def _w_sin(x):
    return np.sin(TAU * x)


def _w_tri(x):
    return 4 * np.abs(x - .5) - 1


def _w_saw(x):
    return 2 * x - 1


def _w_pulse(x):
    return np.where(x < .5, F32(1), F32(-1))


def _w_organ(x):
    a = TAU * x
    return (np.sin(a) + .5 * np.sin(2 * a) + .25 * np.sin(4 * a)) * F32(.65)


def _w_step(x):
    return np.floor(np.sin(TAU * x) * 4 + .5) * F32(.25)


def _w_formant(x):
    return np.sin(TAU * 3 * x) * np.sin(math.pi * x) * F32(1.4)


def _w_clip(x):
    return np.tanh(5 * np.sin(TAU * x))


def _w_noise(x):
    v = np.sin(x * 91.7) * F32(43758.5453)
    return (v - np.floor(v)) * 2 - 1


def _w_byte(x):
    q = (x * 256).astype(np.int32)
    return (((q * ((q >> 3) | (q >> 5))) & 255).astype(F32)) * F32(1 / 127.5) - 1


WAVES = [_w_sin, _w_tri, _w_saw, _w_pulse, _w_organ, _w_step, _w_formant, _w_clip, _w_noise, _w_byte]

# ---------------------------------------------------------------- фильтр (FIR-резонанс)
FL = 96
FSUB = 128
_n = np.arange(FL, dtype=np.float64)
_TAPER = np.ones(FL)
_TAPER[int(FL * .6):] = np.cos(np.linspace(0, math.pi / 2, FL - int(FL * .6))) ** 2
_IR = {}


def _make_ir(fc, q):
    w0 = TAU * fc / SR
    cw, sw = math.cos(w0), math.sin(w0)
    al = sw / (2 * q)
    a0 = 1 + al
    a1 = 2 * cw / a0
    a2 = -(1 - al) / a0
    b0 = (1 - cw) / 2 / a0
    r = math.sqrt(max(1e-6, -a2))
    th = math.acos(max(-1.0, min(1.0, a1 / (2 * r))))
    hr = np.exp(_n * math.log(r)) * np.sin((_n + 1) * th) / max(1e-4, math.sin(th))
    h = hr.copy()
    h[1:] += 2 * hr[:-1]
    h[2:] += hr[:-2]
    h *= _TAPER
    sm = h.sum()
    if abs(sm) > 1e-6:
        h /= sm
    return h.astype(F32)


def get_ir(fc, q):
    key = (int(round(math.log2(max(fc, 30.0)) * 6)), int(round(q * 3)))
    h = _IR.get(key)
    if h is None:
        h = _make_ir(2 ** (key[0] / 6), max(.5, key[1] / 3))
        if len(_IR) > 2000:
            _IR.clear()
        _IR[key] = h
    return h


# ---------------------------------------------------------------- синт-голос
class SynthVoice:
    def __init__(s, P, eng):
        s.P, s.e = P, eng
        s.age = 10 ** 9
        s.r = np.ones(1)
        s.ph = np.zeros(1)
        s.phm = np.zeros(1)
        s.phs = 0.0
        s.f0 = 110.0
        s.vel = 1.0
        s.hist = np.zeros(FL - 1, F32)

    def trigger(s, f0, ratios, vel):
        P = s.P
        V = 1 + int(P["voices"] * 3.99)
        det = P["detune"] ** 2 * 150
        voff = (np.arange(V) - (V - 1) / 2) / max((V - 1) / 2, 1) * det
        r = (np.asarray(ratios)[:, None] * 2 ** (voff[None, :] / 1200)).ravel()
        r = r[:max(1, s.e.maxosc)]
        s.r = r
        s.ph = np.random.rand(len(r)) if len(r) > 1 else np.zeros(1)
        s.phm = np.zeros(len(r))
        s.phs = 0.0
        s.f0, s.vel, s.age = f0, vel, 0

    def seg(s, m):
        P = s.P
        dec = .02 + P["decay"] ** 2 * 1.2
        if s.age > dec * SR * 7:
            s.age += m
            return None
        t = (s.age + A64[:m]) / SR
        atk = .0008 + P["atk"] ** 2 * .25
        env = np.exp(-t / dec) * (1 - np.exp(-t / atk)) * s.vel
        f = s.f0 * (1 + P["drop"] * 6 * np.exp(-t * 35))
        cum = np.cumsum(f) / SR
        s.age += m
        r = s.r
        k = len(r)
        x = (s.ph[:, None] + r[:, None] * cum[None, :]) % 1.0
        s.ph = (s.ph + r * cum[-1]) % 1.0
        x = x.astype(F32)
        env32 = env.astype(F32)
        fm = P["fm"]
        if fm > .01:
            R = .5 + P["ratio"] * 7
            pm = (s.phm[:, None] + (r * R)[:, None] * cum[None, :]) % 1.0
            s.phm = (s.phm + r * R * cum[-1]) % 1.0
            mod = np.sin(TAU * pm.astype(F32))
            x = np.mod(x + ((fm * 1.5) * (.3 + env32))[None, :] * mod, F32(1.0))
        wp = P["warp"]
        if abs(wp - .5) > .02:
            x = np.power(x, F32(2 ** ((wp - .5) * 3.2)))
        sy = P["sync"]
        if sy > .02:
            x = np.mod(x * F32(1 + sy * 7), F32(1.0))
        w = P["wave"] * (NW - 1)
        i = min(int(w), NW - 2)
        fr = w - i
        if fr < .02:
            y = WAVES[i](x)
        elif fr > .98:
            y = WAVES[i + 1](x)
        else:
            y = WAVES[i](x) * F32(1 - fr) + WAVES[i + 1](x) * F32(fr)
        fo = P["fold"]
        if fo > .02:
            y = np.sin(y * F32(1 + fo * 7))
        y = y.sum(axis=0) * F32(1 / math.sqrt(k))
        sb = P["sub"]
        if sb > .02:
            ps = s.phs + .5 * cum
            s.phs = float(ps[-1] % 1.0)
            y = y + F32(sb * .7) * np.sin(TAU * (ps % 1.0).astype(F32))
        y = (y * env32).astype(F32)
        fc = 80 * 2 ** (P["cut"] * 6) * (1 + P["env"] * 8 * np.exp(-t / dec * 1.5))
        fc = np.minimum(fc, SR / 4.5)
        q = .55 + P["res"] ** 2 * 10
        xx = np.concatenate((s.hist, y))
        out = np.empty(m, F32)
        for a in range(0, m, FSUB):
            b = min(m, a + FSUB)
            h = get_ir(float(fc[a]), q)
            out[a:b] = np.convolve(xx[a:b + FL - 1], h, "valid")
        s.hist = xx[-(FL - 1):].copy()
        return out * F32(.5)

    def render(s, n, evs):
        if not evs and s.age > (.02 + s.P["decay"] ** 2 * 1.2) * SR * 7:
            s.age += n
            return None
        out = np.zeros(n, F32)
        pos = 0
        for off, ev in evs:
            if off > pos:
                y = s.seg(off - pos)
                if y is not None:
                    out[pos:off] = y
                pos = off
            s.trigger(ev[1], ev[2], ev[3])
        if pos < n:
            y = s.seg(n - pos)
            if y is not None:
                out[pos:] = y
        return out


# ---------------------------------------------------------------- ударные
def make_drum(lane, P, var):
    rng = np.random.RandomState(var * 7 + lane + 1)
    tune, decay, tone, punch = P["tune"], P["decay"], P["tone"], P["punch"]
    if lane == 0:
        d = .06 + decay * .5
        ln = int(SR * min(1.2, d * 6))
        t = TT[:ln]
        f = (38 + tune * 50) * (1 + punch * 5 * np.exp(-t * 30))
        y = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / d)
        y = y + rng.uniform(-1, 1, ln) * np.exp(-t * 900) * tone * .8
        if tone > .25:
            y = np.tanh(y * (1 + tone * 3))
    elif lane == 1:
        d = .04 + decay * .35
        ln = int(SR * min(.8, d * 6))
        t = TT[:ln]
        f = (120 + tune * 160) * (1 + .6 * np.exp(-t * 40))
        body = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / (d * .45))
        nz = np.diff(rng.uniform(-1, 1, ln + 1)) * np.exp(-t / d)
        y = body * (1 - tone) * .9 + nz * (.3 + tone)
    elif lane in (2, 3):
        d = (.012 + decay * .09) if lane == 2 else (.08 + decay * .5)
        ln = int(SR * min(.9, d * 7))
        t = TT[:ln]
        fr = np.array([205.3, 304.4, 369.6, 522.7, 540.0, 800.0]) * (.7 + tune * 1.2)
        met = np.sign(np.sin(TAU * fr[:, None] * t[None, :])).sum(0) / 6
        nz = np.diff(rng.uniform(-1, 1, ln + 1))
        y = (met * tone * .8 + nz * (1 - tone * .7)) * np.exp(-t / d)
    elif lane == 4:
        d = .05 + decay * .3
        ln = int(SR * min(.7, d * 7))
        t = TT[:ln]
        env = np.exp(-t / d) * (t >= .033) * .7
        for k in range(4):
            tk = t - k * .011
            env = env + np.where(tk >= 0, np.exp(-np.maximum(tk, 0) / .004), 0)
        nz = rng.uniform(-1, 1, ln + 2)
        y = (nz[2:] - nz[:-2]) * .5 * env
        y = y + np.convolve(rng.uniform(-1, 1, ln), [.3, .4, .3], "same") * env * (1 - tone) * .4
    else:
        d = .06 + decay * .45
        ln = int(SR * min(1.0, d * 6))
        t = TT[:ln]
        f = (70 + tune * 300) * (1 + punch * 2.5 * np.exp(-t * 18))
        ph = np.cumsum(f) / SR
        idx = tone * 4 * np.exp(-t * 20)
        y = np.sin(TAU * ph + idx * np.sin(TAU * ph * (1.5 + tone * 2))) * np.exp(-t / d)
    pk = float(np.max(np.abs(y))) if len(y) else 1.0
    if pk > 1:
        y = y / pk
    return (y * .9).astype(F32)


class DrumTrack:
    def __init__(s, D):
        s.D = D
        s.hits = []
        s.cache = {}

    def buf(s, lane):
        P = s.D[lane]
        var = random.randrange(3) if lane in (1, 2, 3, 4) else 0
        key = (lane, var) + tuple(round(P[k], 2) for k in ("tune", "decay", "tone", "punch"))
        b = s.cache.get(key)
        if b is None:
            if len(s.cache) > 90:
                s.cache.clear()
            b = s.cache[key] = make_drum(lane, P, var)
        return b

    def render(s, n, evs):
        for off, ev in evs:
            lane, vel = ev[1], ev[2]
            if lane == 2:
                s.hits = [h for h in s.hits if h[2] != 3]
            s.hits.append([s.buf(lane), -off, lane, vel * s.D[lane]["vol"]])
        if not s.hits:
            return None
        out = np.zeros(n, F32)
        for h in s.hits:
            buf, pos = h[0], h[1]
            a = max(pos, 0)
            o = max(-pos, 0)
            ln = min(n - o, len(buf) - a)
            if ln > 0:
                out[o:o + ln] += buf[a:a + ln] * F32(h[3])
            h[1] = pos + n
        s.hits = [h for h in s.hits if h[1] < len(h[0])]
        return out


# ---------------------------------------------------------------- сэмплер
def default_sample():
    n = int(SR * 1.6)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for f in (110.0, 138.6, 164.8, 220.0):
        y += np.sin(TAU * (f * t + 3 * np.sin(TAU * f * .5 * t) * np.exp(-t * 3))) * np.exp(-t * 2.2)
    rng = np.random.RandomState(3)
    for k, st in enumerate((0.0, .4, .8, 1.15)):
        i = int(st * SR)
        ln = int(.09 * SR)
        y[i:i + ln] += np.diff(rng.uniform(-1, 1, ln + 1)) * np.exp(-np.arange(ln) / SR / .025) * 1.5
    y = y / max(1e-6, np.max(np.abs(y))) * .85
    return y.astype(F32)


class Sampler:
    def __init__(s, P):
        s.P = P
        s.buf = default_sample()
        s.vs = []

    def set(s, a):
        a = np.asarray(a, F32)
        if len(a) < 256:
            return
        pk = float(np.max(np.abs(a)))
        s.buf = (a / max(pk, 1e-4) * .9).astype(F32)

    def region(s):
        N = len(s.buf)
        s0 = int(s.P["start"] * (N - 1))
        sl = max(256, int(s.P["len"] * N))
        return s0, min(sl, N - s0)

    def render(s, n, evs):
        P = s.P
        for off, ev in evs:
            N = len(s.buf)
            s0 = int(P["start"] * (N - 1)) + int(random.random() * P["scrub"] * N * .3)
            s0 = min(s0, N - 257)
            sl = max(256, min(int(P["len"] * N), N - s0))
            gl = 0
            if P["gran"] > .02:
                gl = max(96, int(sl * (1 - P["gran"]) ** 2))
            s.vs.append(dict(age=-off, rate=ev[1], vel=ev[2], s0=s0, sl=sl, rev=P["rev"] > .5, gl=gl))
            if len(s.vs) > 5:
                s.vs.pop(0)
        if not s.vs:
            return None
        out = np.zeros(n, F32)
        dec = .03 + P["decay"] ** 2 * 2
        hold = P["decay"] > .97
        N = len(s.buf)
        keep = []
        for v in s.vs:
            a = v["age"] + A64[:n]
            p = np.maximum(a, 0) * v["rate"]
            sl = v["sl"]
            if v["gl"]:
                p = p % v["gl"]
                ok = a >= 0
                end = False
            else:
                ok = (a >= 0) & (p < sl - 1)
                end = (v["age"] + n) * v["rate"] >= sl - 1
            if hold:
                env = np.minimum(1.0, np.maximum(sl - p, 0) / 64.0)
                if v["gl"]:
                    env = np.ones(n)
            else:
                env = np.exp(-np.maximum(a, 0) / SR / dec)
            j = (v["s0"] + sl - 1 - p) if v["rev"] else (v["s0"] + p)
            j = np.clip(j, 0, N - 2)
            i0 = j.astype(np.int32)
            fr = (j - i0).astype(F32)
            y = s.buf[i0] * (1 - fr) + s.buf[i0 + 1] * fr
            out += y * (env * ok * v["vel"]).astype(F32)
            v["age"] += n
            if not end and (v["age"] / SR < dec * 7 or hold):
                keep.append(v)
            elif v["gl"] and v["age"] / SR < dec * 7 and not hold:
                keep.append(v)
        s.vs = keep
        return out


# ---------------------------------------------------------------- глитч
RB = SR * 2


def _fade(c):
    f = min(48, c // 4)
    w = np.ones(c, F32)
    if f > 1:
        rp = np.linspace(0, 1, f).astype(F32)
        w[:f] = rp
        w[-f:] = rp[::-1]
    return w


class Glitch:
    def __init__(s, P):
        s.P = P
        s.ring = np.zeros((2, RB), F32)
        s.w = 0
        s.mode = 0
        s.left = 0
        s.cap = None
        s.pos = 0.0
        s.rate = 1.0
        s.tau = 1000.0
        s.k = 0
        s.gp = 256

    def trigger(s, mode, hold, step):
        P = s.P
        sizes = [.125, .25, .5, 1, 2, 4]
        C = int(step * sizes[min(5, int(P["size"] * 5.99))])
        C = max(160, min(RB - 1, C))

        def grab(c, back=0):
            return s.ring[:, (s.w - back - c + np.arange(c)) % RB]

        s.mode, s.left, s.pos, s.rate, s.k, s.cap = mode, int(hold), 0.0, 1.0, 0, None
        if mode in (1, 8):
            s.cap = grab(C) * _fade(C)
            if mode == 8:
                s.rate = random.choice([2.0, .5, 1.5, .75])
        elif mode == 2:
            s.cap = (grab(C) * _fade(C))[:, ::-1].copy()
        elif mode == 3:
            g = max(160, C // 3)
            s.cap = grab(g) * _fade(g)
        elif mode == 4:
            c2 = min(RB - 1, max(C, int(.45 * SR)))
            s.cap = grab(c2)
            s.tau = max(1500.0, hold * .5)
        elif mode == 6:
            s.gp = max(64, C // 2)
        elif mode == 7:
            ch = max(160, C // 4)
            w = _fade(ch)
            parts = [s.ring[:, (s.w - random.randrange(ch, RB - 1) + np.arange(ch)) % RB] * w for _ in range(8)]
            s.cap = np.concatenate(parts, axis=1)

    def _seg(s, g, out, a, b):
        m = b - a
        dry = g[:, a:b]
        mode = s.mode
        if mode == 0:
            out[:, a:b] = dry
            return
        if mode in (1, 2, 3, 7, 8):
            Lc = s.cap.shape[1]
            ii = ((s.pos + A64[:m] * s.rate) % Lc).astype(np.int32)
            wet = s.cap[:, ii]
            s.pos = (s.pos + m * s.rate) % Lc
        elif mode == 4:
            r = np.exp(-(s.k + A64[:m]) / s.tau)
            p = s.pos + np.cumsum(r)
            s.pos = float(p[-1])
            s.k += m
            ii = np.minimum(p, s.cap.shape[1] - 1).astype(np.int32)
            wet = s.cap[:, ii] * np.minimum(1.0, r * 5).astype(F32)[None, :]
        elif mode == 5:
            y = np.repeat(dry[:, ::8], 8, axis=1)[:, :m]
            wet = np.round(y * 7) / 7
        else:
            gate = (((s.k + A32i[:m]) // s.gp) % 2).astype(F32)
            s.k += m
            wet = dry * gate[None, :]
        mx = s.P["mix"]
        out[:, a:b] = dry * F32(1 - mx) + wet * F32(mx)
        s.left -= m
        if s.left <= 0:
            s.mode = 0

    def process(s, g, evs, n):
        out = np.empty_like(g)
        pos = 0
        for off, ev in evs:
            if off > pos:
                s._seg(g, out, pos, off)
                pos = off
            s.trigger(ev[1], ev[2], ev[3])
        if pos < n:
            s._seg(g, out, pos, n)
        idx = (s.w + A32i[:n]) % RB
        s.ring[:, idx] = g
        s.w = (s.w + n) % RB
        return out


# ---------------------------------------------------------------- эхо / реверб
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

    def process(s, x, size, fb):
        n = len(x)
        iw = (s.w + A32i[:n])[None, :] % RN
        d = np.clip((RDEL * (.6 + size * .8)).astype(np.int64), 530, 3800)[:, None]
        rd0 = s.b[s.ar, (iw - d) % RN]
        rd1 = s.b[s.ar, (iw - d - 1) % RN]
        g = F32(.55 + fb * .4)
        s.b[s.ar, iw] = x[None, :] * F32(.5) + (rd0 + rd1) * F32(.5) * g
        s.w = (s.w + n) % RN
        return (rd0[0] + rd0[2] + rd0[4]) * F32(.3), (rd0[1] + rd0[3] + rd0[5]) * F32(.3)


# ---------------------------------------------------------------- движок
class Engine:
    def __init__(s):
        s.M = {k: d for k, _, d, _ in MASTER_KNOBS}
        s.fx, s.sq, s.P = [], [], []
        for t in range(NT):
            f = {k: d for k, _, d, _ in FX_KNOBS}
            f.update(FX_PATCH[t])
            s.fx.append(f)
            q = {k: d for k, _, d, _ in SEQ_KNOBS}
            q["oct"] = SEQ_OCT[t]
            s.sq.append(q)
            if KIND[t] == "syn":
                p = {k: d for k, _, d, _ in SYN_KNOBS}
                p.update(SYN_PATCH[t])
                s.P.append(p)
            elif KIND[t] == "samp":
                s.P.append({k: d for k, _, d, _ in SAMP_KNOBS})
            elif KIND[t] == "glit":
                s.P.append({k: d for k, _, d, _ in GLIT_KNOBS})
            else:
                s.P.append(None)
        s.D = []
        for i in range(6):
            p = {k: d for k, _, d, _ in DRUM_KNOBS}
            p.update(DRUM_PATCH[i])
            s.D.append(p)
        s.pat = [[[[[0] * NSTEP, [1 if KIND[t] in ("drum", "glit") else 0] * NSTEP]
                   for _ in range(LANES[t])] for t in range(NT)] for _ in range(NPAT)]
        s.cp, s.pending, s.chain = 0, None, 0
        s.tonic, s.scale = 9, 5
        s.mute = [False] * NT
        s.playing, s.alive = False, True
        s.pos, s.tick, s.next_tick = 0, 0, 0.0
        s.q = [[] for _ in range(NT)]
        s.aud = []
        s.cur = [-1] * NT
        s.dirty = False
        s.load = 0.0
        s.maxosc = 16
        s._slow = 0
        s._fast = 0
        s.voices = [SynthVoice(s.P[t], s) for t in range(4)]
        s.drumt = DrumTrack(s.D)
        s.samp = Sampler(s.P[5])
        s.glit = Glitch(s.P[6])
        s.echo, s.rev = Echo(), Reverb()
        s.pst = [dict(fn=-1, a=3, b=2, c=97, t=0) for _ in range(NT)]
        s.ring = np.zeros(SR * 8, F32)
        s.rw = 0
        s.demo()

    # ---------- паттерны
    def demo(s):
        rng = random.Random(7)
        p = s.pat[0]
        for i in range(NSTEP):
            p[4][0][0][i] = 1 if i % 4 == 0 else 0
            p[4][1][0][i] = 1 if i % 8 == 4 else 0
            p[4][2][0][i] = 1 if i % 2 == 0 else 0
            p[4][3][0][i] = 1 if i % 16 == 14 else 0
            p[4][4][0][i] = 1 if i % 16 == 12 else 0
        for i, v in enumerate(p[4][2][0]):
            if v and i % 4 == 2:
                p[4][2][0][i] = 2
        bar = euclid(9, 16)
        motif = [0, 0, 2, 0, 3, 0, 5, 2, 0, 4]
        for i in range(NSTEP):
            if bar[i % 16]:
                p[0][0][0][i] = 1
                p[0][0][1][i] = motif[(i // 2) % len(motif)] - 5 * ((i // 16) % 2)
        bar2 = euclid(5, 16, 3)
        for i in range(NSTEP):
            if bar2[i % 16] and rng.random() < .8:
                p[1][0][0][i] = 2 if i % 16 == 0 else 1
                p[1][0][1][i] = rng.choice([0, 2, 4, 5, 7, 9, 4])
        for i in range(0, NSTEP, 16):
            p[2][0][0][i] = 1
            p[2][0][1][i] = [0, 3, 1, 4][i // 16] - 2

    def nonempty(s, pi):
        return any(any(g) for tr in s.pat[pi] for g, _ in tr)

    def lane_data(s, t, lane):
        return s.pat[s.cp][t][lane]

    def set_pattern(s, pi):
        if s.playing:
            s.pending = pi if pi != s.cp else None
        else:
            s.cp, s.pending = pi, None
            s.dirty = True

    def copy_pattern(s, src, dst):
        for t in range(NT):
            for ln in range(LANES[t]):
                g, n = s.pat[src][t][ln]
                s.pat[dst][t][ln] = [list(g), list(n)]

    def clear_lane(s, t, lane):
        g, n = s.pat[s.cp][t][lane]
        for i in range(NSTEP):
            g[i] = 0

    def shift_lane(s, t, lane, d):
        g, n = s.pat[s.cp][t][lane]
        d %= NSTEP
        g[:], n[:] = g[-d:] + g[:-d], n[-d:] + n[:-d]

    def double_lane(s, t, lane):
        g, n = s.pat[s.cp][t][lane]
        L = max(1, min(NSTEP // 2, int(round(s.sq[t]["len"] * 63)) + 1))
        for i in range(L, NSTEP):
            g[i], n[i] = g[i % L], n[i % L]

    def randomize(s, t, lane=None):
        k = KIND[t]
        lanes = range(LANES[t]) if lane is None else [lane]
        for ln in lanes:
            g, n = s.pat[s.cp][t][ln]
            if k == "drum":
                ks = [(3, 5), (2, 3), (5, 11), (1, 3), (1, 3), (2, 5)][ln]
                rot = 4 if ln in (1, 4) else random.randrange(16)
                bar = euclid(random.randint(*ks), 16, rot)
            elif k == "glit":
                bar = [1 if random.random() < .12 else 0 for _ in range(16)]
            else:
                bar = euclid(random.randint(4, 10), 16, random.randrange(16))
            motif = [random.choice([0, 0, 2, 4, 7, -3, 5, 9, 3]) for _ in range(random.randint(3, 8))]
            for i in range(NSTEP):
                v = bar[i % 16]
                if random.random() < .06:
                    v ^= 1
                g[i] = (2 if random.random() < .15 else 1) if v else 0
                if k == "drum":
                    n[i] = 1 if random.random() > .12 else random.choice([2, 3, 4])
                elif k == "glit":
                    n[i] = random.randint(1, 8)
                else:
                    n[i] = motif[i % len(motif)] + random.choice([0, 0, 0, 2, -2])
        s.dirty = True

    def mutate(s, t, amt):
        for _ in range(1 + int(amt * 4)):
            ln = random.randrange(LANES[t])
            g, n = s.pat[s.cp][t][ln]
            i = random.randrange(NSTEP)
            r = random.random()
            if r < .5:
                g[i] = 0 if g[i] else 1
            elif KIND[t] in ("syn", "samp"):
                n[i] += random.choice([-2, -1, 1, 2])
            elif KIND[t] == "drum":
                n[i] = random.randint(1, 4)
        s.dirty = True

    # ---------- транспорт
    def start(s):
        s.tick, s.next_tick = 0, float(s.pos)
        s.q = [[] for _ in range(NT)]
        s.pending = None
        s.playing = True

    def stop(s):
        s.playing = False
        s.q = [[] for _ in range(NT)]
        s.cur = [-1] * NT

    def audition(s, t, lane, nv):
        s.aud.append((t, lane, nv))

    # ---------- секвенсор
    def edo(s):
        return int(5 + s.M["edo"] * 19)

    def octave(s, t):
        return int(round(s.sq[t]["oct"] * 6)) - 3

    def base_midi(s, t):
        return 36 + s.tonic + 12 * s.octave(t)

    def note_midi_name(s, t, deg):
        return midi_name(s.base_midi(t) + scale_semi(deg, SCALES[s.scale][1]))

    def sched(s, t, at, ev):
        s.q[t].append((at, ev))

    def fire(s, t, lane, nv, vel, at, dur, ch):
        k = KIND[t]
        if k == "syn":
            deg = nv
            if ch and random.random() < ch * .3:
                deg += random.choice([-7, -5, 5, 7, random.randint(-4, 4)])
            sc = SCALES[s.scale][1]
            sem0 = scale_semi(deg, sc)
            P = s.P[t]
            iv = CHORDS[min(len(CHORDS) - 1, int(P["chord"] * len(CHORDS)))][1]
            semis = [sem0] + [snap(sem0 + x, sc) if s.scale else sem0 + x for x in iv[1:]]
            edo = s.edo()
            froot = 440.0 * 2 ** ((s.base_midi(t) - 69) / 12)
            f0 = max(20.0, min(froot * 2 ** (sem0 / edo), 3000.0))
            ratios = [2 ** ((x - sem0) / edo) for x in semis]
            ev = ("note", f0, ratios, vel)
        elif k == "drum":
            ev = ("hit", lane, vel)
        elif k == "samp":
            sc = SCALES[s.scale][1]
            P = s.P[5]
            semi = scale_semi(nv, sc) + (P["tune"] - .5) * 48 + s.octave(t) * 12
            if P["jit"] > 0:
                semi += random.uniform(-1, 1) * P["jit"] * 6
            ev = ("play", 2 ** (semi / s.edo()), vel)
        else:
            ev = ("gl", nv if nv else random.randint(1, 8),
                  dur * (1 + int(s.P[6]["hold"] * 7.99)) * .95, dur)
        r = 1
        if k in ("syn", "samp") and ch and random.random() < ch * .3:
            r = random.choice([2, 3, 4])
        elif k == "drum":
            r = max(1, min(4, nv))
            if ch and random.random() < ch * .2:
                r = random.choice([2, 3])
        for j in range(r):
            s.sched(t, at + int(dur * j / r), ev)

    def do_tick(s):
        tk = s.tick
        if tk > 0 and tk % NSTEP == 0:
            if s.pending is not None:
                s.cp, s.pending = s.pending, None
            elif s.chain == 1:
                for k in range(1, NPAT + 1):
                    p = (s.cp + k) % NPAT
                    if s.nonempty(p):
                        s.cp = p
                        break
            elif s.chain == 2:
                ch = [p for p in range(NPAT) if s.nonempty(p)]
                if ch:
                    s.cp = random.choice(ch)
            s.dirty = True
        M = s.M
        ch = M["chaos"]
        bpm = 70 + M["tempo"] * 230
        base = SR * 60 / bpm / 4
        sw = M["swing"] * .5
        dur = base * (1 + (sw if tk % 2 == 0 else -sw))
        dur *= 1 + (random.random() - .5) * M["drift"] * 1.2
        at = int(s.next_tick)
        for t in range(NT):
            sq = s.sq[t]
            L = max(1, int(round(sq["len"] * 63)) + 1)
            d = min(4, int(sq["dir"] * 4.99))
            if d == 0:
                i = tk % L
            elif d == 1:
                i = L - 1 - tk % L
            elif d == 2:
                per = max(1, 2 * L - 2)
                kk = tk % per
                i = kk if kk < L else per - kk
            elif d == 3:
                i = random.randrange(L)
            else:
                s.pst[t]["pos"] = (s.pst[t].get("pos", 0) + random.choice([-1, 0, 1, 1])) % L
                i = s.pst[t]["pos"]
            if i == 0 and sq["mut"] > .01 and random.random() < sq["mut"] and d != 3:
                s.mutate(t, sq["mut"])
            s.cur[t] = i
            fired = False
            for ln in range(LANES[t]):
                g, n = s.pat[s.cp][t][ln]
                on = g[i]
                if not on and ch and random.random() < ch * .08:
                    on = 1
                elif on and ch and random.random() < ch * .05:
                    on = 0
                if on and random.random() > sq["prob"]:
                    on = 0
                if on:
                    fired = True
                    s.fire(t, ln, n[i], 1.0 if on == 2 else .65, at, dur, ch)
            if KIND[t] == "glit" and not fired and s.P[6]["rand"] > 0 and random.random() < s.P[6]["rand"] * .2:
                s.fire(t, 0, 0, 1.0, at, dur, ch)
        s.tick += 1
        s.next_tick += dur

    def take(s, t, end):
        q = s.q[t]
        if not q:
            return []
        now = [e for e in q if e[0] < end]
        if not now:
            return []
        s.q[t] = [e for e in q if e[0] >= end]
        now.sort(key=lambda e: e[0])
        return [(max(0, e[0] - s.pos), e[1]) for e in now]

    # ---------- эффекты
    def pain(s, t, x, amt):
        st = s.pst[t]
        n = len(x)
        if st["fn"] < 0 or random.random() < .015 + amt * .2:
            st["fn"] = random.randrange(8)
            st["a"] = random.randint(1, 7)
            st["b"] = random.randint(1, 5)
            st["c"] = random.randint(3, 251) | 1
        q = ((np.clip(x, -1, 1) * .5 + .5) * 255.0).astype(np.int32)
        tt = st["t"] + A32i[:n]
        st["t"] = (st["t"] + n) & 0xFFFFFF
        a, b, c, f = st["a"], st["b"], st["c"], st["fn"]
        if f == 0:
            y = q ^ (q >> a)
        elif f == 1:
            y = q * c
        elif f == 2:
            y = q & (tt >> a)
        elif f == 3:
            y = q ^ ((tt * b) >> a)
        elif f == 4:
            y = q + (q << b)
        elif f == 5:
            y = q | (tt >> a)
        elif f == 6:
            y = (q ^ c) + (q >> a)
        else:
            y = (q * q) >> a
        y = y & 255
        fl = np.random.random(n) < amt * .04
        if fl.any():
            y = y ^ (fl.astype(np.int32) * (1 << random.randrange(8)))
        z = y.astype(F32) * F32(1 / 127.5) - 1
        z = z * np.minimum(F32(1), np.abs(x) * F32(3))
        return x * F32(1 - amt) + z * F32(amt)

    def insert(s, t, x):
        f = s.fx[t]
        n = len(x)
        if f["pain"] > .01:
            x = s.pain(t, x, f["pain"])
        k = 2 ** int(round(f["rate"] * 5))
        if k > 1:
            x = np.repeat(x[::k], k)[:n]
        if f["bits"] < .99:
            lv = 2 ** (int(3 + f["bits"] * 13) - 1)
            x = np.round(x * lv) / lv
        if f["drive"] > .01:
            x = np.tanh(x * F32(1 + f["drive"] * 8))
        return x

    # ---------- рендер
    def render(s, n):
        t0 = time.perf_counter()
        end = s.pos + n
        M = s.M
        while s.aud:
            t, ln, nv = s.aud.pop(0)
            bpm = 70 + M["tempo"] * 230
            s.fire(t, ln, nv, 1.0, s.pos, SR * 60 / bpm / 4, 0.0)
        if s.playing:
            while s.next_tick < end:
                s.do_tick()
        dL = np.zeros(n, F32)
        dR = np.zeros(n, F32)
        gL = np.zeros(n, F32)
        gR = np.zeros(n, F32)
        eb = np.zeros(n, F32)
        rb = np.zeros(n, F32)
        for t in range(6):
            evs = s.take(t, end)
            if t < 4:
                x = s.voices[t].render(n, evs)
            elif t == 4:
                x = s.drumt.render(n, evs)
            else:
                x = s.samp.render(n, evs)
            if x is None or s.mute[t]:
                continue
            x = s.insert(t, x)
            f = s.fx[t]
            th = f["pan"] * math.pi / 2
            vol = f["vol"] * 1.4142
            gl = f["gl"]
            cl, cr = math.cos(th) * vol, math.sin(th) * vol
            dL += x * F32(cl * (1 - gl))
            dR += x * F32(cr * (1 - gl))
            if gl > .01:
                gL += x * F32(cl * gl)
                gR += x * F32(cr * gl)
            if f["echo"] > .01:
                eb += x * F32(f["vol"] * f["echo"])
            if f["rev"] > .01:
                rb += x * F32(f["vol"] * f["rev"])
        gout = s.glit.process(np.stack((gL, gR)), s.take(6, end), n)
        bpm = 70 + M["tempo"] * 230
        d = max(BLK + 8, int(SR * 60 / bpm * ECHO_DIV[min(5, int(M["etime"] * 5.99))]))
        eL, eR = s.echo.process(eb, min(d, DLN - 1), M["efb"])
        rL, rR = s.rev.process(rb, M["rsize"], M["rfb"])
        L = dL + gout[0] + eL + rL
        R = dR + gout[1] + eR + rR
        mid = (L + R) * F32(.5)
        sd = (L - R) * F32(.5 * M["width"] * 2)
        drv = F32(1 + M["drive"] * 5)
        L = np.tanh((mid + sd) * drv) * F32(M["vol"] * .9)
        R = np.tanh((mid - sd) * drv) * F32(M["vol"] * .9)
        idx = (s.rw + A32i[:n]) % len(s.ring)
        s.ring[idx] = (L + R) * F32(.5)
        s.rw = (s.rw + n) % len(s.ring)
        s.pos = end
        out = np.empty((n, 2), "<i2")
        out[:, 0] = np.clip(L, -1, 1) * 32767
        out[:, 1] = np.clip(R, -1, 1) * 32767
        dt = time.perf_counter() - t0
        ld = dt / (n / SR)
        s.load = s.load * .9 + ld * .1
        if s.load > .85:
            s._slow += 1
            s._fast = 0
            if s._slow > 6 and s.maxosc > 3:
                s.maxosc -= 1
                s._slow = 0
        elif s.load < .5:
            s._fast += 1
            s._slow = 0
            if s._fast > 300 and s.maxosc < 16:
                s.maxosc += 1
                s._fast = 0
        return out.tobytes()

    def resample(s, sec=4.0):
        n = int(sec * SR)
        idx = (s.rw - n + np.arange(n)) % len(s.ring)
        return s.ring[idx].copy()

    # ---------- сохранение
    def dump(s):
        return dict(v=1, M=s.M, fx=s.fx, sq=s.sq, P=s.P, D=s.D, pat=s.pat, cp=s.cp,
                    tonic=s.tonic, scale=s.scale, mute=s.mute, chain=s.chain)

    def load_dump(s, d):
        def upd(dst, src):
            if isinstance(dst, dict) and isinstance(src, dict):
                for k in dst:
                    if k in src and isinstance(src[k], (int, float)):
                        dst[k] = src[k]
        upd(s.M, d.get("M"))
        for t in range(NT):
            upd(s.fx[t], d.get("fx", [{}] * NT)[t])
            upd(s.sq[t], d.get("sq", [{}] * NT)[t])
            if s.P[t] is not None and d.get("P") and d["P"][t]:
                upd(s.P[t], d["P"][t])
        for i in range(6):
            upd(s.D[i], d.get("D", [{}] * 6)[i])
        pat = d.get("pat")
        if pat and len(pat) == NPAT:
            for p in range(NPAT):
                for t in range(NT):
                    for ln in range(LANES[t]):
                        g, n = pat[p][t][ln]
                        if len(g) == NSTEP and len(n) == NSTEP:
                            s.pat[p][t][ln] = [list(map(int, g)), list(map(int, n))]
        s.cp = int(d.get("cp", 0)) % NPAT
        s.tonic = int(d.get("tonic", s.tonic)) % 12
        s.scale = int(d.get("scale", s.scale)) % len(SCALES)
        s.mute = list(d.get("mute", s.mute))[:NT]
        s.chain = int(d.get("chain", 0))
        s.dirty = True
