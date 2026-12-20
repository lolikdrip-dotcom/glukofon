"""ГЛЮКОФОН v0.3 — лёгкий эмулятор трёх железяк.
FM (Model Cycles spirit) + Sampler (Volca Sample 2 spirit) + SuperSaw.
Только numpy. Потокобезопасный, быстрый IIR-фильтр для armeabi-v7a,
кроссфейды, просадка питания, самовозбуждение, эффекты на удары.
"""
import math
import random
import threading
import time

import numpy as np

SR = 22050
BLK = 512
NSTEP = 16
NPAT = 8
F32 = np.float32
TAU = 2 * math.pi

TRACKS = ["FM1", "FM2", "FM3", "FM4", "SAMP", "SAW"]
KIND = ["fm", "fm", "fm", "fm", "samp", "saw"]
NT = 6

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

SCALES = [
    ("ХРОМАТ", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    ("МАЖОР", [0, 2, 4, 5, 7, 9, 11]),
    ("МИНОР", [0, 2, 3, 5, 7, 8, 10]),
    ("ДОРИЙ", [0, 2, 3, 5, 7, 9, 10]),
    ("ПЕНТ-МИН", [0, 3, 5, 7, 10]),
    ("БЛЮЗ", [0, 3, 5, 6, 7, 10]),
    ("ХИРАДЗЁШИ", [0, 2, 3, 7, 8]),
]

def pct(v):
    return f"{int(v * 100)}"

def _ms(v):
    return f"{int((.01 + v * v * 1.4) * 1000)}мс"

def _hz(v):
    return f"{int(60 * 2 ** (v * 7))}"

def scale_semi(d, sc):
    o, i = divmod(int(d), len(sc))
    return o * 12 + sc[i % len(sc)]

def euclid(k, n, rot=0):
    if k <= 0:
        return [0] * n
    return [1 if ((i + rot) * k) % n < k else 0 for i in range(n)]

def midi_name(m):
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


class FastFilter:
    __slots__ = ("lp", "bp", "q", "fc", "selfosc")

    def __init__(self):
        self.lp = 0.0
        self.bp = 0.0
        self.q = 0.5
        self.fc = 800.0
        self.selfosc = 0.0

    def set(self, fc, res, selfosc=0.0):
        self.fc = max(30.0, min(fc, SR * 0.45))
        self.q = 0.4 + res * res * 12.0
        self.selfosc = selfosc

    def process_block(self, buf):
        out = np.empty_like(buf)
        f = 2.0 * math.sin(math.pi * min(self.fc / SR, 0.49))
        q = max(0.05, 1.0 / self.q)
        lp, bp = self.lp, self.bp
        so = self.selfosc * 0.35
        for i in range(len(buf)):
            x = float(buf[i])
            if so > 0.01:
                x += bp * so
            lp += f * bp
            bp += f * (x - lp - bp * q)
            if abs(lp) > 4.0:
                lp = math.tanh(lp)
            if abs(bp) > 4.0:
                bp = math.tanh(bp)
            out[i] = lp
        self.lp, self.bp = lp, bp
        return out.astype(F32)


class FMVoice:
    __slots__ = ("age", "f0", "vel", "ratios", "algo", "P", "ph", "env", "filt")

    def __init__(self, P):
        self.P = P
        self.age = 1e9
        self.f0 = 110.0
        self.vel = 1.0
        self.ratios = np.ones(4, F32)
        self.algo = 0
        self.ph = np.zeros(4, np.float64)
        self.env = 0.0
        self.filt = FastFilter()

    def trigger(self, f0, ratios, vel, algo=0):
        self.f0 = max(20.0, f0)
        self.ratios = np.asarray(ratios, F32)[:4]
        if len(self.ratios) < 4:
            self.ratios = np.pad(self.ratios, (0, 4 - len(self.ratios)), constant_values=1.0)
        self.vel = vel
        self.algo = algo % 8
        self.age = 0
        self.ph[:] = np.random.rand(4) * 0.01
        self.env = 0.0
        self.filt.lp = self.filt.bp = 0.0

    def render(self, n, events):
        P = self.P
        if not events and self.age > (0.02 + P.get("decay", 0.4) ** 2 * 1.5) * SR * 5:
            self.age += n
            return None
        out = np.zeros(n, F32)
        pos = 0
        for off, ev in events:
            if off > pos:
                y = self._seg(off - pos)
                if y is not None:
                    out[pos:off] = y
                pos = off
            self.trigger(ev[1], ev[2], ev[3], ev[4] if len(ev) > 4 else 0)
        if pos < n:
            y = self._seg(n - pos)
            if y is not None:
                out[pos:] = y
        return out

    def _seg(self, m):
        P = self.P
        dec = 0.02 + P.get("decay", 0.4) ** 2 * 1.4
        if self.age > dec * SR * 6:
            self.age += m
            return None
        t = (self.age + np.arange(m, dtype=np.float64)) / SR
        atk = 0.0006 + P.get("atk", 0.0) ** 2 * 0.2
        env = np.exp(-t / dec) * (1.0 - np.exp(-t / atk)) * self.vel
        drop = P.get("drop", 0.2)
        f = self.f0 * (1.0 + drop * 5.0 * np.exp(-t * 28))
        self.age += m

        r = self.ratios
        fb = P.get("fb", 0.15)
        mod_idx = P.get("mod", 0.45) * 4.0
        ph = self.ph.copy()
        y = np.zeros(m, F32)

        for i in range(m):
            m3 = math.sin(TAU * ph[3]) * mod_idx * (0.6 + env[i] * 0.4)
            m2 = math.sin(TAU * (ph[2] + m3 * 0.3)) * mod_idx * 0.7
            if self.algo >= 4:
                m1 = math.sin(TAU * (ph[1] + m2 + self.env * fb * 2.0)) * mod_idx
            else:
                m1 = math.sin(TAU * (ph[1] + m2)) * mod_idx * 0.8
            car = math.sin(TAU * (ph[0] + m1))
            y[i] = car * env[i]
            ph[0] += f[i] * r[0] / SR
            ph[1] += f[i] * r[1] / SR
            ph[2] += f[i] * r[2] / SR
            ph[3] += f[i] * r[3] / SR
            self.env = env[i]

        self.ph = ph % 1.0

        cut = 70 * 2 ** (P.get("cut", 0.55) * 6.5)
        res = P.get("res", 0.25)
        so = P.get("selfosc", 0.0)
        env_amt = P.get("env", 0.35)
        self.filt.set(cut * (1 + env_amt * 6 * math.exp(-t[0] / dec * 1.4)), res, so)
        y = self.filt.process_block(y)
        return (y * 0.45).astype(F32)


class SuperSawVoice:
    __slots__ = ("age", "f0", "vel", "P", "ph", "filt")

    def __init__(self, P):
        self.P = P
        self.age = 1e9
        self.f0 = 110.0
        self.vel = 1.0
        self.ph = np.zeros(7, np.float64)
        self.filt = FastFilter()

    def trigger(self, f0, vel):
        self.f0 = max(25.0, f0)
        self.vel = vel
        self.age = 0
        self.ph = np.random.rand(7)
        self.filt.lp = self.filt.bp = 0.0

    def render(self, n, events):
        P = self.P
        if not events and self.age > (0.03 + P.get("decay", 0.5) ** 2 * 1.8) * SR * 4:
            self.age += n
            return None
        out = np.zeros(n, F32)
        pos = 0
        for off, ev in events:
            if off > pos:
                y = self._seg(off - pos)
                if y is not None:
                    out[pos:off] = y
                pos = off
            self.trigger(ev[1], ev[2])
        if pos < n:
            y = self._seg(n - pos)
            if y is not None:
                out[pos:] = y
        return out

    def _seg(self, m):
        P = self.P
        dec = 0.03 + P.get("decay", 0.5) ** 2 * 1.6
        if self.age > dec * SR * 5:
            self.age += m
            return None
        t = (self.age + np.arange(m, dtype=np.float64)) / SR
        atk = 0.001 + P.get("atk", 0.05) ** 2 * 0.3
        env = np.exp(-t / dec) * (1.0 - np.exp(-t / atk)) * self.vel
        det = P.get("detune", 0.35) ** 2 * 0.018
        n_voices = 3 + int(P.get("voices", 0.6) * 4.99)
        self.age += m

        y = np.zeros(m, F32)
        for v in range(n_voices):
            off = (v - (n_voices - 1) / 2) * det
            ph = self.ph[v]
            f = self.f0 * (1.0 + off)
            for i in range(m):
                ph += f / SR
                if ph >= 1.0:
                    ph -= 1.0
                s = 2.0 * ph - 1.0
                if ph < 0.01:
                    s -= ph / 0.01
                y[i] += s
            self.ph[v] = ph
        y /= math.sqrt(n_voices)
        y *= env

        cut = 80 * 2 ** (P.get("cut", 0.6) * 6)
        res = P.get("res", 0.2)
        so = P.get("selfosc", 0.0)
        self.filt.set(cut, res, so)
        y = self.filt.process_block(y.astype(F32))
        return (y * 0.4).astype(F32)


def default_sample():
    n = int(SR * 1.2)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for f in (98.0, 130.8, 164.8, 196.0):
        y += np.sin(TAU * (f * t + 1.5 * np.sin(TAU * f * 0.4 * t) * np.exp(-t * 4))) * np.exp(-t * 2.5)
    rng = np.random.RandomState(5)
    for st in (0.0, 0.35, 0.7):
        i = int(st * SR)
        ln = int(0.07 * SR)
        y[i:i + ln] += np.diff(rng.uniform(-1, 1, ln + 1)) * np.exp(-np.arange(ln) / SR / 0.02) * 1.3
    y = y / max(1e-6, np.max(np.abs(y))) * 0.85
    return y.astype(F32)


class Sampler:
    __slots__ = ("P", "slots", "folder", "vs", "xfade", "lock")

    def __init__(self, P):
        self.P = P
        self.slots = [default_sample() for _ in range(8)]
        self.folder = 0
        self.vs = []
        self.xfade = 64
        self.lock = threading.Lock()

    def set_slot(self, idx, data):
        a = np.asarray(data, F32)
        if len(a) < 128:
            return
        pk = float(np.max(np.abs(a)))
        with self.lock:
            self.slots[idx % 8] = (a / max(pk, 1e-4) * 0.9).astype(F32)

    def current(self):
        return self.slots[self.folder % 8]

    def render(self, n, events):
        P = self.P
        with self.lock:
            for off, ev in events:
                slot = ev[3] if len(ev) > 3 else self.folder
                buf = self.slots[slot % 8]
                rate = float(ev[1])
                vel = float(ev[2])
                if P.get("rev", 0) > 0.5:
                    buf = buf[::-1].copy()
                start = int(P.get("start", 0.0) * (len(buf) - 1))
                length = max(64, int(P.get("len", 0.7) * len(buf)))
                self.vs.append([buf, float(start), rate, vel, 0, length])
            if not self.vs:
                return None
            out = np.zeros(n, F32)
            alive = []
            for v in self.vs:
                buf, pos, rate, vel, age, length = v
                for i in range(n):
                    if age >= length:
                        break
                    ip = int(pos)
                    if 0 <= ip < len(buf) - 1:
                        frac = pos - ip
                        s = buf[ip] * (1 - frac) + buf[ip + 1] * frac
                        fade = 1.0
                        if age > length - self.xfade:
                            fade = max(0.0, (length - age) / self.xfade)
                        out[i] += s * vel * fade
                    pos += rate
                    age += 1
                if age < length and 0 <= pos < len(buf):
                    alive.append([buf, pos, rate, vel, age, length])
            self.vs = alive
            return out


class Echo:
    def __init__(self, max_len=SR * 2):
        self.buf = np.zeros(max_len, F32)
        self.pos = 0
        self.max_len = max_len

    def process(self, x, delay, fb):
        n = len(x)
        out = np.empty(n, F32)
        d = max(1, min(int(delay), self.max_len - 1))
        for i in range(n):
            rpos = (self.pos - d) % self.max_len
            y = self.buf[rpos]
            self.buf[self.pos] = x[i] + y * fb
            out[i] = y
            self.pos = (self.pos + 1) % self.max_len
        return out


class Reverb:
    def __init__(self):
        self.taps = [int(SR * x) for x in (0.029, 0.037, 0.053, 0.067, 0.079, 0.097)]
        self.bufs = [np.zeros(t + 8, F32) for t in self.taps]
        self.pos = [0] * len(self.taps)

    def process(self, x, size, fb):
        n = len(x)
        out = np.zeros(n, F32)
        for ti, (tap, buf) in enumerate(zip(self.taps, self.bufs)):
            d = max(1, int(tap * (0.4 + size * 1.2)))
            p = self.pos[ti]
            for i in range(n):
                r = (p - d) % len(buf)
                y = buf[r]
                buf[p] = x[i] * 0.3 + y * fb * 0.7
                out[i] += y
                p = (p + 1) % len(buf)
            self.pos[ti] = p
        return (out * 0.25).astype(F32)


class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.M = {
            "tempo": 0.45, "swing": 0.0, "chaos": 0.1, "vol": 0.8,
            "drive": 0.15, "width": 0.55, "etime": 0.5, "efb": 0.4,
            "rsize": 0.45, "rfb": 0.5, "sag": 0.25,
        }
        self.fx = []
        for _ in range(NT):
            self.fx.append({
                "vol": 0.75, "pan": 0.5, "drive": 0.0, "echo": 0.1,
                "rev": 0.1, "hit_fx": 0.0,
            })
        self.sq = []
        for t in range(NT):
            self.sq.append({"len": 1.0, "prob": 1.0, "oct": 0.5, "mut": 0.0})
        self.P = []
        for i in range(4):
            self.P.append({
                "mod": 0.4, "fb": 0.15, "ratio": 0.35, "atk": 0.05,
                "decay": 0.35, "drop": 0.25, "cut": 0.55, "res": 0.3,
                "env": 0.4, "selfosc": 0.0, "algo": 0.2,
            })
        self.P.append({
            "start": 0.0, "len": 0.7, "tune": 0.5, "decay": 0.8,
            "rev": 0.0, "slot": 0.0,
        })
        self.P.append({
            "detune": 0.35, "voices": 0.6, "atk": 0.08, "decay": 0.5,
            "cut": 0.6, "res": 0.2, "selfosc": 0.0,
        })

        self.pat = [[[[0] * NSTEP, [0] * NSTEP] for _ in range(NT)] for _ in range(NPAT)]
        self.cp = 0
        self.pending = None
        self.chain = 0
        self.tonic = 9
        self.scale = 2
        self.mute = [False] * NT
        self.playing = False
        self.alive = True
        self.pos = 0
        self.tick = 0
        self.next_tick = 0.0
        self.q = [[] for _ in range(NT)]
        self.aud = []
        self.cur = [-1] * NT
        self.dirty = False
        self.load = 0.0
        self.power = 1.0

        self.voices = [FMVoice(self.P[t]) for t in range(4)]
        self.samp = Sampler(self.P[4])
        self.saw = SuperSawVoice(self.P[5])
        self.echo = Echo()
        self.rev = Reverb()
        self.ring = np.zeros(SR * 6, F32)
        self.rw = 0
        self._demo()

    def _demo(self):
        p = self.pat[0]
        for i in range(0, NSTEP, 4):
            p[0][0][i] = 1
            p[0][1][i] = -5
        for i in range(4, NSTEP, 8):
            p[1][0][i] = 1
            p[1][1][i] = 0
        for i in range(0, NSTEP, 2):
            p[2][0][i] = 1 if i % 4 else 2
            p[2][1][i] = 7
        for i in (0, 6, 10, 14):
            p[4][0][i] = 1
            p[4][1][i] = 0
        for i in (0, 8):
            p[5][0][i] = 1
            p[5][1][i] = 0

    def nonempty(self, pi):
        return any(any(g) for g, _ in self.pat[pi])

    def lane_data(self, t):
        return self.pat[self.cp][t]

    def set_pattern(self, pi):
        with self.lock:
            if self.playing:
                self.pending = pi if pi != self.cp else None
            else:
                self.cp = pi
                self.pending = None
                self.dirty = True

    def clear_lane(self, t):
        g, n = self.pat[self.cp][t]
        for i in range(NSTEP):
            g[i] = 0

    def shift_lane(self, t, d):
        g, n = self.pat[self.cp][t]
        d %= NSTEP
        g[:], n[:] = g[-d:] + g[:-d], n[-d:] + n[:-d]

    def randomize(self, t):
        g, n = self.pat[self.cp][t]
        k = KIND[t]
        if k == "fm":
            dens = random.randint(3, 9)
            bar = euclid(dens, 16, random.randrange(8))
            motif = [random.choice([-7, -5, -3, 0, 2, 4, 5, 7]) for _ in range(random.randint(3, 6))]
        elif k == "samp":
            bar = euclid(random.randint(2, 6), 16, random.randrange(4))
            motif = [0] * 8
        else:
            bar = euclid(random.randint(2, 5), 16, 0)
            motif = [random.choice([-5, 0, 3, 7]) for _ in range(4)]
        for i in range(NSTEP):
            v = bar[i % 16]
            if random.random() < 0.05:
                v ^= 1
            g[i] = (2 if random.random() < 0.12 else 1) if v else 0
            n[i] = motif[i % len(motif)]
        self.dirty = True

    def start(self):
        with self.lock:
            self.tick = 0
            self.next_tick = float(self.pos)
            self.q = [[] for _ in range(NT)]
            self.pending = None
            self.playing = True

    def stop(self):
        with self.lock:
            self.playing = False
            self.q = [[] for _ in range(NT)]
            self.cur = [-1] * NT

    def audition(self, t, nv=0):
        with self.lock:
            self.aud.append((t, nv))

    def base_midi(self, t):
        return 36 + self.tonic + 12 * (int(round(self.sq[t]["oct"] * 6)) - 3)

    def note_midi_name(self, t, deg):
        return midi_name(self.base_midi(t) + scale_semi(deg, SCALES[self.scale][1]))

    def sched(self, t, at, ev):
        self.q[t].append((at, ev))

    def fire(self, t, nv, vel, at, dur):
        k = KIND[t]
        sc = SCALES[self.scale][1]
        if k == "fm":
            deg = nv
            sem0 = scale_semi(deg, sc)
            froot = 440.0 * 2 ** ((self.base_midi(t) - 69) / 12.0)
            f0 = max(20.0, min(froot * 2 ** (sem0 / 12.0), 2800.0))
            rbase = 0.5 + self.P[t].get("ratio", 0.35) * 3.5
            ratios = [1.0, rbase, rbase * 1.5, rbase * 2.0]
            algo = int(self.P[t].get("algo", 0.2) * 7.99)
            ev = ("note", f0, ratios, vel, algo)
            if self.fx[t].get("hit_fx", 0) > 0.1 and random.random() < self.fx[t]["hit_fx"]:
                self.P[t]["drop"] = min(1.0, self.P[t].get("drop", 0.2) + 0.25)
        elif k == "samp":
            semi = scale_semi(nv, sc) + (self.P[4].get("tune", 0.5) - 0.5) * 24
            rate = 2 ** (semi / 12.0)
            slot = int(self.P[4].get("slot", 0) * 7.99)
            ev = ("play", rate, vel, slot)
        else:
            deg = nv
            sem0 = scale_semi(deg, sc)
            froot = 440.0 * 2 ** ((self.base_midi(t) - 69) / 12.0)
            f0 = max(25.0, min(froot * 2 ** (sem0 / 12.0), 2500.0))
            ev = ("note", f0, vel)
        self.sched(t, at, ev)

    def do_tick(self):
        tk = self.tick
        if tk > 0 and tk % NSTEP == 0:
            if self.pending is not None:
                self.cp = self.pending
                self.pending = None
            elif self.chain == 1:
                for k in range(1, NPAT + 1):
                    p = (self.cp + k) % NPAT
                    if self.nonempty(p):
                        self.cp = p
                        break
            elif self.chain == 2:
                ch = [p for p in range(NPAT) if self.nonempty(p)]
                if ch:
                    self.cp = random.choice(ch)
            self.dirty = True

        M = self.M
        ch = M["chaos"]
        bpm = 70 + M["tempo"] * 230
        base = SR * 60 / bpm / 4
        sw = M["swing"] * 0.45
        dur = base * (1 + (sw if tk % 2 == 0 else -sw))
        at = int(self.next_tick)

        for t in range(NT):
            sq = self.sq[t]
            L = max(1, int(round(sq["len"] * (NSTEP - 1))) + 1)
            i = tk % L
            self.cur[t] = i
            g, n = self.pat[self.cp][t]
            on = g[i]
            if not on and ch and random.random() < ch * 0.07:
                on = 1
            elif on and ch and random.random() < ch * 0.04:
                on = 0
            if on and random.random() > sq["prob"]:
                on = 0
            if on:
                self.fire(t, n[i], 1.0 if on == 2 else 0.7, at, dur)

        self.tick += 1
        self.next_tick += dur

    def take(self, t, end):
        q = self.q[t]
        if not q:
            return []
        now = [e for e in q if e[0] < end]
        if not now:
            return []
        self.q[t] = [e for e in q if e[0] >= end]
        now.sort(key=lambda e: e[0])
        return [(max(0, e[0] - self.pos), e[1]) for e in now]

    def render(self, n):
        t0 = time.perf_counter()
        with self.lock:
            end = self.pos + n
            M = self.M
            while self.aud:
                t, nv = self.aud.pop(0)
                bpm = 70 + M["tempo"] * 230
                self.fire(t, nv, 1.0, self.pos, SR * 60 / bpm / 4)
            if self.playing:
                while self.next_tick < end:
                    self.do_tick()

            dL = np.zeros(n, F32)
            dR = np.zeros(n, F32)
            eb = np.zeros(n, F32)
            rb = np.zeros(n, F32)

            sag = 1.0 - (1.0 - self.power) * M.get("sag", 0.2) * 0.6

            for t in range(NT):
                if self.mute[t]:
                    continue
                evs = self.take(t, end)
                if t < 4:
                    x = self.voices[t].render(n, evs)
                elif t == 4:
                    x = self.samp.render(n, evs)
                else:
                    x = self.saw.render(n, evs)
                if x is None:
                    continue
                f = self.fx[t]
                if f["drive"] > 0.01:
                    x = np.tanh(x * (1 + f["drive"] * 6)).astype(F32)
                th = f["pan"] * math.pi / 2
                vol = f["vol"] * 1.25 * sag
                cl, cr = math.cos(th) * vol, math.sin(th) * vol
                dL += x * F32(cl)
                dR += x * F32(cr)
                if f["echo"] > 0.01:
                    eb += x * F32(f["vol"] * f["echo"])
                if f["rev"] > 0.01:
                    rb += x * F32(f["vol"] * f["rev"])

            bpm = 70 + M["tempo"] * 230
            dly = max(BLK + 4, int(SR * 60 / bpm * [0.25, 0.5, 0.75, 1.0, 1.5, 2.0][min(5, int(M["etime"] * 5.99))]))
            eL = self.echo.process(eb, dly, M["efb"])
            eR = self.echo.process(eb * 0.9, int(dly * 1.03), M["efb"] * 0.95)
            rL = self.rev.process(rb, M["rsize"], M["rfb"])
            rR = self.rev.process(rb * 0.85, M["rsize"] * 1.05, M["rfb"])

            L = dL + eL + rL
            R = dR + eR + rR
            mid = (L + R) * 0.5
            sd = (L - R) * 0.5 * M["width"] * 2
            drv = 1.0 + M["drive"] * 4.5
            L = np.tanh((mid + sd) * drv) * M["vol"] * 0.88
            R = np.tanh((mid - sd) * drv) * M["vol"] * 0.88

            idx = (self.rw + np.arange(n)) % len(self.ring)
            self.ring[idx] = ((L + R) * 0.5).astype(F32)
            self.rw = (self.rw + n) % len(self.ring)
            self.pos = end

            out = np.empty((n, 2), "<i2")
            out[:, 0] = np.clip(L, -1, 1) * 32767
            out[:, 1] = np.clip(R, -1, 1) * 32767

        dt = time.perf_counter() - t0
        ld = dt / (n / SR)
        self.load = self.load * 0.88 + ld * 0.12
        if self.load > 0.7:
            self.power = max(0.55, self.power - 0.012)
        else:
            self.power = min(1.0, self.power + 0.004)
        return out.tobytes()

    def resample(self, sec=3.0):
        n = int(sec * SR)
        with self.lock:
            idx = (self.rw - n + np.arange(n)) % len(self.ring)
            return self.ring[idx].copy()

    def dump(self):
        with self.lock:
            return dict(
                v=2, M=self.M, fx=self.fx, sq=self.sq, P=self.P,
                pat=self.pat, cp=self.cp, tonic=self.tonic, scale=self.scale,
                mute=self.mute, chain=self.chain, folder=self.samp.folder,
            )

    def load_dump(self, d):
        with self.lock:
            def upd(dst, src):
                if isinstance(dst, dict) and isinstance(src, dict):
                    for k in dst:
                        if k in src and isinstance(src[k], (int, float)):
                            dst[k] = float(src[k])
            upd(self.M, d.get("M", {}))
            for t in range(NT):
                if t < len(d.get("fx", [])):
                    upd(self.fx[t], d["fx"][t])
                if t < len(d.get("sq", [])):
                    upd(self.sq[t], d["sq"][t])
                if t < len(d.get("P", [])) and d["P"][t]:
                    upd(self.P[t], d["P"][t])
            pat = d.get("pat")
            if pat and len(pat) == NPAT:
                for p in range(NPAT):
                    for t in range(NT):
                        g, n = pat[p][t]
                        if len(g) == NSTEP and len(n) == NSTEP:
                            self.pat[p][t] = [list(map(int, g)), list(map(int, n))]
            self.cp = int(d.get("cp", 0)) % NPAT
            self.tonic = int(d.get("tonic", self.tonic)) % 12
            self.scale = int(d.get("scale", self.scale)) % len(SCALES)
            self.mute = list(d.get("mute", self.mute))[:NT]
            self.chain = int(d.get("chain", 0))
            self.samp.folder = int(d.get("folder", 0)) % 8
            self.dirty = True
