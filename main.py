import math
import random
import threading

import numpy as np
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import Color, Line, Rectangle
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.gridlayout import GridLayout
from kivy.uix.label import Label
from kivy.uix.widget import Widget

SR = 22050
BLK = 256
DL = SR * 2


def pct(v):
    return f"{int(v * 100)}"


# key, label, default, formatter
KNOBS = [
    ("tempo", "ТЕМП", .45, lambda v: f"{int(70 + v * 230)}"),
    ("wave", "ВОЛНА", .30, lambda v: f"{v * 3:.1f}"),
    ("fm", "ЧМ", .40, pct),
    ("ratio", "ЧМ-ВЕС", .35, lambda v: f"{.5 + v * 7:.2f}"),
    ("fold", "ФОЛД", .30, pct),
    ("cut", "СРЕЗ", .40, lambda v: f"{int(80 * 2 ** (v * 6))}"),
    ("res", "РЕЗ", .50, pct),
    ("env", "ЭНВ>СРЕЗ", .50, pct),
    ("decay", "ДЕКЕЙ", .35, lambda v: f"{int((.02 + v * v * .9) * 1000)}мс"),
    ("drop", "ПАДЕНИЕ", .30, pct),
    ("bits", "БИТЫ", .80, lambda v: str(int(3 + v * 13))),
    ("rate", "ДЕЦИМ", .10, lambda v: str(2 ** int(round(v * 5)))),
    ("drive", "ДРАЙВ", .30, pct),
    ("delay", "ЭХО", .35, pct),
    ("fb", "ОБРАТКА", .50, pct),
    ("edo", "СТРОЙ", .45, lambda v: f"{int(5 + v * 19)}-эдо"),
    ("chaos", "ХАОС", .25, pct),
    ("len", "ДЛИНА", .90, lambda v: str(int(3 + v * 13))),
    ("glitch", "ГЛИТЧ", .20, pct),
    ("drift", "ДРЕЙФ", .20, pct),
]


class Synth:
    def __init__(s):
        s.P = {k: d for k, _, d, _ in KNOBS}
        s.on = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0]
        s.deg = [0, 0, 7, 3, 0, -5, 0, 12, 2, 0, 0, 9, 0, -2, 5, 0]
        s.playing = False
        s.alive = True
        s.cur = -1
        s.pos = 0
        s.step_i = 0
        s.next_step = 0.0
        s.queue = []
        s.ph1 = 0.0
        s.ph2 = 0.0
        s.age = 10 ** 9
        s.freq = 55.0
        s.lo = 0.0
        s.ba = 0.0
        s.dl = np.zeros(DL, dtype=np.float32)
        s.w = 0
        s.last = np.zeros(BLK)

    # ---------- transport ----------
    def start(s):
        s.next_step = float(s.pos)
        s.step_i = 0
        s.queue = []
        s.playing = True

    def stop(s):
        s.playing = False
        s.queue = []
        s.cur = -1

    # ---------- sequencer ----------
    def do_step(s):
        P = s.P
        L = int(3 + P["len"] * 13)
        i = s.step_i % L
        s.cur = i
        s.step_i += 1
        ch = P["chaos"]
        if random.random() < ch * .25:
            s.step_i += random.choice([1, 2, -1])
        bpm = 70 + P["tempo"] * 230
        base = SR * 60 / bpm / 4
        dur = base * (1 + (random.random() - .5) * P["drift"] * 1.2)
        on = s.on[i]
        if not on and random.random() < ch * .2:
            on = 1
        elif on and random.random() < ch * .1:
            on = 0
        if on:
            d = s.deg[i]
            if random.random() < ch * .4:
                d += random.choice([-12, -7, 5, 7, 12, random.randint(-9, 9)])
            edo = int(5 + P["edo"] * 19)
            f = 55.0 * 2 ** (d / edo)
            n = 1
            if random.random() < ch * .5:
                n = random.choice([2, 3, 4, 5, 7])
            t0 = int(s.next_step)
            for k in range(n):
                ff = f
                if random.random() < ch * .2:
                    ff *= 2 ** random.choice([-1, 1])
                s.queue.append((t0 + int(dur * k / n), min(ff, 3000.0)))
            s.queue.sort()
        s.next_step += dur

    # ---------- voice ----------
    def voice(s, m):
        P = s.P
        dec = .02 + P["decay"] ** 2 * .9
        if s.age > dec * SR * 9:
            s.age += m
            s.lo = s.ba = 0.0
            return np.zeros(m)
        t = (s.age + np.arange(m)) / SR
        env = np.exp(-t / dec) * (1 - np.exp(-t * 1500))
        f = s.freq * (1 + P["drop"] * 6 * np.exp(-t * 35))
        s.age += m
        p1 = s.ph1 + np.cumsum(f) / SR
        s.ph1 = p1[-1] % 1.0
        r = .5 + P["ratio"] * 7
        p2 = s.ph2 + np.cumsum(f * r) / SR
        s.ph2 = p2[-1] % 1.0
        mod = np.sin(2 * np.pi * p2)
        x = (p1 + P["fm"] * 1.5 * (.3 + env) * mod) % 1.0
        fns = [
            lambda x: np.sin(2 * np.pi * x),
            lambda x: 4 * np.abs(x - .5) - 1,
            lambda x: 2 * x - 1,
            lambda x: np.where(x < .5, 1.0, -1.0),
        ]
        w = P["wave"] * 3
        i = min(int(w), 2)
        fr = w - i
        y = fns[i](x) * (1 - fr) + fns[i + 1](x) * fr
        y = np.sin(y * (1 + P["fold"] * 7)) * env
        fc = 80 * 2 ** (P["cut"] * 6) * (1 + P["env"] * 8 * np.exp(-t / dec * 1.5))
        fc = np.minimum(fc, SR / 6)
        ff = (2 * np.sin(np.pi * fc / SR)).tolist()
        q = 1.9 - P["res"] * 1.8
        lo, ba = s.lo, s.ba
        yl = y.tolist()
        o = [0.0] * m
        for k in range(m):
            f_ = ff[k]
            lo += f_ * ba
            hi = yl[k] - lo - q * ba
            ba += f_ * hi
            o[k] = lo
        if not (abs(lo) < 20 and abs(ba) < 20):
            lo = ba = 0.0
        s.lo, s.ba = lo, ba
        return np.array(o)

    # ---------- block render ----------
    def render(s, n):
        out = np.zeros(n)
        filled = 0
        end = s.pos + n
        while filled < n:
            cur = s.pos + filled
            if s.playing and s.next_step <= cur:
                s.do_step()
                continue
            if s.queue and s.queue[0][0] <= cur:
                _, s.freq = s.queue.pop(0)
                s.age = 0
                continue
            nxt = end
            if s.playing:
                nxt = min(nxt, int(math.ceil(s.next_step)))
            if s.queue:
                nxt = min(nxt, s.queue[0][0])
            m = max(1, nxt - cur)
            out[filled:filled + m] = s.voice(m)
            filled += m
        s.pos = end

        P = s.P
        out = np.tanh(out * (1 + P["drive"] * 6))
        k = 2 ** int(round(P["rate"] * 5))
        if k > 1:
            out = np.repeat(out[::k], k)[:n]
        bits = int(3 + P["bits"] * 13)
        if bits < 16:
            lv = 2 ** (bits - 1)
            out = np.round(out * lv) / lv
        if P["glitch"] > 0 and random.random() < P["glitch"] * .2:
            g = random.choice([32, 64, 128])
            seg = s.last[-g:].copy()
            if random.random() < .3:
                seg = seg[::-1]
            out = np.tile(seg, n // g + 1)[:n]
        s.last = out

        bpm = 70 + P["tempo"] * 230
        d = max(BLK, min(DL - 1, int(SR * 60 / bpm * .75)))
        idx = (s.w + np.arange(n)) % DL
        rd = s.dl[(idx - d) % DL]
        s.dl[idx] = np.tanh(out + P["fb"] * .9 * rd)
        s.w = (s.w + n) % DL
        out = out + P["delay"] * rd
        out = np.clip(out * .6, -1, 1)
        return (out * 32767).astype("<i2").tobytes()


def audio_loop(synth):
    write = None
    try:
        from jnius import autoclass
        AT = autoclass("android.media.AudioTrack")
        mn = AT.getMinBufferSize(SR, 4, 2)  # mono, pcm16
        tr = AT(3, SR, 4, 2, max(mn, BLK * 2 * 6), 1)  # music, stream
        tr.play()
        write = lambda b: tr.write(b, 0, len(b))
    except Exception as e:
        print("jnius audio failed:", e)
        try:
            import sounddevice as sd
            st = sd.RawOutputStream(samplerate=SR, channels=1, dtype="int16", blocksize=BLK)
            st.start()
            write = st.write
        except Exception as e2:
            print("no audio:", e2)
            return
    while synth.alive:
        write(synth.render(BLK))


# ---------------- UI ----------------
ACID = (.55, 1, .1, 1)
PINK = (1, .1, .6, 1)
DIM = (.25, .25, .3, 1)


class Knob(Widget):
    def __init__(s, syn, key, label, fmt, **kw):
        super().__init__(**kw)
        s.syn, s.key, s.name, s.fmt = syn, key, label, fmt
        s.lab = Label(font_size="11sp", color=(.9, .9, .9, 1), halign="center", valign="bottom")
        s.add_widget(s.lab)
        s.bind(pos=s.redraw, size=s.redraw)
        s.redraw()

    def set(s, v):
        s.syn.P[s.key] = max(0.0, min(1.0, v))
        s.redraw()

    def redraw(s, *a):
        v = s.syn.P[s.key]
        cx = s.center_x
        cy = s.y + s.height * .62
        r = min(s.width * .38, s.height * .3)
        s.canvas.before.clear()
        with s.canvas.before:
            Color(*DIM)
            Line(circle=(cx, cy, r, -135, 135), width=dp(2))
            Color(*PINK)
            Line(circle=(cx, cy, r, -135, -135 + 270 * v), width=dp(2.5))
            Color(*ACID)
            a = math.radians(-135 + 270 * v)
            Line(points=[cx, cy, cx + r * math.sin(a), cy + r * math.cos(a)], width=dp(2))
        s.lab.size = (s.width, s.height * .4)
        s.lab.text_size = s.lab.size
        s.lab.pos = s.pos
        s.lab.text = f"{s.name}\n{s.fmt(v)}"

    def on_touch_down(s, touch):
        if s.collide_point(*touch.pos):
            touch.grab(s)
            return True

    def on_touch_move(s, touch):
        if touch.grab_current is s:
            s.set(s.syn.P[s.key] + touch.dy / dp(160))
            return True

    def on_touch_up(s, touch):
        if touch.grab_current is s:
            touch.ungrab(s)
            return True


class Step(Widget):
    def __init__(s, syn, i, **kw):
        super().__init__(**kw)
        s.syn, s.i = syn, i
        s.shown = None
        s.bind(pos=s.redraw, size=s.redraw)

    def redraw(s, *a):
        syn, i = s.syn, s.i
        x, y, w, h = s.x + 2, s.y + 2, s.width - 4, s.height - 4
        playing = syn.cur == i and syn.playing
        s.canvas.clear()
        with s.canvas:
            if playing:
                Color(1, 1, 1, 1)
            elif syn.on[i]:
                Color(*PINK)
            else:
                Color(.15, .15, .18, 1)
            Rectangle(pos=(x, y + h * .62), size=(w, h * .38))
            Color(*DIM)
            Line(rectangle=(x, y, w, h * .58), width=1)
            Color(*ACID)
            fill = (syn.deg[i] + 12) / 24
            Rectangle(pos=(x + 1, y + 1), size=(w - 2, max(2, (h * .58 - 2) * fill)))

    def on_touch_down(s, touch):
        if not s.collide_point(*touch.pos):
            return False
        touch.grab(s)
        if touch.y > s.y + s.height * .6:
            s.syn.on[s.i] ^= 1
            touch.ud["mode"] = "t"
        else:
            touch.ud["mode"] = "p"
            s.pitch(touch)
        s.redraw()
        return True

    def pitch(s, touch):
        v = (touch.y - s.y) / (s.height * .58)
        v = max(0.0, min(1.0, v))
        s.syn.deg[s.i] = int(round(v * 24 - 12))
        s.redraw()

    def on_touch_move(s, touch):
        if touch.grab_current is s and touch.ud.get("mode") == "p":
            s.pitch(touch)
            return True

    def on_touch_up(s, touch):
        if touch.grab_current is s:
            touch.ungrab(s)
            return True


class GlukofonApp(App):
    def build(s):
        Window.clearcolor = (.04, .04, .05, 1)
        s.syn = Synth()
        root = BoxLayout(orientation="vertical", padding=dp(4), spacing=dp(4))
        root.add_widget(Label(text="ГЛЮКОФОН", size_hint_y=.05, color=ACID, bold=True, font_size="16sp"))

        g = GridLayout(cols=4, size_hint_y=.58)
        s.knobs = []
        for k, lab, d, fmt in KNOBS:
            kn = Knob(s.syn, k, lab, fmt)
            s.knobs.append(kn)
            g.add_widget(kn)
        root.add_widget(g)

        sg = GridLayout(cols=8, size_hint_y=.27, spacing=dp(3))
        s.steps = [Step(s.syn, i) for i in range(16)]
        for st in s.steps:
            st.redraw()
            sg.add_widget(st)
        root.add_widget(sg)

        bar = BoxLayout(size_hint_y=.1, spacing=dp(4))
        s.play = Button(text="ПУСК", background_color=(.2, .6, .1, 1))
        s.play.bind(on_release=s.toggle)
        b2 = Button(text="РАНД\nСЕК", background_color=(.6, .1, .4, 1))
        b2.bind(on_release=s.rand_seq)
        b3 = Button(text="РАНД\nПАТЧ", background_color=(.4, .1, .6, 1))
        b3.bind(on_release=s.rand_patch)
        b4 = Button(text="ПУСТО", background_color=(.3, .3, .3, 1))
        b4.bind(on_release=s.clear)
        for b in (s.play, b2, b3, b4):
            bar.add_widget(b)
        root.add_widget(bar)

        Clock.schedule_interval(s.tick, 1 / 25)
        threading.Thread(target=audio_loop, args=(s.syn,), daemon=True).start()
        return root

    def tick(s, dt):
        for st in s.steps:
            key = (st.syn.cur == st.i and st.syn.playing, st.syn.on[st.i], st.syn.deg[st.i])
            if key != st.shown:
                st.shown = key
                st.redraw()

    def toggle(s, *a):
        if s.syn.playing:
            s.syn.stop()
            s.play.text = "ПУСК"
        else:
            s.syn.start()
            s.play.text = "СТОП"

    def rand_seq(s, *a):
        s.syn.on = [1 if random.random() < .6 else 0 for _ in range(16)]
        s.syn.on[0] = 1
        s.syn.deg = [random.randint(-12, 12) for _ in range(16)]

    def rand_patch(s, *a):
        for kn in s.knobs:
            v = random.random()
            if kn.key == "bits":
                v = .3 + v * .7
            elif kn.key == "cut":
                v = .2 + v * .8
            elif kn.key == "fb":
                v *= .75
            elif kn.key == "tempo":
                v = .25 + v * .6
            elif kn.key == "len":
                v = .2 + v * .8
            kn.set(v)

    def clear(s, *a):
        s.syn.on = [0] * 16

    def on_pause(s):
        return True

    def on_stop(s):
        s.syn.alive = False


if __name__ == "__main__":
    GlukofonApp().run()
