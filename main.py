import json
import math
import os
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

from engine import (BLK, CHORDS, DRUM_KNOBS, Engine, FX_KNOBS, GLIT_KNOBS, GL_NAMES, KIND,
                    LANE_NAMES, LANES, MASTER_KNOBS, NOTE_NAMES, NPAT, NSTEP, SAMP_KNOBS,
                    SCALES, SEQ_KNOBS, SR, SYN_KNOBS, TRACKS)

# ---------------------------------------------------------------- цвета
BG = (.06, .065, .08, 1)
PANEL = (.125, .135, .165, 1)
PANEL2 = (.18, .19, .23, 1)
TXT = (.86, .88, .92, 1)
MUTED = (.52, .55, .62, 1)
ACC = (.45, .72, .95, 1)
AMBER = (.95, .7, .3, 1)
DIM = (.24, .25, .3, 1)
TCOL = [(.36, .62, .86, 1), (.5, .76, .5, 1), (.9, .68, .36, 1), (.74, .52, .82, 1),
        (.88, .46, .42, 1), (.38, .76, .72, 1), (.82, .8, .46, 1)]


def lighten(c, k):
    return (c[0] + (1 - c[0]) * k, c[1] + (1 - c[1]) * k, c[2] + (1 - c[2]) * k, 1)


# ---------------------------------------------------------------- звук (Android)
def audio_loop(eng):
    write = None
    try:
        from jnius import autoclass
        try:
            autoclass("android.os.Process").setThreadPriority(-16)
        except Exception:
            pass
        AT = autoclass("android.media.AudioTrack")
        mn = AT.getMinBufferSize(SR, 12, 2)  # stereo, pcm16
        tr = AT(3, SR, 12, 2, max(mn, BLK * 4 * 4), 1)  # music, stream
        tr.play()
        write = lambda b: tr.write(b, 0, len(b))
    except Exception as e:
        print("jnius audio failed:", e)
        try:
            import sounddevice as sd
            st = sd.RawOutputStream(samplerate=SR, channels=2, dtype="int16", blocksize=BLK)
            st.start()
            write = st.write
        except Exception as e2:
            print("no audio:", e2)
            return
    while eng.alive:
        write(eng.render(BLK))


def record_mic(sec):
    from jnius import autoclass
    AR = autoclass("android.media.AudioRecord")
    mn = AR.getMinBufferSize(SR, 16, 2)  # mono in, pcm16
    rec = AR(1, SR, 16, 2, max(mn, 8192))
    if rec.getState() != 1:
        raise RuntimeError("нет доступа к микрофону")
    need = int(sec * SR) * 2
    buf = bytearray()
    rec.startRecording()
    try:
        while len(buf) < need:
            tmp = bytearray(min(4096, need - len(buf)))
            r = rec.read(tmp, 0, len(tmp))
            if r <= 0:
                break
            buf += tmp[:r]
    finally:
        rec.stop()
        rec.release()
    if len(buf) < 2000:
        raise RuntimeError("пустая запись")
    return np.frombuffer(bytes(buf), dtype="<i2").astype(np.float32) / 32768.0


# ---------------------------------------------------------------- виджеты
class Btn(Button):
    def __init__(s, text="", col=PANEL2, fs="13sp", **kw):
        super().__init__(text=text, background_normal="", background_down="",
                         background_color=col, color=TXT, font_size=fs, **kw)
        s.col = col

    def on_state(s, w, st):
        s.background_color = lighten(s.col, .25) if st == "down" else s.col

    def setcol(s, c):
        s.col = c
        s.background_color = c


class Knob(Widget):
    def __init__(s, d, key, label, fmt, dflt, col, cb=None, **kw):
        super().__init__(**kw)
        s.d, s.key, s.name, s.fmt, s.dflt, s.col, s.cb = d, key, label, fmt, dflt, col, cb
        s.lab = Label(font_size="11sp", color=TXT, halign="center", valign="bottom", markup=True)
        s.add_widget(s.lab)
        s.bind(pos=s.redraw, size=s.redraw)
        s.redraw()

    def set(s, v):
        s.d[s.key] = max(0.0, min(1.0, v))
        s.redraw()
        if s.cb:
            s.cb()

    def redraw(s, *a):
        v = s.d[s.key]
        cx = s.center_x
        cy = s.y + s.height * .6
        r = min(s.width * .36, s.height * .28)
        s.canvas.before.clear()
        with s.canvas.before:
            Color(*DIM)
            Line(circle=(cx, cy, r, -135, 135), width=dp(2))
            Color(*s.col)
            if v > .003:
                Line(circle=(cx, cy, r, -135, -135 + 270 * v), width=dp(2.5))
            Color(*TXT)
            a = math.radians(-135 + 270 * v)
            Line(points=[cx + r * .35 * math.sin(a), cy + r * .35 * math.cos(a),
                         cx + r * math.sin(a), cy + r * math.cos(a)], width=dp(1.6))
        s.lab.size = (s.width, s.height * .42)
        s.lab.text_size = s.lab.size
        s.lab.pos = s.pos
        s.lab.text = f"[color=8a8fa0]{s.name}[/color]\n{s.fmt(v)}"

    def on_touch_down(s, touch):
        if s.collide_point(*touch.pos):
            if touch.is_double_tap:
                s.set(s.dflt)
                return True
            touch.grab(s)
            return True
        return False

    def on_touch_move(s, touch):
        if touch.grab_current is s:
            s.set(s.d[s.key] + touch.dy / dp(150))
            return True

    def on_touch_up(s, touch):
        if touch.grab_current is s:
            touch.ungrab(s)
            return True


def knob_grid(d, specs, cols, col, cb=None, **kw):
    g = GridLayout(cols=cols, spacing=dp(2), **kw)
    for key, label, dflt, fmt in specs:
        g.add_widget(Knob(d, key, label, fmt, dflt, col, cb=cb))
    return g


class WaveView(Widget):
    def __init__(s, samp, col, **kw):
        super().__init__(**kw)
        s.samp, s.col = samp, col
        s.bind(pos=s.redraw, size=s.redraw)

    def redraw(s, *a):
        buf = s.samp.buf
        N = len(buf)
        W = max(8, int(s.width / dp(2)))
        k = max(1, N // W)
        pk = np.abs(buf[:k * W]).reshape(W, k).max(1)
        cy = s.center_y
        up, dn = [], []
        for i in range(W):
            x = s.x + s.width * i / (W - 1)
            h = float(pk[i]) * s.height * .45
            up += [x, cy + h]
            dn = [x, cy - h] + dn
        s0, sl = s.samp.region()
        x0 = s.x + s.width * s0 / N
        x1 = s.width * sl / N
        s.canvas.clear()
        with s.canvas:
            Color(*PANEL)
            Rectangle(pos=s.pos, size=s.size)
            Color(s.col[0], s.col[1], s.col[2], .22)
            Rectangle(pos=(x0, s.y), size=(x1, s.height))
            Color(*s.col)
            Line(points=up + dn, width=dp(1), close=True)


class StepGrid(Widget):
    RANGE = {"syn": (-14, 28), "samp": (-14, 28), "drum": (1, 4), "glit": (1, 8)}

    def __init__(s, on_info, on_audition, **kw):
        super().__init__(**kw)
        s.on_info, s.on_audition = on_info, on_audition
        s.mode = 0
        s.g, s.n = [0] * NSTEP, [0] * NSTEP
        s.kind, s.L, s.col, s.head = "syn", NSTEP, ACC, -1
        s.lo, s.hi = s.RANGE["syn"]
        s.cells = []
        with s.canvas:
            for i in range(NSTEP):
                c1 = Color(*DIM)
                r1 = Rectangle()
                c2 = Color(0, 0, 0, 0)
                r2 = Rectangle()
                s.cells.append((c1, r1, c2, r2))
        s.bind(pos=s.layout, size=s.layout)

    def bind_data(s, g, n, kind, L, col):
        s.g, s.n, s.kind, s.L, s.col = g, n, kind, L, col
        s.lo, s.hi = s.RANGE[kind]
        s.layout()

    def layout(s, *a):
        cw, ch = s.width / 8, s.height / 8
        for i, (c1, r1, c2, r2) in enumerate(s.cells):
            r, c = divmod(i, 8)
            r1.pos = (s.x + c * cw + 1.5, s.top - (r + 1) * ch + 1.5)
            r1.size = (cw - 3, ch - 3)
            s.paint(i)

    def paint(s, i):
        c1, r1, c2, r2 = s.cells[i]
        st = s.g[i]
        if i >= s.L:
            col = (.08, .085, .1, 1)
        elif st == 0:
            col = (.17, .18, .215, 1) if (i // 4) % 2 == 0 else (.14, .15, .185, 1)
        elif st == 1:
            col = s.col
        else:
            col = lighten(s.col, .5)
        if i == s.head and i < s.L:
            col = lighten(col, .6)
        c1.rgba = col
        if st and i < s.L:
            fr = (s.n[i] - s.lo) / float(s.hi - s.lo)
            fr = max(0.0, min(1.0, fr))
            h = r1.size[1]
            c2.rgba = (0, 0, 0, .5)
            r2.size = (r1.size[0], dp(3))
            r2.pos = (r1.pos[0], r1.pos[1] + fr * (h - dp(3)))
        else:
            c2.rgba = (0, 0, 0, 0)

    def set_head(s, h):
        old = s.head
        s.head = h
        if 0 <= old < NSTEP:
            s.paint(old)
        if 0 <= h < NSTEP:
            s.paint(h)

    def idx_at(s, x, y):
        if not s.collide_point(x, y):
            return -1
        c = min(7, max(0, int((x - s.x) / (s.width / 8))))
        r = min(7, max(0, int((s.top - y) / (s.height / 8))))
        return r * 8 + c

    def setg(s, i, v):
        if s.g[i] != v:
            s.g[i] = v
            s.paint(i)

    def on_touch_down(s, touch):
        i = s.idx_at(*touch.pos)
        if i < 0:
            return False
        touch.grab(s)
        touch.ud.update(i=i, y0=touch.y, last=i)
        if s.mode == 0:
            v = 0 if s.g[i] else 1
            touch.ud["v"] = v
            s.setg(i, v)
            if v:
                s.on_audition(i)
        elif s.mode == 1:
            touch.ud["n0"] = s.n[i]
            if not s.g[i]:
                s.setg(i, 1)
            s.on_audition(i)
        else:
            s.setg(i, 1 if s.g[i] == 2 else 2)
        s.on_info(i)
        return True

    def on_touch_move(s, touch):
        if touch.grab_current is not s:
            return
        if s.mode == 0:
            j = s.idx_at(*touch.pos)
            if j >= 0 and j != touch.ud["last"]:
                touch.ud["last"] = j
                s.setg(j, touch.ud["v"])
                s.on_info(j)
        elif s.mode == 1:
            i = touch.ud["i"]
            d = int((touch.y - touch.ud["y0"]) / dp(11))
            v = max(s.lo, min(s.hi, touch.ud["n0"] + d))
            if v != s.n[i]:
                s.n[i] = v
                s.paint(i)
                s.on_audition(i)
                s.on_info(i)
        return True

    def on_touch_up(s, touch):
        if touch.grab_current is s:
            touch.ungrab(s)
            return True


# ---------------------------------------------------------------- страница секвенсора
class SeqPage(BoxLayout):
    MODES = ["ГЕЙТ", "НОТА", "АКЦЕНТ"]

    def __init__(s, app):
        super().__init__(orientation="vertical", spacing=dp(4))
        s.app = app
        r1 = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(3))
        s.pb = []
        for p in range(NPAT):
            b = Btn(str(p + 1))
            b.bind(on_release=lambda b, p=p: s.pick(p))
            r1.add_widget(b)
            s.pb.append(b)
        s.chain_b = Btn("ЦЕПЬ -", size_hint_x=None, width=dp(66), fs="12sp")
        s.chain_b.bind(on_release=s.cycle_chain)
        s.copy_b = Btn("КОП>", size_hint_x=None, width=dp(52), fs="12sp")
        s.copy_b.bind(on_release=s.copy_next)
        r1.add_widget(s.chain_b)
        r1.add_widget(s.copy_b)
        s.add_widget(r1)

        r2 = BoxLayout(size_hint_y=None, height=dp(34), spacing=dp(3))
        s.ton_b, s.sc_b, s.mode_b = Btn("", fs="12sp"), Btn("", fs="12sp"), Btn("", fs="12sp")
        s.ton_b.bind(on_release=s.next_tonic)
        s.sc_b.bind(on_release=s.next_scale)
        s.mode_b.bind(on_release=s.next_mode)
        for b in (s.ton_b, s.sc_b, s.mode_b):
            r2.add_widget(b)
        s.add_widget(r2)

        s.lane_row = BoxLayout(size_hint_y=None, height=0, spacing=dp(3), opacity=0)
        s.lane_b = []
        for ln in range(6):
            b = Btn(LANE_NAMES[ln], fs="11sp")
            b.bind(on_release=lambda b, ln=ln: app.set_lane(ln))
            s.lane_row.add_widget(b)
            s.lane_b.append(b)
        s.add_widget(s.lane_row)

        s.info = Label(text="", size_hint_y=None, height=dp(20), font_size="12sp", color=MUTED)
        s.add_widget(s.info)
        s.grid = StepGrid(s.show_info, s.audition)
        s.add_widget(s.grid)
        s.kbox = BoxLayout(size_hint_y=None, height=dp(76))
        s.add_widget(s.kbox)

        r3 = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(3))
        for txt, fn in (("РАНД", s.rand), ("ПУСТО", s.clear), ("ДУБЛЬ", s.double),
                        ("<", lambda *a: s.shift(-1)), (">", lambda *a: s.shift(1))):
            b = Btn(txt, fs="12sp")
            b.bind(on_release=fn)
            r3.add_widget(b)
        s.add_widget(r3)

    # --- привязка к треку
    def cur(s):
        a = s.app
        t = a.t
        ln = a.lane if KIND[t] == "drum" else 0
        return t, ln

    def bind_track(s):
        a = s.app
        e = a.eng
        t, ln = s.cur()
        kind = KIND[t]
        L = int(round(e.sq[t]["len"] * 63)) + 1
        g, n = e.lane_data(t, ln)
        s.grid.bind_data(g, n, kind, L, TCOL[t])
        s.grid.set_head(-1)
        if kind == "drum":
            s.lane_row.height, s.lane_row.opacity = dp(32), 1
            for i, b in enumerate(s.lane_b):
                b.setcol(TCOL[t] if i == ln else PANEL2)
        else:
            s.lane_row.height, s.lane_row.opacity = 0, 0
        s.kbox.clear_widgets()
        for key, label, dflt, fmt in SEQ_KNOBS:
            if key == "oct" and kind in ("drum", "glit"):
                continue
            s.kbox.add_widget(Knob(e.sq[t], key, label, fmt, dflt if key != "oct" else .5,
                                   TCOL[t], cb=s.on_seq_knob))
        s.refresh_buttons()
        s.refresh_pat()

    def reload(s):
        t, ln = s.cur()
        e = s.app.eng
        L = int(round(e.sq[t]["len"] * 63)) + 1
        g, n = e.lane_data(t, ln)
        s.grid.bind_data(g, n, KIND[t], L, TCOL[t])
        s.refresh_pat()

    def on_seq_knob(s):
        t, ln = s.cur()
        s.grid.L = int(round(s.app.eng.sq[t]["len"] * 63)) + 1
        s.grid.layout()

    def refresh_buttons(s):
        e = s.app.eng
        t, ln = s.cur()
        s.ton_b.text = f"ТОН {NOTE_NAMES[e.tonic]}"
        s.sc_b.text = SCALES[e.scale][0]
        mn = {"syn": "НОТА", "samp": "НОТА", "drum": "РАТЧ", "glit": "ТИП"}[KIND[t]]
        s.mode_b.text = "РЕЖИМ: " + [s.MODES[0], mn, s.MODES[2]][s.grid.mode]
        s.chain_b.text = "ЦЕПЬ " + ["-", ">>", "?"][e.chain]

    def refresh_pat(s):
        e = s.app.eng
        for p, b in enumerate(s.pb):
            if p == e.cp:
                b.setcol(ACC)
            elif p == e.pending:
                b.setcol(AMBER)
            else:
                b.setcol(PANEL2 if e.nonempty(p) else PANEL)
            b.color = (0, 0, 0, 1) if p == e.cp or p == e.pending else TXT

    def update_head(s):
        a = s.app
        h = a.eng.cur[a.t] if a.eng.playing else -1
        if h != s.grid.head:
            s.grid.set_head(h)

    # --- действия
    def pick(s, p):
        e = s.app.eng
        e.set_pattern(p)
        s.reload()

    def cycle_chain(s, *a):
        e = s.app.eng
        e.chain = (e.chain + 1) % 3
        s.refresh_buttons()

    def copy_next(s, *a):
        e = s.app.eng
        dst = (e.cp + 1) % NPAT
        e.copy_pattern(e.cp, dst)
        e.set_pattern(dst)
        s.reload()

    def next_tonic(s, *a):
        e = s.app.eng
        e.tonic = (e.tonic + 1) % 12
        s.refresh_buttons()
        s.audition(-1)

    def next_scale(s, *a):
        e = s.app.eng
        e.scale = (e.scale + 1) % len(SCALES)
        s.refresh_buttons()
        s.audition(-1)

    def next_mode(s, *a):
        s.grid.mode = (s.grid.mode + 1) % 3
        s.refresh_buttons()

    def rand(s, *a):
        t, ln = s.cur()
        s.app.eng.randomize(t, ln if KIND[t] == "drum" else None)
        s.reload()

    def clear(s, *a):
        t, ln = s.cur()
        s.app.eng.clear_lane(t, ln)
        s.reload()

    def double(s, *a):
        t, ln = s.cur()
        s.app.eng.double_lane(t, ln)
        s.reload()

    def shift(s, d):
        t, ln = s.cur()
        s.app.eng.shift_lane(t, ln, d)
        s.reload()

    def audition(s, i):
        t, ln = s.cur()
        nv = s.grid.n[i] if i >= 0 else 0
        s.app.eng.audition(t, ln, nv)

    def show_info(s, i):
        t, ln = s.cur()
        e = s.app.eng
        g, n = s.grid.g, s.grid.n
        k = KIND[t]
        if k in ("syn", "samp"):
            txt = f"шаг {i + 1}: {e.note_midi_name(t, n[i])}  ({n[i]:+d})"
        elif k == "drum":
            txt = f"шаг {i + 1}: {LANE_NAMES[ln]} x{n[i]}"
        else:
            txt = f"шаг {i + 1}: {GL_NAMES[n[i]]}"
        if g[i] == 2:
            txt += "  акцент"
        elif g[i] == 0:
            txt += "  (пусто)"
        s.info.text = txt


# ---------------------------------------------------------------- приложение
class GlukofonApp(App):
    def build(s):
        Window.clearcolor = BG
        s.eng = Engine()
        s.t, s.lane, s.page = 0, 0, 0
        s.recording = False
        s.load_project()
        e = s.eng

        root = BoxLayout(orientation="vertical", padding=(dp(6), dp(4)), spacing=dp(4))
        hd = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(6))
        s.play = Btn("ПУСК", col=(.2, .5, .32, 1), size_hint_x=None, width=dp(96), fs="15sp")
        s.play.bind(on_release=s.toggle)
        s.bpm = Label(text="", color=TXT, font_size="15sp", bold=True)
        s.cpu = Label(text="", color=MUTED, font_size="12sp", size_hint_x=None, width=dp(70))
        hd.add_widget(s.play)
        hd.add_widget(s.bpm)
        hd.add_widget(s.cpu)
        root.add_widget(hd)

        tb = BoxLayout(size_hint_y=None, height=dp(38), spacing=dp(3))
        s.tb = []
        for t in range(len(TRACKS)):
            b = Btn(TRACKS[t], fs="13sp")
            b.bind(on_release=lambda b, t=t: s.sel_track(t))
            tb.add_widget(b)
            s.tb.append(b)
        root.add_widget(tb)

        s.box = BoxLayout()
        root.add_widget(s.box)

        nv = BoxLayout(size_hint_y=None, height=dp(46), spacing=dp(3))
        s.nb = []
        for i, nm in enumerate(["СЕКВ", "ЗВУК", "ЭФФЕКТЫ", "МАСТЕР"]):
            b = Btn(nm, fs="13sp")
            b.bind(on_release=lambda b, i=i: s.show(i))
            nv.add_widget(b)
            s.nb.append(b)
        root.add_widget(nv)

        s.seq = SeqPage(s)
        s.status = Label(text="")
        s.refresh_tracks()
        s.show(0)
        Clock.schedule_interval(s.tick, 1 / 20)
        Clock.schedule_interval(s.save_project, 30)
        threading.Thread(target=audio_loop, args=(e,), daemon=True).start()
        return root

    def on_start(s):
        try:
            from android.permissions import Permission, request_permissions
            request_permissions([Permission.RECORD_AUDIO])
        except Exception:
            pass

    # --- навигация
    def refresh_tracks(s):
        for t, b in enumerate(s.tb):
            muted = s.eng.mute[t]
            b.text = ("×" if muted else "") + TRACKS[t]
            if t == s.t:
                b.setcol(TCOL[t])
                b.color = (0, 0, 0, 1)
            else:
                b.setcol(PANEL2 if not muted else PANEL)
                b.color = TXT if not muted else MUTED
        for i, b in enumerate(s.nb):
            b.setcol(PANEL2 if i != s.page else (.3, .32, .4, 1))

    def sel_track(s, t):
        if t == s.t:
            s.eng.mute[t] = not s.eng.mute[t]
        else:
            s.t = t
        s.refresh_tracks()
        s.show(s.page)

    def set_lane(s, ln):
        s.lane = ln
        s.show(s.page)

    def show(s, page):
        s.page = page
        s.box.clear_widgets()
        s.refresh_tracks()
        if page == 0:
            s.seq.bind_track()
            s.box.add_widget(s.seq)
        elif page == 1:
            s.box.add_widget(s.sound_page())
        elif page == 2:
            s.box.add_widget(s.fx_page())
        else:
            s.box.add_widget(s.master_page())

    def drum_lane_row(s):
        row = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(3))
        for ln in range(6):
            b = Btn(LANE_NAMES[ln], col=TCOL[4] if ln == s.lane else PANEL2, fs="12sp")
            b.color = (0, 0, 0, 1) if ln == s.lane else TXT
            b.bind(on_release=lambda b, ln=ln: (s.eng.audition(4, ln, 1), s.set_lane(ln)))
            row.add_widget(b)
        return row

    def sound_page(s):
        e, t = s.eng, s.t
        k, col = KIND[t], TCOL[t]
        box = BoxLayout(orientation="vertical", spacing=dp(6))
        if k == "syn":
            box.add_widget(knob_grid(e.P[t], SYN_KNOBS, 4, col))
        elif k == "drum":
            box.add_widget(s.drum_lane_row())
            box.add_widget(knob_grid(e.D[s.lane], DRUM_KNOBS, 5, col, size_hint_y=.3))
            box.add_widget(Widget())
        elif k == "samp":
            wv = WaveView(e.samp, col, size_hint_y=.26)
            s.wv = wv

            def cb():
                wv.redraw()
            box.add_widget(wv)
            r = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(3))
            for txt, fn in (("ЗАПИСЬ МИК", s.rec_mic), ("РЕСЭМПЛ 4с", s.rec_resample),
                            ("ПРОБА", lambda *a: e.audition(5, 0, 0))):
                b = Btn(txt, fs="12sp")
                b.bind(on_release=fn)
                r.add_widget(b)
            box.add_widget(r)
            s.status = Label(text="", color=MUTED, font_size="12sp", size_hint_y=None, height=dp(22))
            box.add_widget(s.status)
            box.add_widget(knob_grid(e.P[5], SAMP_KNOBS, 4, col, cb=cb, size_hint_y=.5))
        else:
            box.add_widget(knob_grid(e.P[6], GLIT_KNOBS, 4, col, size_hint_y=.25))
            txt = ("Шаги этого трека запускают глитч на ШИНЕ.\n"
                   "Пустите треки в шину: ЭФФЕКТЫ > ГЛИТЧ-ШИНА.\n"
                   "В режиме НОТА тяни шаг вверх/вниз - тип:\n\n"
                   "1 СТАТ  повтор куска\n2 РЕВ   реверс куска\n3 ФРИЗ  заморозка зерна\n"
                   "4 ТЕЙП  остановка ленты\n5 КРАШ  биткраш\n6 ЧОП   нарезка гейтом\n"
                   "7 СКРМ  перемешивание\n8 ПИТЧ  зацикл. с другой скоростью\n\n"
                   "СЛУЧ - шанс случайного глитча на пустых шагах.")
            lb = Label(text=txt, color=MUTED, font_size="13sp", halign="left", valign="top")
            lb.bind(size=lambda w, sz: setattr(w, "text_size", sz))
            box.add_widget(lb)
        return box

    def fx_page(s):
        e, t = s.eng, s.t
        box = BoxLayout(orientation="vertical", spacing=dp(6))
        if KIND[t] == "glit":
            lb = Label(text="У трека ГЛИТЧ нет своего звука.\nВыбери другой трек и подними ГЛИТЧ-ШИНУ,\n"
                            "чтобы пропустить его через глитч.",
                       color=MUTED, font_size="14sp", halign="center")
            box.add_widget(lb)
        else:
            box.add_widget(knob_grid(e.fx[t], FX_KNOBS, 3, TCOL[t]))
        return box

    def master_page(s):
        return knob_grid(s.eng.M, MASTER_KNOBS, 4, ACC)

    # --- транспорт
    def toggle(s, *a):
        if s.eng.playing:
            s.eng.stop()
            s.play.text = "ПУСК"
            s.play.setcol((.2, .5, .32, 1))
        else:
            s.eng.start()
            s.play.text = "СТОП"
            s.play.setcol((.7, .28, .28, 1))

    def tick(s, dt):
        e = s.eng
        bpm = int(70 + e.M["tempo"] * 230)
        txt = f"{bpm} BPM"
        if s.bpm.text != txt:
            s.bpm.text = txt
        c = f"CPU {int(e.load * 100)}%"
        if s.cpu.text != c:
            s.cpu.text = c
        if s.page == 0:
            if e.dirty:
                e.dirty = False
                s.seq.reload()
            s.seq.update_head()
            s._n = getattr(s, "_n", 0) + 1
            if s._n % 10 == 0:
                s.seq.refresh_pat()
        else:
            e.dirty = False

    # --- сэмплер
    def rec_mic(s, *a):
        if s.recording:
            return
        s.recording = True
        s.status.text = "ЗАПИСЬ 3с..."
        threading.Thread(target=s._rec_thread, daemon=True).start()

    def _rec_thread(s):
        try:
            a = record_mic(3.0)
            s.eng.samp.set(a)
            msg = "готово: запись с микрофона"
        except Exception as ex:
            msg = "микрофон: " + str(ex)[:60]
        Clock.schedule_once(lambda dt: s._rec_done(msg))

    def _rec_done(s, msg):
        s.recording = False
        s.status.text = msg
        s.save_sample()
        if s.page == 1 and KIND[s.t] == "samp":
            s.wv.redraw()

    def rec_resample(s, *a):
        s.eng.samp.set(s.eng.resample(4.0))
        s.status.text = "готово: ресэмпл мастера"
        s.save_sample()
        s.wv.redraw()

    # --- сохранение
    def _p(s, name):
        try:
            os.makedirs(s.user_data_dir, exist_ok=True)
        except Exception:
            pass
        return os.path.join(s.user_data_dir, name)

    def save_sample(s):
        try:
            np.save(s._p("sample.npy"), s.eng.samp.buf)
        except Exception as ex:
            print("save sample:", ex)

    def save_project(s, *a):
        try:
            with open(s._p("project.json"), "w") as f:
                json.dump(s.eng.dump(), f)
        except Exception as ex:
            print("save:", ex)

    def load_project(s):
        try:
            with open(s._p("project.json")) as f:
                s.eng.load_dump(json.load(f))
        except Exception as ex:
            print("load:", ex)
        try:
            a = np.load(s._p("sample.npy"))
            s.eng.samp.set(a)
        except Exception:
            pass

    def on_pause(s):
        s.save_project()
        return True

    def on_stop(s):
        s.save_project()
        s.eng.alive = False


if __name__ == "__main__":
    GlukofonApp().run()
