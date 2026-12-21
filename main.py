"""ГЛЮКОФОН 2: три железки (FM / сэмплер / суперсо), общий OLED и кривой мастер-пульт."""
import glob
import json
import math
import os
import threading

import numpy as np
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import Color, Line, PopMatrix, PushMatrix, Rectangle, Rotate
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView
from kivy.uix.widget import Widget

import engine as E
from engine import BLK, SR

# ---------------------------------------------------------------- палитра
BG = (.055, .058, .068, 1)
PANEL = (.11, .115, .135, 1)
PANEL2 = (.17, .18, .21, 1)
TXT = (.86, .87, .9, 1)
MUTED = (.5, .52, .58, 1)
OLED_FG = (.55, .95, 1, 1)
OLED_BG = (.012, .02, .03, 1)
DEVC = {"fm": (.95, .56, .2, 1), "smp": (.45, .82, .5, 1), "saw": (.7, .55, .95, 1)}
N_OF = {"mach": 6, "harm": 6, "dest": 5, "wave": 4, "dtime": 6, "brev": 3, "bdly": 3, "chord": 5, "oct": 4}


def lighten(c, k):
    return (c[0] + (1 - c[0]) * k, c[1] + (1 - c[1]) * k, c[2] + (1 - c[2]) * k, 1)


def dim(c, k):
    return (c[0] * k, c[1] * k, c[2] * k, 1)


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
        mn = AT.getMinBufferSize(SR, 12, 2)
        tr = AT(3, SR, 12, 2, max(mn, BLK * 4 * 3), 1)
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
    mn = AR.getMinBufferSize(SR, 16, 2)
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


# ---------------------------------------------------------------- базовые виджеты
class Btn(Button):
    def __init__(s, text="", col=PANEL2, fs="12sp", **kw):
        super().__init__(text=text, background_normal="", background_down="",
                         background_color=col, color=TXT, font_size=fs, **kw)
        s.col = col

    def on_state(s, w, st):
        s.background_color = lighten(s.col, .25) if st == "down" else s.col

    def setcol(s, c, fg=TXT):
        s.col = c
        s.background_color = c
        s.color = fg


class Tilt(Widget):
    """Виджет, который можно наклонить (кривой пульт). Хит-тест в повёрнутых координатах."""

    def __init__(s, angle=0.0, **kw):
        super().__init__(**kw)
        s.angle = angle
        with s.canvas.before:
            PushMatrix()
            s.rot = Rotate(angle=angle, origin=(0, 0))
        with s.canvas.after:
            PopMatrix()
        s.bind(pos=s.redraw, size=s.redraw)

    def lpos(s, x, y):
        a = math.radians(-s.angle)
        dx, dy = x - s.center_x, y - s.center_y
        return dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)

    def hit(s, x, y):
        lx, ly = s.lpos(x, y)
        return abs(lx) <= s.width / 2 + dp(4) and abs(ly) <= s.height / 2 + dp(4)

    def redraw(s, *a):
        s.rot.origin = s.center
        s.rot.angle = s.angle
        s.draw()

    def draw(s):
        pass


class Enc(Widget):
    """Энкодер: тянуть вверх/вниз, двойной тап — сброс. Значение показывает общий OLED."""

    def __init__(s, label, v, fmt, cb, col, dflt=.5, **kw):
        super().__init__(**kw)
        s.name, s.v, s.fmt, s.cb, s.col, s.dflt = label, v, fmt, cb, col, dflt
        s.lab = Label(text=label, font_size="11sp", color=MUTED)
        s.add_widget(s.lab)
        s.bind(pos=s.redraw, size=s.redraw)

    def redraw(s, *a):
        r = min(s.width * .38, s.height * .3)
        cx, cy = s.center_x, s.y + s.height * .6
        s.canvas.clear()
        with s.canvas:
            Color(*PANEL2)
            Line(circle=(cx, cy, r, -135, 135), width=dp(2))
            Color(*s.col)
            if s.v > .004:
                Line(circle=(cx, cy, r, -135, -135 + 270 * s.v), width=dp(2.6))
            Color(*TXT)
            a = math.radians(-135 + 270 * s.v)
            Line(points=[cx + r * .3 * math.sin(a), cy + r * .3 * math.cos(a),
                         cx + r * math.sin(a), cy + r * math.cos(a)], width=dp(1.6))
        s.lab.size = (s.width, s.height * .3)
        s.lab.pos = (s.x, s.y)

    def set(s, v):
        s.v = max(0.0, min(1.0, v))
        s.redraw()
        s.cb(s.v)

    def on_touch_down(s, t):
        if s.collide_point(*t.pos):
            if t.is_double_tap:
                s.set(s.dflt)
                return True
            t.grab(s)
            s.cb(s.v)
            return True
        return False

    def on_touch_move(s, t):
        if t.grab_current is s:
            s.set(s.v + t.dy / dp(140))
            return True

    def on_touch_up(s, t):
        if t.grab_current is s:
            t.ungrab(s)
            return True


class Sel(Tilt):
    """Выбор из списка (нажать: левая половина — назад, правая — вперёд)."""

    def __init__(s, label, v, n, fmt, cb, col, angle=0.0, **kw):
        s.name, s.n, s.fmt, s.cb, s.col = label, n, fmt, cb, col
        s.i = min(n - 1, int(v * n))
        s.lab = Label(font_size="11sp", color=TXT)
        super().__init__(angle=angle, **kw)
        s.add_widget(s.lab)

    def draw(s):
        s.canvas.clear()
        with s.canvas:
            Color(*PANEL2)
            Rectangle(pos=(s.x + dp(2), s.y + s.height * .12), size=(s.width - dp(4), s.height * .6))
            Color(*s.col)
            Rectangle(pos=(s.x + dp(2), s.y + s.height * .12), size=(dp(3), s.height * .6))
        s.lab.size = (s.width, s.height)
        s.lab.pos = s.pos
        s.lab.text = f"[color=8a8fa0]{s.name}[/color]\n{s.fmt((s.i + .5) / s.n)}"
        s.lab.markup = True

    def on_touch_down(s, t):
        if s.hit(*t.pos):
            lx, _ = s.lpos(*t.pos)
            s.i = (s.i + (1 if lx >= 0 else -1)) % s.n
            s.draw()
            s.cb((s.i + .5) / s.n)
            return True
        return False


class Sw(Tilt):
    """Тумблер on/off (только для выключателей, не крутилка)."""

    def __init__(s, label, v, cb, col, angle=0.0, **kw):
        s.name, s.v, s.cb, s.col = label, 1.0 if v > .5 else 0.0, cb, col
        s.lab = Label(text=label, font_size="11sp", color=TXT)
        super().__init__(angle=angle, **kw)
        s.add_widget(s.lab)

    def draw(s):
        w, h = min(s.width * .5, dp(34)), min(s.height * .42, dp(40))
        x, y = s.center_x - w / 2, s.y + s.height * .38
        s.canvas.clear()
        with s.canvas:
            Color(*(dim(s.col, .5) if s.v > .5 else PANEL2))
            Rectangle(pos=(x, y), size=(w, h))
            Color(*(lighten(s.col, .2) if s.v > .5 else MUTED))
            Rectangle(pos=(x + 2, y + (h / 2 if s.v > .5 else 2)), size=(w - 4, h / 2 - 2))
        s.lab.size = (s.width, s.height * .3)
        s.lab.pos = (s.x, s.y)

    def set(s, v, notify=True):
        s.v = 1.0 if v > .5 else 0.0
        s.draw()
        if notify:
            s.cb(s.v)

    def on_touch_down(s, t):
        if s.hit(*t.pos):
            s.set(0.0 if s.v > .5 else 1.0)
            return True
        return False


class Fader(Tilt):
    def __init__(s, label, v, cb, col, horiz=False, angle=0.0, dflt=None, **kw):
        s.name, s.v, s.cb, s.col, s.horiz = label, v, cb, col, horiz
        s.dflt = v if dflt is None else dflt
        s.lab = Label(text=label, font_size="10sp", color=MUTED)
        super().__init__(angle=angle, **kw)
        s.add_widget(s.lab)

    def geom(s):
        if s.horiz:
            lw = dp(54)
            return s.x + lw, s.center_y, s.width - lw - dp(6), 0
        lh = dp(16)
        return s.center_x, s.y + lh + dp(4), 0, s.height - lh - dp(8)

    def draw(s):
        x, y, tw, th = s.geom()
        s.canvas.clear()
        with s.canvas:
            Color(*PANEL2)
            if s.horiz:
                Rectangle(pos=(x, y - dp(2)), size=(tw, dp(4)))
                Color(*s.col)
                Rectangle(pos=(x, y - dp(2)), size=(tw * s.v, dp(4)))
                Color(*TXT)
                Rectangle(pos=(x + tw * s.v - dp(4), y - dp(10)), size=(dp(8), dp(20)))
            else:
                Rectangle(pos=(x - dp(2), y), size=(dp(4), th))
                Color(*s.col)
                Rectangle(pos=(x - dp(2), y), size=(dp(4), th * s.v))
                Color(*TXT)
                Rectangle(pos=(x - dp(11), y + th * s.v - dp(4)), size=(dp(22), dp(8)))
        if s.horiz:
            s.lab.size = (dp(54), s.height)
            s.lab.pos = s.pos
        else:
            s.lab.size = (s.width, dp(16))
            s.lab.pos = s.pos

    def setv(s, v):
        s.v = max(0.0, min(1.0, v))
        s.draw()
        s.cb(s.v)

    def from_touch(s, t):
        lx, ly = s.lpos(*t.pos)
        x, y, tw, th = s.geom()
        if s.horiz:
            s.setv((lx + s.center_x - x) / max(1, tw))
        else:
            s.setv((ly + s.center_y - y) / max(1, th))

    def on_touch_down(s, t):
        if s.hit(*t.pos):
            if t.is_double_tap:
                s.setv(s.dflt)
                return True
            t.grab(s)
            s.from_touch(t)
            return True
        return False

    def on_touch_move(s, t):
        if t.grab_current is s:
            s.from_touch(t)
            return True

    def on_touch_up(s, t):
        if t.grab_current is s:
            t.ungrab(s)
            return True


class Key(Widget):
    """Кнопка шага со светодиодом. down/up — колбэки (нужно для удержания = p-lock)."""

    def __init__(s, idx, down, up, **kw):
        super().__init__(**kw)
        s.idx, s.down_cb, s.up_cb, s.state = idx, down, up, None
        with s.canvas:
            s.c1 = Color(*PANEL2)
            s.r1 = Rectangle()
            s.c2 = Color(0, 0, 0, 0)
            s.r2 = Rectangle()
        s.bind(pos=s.lay, size=s.lay)

    def lay(s, *a):
        s.r1.pos = (s.x + 1.5, s.y + 1.5)
        s.r1.size = (s.width - 3, s.height - 3)
        s.r2.pos = (s.x + 1.5, s.top - dp(7))
        s.r2.size = (s.width - 3, dp(5))

    def paint(s, base, led=None):
        s.c1.rgba = base
        s.c2.rgba = led if led else (0, 0, 0, 0)

    def on_touch_down(s, t):
        if s.collide_point(*t.pos):
            t.grab(s)
            s.down_cb(s.idx)
            return True
        return False

    def on_touch_up(s, t):
        if t.grab_current is s:
            t.ungrab(s)
            s.up_cb(s.idx)
            return True


class Strip(Widget):
    """Вертикальная полоска высоты ноты (0..24) для секвенсора суперсо."""

    def __init__(s, cb, col, **kw):
        super().__init__(**kw)
        s.cb, s.col, s.v, s.head = cb, col, 0, False
        s.bind(pos=s.redraw, size=s.redraw)

    def redraw(s, *a):
        s.canvas.clear()
        with s.canvas:
            Color(*(lighten(PANEL2, .25) if s.head else PANEL2))
            Rectangle(pos=(s.x + 1.5, s.y + 1.5), size=(s.width - 3, s.height - 3))
            Color(*s.col)
            Rectangle(pos=(s.x + 1.5, s.y + 1.5), size=(s.width - 3, (s.height - 3) * s.v / 24.0 + 2))

    def setn(s, n, head=None):
        h = s.head if head is None else head
        if n != s.v or h != s.head:
            s.v, s.head = n, h
            s.redraw()

    def on_touch_down(s, t):
        if s.collide_point(*t.pos):
            t.grab(s)
            s.from_touch(t)
            return True
        return False

    def from_touch(s, t):
        n = int(round(max(0.0, min(1.0, (t.y - s.y) / max(1, s.height))) * 24))
        s.v = n
        s.redraw()
        s.cb(n)

    def on_touch_move(s, t):
        if t.grab_current is s:
            s.from_touch(t)
            return True

    def on_touch_up(s, t):
        if t.grab_current is s:
            t.ungrab(s)
            return True


class Oled(Widget):
    """Общий экранчик: показывает текущий параметр, в простое — состояние прибора."""

    def __init__(s, **kw):
        super().__init__(**kw)
        mk = lambda fs, b=False: Label(font_size=fs, bold=b, color=OLED_FG, halign="left", valign="middle")
        s.l1, s.l2, s.l3 = mk("11sp"), mk("27sp", True), mk("11sp")
        for l in (s.l1, s.l2, s.l3):
            s.add_widget(l)
        s.hold, s.frac = 0.0, None
        with s.canvas.before:
            Color(.2, .55, .6, 1)
            s.bd = Rectangle()
            Color(*OLED_BG)
            s.bg = Rectangle()
            Color(.55, .95, 1, .85)
            s.bar = Rectangle()
        s.bind(pos=s.lay, size=s.lay)

    def lay(s, *a):
        s.bd.pos, s.bd.size = s.pos, s.size
        s.bg.pos = (s.x + 1.5, s.y + 1.5)
        s.bg.size = (s.width - 3, s.height - 3)
        pad = dp(8)
        w = s.width - 2 * pad
        for l, yy, hh in ((s.l1, .72, .24), (s.l2, .28, .44), (s.l3, .06, .2)):
            l.pos = (s.x + pad, s.y + s.height * yy)
            l.size = (w, s.height * hh)
            l.text_size = l.size
        s.draw_bar()

    def draw_bar(s):
        s.bar.pos = (s.x + dp(8), s.y + dp(4))
        s.bar.size = ((s.width - dp(16)) * (s.frac or 0), dp(3) if s.frac is not None else 0)

    def show(s, top, main, sub="", frac=None):
        s.l1.text, s.l2.text, s.l3.text = top, main, sub
        s.hold, s.frac = 1.8, frac
        s.draw_bar()

    def idle(s, top, main, sub):
        if s.hold <= 0:
            s.l1.text, s.l2.text, s.l3.text = top, main, sub
            if s.frac is not None:
                s.frac = None
                s.draw_bar()

    def step(s, dt):
        s.hold = max(0.0, s.hold - dt)


def mk_ctl(spec, v, cb, col, **kw):
    key, label, dflt, kind, fmt = spec
    if kind == "d":
        return Sel(label, v, N_OF[key], fmt, cb, col, **kw)
    if kind == "s":
        return Sw(label, v, cb, col, **kw)
    return Enc(label, v, fmt, cb, col, dflt, **kw)


# ---------------------------------------------------------------- обзор файлов (сэмплер)
class Browser(BoxLayout):
    def __init__(s, app, slot, **kw):
        super().__init__(orientation="vertical", spacing=dp(4), padding=dp(6), **kw)
        s.app, s.slot = app, slot
        with s.canvas.before:
            Color(.04, .045, .055, .97)
            s.bg = Rectangle()
        s.bind(pos=lambda *a: setattr(s.bg, "pos", s.pos), size=lambda *a: setattr(s.bg, "size", s.size))
        s.path = app.roots()[0][1]
        s.title = Label(text="", size_hint_y=None, height=dp(30), color=DEVC["smp"], font_size="12sp",
                        halign="left")
        s.title.bind(size=lambda w, sz: setattr(w, "text_size", sz))
        s.add_widget(s.title)
        r = BoxLayout(size_hint_y=None, height=dp(38), spacing=dp(3))
        for nm, p in app.roots():
            b = Btn(nm, fs="11sp")
            b.bind(on_release=lambda b, p=p: s.go(p))
            r.add_widget(b)
        up = Btn("..", fs="13sp")
        up.bind(on_release=lambda *a: s.go(os.path.dirname(s.path.rstrip("/")) or "/"))
        cl = Btn("X", col=(.6, .25, .25, 1), fs="13sp")
        cl.bind(on_release=lambda *a: app.close_browser())
        r.add_widget(up)
        r.add_widget(cl)
        s.add_widget(r)
        s.sv = ScrollView(do_scroll_x=False)
        s.grid = GridLayout(cols=1, size_hint_y=None, spacing=dp(2))
        s.grid.bind(minimum_height=s.grid.setter("height"))
        s.sv.add_widget(s.grid)
        s.add_widget(s.sv)
        s.go(s.path)

    def go(s, p):
        s.path = p
        s.title.text = f"СЛОТ {s.slot:02d}  {p}"
        s.grid.clear_widgets()
        dirs, files = E.list_dir(p)
        if not dirs and not files:
            s.grid.add_widget(Label(text="(пусто или нет доступа)", size_hint_y=None, height=dp(36), color=MUTED))
        for d in dirs:
            b = Btn("[ " + d + " ]", col=PANEL, size_hint_y=None, height=dp(38))
            b.bind(on_release=lambda b, d=d: s.go(os.path.join(s.path, d)))
            s.grid.add_widget(b)
        for f in files:
            b = Btn(f, col=PANEL2, size_hint_y=None, height=dp(38))
            b.bind(on_release=lambda b, f=f: s.pick(f))
            s.grid.add_widget(b)

    def pick(s, f):
        s.app.load_file(s.slot, os.path.join(s.path, f))


# ---------------------------------------------------------------- FM-панель (Model:Cycles)
class FMPanel(BoxLayout):
    PAGES = ["TRIG", "SRC", "FLTR", "AMP", "LFO"]

    def __init__(s, app):
        super().__init__(orientation="vertical", spacing=dp(4))
        s.app, s.col = app, DEVC["fm"]
        s.t, s.page, s.sub = 0, "TRIG", 1
        s.sel = [0] * 6
        s.held, s.edited, s.kmode = None, False, False
        s.shown = {}
        r = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(3))
        s.tb = []
        for i in range(6):
            b = Btn("", fs="10sp")
            b.bind(on_release=lambda b, i=i: s.pick_track(i))
            r.add_widget(b)
            s.tb.append(b)
        s.add_widget(r)
        s.encrow = BoxLayout(size_hint_y=None, height=dp(88), spacing=dp(2))
        s.add_widget(s.encrow)
        r = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(3))
        s.pb = {}
        for p in s.PAGES:
            b = Btn(p, fs="12sp")
            b.bind(on_release=lambda b, p=p: s.pick_page(p))
            r.add_widget(b)
            s.pb[p] = b
        s.sw_keys = Sw("KEYS", 0, s.set_keys, s.col, size_hint_x=.7)
        s.sw_rec = Sw("REC", 0, lambda v: app.eng.post(s._rec, v), s.col, size_hint_x=.7)
        s.sw_mute = Sw("MUTE", 0, lambda v: app.eng.post(app.eng.set_mute, s.t, v), s.col, size_hint_x=.7)
        clr = Btn("CLR", fs="11sp", size_hint_x=.7)
        clr.bind(on_release=s.clear)
        for w in (s.sw_keys, s.sw_rec, s.sw_mute, clr):
            r.add_widget(w)
        s.add_widget(r)
        s.kg = GridLayout(cols=8, spacing=dp(3))
        s.keys = [Key(i, s.key_down, s.key_up) for i in range(16)]
        for k in s.keys:
            s.kg.add_widget(k)
        s.add_widget(s.kg)
        s.patrow = PatRow(app, "fm", s.col)
        s.add_widget(s.patrow)
        s.rebuild()

    def _rec(s, v):
        s.app.eng.fm.rec = bool(v > .5)

    # --- состояние
    @property
    def pagekey(s):
        return "SRC" + str(s.sub) if s.page == "SRC" else s.page

    def trk(s):
        e = s.app.eng
        return e.fm.pat[e.fm.cp][s.t]

    def val(s, key):
        e = s.app.eng
        if s.page == "TRIG":
            tr, i = s.trk(), s.sel[s.t]
            if key == "note":
                return (tr["note"][i] - 24) / 72.0
            if key == "vel":
                return (tr["vel"][i] - 1) / 126.0
            if key == "prob":
                return tr["prob"][i] / 100.0
            if key == "nud":
                return tr["nud"][i] / 100.0 + .5
            if key == "swing":
                return e.M["swing"]
        elif s.held is not None:
            pl = s.trk()["pl"][s.held]
            if pl and key in pl:
                return pl[key]
        return e.fm.P[s.t][key]

    def rebuild(s):
        s.encrow.clear_widgets()
        for spec in E.FM_PAGES[s.pagekey]:
            key = spec[0]
            s.encrow.add_widget(mk_ctl(spec, s.val(key), lambda v, sp=spec: s.on_ctl(sp, v), s.col))
        for p, b in s.pb.items():
            b.setcol(s.col if p == s.page else PANEL2, (0, 0, 0, 1) if p == s.page else TXT)
        s.refresh_tracks()

    def refresh_tracks(s):
        e = s.app.eng
        for i, b in enumerate(s.tb):
            m = E.MACH[min(5, int(e.fm.P[i]["mach"] * 6))]
            b.text = f"T{i + 1}\n{m}" + ("  x" if e.fm.mute[i] else "")
            b.setcol(s.col if i == s.t else (PANEL if e.fm.mute[i] else PANEL2),
                     (0, 0, 0, 1) if i == s.t else TXT)
        s.sw_mute.set(1.0 if e.fm.mute[s.t] else 0.0, notify=False)

    # --- события
    def pick_track(s, i):
        s.t = i
        s.held = None
        s.rebuild()
        s.app.oled.show("FM", f"TRACK {i + 1}", E.MACH[min(5, int(s.app.eng.fm.P[i]["mach"] * 6))])

    def pick_page(s, p):
        if p == "SRC" and s.page == "SRC":
            s.sub = 3 - s.sub
        s.page = p
        s.rebuild()
        s.app.oled.show("FM · T%d" % (s.t + 1), s.pagekey, "")

    def set_keys(s, v):
        s.kmode = v > .5
        s.shown = {}

    def on_ctl(s, spec, v):
        key, label, dflt, kind, fmt = spec
        e, app = s.app.eng, s.app
        txt = fmt(v)
        pre = f"FM T{s.t + 1}"
        if s.page == "TRIG":
            i = s.sel[s.t]
            if key == "plen":
                e.post(e.set_param, "fm", s.t, "plen", v)
            elif key == "swing":
                e.post(e.set_param, "mst", 0, "swing", v)
            else:
                conv = {"note": 24 + int(round(v * 72)), "vel": 1 + int(round(v * 126)),
                        "prob": int(round(v * 100)), "nud": int(round((v - .5) * 100))}[key]
                e.post(e.set_step, "fm", s.t, i, key, conv)
            pre += f" S{i + 1}"
        elif s.held is not None:
            e.post(e.set_plock, "fm", s.t, s.held, key, v)
            s.edited = True
            pre += f" P-LOCK S{s.held + 1}"
        else:
            e.post(e.set_param, "fm", s.t, key, v)
            if key == "mach":
                e.post(lambda: None)
                s.shown = {}
                Clock.schedule_once(lambda dt: s.refresh_tracks(), .1)
        app.oled.show(pre, f"{label} {txt}", s.pagekey, v)

    def key_down(s, i):
        e = s.app.eng
        if s.kmode:
            note = 48 + i
            e.post(e.audition_fm, s.t, note)
            s.app.oled.show(f"FM T{s.t + 1} KEYS", E.note_name(note), "REC" if e.fm.rec else "")
            return
        s.held, s.edited = i, False
        s.sel[s.t] = i
        s.rebuild()

    def key_up(s, i):
        if s.kmode or s.held != i:
            return
        if not s.edited:
            tr = s.trk()
            e = s.app.eng
            e.post(e.set_step, "fm", s.t, i, "on", 0 if tr["on"][i] else 1)
        s.held = None
        s.rebuild()

    def clear(s, *a):
        e = s.app.eng
        if s.held is not None:
            e.post(e.clear_plock, "fm", s.t, s.held)
            s.app.oled.show(f"FM T{s.t + 1}", "LOCKS CLR", f"step {s.held + 1}")
        else:
            e.post(e.clear_pattern, "fm", s.t)
            s.app.oled.show(f"FM T{s.t + 1}", "TRACK CLR", "")

    def poll(s):
        e = s.app.eng
        tr = s.trk()
        cur = e.fm.cur[s.t] if e.playing else -1
        for i, k in enumerate(s.keys):
            if s.kmode:
                st = ("k", i % 12 in (1, 3, 6, 8, 10))
                if s.shown.get(i) != st:
                    s.shown[i] = st
                    k.paint((.1, .1, .12, 1) if st[1] else (.8, .8, .82, 1))
                continue
            st = (tr["on"][i], i == cur, i == s.sel[s.t], tr["pl"][i] is not None, s.col)
            if s.shown.get(i) != st:
                s.shown[i] = st
                base = s.col if st[0] else PANEL2
                if i % 4 == 0 and not st[0]:
                    base = (.2, .21, .25, 1)
                if st[1]:
                    base = (1, 1, 1, 1)
                k_led = (1, .9, .3, 1) if st[3] else ((.9, .9, .95, 1) if st[2] else None)
                k.paint(base, k_led)
        s.patrow.poll()

    def status(s):
        e = s.app.eng
        return f"FM T{s.t + 1}", E.MACH[min(5, int(e.fm.P[s.t]["mach"] * 6))], f"PAT {e.fm.cp + 1} · {s.pagekey}"


class PatRow(BoxLayout):
    """Ряд кнопок паттернов 1-8 (смена на границе такта) + копирование в следующий."""

    def __init__(s, app, dev, col):
        super().__init__(size_hint_y=None, height=dp(34), spacing=dp(3))
        s.app, s.dev, s.col = app, dev, col
        s.b = []
        for p in range(8):
            b = Btn(str(p + 1), fs="12sp")
            b.bind(on_release=lambda b, p=p: s.pick(p))
            s.add_widget(b)
            s.b.append(b)
        c = Btn("COPY", fs="10sp", size_hint_x=1.5)
        c.bind(on_release=s.copy)
        s.add_widget(c)
        s.last = None

    def d(s):
        return getattr(s.app.eng, s.dev)

    def pick(s, p):
        e = s.app.eng
        e.post(e.select_pattern, s.dev, p)
        s.app.oled.show(s.dev.upper(), f"PATTERN {p + 1}", "queued at bar" if e.playing else "")

    def copy(self, *a):
        e = self.app.eng
        a, b = self.d().cp, (self.d().cp + 1) % 8
        e.post(e.copy_pattern, self.dev, a, b)
        e.post(e.select_pattern, self.dev, b)
        self.app.oled.show(self.dev.upper(), f"COPY {a + 1}>{b + 1}", "")

    def poll(s):
        d = s.d()
        st = (d.cp, d.pend)
        if st != s.last:
            s.last = st
            for p, b in enumerate(s.b):
                if p == d.cp:
                    b.setcol(s.col, (0, 0, 0, 1))
                elif p == d.pend:
                    b.setcol((.95, .8, .3, 1), (0, 0, 0, 1))
                else:
                    b.setcol(PANEL2)


# ---------------------------------------------------------------- сэмплер-панель (Volca Sample 2)
class SmpPanel(BoxLayout):
    def __init__(s, app):
        super().__init__(orientation="vertical", spacing=dp(4))
        s.app, s.col = app, DEVC["smp"]
        s.part = 0
        s.held, s.edited = None, False
        s.shown = {}
        r = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(3))
        pv, nx = Btn("<", fs="14sp", size_hint_x=.35), Btn(">", fs="14sp", size_hint_x=.35)
        pv.bind(on_release=lambda *a: s.slot_step(-1))
        nx.bind(on_release=lambda *a: s.slot_step(1))
        s.slot_l = Label(text="", font_size="12sp", color=s.col, size_hint_x=1.5)
        r.add_widget(pv)
        r.add_widget(s.slot_l)
        r.add_widget(nx)
        for nm, fn in (("LOAD", s.load), ("REC", s.rec), ("RSMP", s.rsmp), ("DEL", s.delete)):
            b = Btn(nm, fs="11sp")
            b.bind(on_release=fn)
            r.add_widget(b)
        s.add_widget(r)
        mid = BoxLayout(spacing=dp(6))
        left = BoxLayout(orientation="vertical", spacing=dp(4), size_hint_x=.44)
        s.kg = GridLayout(cols=4, spacing=dp(3))
        s.keys = [Key(i, s.key_down, s.key_up) for i in range(16)]
        for k in s.keys:
            s.kg.add_widget(k)
        left.add_widget(s.kg)
        pg = GridLayout(cols=5, spacing=dp(3), size_hint_y=None, height=dp(78))
        s.pbs = []
        for i in range(10):
            b = Btn(str(i + 1), fs="12sp")
            b.bind(on_release=lambda b, i=i: s.pick_part(i))
            pg.add_widget(b)
            s.pbs.append(b)
        left.add_widget(pg)
        mid.add_widget(left)
        right = BoxLayout(orientation="vertical", spacing=dp(2), size_hint_x=.56)
        s.fcol = BoxLayout(orientation="vertical")
        right.add_widget(s.fcol)
        s.swrow = GridLayout(cols=5, size_hint_y=None, height=dp(52))
        right.add_widget(s.swrow)
        mid.add_widget(right)
        s.add_widget(mid)
        s.patrow = PatRow(app, "smp", s.col)
        s.add_widget(s.patrow)
        s.rebuild()

    def trk(s):
        e = s.app.eng
        return e.smp.pat[e.smp.cp][s.part]

    def val(s, key):
        e = s.app.eng
        if s.held is not None:
            pl = s.trk()["pl"][s.held]
            if pl and key in pl:
                return pl[key]
        return e.smp.P[s.part][key]

    def rebuild(s):
        s.fcol.clear_widgets()
        for spec in E.SMP_SPECS:
            s.fcol.add_widget(Fader(spec[1], s.val(spec[0]), lambda v, sp=spec: s.on_ctl(sp, v), s.col,
                                    horiz=True, dflt=spec[2]))
        s.swrow.clear_widgets()
        for key, label in E.SMP_SW + [("mute", "MUTE")]:
            spec = (key, label, 0, "s", lambda v: "ON" if v > .5 else "OFF")
            s.swrow.add_widget(Sw(label, s.val(key), lambda v, sp=spec: s.on_ctl(sp, v), s.col))
        for i, b in enumerate(s.pbs):
            b.setcol(s.col if i == s.part else PANEL2, (0, 0, 0, 1) if i == s.part else TXT)
        s.slot_label()

    def slot_label(s):
        e = s.app.eng
        sl = int(e.smp.P[s.part]["slot"])
        nm = e.smp.slots[sl][0] if e.smp.slots[sl] else "(empty)"
        s.slot_l.text = f"PART {s.part + 1}  SLOT {sl:02d}  {nm[:12]}"

    def pick_part(s, i):
        s.part, s.held = i, None
        s.rebuild()
        s.app.oled.show("SMP", f"PART {i + 1}", s.slot_l.text)

    def slot_step(s, d):
        e = s.app.eng
        sl = (int(e.smp.P[s.part]["slot"]) + d) % 100
        e.post(e.set_param, "smp", s.part, "slot", sl)
        e.smp.P[s.part]["slot"] = sl  # для мгновенной подписи; движок получит то же значение
        s.slot_label()
        e.post(e.audition_smp, s.part)
        s.app.oled.show("SMP", f"SLOT {sl:02d}", e.smp.slots[sl][0] if e.smp.slots[sl] else "(empty)")

    def cur_slot(s):
        return int(s.app.eng.smp.P[s.part]["slot"])

    def load(s, *a):
        s.app.open_browser(s.cur_slot())

    def rec(s, *a):
        s.app.rec_mic(s.cur_slot())

    def rsmp(s, *a):
        s.app.rec_resample(s.cur_slot())

    def delete(s, *a):
        e, sl = s.app.eng, s.cur_slot()
        e.post(e.clear_slot, sl)
        s.app.delete_slot_file(sl)
        s.app.oled.show("SMP", f"SLOT {sl:02d}", "cleared")

    def on_ctl(s, spec, v):
        key, label, d, kind, fmt = spec
        e = s.app.eng
        pre = f"SMP P{s.part + 1}"
        if s.held is not None:
            e.post(e.set_plock, "smp", s.part, s.held, key, v)
            s.edited = True
            pre += f" MOTION S{s.held + 1}"
        else:
            e.post(e.set_param, "smp", s.part, key, v)
        s.app.oled.show(pre, f"{label} {fmt(v)}", "", v if kind == "c" else None)

    def key_down(s, i):
        s.held, s.edited = i, False
        s.rebuild()

    def key_up(s, i):
        if s.held != i:
            return
        e = s.app.eng
        if not s.edited:
            e.post(e.set_step, "smp", s.part, i, "on", 0 if s.trk()["on"][i] else 1)
        s.held = None
        s.rebuild()

    def poll(s):
        e = s.app.eng
        tr = s.trk()
        cur = e.smp.cur if e.playing else -1
        for i, k in enumerate(s.keys):
            st = (tr["on"][i], i == cur, tr["pl"][i] is not None)
            if s.shown.get(i) != st:
                s.shown[i] = st
                base = s.col if st[0] else PANEL2
                if i % 4 == 0 and not st[0]:
                    base = (.2, .21, .25, 1)
                if st[1]:
                    base = (1, 1, 1, 1)
                k.paint(base, (1, .9, .3, 1) if st[2] else None)
        s.patrow.poll()

    def status(s):
        return "SMP", f"PART {s.part + 1}", f"PAT {s.app.eng.smp.cp + 1}"


# ---------------------------------------------------------------- Super Saw
class SawPanel(BoxLayout):
    def __init__(s, app):
        super().__init__(orientation="vertical", spacing=dp(4))
        s.app, s.col = app, DEVC["saw"]
        e = app.eng
        P = e.saw.P
        r = BoxLayout(size_hint_y=None, height=dp(56), spacing=dp(3))
        for key, label, d in E.SAW_SW:
            spec = (key, label, d, "s", lambda v: "ON" if v > .5 else "OFF")
            r.add_widget(Sw(label, P[key], lambda v, sp=spec: s.on_ctl(sp, v), s.col))
        for spec in E.SAW_DISC:
            r.add_widget(Sel(spec[1], P[spec[0]], N_OF[spec[0]], spec[4],
                             lambda v, sp=spec: s.on_ctl(sp, v), s.col))
        s.add_widget(r)
        fr = BoxLayout(spacing=dp(2), size_hint_y=.9)
        for spec in E.SAW_SPECS:
            fr.add_widget(Fader(spec[1], P[spec[0]], lambda v, sp=spec: s.on_ctl(sp, v), s.col, dflt=spec[2]))
        s.add_widget(fr)
        s.cols = []
        for row in range(2):
            g = GridLayout(cols=8, spacing=dp(2))
            for c in range(8):
                i = row * 8 + c
                col = BoxLayout(orientation="vertical", spacing=dp(2))
                st = Strip(lambda n, i=i: s.set_note(i, n), s.col, size_hint_y=2)
                kk = [Key(i, lambda x: None, lambda x, f=f, i=i: s.toggle(f, i), size_hint_y=.8) for f in ("on", "acc", "sld")]
                col.add_widget(st)
                for k in kk:
                    col.add_widget(k)
                g.add_widget(col)
                s.cols.append((st, kk))
            s.add_widget(g)
        s.patrow = PatRow(app, "saw", s.col)
        s.add_widget(s.patrow)
        s.shown = {}

    def trk(s):
        e = s.app.eng
        return e.saw.pat[e.saw.cp]

    def on_ctl(s, spec, v):
        key, label, d, kind, fmt = spec
        e = s.app.eng
        e.post(e.set_param, "saw", 0, key, v)
        s.app.oled.show("SUPERSAW", f"{label} {fmt(v)}", "", v if kind == "c" else None)

    def set_note(s, i, n):
        e = s.app.eng
        e.post(e.set_step, "saw", 0, i, "note", n)
        e.post(e.audition_saw, n)
        s.app.oled.show("SUPERSAW", f"STEP {i + 1}  {E.note_name(36 + n)}", "", n / 24.0)

    def toggle(s, f, i):
        e = s.app.eng
        e.post(e.set_step, "saw", 0, i, f, 0 if s.trk()[f][i] else 1)

    def poll(s):
        e = s.app.eng
        tr = s.trk()
        cur = e.saw.cur if e.playing else -1
        for i, (st, kk) in enumerate(s.cols):
            sig = (tr["on"][i], tr["acc"][i], tr["sld"][i], i == cur, tr["note"][i])
            if s.shown.get(i) != sig:
                s.shown[i] = sig
                st.setn(tr["note"][i], i == cur)
                for k, f, c in zip(kk, ("on", "acc", "sld"), (s.col, (1, .55, .35, 1), (.4, .85, .95, 1))):
                    k.paint(c if tr[f][i] else (PANEL2 if i != cur else (.3, .31, .36, 1)))
        s.patrow.poll()

    def status(s):
        return "SUPERSAW", "READY", f"PAT {s.app.eng.saw.cp + 1}"


# ---------------------------------------------------------------- кривой мастер-пульт
class Console(FloatLayout):
    ROW1 = ["lvl_fm", "lvl_smp", "lvl_saw", "rev", "dly", "dfb", "dtime", "rsize"]
    ROW2 = ["drive", "sag", "pwr", "duck", "pump", "brev", "bdly"]
    ANG1 = [-9, 6, -5, 11, -7, 4, -12, 8]
    ANG2 = [7, -10, 5, -6, 12, -8, 4]
    DY1 = [0, .03, -.01, .045, 0, .02, -.02, .035]
    DY2 = [.02, 0, .045, -.01, .03, 0, .02]
    DX1 = [0, .004, -.004, .006, 0, -.005, .004, 0]
    DX2 = [.01, 0, .005, -.006, .004, 0, .008]

    def __init__(s, app, **kw):
        super().__init__(**kw)
        spec = {sp[0]: sp for sp in E.MST_SPECS}
        e = app.eng
        col = (.88, .72, .35, 1)
        for row, (keys, angs, dys, dxs, y0) in enumerate(((s.ROW1, s.ANG1, s.DY1, s.DX1, .52),
                                                           (s.ROW2, s.ANG2, s.DY2, s.DX2, .02))):
            n = len(keys)
            for i, k in enumerate(keys):
                sp = spec[k]
                cb = lambda v, sp=sp: s.on_ctl(app, sp, v)
                kw_ = dict(size_hint=(1.0 / 8 - .004, .46),
                           pos_hint={"x": i / 8 + dxs[i], "y": y0 + dys[i]})
                if sp[3] == "d":
                    w = Sel(sp[1], e.M[k], N_OF[k], sp[4], cb, col, angle=angs[i], **kw_)
                else:
                    w = Fader(sp[1], e.M[k], cb, col, angle=angs[i], dflt=sp[2], **kw_)
                s.add_widget(w)

    def on_ctl(s, app, sp, v):
        key, label, d, kind, fmt = sp
        app.eng.post(app.eng.set_param, "mst", 0, key, v)
        app.oled.show("MASTER", f"{label} {fmt(v)}", "", v if kind == "c" else None)


# ---------------------------------------------------------------- приложение
class GlukofonApp(App):
    def build(s):
        Window.clearcolor = BG
        s.eng = E.Engine()
        s.load_project()
        s.dev = "fm"
        root = FloatLayout()
        s.root_fl = root
        main = BoxLayout(orientation="vertical", padding=(dp(5), dp(4)), spacing=dp(4))
        top = BoxLayout(size_hint_y=None, height=dp(100), spacing=dp(6))
        s.oled = Oled(size_hint_x=.66)
        right = BoxLayout(orientation="vertical", spacing=dp(2))
        s.play = Sw("PLAY", 0, s.toggle, (.9, .35, .3, 1), size_hint_y=1.3)
        s.bpm = Fader("BPM", s.eng.M["bpm"], s.set_bpm, (.88, .72, .35, 1), horiz=True, size_hint_y=.8)
        right.add_widget(s.play)
        right.add_widget(s.bpm)
        top.add_widget(s.oled)
        top.add_widget(right)
        main.add_widget(top)
        tabs = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(4))
        s.tabs = {}
        for d, nm in (("fm", "FM · CYCLES"), ("smp", "SAMPLE · 2"), ("saw", "SUPER SAW")):
            b = Btn(nm, fs="12sp")
            b.bind(on_release=lambda b, d=d: s.show(d))
            tabs.add_widget(b)
            s.tabs[d] = b
        main.add_widget(tabs)
        s.holder = BoxLayout()
        main.add_widget(s.holder)
        s.panels = {"fm": FMPanel(s), "smp": SmpPanel(s), "saw": SawPanel(s)}
        s.console = Console(s, size_hint_y=None, height=dp(206))
        main.add_widget(s.console)
        root.add_widget(main)
        s.browser = None
        s.show("fm")
        s.recording = False
        Clock.schedule_interval(s.tick, 1 / 20)
        Clock.schedule_interval(s.save_project, 30)
        threading.Thread(target=audio_loop, args=(s.eng,), daemon=True).start()
        return root

    def on_start(s):
        try:
            from android.permissions import request_permissions
            request_permissions(["android.permission.RECORD_AUDIO",
                                 "android.permission.READ_EXTERNAL_STORAGE",
                                 "android.permission.READ_MEDIA_AUDIO"])
        except Exception:
            pass

    def show(s, d):
        s.dev = d
        s.holder.clear_widgets()
        s.holder.add_widget(s.panels[d])
        for k, b in s.tabs.items():
            b.setcol(DEVC[k] if k == d else PANEL2, (0, 0, 0, 1) if k == d else TXT)

    def toggle(s, v):
        e = s.eng
        e.post(e.start if v > .5 else e.stop)
        s.oled.show("TRANSPORT", "PLAY" if v > .5 else "STOP", "")

    def set_bpm(s, v):
        e = s.eng
        e.post(e.set_param, "mst", 0, "bpm", v)
        s.oled.show("TEMPO", f"{int(70 + v * 230)} BPM", "", v)

    def tick(s, dt):
        e = s.eng
        s.oled.step(dt)
        p = s.panels[s.dev]
        p.poll()
        a, b, c = p.status()
        s.oled.idle(a, b, f"{c}   {int(70 + e.M['bpm'] * 230)}BPM  CPU {int(e.load * 100)}%  PWR {int(e.V * 100)}%"
                    + (f"  ECO{e.eco}" if e.eco else ""))

    # --- файлы и сэмплы
    def roots(s):
        out = []
        base = os.path.join(s.user_data_dir, "samples")
        os.makedirs(os.path.join(base, "rec"), exist_ok=True)
        out.append(("APP", base))
        for nm, p in (("MUSIC", "/storage/emulated/0/Music"), ("DOWNLOAD", "/storage/emulated/0/Download"),
                      ("GLUKOFON", "/storage/emulated/0/Glukofon"), ("SD", "/sdcard")):
            if os.path.isdir(p):
                out.append((nm, p))
        return out

    def open_browser(s, slot):
        s.close_browser()
        s.browser = Browser(s, slot, size_hint=(1, 1))
        s.root_fl.add_widget(s.browser)

    def close_browser(s):
        if s.browser is not None:
            s.root_fl.remove_widget(s.browser)
            s.browser = None

    def load_file(s, slot, path):
        try:
            a = E.load_wav(path)
        except Exception as ex:
            s.oled.show("LOAD FAIL", str(ex)[:24], os.path.basename(path)[:28])
            return
        name = os.path.splitext(os.path.basename(path))[0][:16]
        s.put_slot(slot, name, a)
        s.close_browser()
        s.oled.show("LOADED", f"SLOT {slot:02d}", name)

    def put_slot(s, slot, name, a):
        s.eng.post(s.eng.set_slot, slot, name, a)
        s.save_slot_file(slot, name, a)
        pan = s.panels.get("smp")
        if pan:
            Clock.schedule_once(lambda dt: pan.slot_label(), .2)

    def _slotdir(s):
        d = os.path.join(s.user_data_dir, "slots")
        os.makedirs(d, exist_ok=True)
        return d

    def save_slot_file(s, slot, name, a):
        try:
            s.delete_slot_file(slot)
            pk = max(1e-6, float(np.max(np.abs(a))))
            E.save_wav(os.path.join(s._slotdir(), f"{slot:02d}__{name}.wav"), a / pk * .9)
        except Exception as ex:
            print("save slot:", ex)

    def delete_slot_file(s, slot):
        for f in glob.glob(os.path.join(s._slotdir(), f"{slot:02d}__*.wav")):
            try:
                os.remove(f)
            except OSError:
                pass

    def rec_mic(s, slot):
        if s.recording:
            return
        s.recording = True
        s.oled.show("SAMPLE", "REC 3s...", f"SLOT {slot:02d}")
        threading.Thread(target=s._rec_thread, args=(slot,), daemon=True).start()

    def _rec_thread(s, slot):
        try:
            a = record_mic(3.0)
            name = f"mic{slot:02d}"
            msg = ("MIC OK", f"SLOT {slot:02d}")
            Clock.schedule_once(lambda dt: s._rec_done(slot, name, a, msg))
        except Exception as ex:
            m = ("MIC FAIL", str(ex)[:26])
            Clock.schedule_once(lambda dt: s._rec_done(slot, None, None, m))

    def _rec_done(s, slot, name, a, msg):
        s.recording = False
        if a is not None:
            s.put_slot(slot, name, a)
            try:
                E.save_wav(os.path.join(s.user_data_dir, "samples", "rec", name + ".wav"), a)
            except Exception:
                pass
        s.oled.show("SAMPLE", msg[0], msg[1])

    def rec_resample(s, slot):
        a = s.eng.call(s.eng.capture, 4.0)
        s.put_slot(slot, f"rsmp{slot:02d}", a)
        s.oled.show("SAMPLE", "RESAMPLE 4s", f"SLOT {slot:02d}")

    # --- сохранение проекта
    def _p(s, name):
        os.makedirs(s.user_data_dir, exist_ok=True)
        return os.path.join(s.user_data_dir, name)

    def save_project(s, *a):
        try:
            with open(s._p("project.json"), "w") as f:
                json.dump(s.eng.snapshot(), f)
        except Exception as ex:
            print("save:", ex)

    def load_project(s):
        try:
            with open(s._p("project.json")) as f:
                s.eng.load_state(json.load(f))
        except Exception as ex:
            print("load:", ex)
        try:
            for f in sorted(glob.glob(os.path.join(s._slotdir(), "*__*.wav"))):
                b = os.path.basename(f)
                slot = int(b[:2])
                s.eng.set_slot(slot, b[4:-4], E.load_wav(f))
        except Exception as ex:
            print("slots:", ex)

    def on_pause(s):
        s.save_project()
        return True

    def on_stop(s):
        s.save_project()
        s.eng.alive = False


if __name__ == "__main__":
    GlukofonApp().run()
