"""ГЛЮКОФОН — лёгкий UI трёх железяк.
Кнопки + тумблеры, общий OLED текущего параметра, кривой мастер-пульт.
Без крутилок-вкл/выкл и тяжёлой графики.
"""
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

from engine import (BLK, Engine, KIND, NSTEP, NPAT, NOTE_NAMES, SCALES, SR, TRACKS, pct, _ms, _hz)

# ---------------------------------------------------------------- цвета (минимально)
BG = (.05, .055, .07, 1)
PANEL = (.12, .13, .16, 1)
PANEL2 = (.17, .18, .22, 1)
TXT = (.88, .9, .93, 1)
MUTED = (.5, .53, .6, 1)
ACC = (.4, .75, .95, 1)
AMBER = (.95, .72, .28, 1)
DIM = (.22, .23, .28, 1)
OLED = (.08, .12, .1, 1)
TCOL = [(.4, .65, .9, 1), (.5, .8, .5, 1), (.9, .7, .35, 1),
        (.75, .55, .85, 1), (.4, .8, .75, 1), (.85, .8, .4, 1)]


def lighten(c, k):
    return (c[0] + (1 - c[0]) * k, c[1] + (1 - c[1]) * k, c[2] + (1 - c[2]) * k, 1)


# ---------------------------------------------------------------- звук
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
        tr = AT(3, SR, 12, 2, max(mn, BLK * 4 * 4), 1)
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


# ---------------------------------------------------------------- виджеты
class Btn(Button):
    def __init__(s, text="", col=PANEL2, fs="13sp", **kw):
        super().__init__(text=text, background_normal="", background_down="",
                         background_color=col, color=TXT, font_size=fs, **kw)
        s.col = col

    def on_state(s, w, st):
        s.background_color = lighten(s.col, .22) if st == "down" else s.col

    def setcol(s, c):
        s.col = c
        s.background_color = c


class Toggle(Btn):
    """Тумблер вкл/выкл без крутилки."""
    def __init__(s, text, d, key, col=PANEL2, **kw):
        super().__init__(text=text, col=col, **kw)
        s.d, s.key = d, key
        s.refresh()
        s.bind(on_release=s.flip)

    def flip(s, *a):
        s.d[s.key] = 0.0 if s.d[s.key] > 0.5 else 1.0
        s.refresh()

    def refresh(s):
        on = s.d[s.key] > 0.5
        s.setcol(ACC if on else PANEL2)
        s.color = (0, 0, 0, 1) if on else TXT


class StepBtn(Btn):
    """Кнопка параметра: тап = выбрать для OLED, удержание/свайп = изменить."""
    def __init__(s, d, key, label, fmt, dflt, col, oled_cb, **kw):
        super().__init__(text=label, col=col, fs="12sp", **kw)
        s.d, s.key, s.name, s.fmt, s.dflt = d, key, label, fmt, dflt
        s.col0 = col
        s.oled_cb = oled_cb
        s._y0 = 0
        s.bind(on_press=s._down)

    def _down(s, *a):
        s.oled_cb(s)
        s._y0 = None

    def on_touch_down(s, touch):
        if s.collide_point(*touch.pos):
            touch.grab(s)
            s._y0 = touch.y
            s.oled_cb(s)
            return True
        return False

    def on_touch_move(s, touch):
        if touch.grab_current is s and s._y0 is not None:
            dy = (touch.y - s._y0) / dp(120)
            s.d[s.key] = max(0.0, min(1.0, s.d[s.key] + dy))
            s._y0 = touch.y
            s.oled_cb(s)
            return True

    def on_touch_up(s, touch):
        if touch.grab_current is s:
            touch.ungrab(s)
            if touch.is_double_tap:
                s.d[s.key] = s.dflt
                s.oled_cb(s)
            return True


class OLED(Label):
    """Общий OLED-экран текущего параметра."""
    def __init__(s, **kw):
        super().__init__(text="—", color=(.55, .95, .65, 1), font_size="16sp",
                         bold=True, halign="center", valign="middle", **kw)
        s.bind(size=lambda *a: setattr(s, "text_size", s.size))
        with s.canvas.before:
            Color(*OLED)
            s.bg = Rectangle(pos=s.pos, size=s.size)
        s.bind(pos=s._upd, size=s._upd)

    def _upd(s, *a):
        s.bg.pos = s.pos
        s.bg.size = s.size

    def show(s, name, val_str):
        s.text = f"{name}\n{val_str}"


class StepGrid(Widget):
    """Компактная 4x4 сетка шагов."""
    def __init__(s, on_info, on_audition, **kw):
        super().__init__(**kw)
        s.on_info, s.on_audition = on_info, on_audition
        s.mode = 0  # 0=gate 1=note 2=accent
        s.g, s.n = [0] * NSTEP, [0] * NSTEP
        s.kind, s.L, s.col, s.head = "fm", NSTEP, ACC, -1
        s.lo, s.hi = -12, 24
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
        s.lo, s.hi = (-12, 24) if kind in ("fm", "saw") else (0, 7)
        s.layout()

    def layout(s, *a):
        cw, ch = s.width / 4, s.height / 4
        for i, (c1, r1, c2, r2) in enumerate(s.cells):
            r, c = divmod(i, 4)
            r1.pos = (s.x + c * cw + 1.5, s.top - (r + 1) * ch + 1.5)
            r1.size = (cw - 3, ch - 3)
            s.paint(i)

    def paint(s, i):
        c1, r1, c2, r2 = s.cells[i]
        st = s.g[i]
        if i >= s.L:
            col = (.07, .075, .09, 1)
        elif st == 0:
            col = (.16, .17, .2, 1) if (i // 4) % 2 == 0 else (.13, .14, .17, 1)
        elif st == 1:
            col = s.col
        else:
            col = lighten(s.col, .45)
        if i == s.head and i < s.L:
            col = lighten(col, .55)
        c1.rgba = col
        if st and i < s.L:
            fr = (s.n[i] - s.lo) / float(max(1, s.hi - s.lo))
            fr = max(0.0, min(1.0, fr))
            h = r1.size[1]
            c2.rgba = (0, 0, 0, .45)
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
        c = min(3, max(0, int((x - s.x) / (s.width / 4))))
        r = min(3, max(0, int((s.top - y) / (s.height / 4))))
        return r * 4 + c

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
            d = int((touch.y - touch.ud["y0"]) / dp(10))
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


# ---------------------------------------------------------------- страницы
class SeqPage(BoxLayout):
    def __init__(s, app):
        super().__init__(orientation="vertical", spacing=dp(3))
        s.app = app
        # паттерны
        r1 = BoxLayout(size_hint_y=None, height=dp(34), spacing=dp(2))
        s.pb = []
        for p in range(NPAT):
            b = Btn(str(p + 1), fs="12sp")
            b.bind(on_release=lambda b, p=p: s.pick(p))
            r1.add_widget(b)
            s.pb.append(b)
        s.chain_b = Btn("ЦЕПЬ-", size_hint_x=None, width=dp(58), fs="11sp")
        s.chain_b.bind(on_release=s.cycle_chain)
        r1.add_widget(s.chain_b)
        s.add_widget(r1)

        r2 = BoxLayout(size_hint_y=None, height=dp(32), spacing=dp(2))
        s.ton_b = Btn("", fs="12sp")
        s.sc_b = Btn("", fs="12sp")
        s.mode_b = Btn("", fs="12sp")
        s.ton_b.bind(on_release=s.next_tonic)
        s.sc_b.bind(on_release=s.next_scale)
        s.mode_b.bind(on_release=s.next_mode)
        for b in (s.ton_b, s.sc_b, s.mode_b):
            r2.add_widget(b)
        s.add_widget(r2)

        s.info = Label(text="", size_hint_y=None, height=dp(18), font_size="11sp", color=MUTED)
        s.add_widget(s.info)
        s.grid = StepGrid(s.show_info, s.audition)
        s.add_widget(s.grid)

        r3 = BoxLayout(size_hint_y=None, height=dp(34), spacing=dp(2))
        for txt, fn in (("РАНД", s.rand), ("ПУСТО", s.clear),
                        ("<", lambda *a: s.shift(-1)), (">", lambda *a: s.shift(1))):
            b = Btn(txt, fs="12sp")
            b.bind(on_release=fn)
            r3.add_widget(b)
        s.add_widget(r3)

    def cur(s):
        return s.app.t

    def bind_track(s):
        a = s.app
        e = a.eng
        t = s.cur()
        kind = KIND[t]
        L = max(1, int(round(e.sq[t]["len"] * (NSTEP - 1))) + 1)
        g, n = e.lane_data(t)
        s.grid.bind_data(g, n, kind, L, TCOL[t])
        s.grid.set_head(-1)
        s.refresh_buttons()
        s.refresh_pat()

    def reload(s):
        t = s.cur()
        e = s.app.eng
        L = max(1, int(round(e.sq[t]["len"] * (NSTEP - 1))) + 1)
        g, n = e.lane_data(t)
        s.grid.bind_data(g, n, KIND[t], L, TCOL[t])
        s.refresh_pat()

    def refresh_buttons(s):
        e = s.app.eng
        t = s.cur()
        s.ton_b.text = f"ТОН {NOTE_NAMES[e.tonic]}"
        s.sc_b.text = SCALES[e.scale][0]
        mn = {"fm": "НОТА", "samp": "СЛОТ", "saw": "НОТА"}[KIND[t]]
        s.mode_b.text = ["ГЕЙТ", mn, "АКЦ"][s.grid.mode]
        s.chain_b.text = "ЦЕПЬ" + ["-", ">>", "?"][e.chain]

    def refresh_pat(s):
        e = s.app.eng
        for p, b in enumerate(s.pb):
            if p == e.cp:
                b.setcol(ACC)
                b.color = (0, 0, 0, 1)
            elif p == e.pending:
                b.setcol(AMBER)
                b.color = (0, 0, 0, 1)
            else:
                b.setcol(PANEL2 if e.nonempty(p) else PANEL)
                b.color = TXT

    def update_head(s):
        a = s.app
        h = a.eng.cur[a.t] if a.eng.playing else -1
        if h != s.grid.head:
            s.grid.set_head(h)

    def pick(s, p):
        s.app.eng.set_pattern(p)
        s.reload()

    def cycle_chain(s, *a):
        e = s.app.eng
        e.chain = (e.chain + 1) % 3
        s.refresh_buttons()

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
        s.app.eng.randomize(s.cur())
        s.reload()

    def clear(s, *a):
        s.app.eng.clear_lane(s.cur())
        s.reload()

    def shift(s, d):
        s.app.eng.shift_lane(s.cur(), d)
        s.reload()

    def audition(s, i):
        t = s.cur()
        nv = s.grid.n[i] if i >= 0 else 0
        s.app.eng.audition(t, nv)

    def show_info(s, i):
        t = s.cur()
        e = s.app.eng
        g, n = s.grid.g, s.grid.n
        k = KIND[t]
        if k in ("fm", "saw"):
            txt = f"ш{i+1}: {e.note_midi_name(t, n[i])} ({n[i]:+d})"
        else:
            txt = f"ш{i+1}: слот {n[i] % 8}"
        if g[i] == 2:
            txt += " акц"
        elif g[i] == 0:
            txt += " —"
        s.info.text = txt


# ---------------------------------------------------------------- приложение
class GlukofonApp(App):
    def build(s):
        Window.clearcolor = BG
        s.eng = Engine()
        s.t, s.page = 0, 0
        s.recording = False
        s.cur_step = None  # текущий StepBtn для OLED
        s.load_project()
        e = s.eng

        root = BoxLayout(orientation="vertical", padding=(dp(5), dp(3)), spacing=dp(3))

        # --- шапка: play + oled + bpm/cpu
        hd = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(4))
        s.play = Btn("ПУСК", col=(.18, .48, .3, 1), size_hint_x=None, width=dp(72), fs="14sp")
        s.play.bind(on_release=s.toggle)
        s.oled = OLED(size_hint_x=1)
        s.bpm = Label(text="", color=TXT, font_size="13sp", bold=True, size_hint_x=None, width=dp(70))
        s.cpu = Label(text="", color=MUTED, font_size="11sp", size_hint_x=None, width=dp(52))
        hd.add_widget(s.play)
        hd.add_widget(s.oled)
        hd.add_widget(s.bpm)
        hd.add_widget(s.cpu)
        root.add_widget(hd)

        # --- треки
        tb = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(2))
        s.tb = []
        for t in range(len(TRACKS)):
            b = Btn(TRACKS[t], fs="12sp")
            b.bind(on_release=lambda b, t=t: s.sel_track(t))
            tb.add_widget(b)
            s.tb.append(b)
        root.add_widget(tb)

        s.box = BoxLayout()
        root.add_widget(s.box)

        # --- навигация страниц
        nv = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(2))
        s.nb = []
        for i, nm in enumerate(["СЕКВ", "ЗВУК", "ЭФФ", "МАСТЕР"]):
            b = Btn(nm, fs="12sp")
            b.bind(on_release=lambda b, i=i: s.show(i))
            nv.add_widget(b)
            s.nb.append(b)
        root.add_widget(nv)

        s.seq = SeqPage(s)
        s.status = Label(text="")
        s.refresh_tracks()
        s.show(0)
        Clock.schedule_interval(s.tick, 1 / 18)
        Clock.schedule_interval(s.save_project, 30)
        threading.Thread(target=audio_loop, args=(e,), daemon=True).start()
        return root

    def on_start(s):
        try:
            from android.permissions import Permission, request_permissions
            request_permissions([Permission.RECORD_AUDIO])
        except Exception:
            pass

    def oled_update(s, stepbtn):
        s.cur_step = stepbtn
        if stepbtn:
            v = stepbtn.d[stepbtn.key]
            s.oled.show(stepbtn.name, stepbtn.fmt(v))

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
            b.setcol(PANEL2 if i != s.page else (.28, .3, .38, 1))

    def sel_track(s, t):
        if t == s.t:
            s.eng.mute[t] = not s.eng.mute[t]
        else:
            s.t = t
        s.refresh_tracks()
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

    def sound_page(s):
        e, t = s.eng, s.t
        k, col = KIND[t], TCOL[t]
        box = BoxLayout(orientation="vertical", spacing=dp(4))

        if k == "fm":
            specs = [
                ("mod", "МОД", 0.4, pct),
                ("fb", "ОБР.СВЯЗЬ", 0.15, pct),
                ("ratio", "RATIO", 0.35, lambda v: f"{.5 + v * 3.5:.1f}"),
                ("algo", "АЛГО", 0.2, lambda v: str(1 + int(v * 7.99))),
                ("atk", "АТАКА", 0.05, _ms),
                ("decay", "ДЕКЕЙ", 0.35, _ms),
                ("drop", "ПАДЕНИЕ", 0.25, pct),
                ("cut", "СРЕЗ", 0.55, _hz),
                ("res", "РЕЗ", 0.3, pct),
                ("env", "ЭНВ>СРЕЗ", 0.4, pct),
                ("selfosc", "САМОВОЗБ", 0.0, pct),
            ]
            g = GridLayout(cols=3, spacing=dp(2))
            for key, label, dflt, fmt in specs:
                g.add_widget(StepBtn(e.P[t], key, label, fmt, dflt, col, s.oled_update))
            box.add_widget(g)

        elif k == "samp":
            # слоты / папки
            r = BoxLayout(size_hint_y=None, height=dp(34), spacing=dp(2))
            for i in range(8):
                b = Btn(str(i + 1), col=ACC if i == e.samp.folder else PANEL2, fs="12sp")
                b.color = (0, 0, 0, 1) if i == e.samp.folder else TXT
                b.bind(on_release=lambda b, i=i: s.set_slot(i))
                r.add_widget(b)
            box.add_widget(r)

            r2 = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(2))
            for txt, fn in (("ЗАПИСЬ 3с", s.rec_mic), ("РЕСЭМПЛ", s.rec_resample),
                            ("ПРОБА", lambda *a: e.audition(4, 0))):
                b = Btn(txt, fs="11sp")
                b.bind(on_release=fn)
                r2.add_widget(b)
            box.add_widget(r2)
            s.status = Label(text="", color=MUTED, font_size="11sp", size_hint_y=None, height=dp(18))
            box.add_widget(s.status)

            specs = [
                ("start", "СТАРТ", 0.0, pct),
                ("len", "ДЛИНА", 0.7, pct),
                ("tune", "ТОН", 0.5, lambda v: f"{(v - .5) * 24:+.0f}"),
                ("rev", "РЕВЕРС", 0.0, lambda v: "ВКЛ" if v > .5 else "ВЫКЛ"),
                ("slot", "СЛОТ", 0.0, lambda v: str(1 + int(v * 7.99))),
            ]
            g = GridLayout(cols=3, spacing=dp(2))
            for key, label, dflt, fmt in specs:
                if key == "rev":
                    g.add_widget(Toggle("РЕВЕРС", e.P[4], "rev", col))
                else:
                    g.add_widget(StepBtn(e.P[4], key, label, fmt, dflt, col, s.oled_update))
            box.add_widget(g)

        else:  # saw
            specs = [
                ("detune", "ДЕТЮН", 0.35, pct),
                ("voices", "ГОЛОСА", 0.6, lambda v: str(3 + int(v * 4.99))),
                ("atk", "АТАКА", 0.08, _ms),
                ("decay", "ДЕКЕЙ", 0.5, _ms),
                ("cut", "СРЕЗ", 0.6, _hz),
                ("res", "РЕЗ", 0.2, pct),
                ("selfosc", "САМОВОЗБ", 0.0, pct),
            ]
            g = GridLayout(cols=3, spacing=dp(2))
            for key, label, dflt, fmt in specs:
                g.add_widget(StepBtn(e.P[5], key, label, fmt, dflt, col, s.oled_update))
            box.add_widget(g)

        return box

    def set_slot(s, i):
        s.eng.samp.folder = i
        s.eng.P[4]["slot"] = i / 7.0
        s.show(1)

    def fx_page(s):
        e, t = s.eng, s.t
        col = TCOL[t]
        box = BoxLayout(orientation="vertical", spacing=dp(4))
        specs = [
            ("vol", "УРОВЕНЬ", 0.75, pct),
            ("pan", "ПАН", 0.5, lambda v: f"{int((v - .5) * 200):+d}"),
            ("drive", "ДРАЙВ", 0.0, pct),
            ("echo", "ЭХО", 0.1, pct),
            ("rev", "РЕВЕРБ", 0.1, pct),
            ("hit_fx", "УДАР-FX", 0.0, pct),
        ]
        g = GridLayout(cols=3, spacing=dp(2))
        for key, label, dflt, fmt in specs:
            g.add_widget(StepBtn(e.fx[t], key, label, fmt, dflt, col, s.oled_update))
        box.add_widget(g)
        return box

    def master_page(s):
        """Кривой мастер-пульт: асимметричная раскладка."""
        e = s.eng
        box = BoxLayout(orientation="vertical", spacing=dp(3))

        # верхний ряд — темп и свинг крупнее
        r1 = BoxLayout(size_hint_y=None, height=dp(52), spacing=dp(3))
        r1.add_widget(StepBtn(e.M, "tempo", "ТЕМП", lambda v: str(int(70 + v * 230)), 0.45, ACC, s.oled_update))
        r1.add_widget(StepBtn(e.M, "swing", "СВИНГ", pct, 0.0, ACC, s.oled_update))
        r1.add_widget(StepBtn(e.M, "chaos", "ХАОС", pct, 0.1, AMBER, s.oled_update))
        box.add_widget(r1)

        # средний кривой ряд
        r2 = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(3))
        r2.add_widget(StepBtn(e.M, "vol", "ГРОМК", pct, 0.8, ACC, s.oled_update, size_hint_x=1.3))
        r2.add_widget(StepBtn(e.M, "drive", "ДРАЙВ", pct, 0.15, ACC, s.oled_update))
        r2.add_widget(StepBtn(e.M, "width", "ШИРИНА", pct, 0.55, ACC, s.oled_update, size_hint_x=.8))
        box.add_widget(r2)

        # эхо / реверб
        r3 = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(2))
        r3.add_widget(StepBtn(e.M, "etime", "ЭХО ТАКТ", lambda v: ["1/16","1/8","3/16","1/4","3/8","1/2"][min(5, int(v * 5.99))], 0.5, PANEL2, s.oled_update))
        r3.add_widget(StepBtn(e.M, "efb", "ЭХО ОБР", pct, 0.4, PANEL2, s.oled_update))
        r3.add_widget(StepBtn(e.M, "rsize", "РЕВ РАЗМ", pct, 0.45, PANEL2, s.oled_update))
        r3.add_widget(StepBtn(e.M, "rfb", "РЕВ ХВОСТ", pct, 0.5, PANEL2, s.oled_update))
        box.add_widget(r3)

        # просадка питания — отдельно, «криво»
        r4 = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(4))
        r4.add_widget(Widget(size_hint_x=.25))
        r4.add_widget(StepBtn(e.M, "sag", "ПРОСАДКА", pct, 0.25, AMBER, s.oled_update, size_hint_x=1.2))
        r4.add_widget(Widget(size_hint_x=.55))
        box.add_widget(r4)

        tip = Label(text="тяни кнопку вверх/вниз · двойной тап = сброс",
                    color=MUTED, font_size="11sp", size_hint_y=None, height=dp(20))
        box.add_widget(tip)
        return box

    # --- транспорт
    def toggle(s, *a):
        if s.eng.playing:
            s.eng.stop()
            s.play.text = "ПУСК"
            s.play.setcol((.18, .48, .3, 1))
        else:
            s.eng.start()
            s.play.text = "СТОП"
            s.play.setcol((.7, .26, .26, 1))

    def tick(s, dt):
        e = s.eng
        bpm = int(70 + e.M["tempo"] * 230)
        txt = f"{bpm}"
        if s.bpm.text != txt:
            s.bpm.text = txt
        c = f"{int(e.load * 100)}%"
        if s.cpu.text != c:
            s.cpu.text = c
        # power indicator on oled if idle
        if s.cur_step is None and not s.eng.playing:
            pwr = int(e.power * 100)
            s.oled.show("ПИТАНИЕ", f"{pwr}%")
        if s.page == 0:
            if e.dirty:
                e.dirty = False
                s.seq.reload()
            s.seq.update_head()
            s._n = getattr(s, "_n", 0) + 1
            if s._n % 8 == 0:
                s.seq.refresh_pat()
        else:
            e.dirty = False

    # --- сэмплер
    def rec_mic(s, *a):
        if s.recording:
            return
        s.recording = True
        s.status.text = "запись 3с..."
        threading.Thread(target=s._rec_thread, daemon=True).start()

    def _rec_thread(s):
        try:
            a = record_mic(3.0)
            slot = s.eng.samp.folder
            s.eng.samp.set_slot(slot, a)
            msg = f"готово → слот {slot + 1}"
        except Exception as ex:
            msg = "мик: " + str(ex)[:50]
        Clock.schedule_once(lambda dt: s._rec_done(msg))

    def _rec_done(s, msg):
        s.recording = False
        s.status.text = msg
        s.save_sample()

    def rec_resample(s, *a):
        data = s.eng.resample(3.0)
        slot = s.eng.samp.folder
        s.eng.samp.set_slot(slot, data)
        s.status.text = f"ресэмпл → слот {slot + 1}"
        s.save_sample()

    # --- сохранение
    def _p(s, name):
        try:
            os.makedirs(s.user_data_dir, exist_ok=True)
        except Exception:
            pass
        return os.path.join(s.user_data_dir, name)

    def save_sample(s):
        try:
            for i in range(8):
                np.save(s._p(f"slot{i}.npy"), s.eng.samp.slots[i])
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
            for i in range(8):
                a = np.load(s._p(f"slot{i}.npy"))
                s.eng.samp.set_slot(i, a)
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
