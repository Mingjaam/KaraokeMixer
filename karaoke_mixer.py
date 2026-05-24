#!/usr/bin/env python3
"""
노래방 믹서 — PixiTune Edition
마이크 에코 + 루프백 + 듀얼 출력 (헤드폰 & 디스코드 동시)
"""

import sys, threading
import numpy as np

for _p in ('customtkinter', 'sounddevice', 'pyaudiowpatch', 'numpy'):
    try:
        __import__(_p)
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, '-m', 'pip', 'install', _p], check=True)

import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import sounddevice as sd
import pyaudiowpatch as pyaudio

# ── PixiTune palette
CREAM  = "#FFF5DB"
PAPER  = "#FFFCF0"
INK    = "#291F2E"
LINE   = "#402E42"
PINK   = "#FF6BA6"
MINT   = "#73DBA3"
SKY    = "#57A8FA"
LEMON  = "#FFD647"
VIOLET = "#8A6BF0"
PEACH  = "#FF8C7A"
SHADOW = "#CABCCE"
TSEC   = "#7A6A80"
SLIDER_TRACK = "#DDD0E2"

BLOCK  = 1024
MAXDLY = 96000   # 2 s @ 48 kHz
NONE   = "─  없음  ─"

ctk.set_appearance_mode("light")


# ══════════════════════════════════════════════
#  Audio Engine
# ══════════════════════════════════════════════
class AudioEngine:
    def __init__(self):
        self.echo_buf    = np.zeros((MAXDLY, 2), dtype=np.float32)
        self.echo_pos    = 0
        self.mic_vol     = 1.0
        self.music_vol   = 1.0
        self.echo_delay  = int(0.20 * 48000)
        self.echo_fb     = 0.35
        self.echo_wet    = 0.50
        self.sample_rate = 48000

        self._lb_buf  = np.zeros((BLOCK, 2), dtype=np.float32)
        self._mix_buf = np.zeros((BLOCK, 2), dtype=np.float32)
        self._lb_lock  = threading.Lock()
        self._mix_lock = threading.Lock()
        self._running  = False

        self.s1 = None   # duplex: mic + out1
        self.s2 = None   # out2 (optional)
        self._lb_th = None

    @staticmethod
    def _stereo(a, n):
        a = np.asarray(a[:n], dtype=np.float32)
        if a.ndim == 1:    a = a[:, None]
        if a.shape[1] == 1: return np.repeat(a, 2, axis=1)
        return a[:, :2]

    def _echo(self, audio):
        d   = max(1, min(self.echo_delay, MAXDLY - 1))
        fb  = self.echo_fb
        wet = self.echo_wet
        n   = len(audio)
        out = np.empty((n, 2), dtype=np.float32)
        for i in range(n):
            rp     = (self.echo_pos - d) % MAXDLY
            dl     = self.echo_buf[rp]
            out[i] = audio[i] * (1 - wet) + dl * wet
            self.echo_buf[self.echo_pos] = audio[i] + dl * fb
            self.echo_pos = (self.echo_pos + 1) % MAXDLY
        return out

    def _lb_worker(self, idx, ch, sr):
        p = pyaudio.PyAudio()
        try:
            st = p.open(format=pyaudio.paFloat32, channels=ch, rate=sr,
                        input=True, input_device_index=idx,
                        frames_per_buffer=BLOCK)
            while self._running:
                raw  = st.read(BLOCK, exception_on_overflow=False)
                data = np.frombuffer(raw, dtype=np.float32).reshape(-1, ch)
                with self._lb_lock:
                    self._lb_buf = self._stereo(data, len(data))
            st.stop_stream(); st.close()
        except Exception as e:
            print(f"[lb] {e}")
        finally:
            p.terminate()

    def _mic_cb(self, indata, outdata, frames, _t, _s):
        mic   = self._stereo(indata, frames) * self.mic_vol
        fx    = self._echo(mic)
        with self._lb_lock:
            lb = self._lb_buf[:frames].copy()
        music = (lb * self.music_vol if len(lb) >= frames
                 else np.zeros((frames, 2), np.float32))
        mixed = np.clip(fx + music, -1.0, 1.0)
        with self._mix_lock:
            self._mix_buf[:frames] = mixed
        ch = outdata.shape[1]
        outdata[:frames, :min(ch, 2)] = mixed[:, :min(ch, 2)]
        if ch > 2: outdata[:frames, 2:] = 0

    def _out2_cb(self, outdata, frames, _t, _s):
        with self._mix_lock:
            data = self._mix_buf[:frames].copy()
        ch = outdata.shape[1]
        outdata[:frames, :min(ch, 2)] = data[:, :min(ch, 2)]
        if ch > 2: outdata[:frames, 2:] = 0

    def start(self, mic, out1, out2, lb_idx, lb_ch, lb_sr):
        i1  = sd.query_devices(out1)
        im  = sd.query_devices(mic)
        sr  = int(i1['default_samplerate']) or lb_sr
        self.sample_rate = sr
        self._running = True

        self._lb_th = threading.Thread(
            target=self._lb_worker, args=(lb_idx, lb_ch, lb_sr), daemon=True)
        self._lb_th.start()

        self.s1 = sd.Stream(
            device=(mic, out1), samplerate=sr,
            channels=(min(int(im['max_input_channels']), 2),
                      min(int(i1['max_output_channels']), 2)),
            blocksize=BLOCK, dtype='float32', callback=self._mic_cb)
        self.s1.start()

        if out2 is not None:
            i2 = sd.query_devices(out2)
            self.s2 = sd.OutputStream(
                device=out2, samplerate=sr,
                channels=min(int(i2['max_output_channels']), 2),
                blocksize=BLOCK, dtype='float32', callback=self._out2_cb)
            self.s2.start()

    def stop(self):
        self._running = False
        for s in (self.s1, self.s2):
            if s:
                try: s.stop(); s.close()
                except: pass
        self.s1 = self.s2 = None
        if self._lb_th:
            self._lb_th.join(timeout=2.0)
            self._lb_th = None
        self.echo_buf[:] = 0
        self.echo_pos = 0


# ══════════════════════════════════════════════
#  GUI — PixiTune Design
# ══════════════════════════════════════════════
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("노래방 믹서")
        self.resizable(False, False)
        self.configure(fg_color=CREAM)

        self.engine  = AudioEngine()
        self.running = False

        self.v_mic_vol   = tk.DoubleVar(value=1.0)
        self.v_music_vol = tk.DoubleVar(value=1.0)
        self.v_delay     = tk.DoubleVar(value=200.0)
        self.v_fb        = tk.DoubleVar(value=0.35)
        self.v_wet       = tk.DoubleVar(value=0.50)
        self.v_mic       = tk.StringVar()
        self.v_out1      = tk.StringVar()
        self.v_out2      = tk.StringVar(value=NONE)
        self.v_lb        = tk.StringVar()

        self.mic_map: dict[str, int]  = {}
        self.out_map: dict[str, int]  = {}
        self.lb_map:  dict[str, dict] = {}

        self._build()
        self._bind_params()
        self._scan()

    # ── fonts
    def _f(self, size=13, bold=False):
        return ctk.CTkFont("Malgun Gothic", size, "bold" if bold else "normal")

    # ── panel with hard offset shadow
    def _panel(self, parent, title, dot_color=PINK):
        outer = ctk.CTkFrame(parent, fg_color=SHADOW, corner_radius=12)
        card  = ctk.CTkFrame(outer, fg_color=PAPER,
                             border_color=LINE, border_width=2, corner_radius=10)
        card.pack(fill="both", expand=True, padx=(0, 4), pady=(0, 4))

        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.pack(fill="x", padx=14, pady=(12, 10))
        ctk.CTkFrame(hdr, width=6, height=16, fg_color=dot_color,
                     corner_radius=3).pack(side="left")
        ctk.CTkLabel(hdr, text="  " + title, font=self._f(14, True),
                     text_color=INK).pack(side="left")
        return outer, card

    # ── device row
    def _dev_row(self, parent, label, var, attr):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(0, 7))
        ctk.CTkLabel(row, text=label, width=108, anchor="w",
                     font=self._f(12), text_color=INK).pack(side="left")
        om = ctk.CTkOptionMenu(
            row, variable=var, values=["…"],
            fg_color=CREAM, button_color=LINE,
            button_hover_color=VIOLET, text_color=INK,
            dropdown_fg_color=PAPER, dropdown_text_color=INK,
            dropdown_hover_color=CREAM,
            font=self._f(11), dropdown_font=self._f(11),
            width=220, anchor="w",
            dynamic_resizing=False)
        om.pack(side="left")
        setattr(self, attr, om)

    # ── slider row
    def _slider_row(self, parent, label, var, lo, hi, fmt, color):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(0, 10))

        ctk.CTkLabel(row, text=label, width=80, anchor="w",
                     font=self._f(12), text_color=INK).pack(side="left")

        val = ctk.CTkLabel(row, text=fmt.format(var.get()), width=56,
                           anchor="e", font=self._f(12, True), text_color=color)
        val.pack(side="right")

        ctk.CTkSlider(
            row, variable=var, from_=lo, to=hi,
            progress_color=color, button_color=color,
            button_hover_color=PEACH, fg_color=SLIDER_TRACK,
            height=14,
            command=lambda v: val.configure(text=fmt.format(float(v)))
        ).pack(side="left", fill="x", expand=True, padx=(8, 10))

    # ── build layout
    def _build(self):
        # ── header
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=18, pady=(18, 4))
        ctk.CTkLabel(hdr, text="🎤", font=self._f(22)).pack(side="left")
        ctk.CTkLabel(hdr, text=" 노래방 믹서",
                     font=self._f(21, True), text_color=INK).pack(side="left")
        ctk.CTkLabel(hdr, text="  믹서 · 에코 · 루프백",
                     font=self._f(11), text_color=TSEC).pack(side="left", pady=(5, 0))

        # ── 장치 설정
        p1o, p1 = self._panel(self, "장치 설정", SKY)
        p1o.pack(fill="x", padx=18, pady=(14, 0))
        self._dev_row(p1, "마이크",             self.v_mic,  "om_mic")
        self._dev_row(p1, "출력 1  (헤드폰)",    self.v_out1, "om_out1")
        self._dev_row(p1, "출력 2  (디스코드)",  self.v_out2, "om_out2")
        self._dev_row(p1, "음악 소스",            self.v_lb,   "om_lb")

        btn_row = ctk.CTkFrame(p1, fg_color="transparent")
        btn_row.pack(fill="x", padx=14, pady=(4, 12))
        ctk.CTkButton(
            btn_row, text="새로고침", width=84, height=28,
            fg_color=LINE, hover_color=VIOLET, text_color=PAPER,
            corner_radius=7, font=self._f(11, True),
            command=self._scan).pack(side="right")

        # ── 볼륨
        p2o, p2 = self._panel(self, "볼륨", MINT)
        p2o.pack(fill="x", padx=18, pady=(12, 0))
        self._slider_row(p2, "🎤 마이크", self.v_mic_vol,   0, 2.0, '{:.0%}', PINK)
        self._slider_row(p2, "🎵 음악",   self.v_music_vol, 0, 2.0, '{:.0%}', SKY)
        ctk.CTkFrame(p2, height=2, fg_color="transparent").pack()

        # ── 에코
        p3o, p3 = self._panel(self, "에코 / 잔향", VIOLET)
        p3o.pack(fill="x", padx=18, pady=(12, 0))
        self._slider_row(p3, "딜레이",    self.v_delay, 10,  800, '{:.0f} ms', VIOLET)
        self._slider_row(p3, "피드백",    self.v_fb,     0,  0.9, '{:.0%}',    PEACH)
        self._slider_row(p3, "에코 강도", self.v_wet,    0,  1.0, '{:.0%}',    LEMON)
        ctk.CTkFrame(p3, height=2, fg_color="transparent").pack()

        # ── 컨트롤 버튼
        ctrl = ctk.CTkFrame(self, fg_color="transparent")
        ctrl.pack(pady=(16, 20))

        self.btn_start = ctk.CTkButton(
            ctrl, text="▶  시작", width=126, height=44,
            fg_color=MINT, hover_color="#56C882",
            text_color=INK, border_color=LINE, border_width=2,
            corner_radius=10, font=self._f(16, True),
            command=self._start)
        self.btn_start.pack(side="left", padx=6)

        self.btn_stop = ctk.CTkButton(
            ctrl, text="■  정지", width=126, height=44,
            fg_color=PEACH, hover_color="#E07060",
            text_color=INK, border_color=LINE, border_width=2,
            corner_radius=10, font=self._f(16, True),
            state="disabled", command=self._stop)
        self.btn_stop.pack(side="left", padx=6)

        self.lbl_status = ctk.CTkLabel(
            ctrl, text="● 정지", text_color=PEACH, font=self._f(14, True))
        self.lbl_status.pack(side="left", padx=(12, 0))

    # ── bind engine params
    def _bind_params(self):
        e = self.engine
        self.v_mic_vol.trace_add('write',
            lambda *_: setattr(e, 'mic_vol',   self.v_mic_vol.get()))
        self.v_music_vol.trace_add('write',
            lambda *_: setattr(e, 'music_vol', self.v_music_vol.get()))
        self.v_delay.trace_add('write',
            lambda *_: setattr(e, 'echo_delay',
                               int(self.v_delay.get() / 1000 * e.sample_rate)))
        self.v_fb.trace_add('write',
            lambda *_: setattr(e, 'echo_fb',  self.v_fb.get()))
        self.v_wet.trace_add('write',
            lambda *_: setattr(e, 'echo_wet', self.v_wet.get()))

    # ── scan devices
    def _scan(self):
        # sounddevice — WASAPI mic + output
        try:
            devs   = sd.query_devices()
            apis   = sd.query_hostapis()
            wasapi = next((i for i, a in enumerate(apis) if 'WASAPI' in a['name']), None)
            self.mic_map, self.out_map = {}, {}
            for i, d in enumerate(devs):
                if d['hostapi'] != wasapi: continue
                if d['max_input_channels'] > 0 and d['max_output_channels'] == 0:
                    self.mic_map[d['name']] = i
                if d['max_output_channels'] > 0:
                    self.out_map[d['name']] = i

            mics  = list(self.mic_map)
            outs  = list(self.out_map)
            outs2 = [NONE] + outs

            self.om_mic.configure(values=mics  or ["(없음)"])
            self.om_out1.configure(values=outs  or ["(없음)"])
            self.om_out2.configure(values=outs2)

            if mics  and not self.v_mic.get():  self.v_mic.set(mics[0])
            if outs  and not self.v_out1.get(): self.v_out1.set(outs[0])
        except Exception as e:
            messagebox.showerror("장치 오류", str(e))

        # pyaudiowpatch — loopback
        try:
            p = pyaudio.PyAudio()
            self.lb_map = {}
            for dev in p.get_loopback_device_info_generator():
                self.lb_map[dev['name']] = dict(dev)
            p.terminate()
            lbs = list(self.lb_map)
            self.om_lb.configure(values=lbs or ["(없음)"])
            if lbs and not self.v_lb.get(): self.v_lb.set(lbs[0])
        except Exception as e:
            messagebox.showerror("루프백 오류", str(e))

    # ── start / stop
    def _start(self):
        mic_idx  = self.mic_map.get(self.v_mic.get())
        out1_idx = self.out_map.get(self.v_out1.get())
        lb_dev   = self.lb_map.get(self.v_lb.get())
        out2_val = self.v_out2.get()
        out2_idx = self.out_map.get(out2_val) if out2_val != NONE else None

        if None in (mic_idx, out1_idx, lb_dev):
            messagebox.showerror("오류", "마이크, 출력 1, 음악 소스를 모두 선택하세요.")
            return
        try:
            self.engine.start(
                mic_idx, out1_idx, out2_idx,
                int(lb_dev['index']),
                int(lb_dev['maxInputChannels']),
                int(lb_dev['defaultSampleRate']))
        except Exception as e:
            messagebox.showerror("스트림 오류", str(e))
            return

        self.running = True
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.lbl_status.configure(text="● 실행 중", text_color=MINT)

    def _stop(self):
        if not self.running: return
        self.engine.stop()
        self.running = False
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.lbl_status.configure(text="● 정지", text_color=PEACH)

    def on_close(self):
        self._stop()
        self.destroy()


def main():
    app = App()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()


if __name__ == '__main__':
    main()
