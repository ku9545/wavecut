# -*- coding: utf-8 -*-
"""
WAV 파형 편집/자르기 도구 (Windows 데스크톱용)
=================================================
- WAV 파일을 열어 '파형'과 '스펙트로그램'을 함께 보여줍니다.
  (스펙트로그램은 음악/음성/잡음/무음을 눈으로 구분하는 데 큰 도움이 됩니다.)
- 마우스로 두 지점(시각)을 드래그해 구간을 선택하면 그 부분이 노란색으로 활성화됩니다.
- Enter : 선택 구간을 새 WAV 파일로 '저장'합니다.
- Del   : 선택 구간을 원본에서 '삭제'하고(잘라내고) 앞뒤를 이어 붙입니다.
- Space : 선택 구간(없으면 전체) 재생 / 정지  ※ sounddevice 설치 시
- Ctrl+S: 현재 편집된 전체 오디오를 저장 (여러 번 삭제한 결과 저장)
- Ctrl+Z: 마지막 편집(삭제) 되돌리기

필요 패키지:
    pip install numpy matplotlib
    (선택, 재생용) pip install sounddevice

실행:
    python wav_cutter_windows.py
"""

import os
import sys
import wave
import struct
import numpy as np

import tkinter as tk
from tkinter import filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import SpanSelector

# 재생 기능은 선택 사항 (없어도 편집/저장은 동작)
try:
    import sounddevice as sd
    HAS_SD = True
except Exception:
    HAS_SD = False


# ------------------------------------------------------------------
# WAV 읽기/쓰기 (표준 wave 모듈 사용, 8/16/24/32-bit PCM 및 32-bit float 지원)
# ------------------------------------------------------------------
def read_wav(path):
    """WAV 파일을 읽어 (float32 [-1,1] 모노/멀티 numpy 배열, samplerate) 반환.
       내부 편집은 모노(평균)로 하지만, 저장 시 원래 채널수/샘플폭을 유지한다."""
    with wave.open(path, "rb") as w:
        n_channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        framerate = w.getframerate()
        n_frames = w.getnframes()
        raw = w.readframes(n_frames)

    if sampwidth == 1:
        # 8-bit unsigned
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        # 24-bit: 3바이트씩 → int32
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (a[:, 0].astype(np.int32)
                | (a[:, 1].astype(np.int32) << 8)
                | (a[:, 2].astype(np.int32) << 16))
        # 부호 확장
        ints = np.where(ints & 0x800000, ints - (1 << 24), ints)
        data = ints.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        # 32-bit int로 우선 시도
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError("지원하지 않는 샘플 폭입니다: %d bytes" % sampwidth)

    if n_channels > 1:
        data = data.reshape(-1, n_channels)
    meta = {"n_channels": n_channels, "sampwidth": sampwidth, "framerate": framerate}
    return data, framerate, meta


def write_wav(path, data, framerate, meta):
    """float32 [-1,1] 배열을 원본 메타(채널수/샘플폭)에 맞춰 저장."""
    n_channels = meta["n_channels"]
    sampwidth = meta["sampwidth"]

    d = np.asarray(data, dtype=np.float32)
    if d.ndim == 1 and n_channels > 1:
        # 모노로 편집된 것을 멀티채널로 복제
        d = np.repeat(d.reshape(-1, 1), n_channels, axis=1)
    if d.ndim == 2 and n_channels == 1:
        d = d.mean(axis=1)

    d = np.clip(d, -1.0, 1.0)
    flat = d.reshape(-1)

    if sampwidth == 1:
        out = ((flat * 128.0) + 128.0).clip(0, 255).astype(np.uint8).tobytes()
    elif sampwidth == 2:
        out = (flat * 32767.0).astype("<i2").tobytes()
    elif sampwidth == 3:
        ints = (flat * 8388607.0).astype(np.int32)
        ints = np.clip(ints, -8388608, 8388607).astype(np.int32)
        b = np.empty((ints.shape[0], 3), dtype=np.uint8)
        b[:, 0] = ints & 0xFF
        b[:, 1] = (ints >> 8) & 0xFF
        b[:, 2] = (ints >> 16) & 0xFF
        out = b.tobytes()
    elif sampwidth == 4:
        out = (flat * 2147483647.0).astype("<i4").tobytes()
    else:
        raise ValueError("지원하지 않는 샘플 폭입니다: %d bytes" % sampwidth)

    with wave.open(path, "wb") as w:
        w.setnchannels(n_channels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.writeframes(out)


# ------------------------------------------------------------------
# 메인 애플리케이션
# ------------------------------------------------------------------
class WavCutterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("WAV 파형 편집/자르기 도구")
        self.root.geometry("1150x720")

        # 상태
        self.path = None
        self.sr = None
        self.meta = None
        self.mono = None          # 화면/편집용 모노 (float32)
        self.multi = None         # 저장용 원본 채널 데이터 (편집과 동기화)
        self.sel = None           # (t_start, t_end) 초
        self.undo_stack = []
        self.playing = False
        self.save_index = 0

        self._build_ui()

    # ---------------- UI ----------------
    def _build_ui(self):
        top = tk.Frame(self.root)
        top.pack(side=tk.TOP, fill=tk.X, padx=6, pady=4)

        tk.Button(top, text="WAV 열기", command=self.open_file).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="선택 구간 저장 (Enter)", command=self.save_selection).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="선택 구간 삭제 (Del)", command=self.delete_selection).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="재생/정지 (Space)", command=self.toggle_play).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="전체 저장 (Ctrl+S)", command=self.save_all).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="되돌리기 (Ctrl+Z)", command=self.undo).pack(side=tk.LEFT, padx=3)

        self.info = tk.Label(top, text="파일을 열어 주세요.", anchor="w")
        self.info.pack(side=tk.LEFT, padx=12)

        # matplotlib figure: 위=파형, 아래=스펙트로그램
        self.fig, (self.ax_wave, self.ax_spec) = plt.subplots(
            2, 1, figsize=(11, 6), sharex=True,
            gridspec_kw={"height_ratios": [1, 1], "hspace": 0.15})
        self.fig.subplots_adjust(left=0.06, right=0.98, top=0.96, bottom=0.08)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, self.root)
        toolbar.update()

        # 구간 선택기 (파형 위에서 드래그)
        self.span = SpanSelector(
            self.ax_wave, self.on_select, "horizontal",
            useblit=True, interactive=True, drag_from_anywhere=True,
            props=dict(alpha=0.35, facecolor="gold"))

        # 키 바인딩
        self.root.bind("<Return>", lambda e: self.save_selection())
        self.root.bind("<Delete>", lambda e: self.delete_selection())
        self.root.bind("<space>", lambda e: self.toggle_play())
        self.root.bind("<Control-s>", lambda e: self.save_all())
        self.root.bind("<Control-z>", lambda e: self.undo())

    # ---------------- 파일 열기 ----------------
    def open_file(self):
        path = filedialog.askopenfilename(
            title="WAV 파일 선택",
            filetypes=[("WAV 파일", "*.wav"), ("모든 파일", "*.*")])
        if not path:
            return
        try:
            data, sr, meta = read_wav(path)
        except Exception as e:
            messagebox.showerror("열기 실패", "파일을 읽을 수 없습니다.\n%s" % e)
            return

        self.path = path
        self.sr = sr
        self.meta = meta
        if data.ndim == 2:
            self.multi = data.copy()
            self.mono = data.mean(axis=1).astype(np.float32)
        else:
            self.multi = data.copy()
            self.mono = data.astype(np.float32)
        self.sel = None
        self.undo_stack = []
        self.save_index = 0
        self.draw()

    # ---------------- 그리기 ----------------
    def draw(self):
        self.ax_wave.clear()
        self.ax_spec.clear()

        n = len(self.mono)
        dur = n / self.sr if self.sr else 0
        t = np.linspace(0, dur, n, endpoint=False)

        # 파형: 표본이 많으면 min/max 포락선으로 다운샘플하여 빠르게 그림
        max_pts = 6000
        if n > max_pts * 2:
            step = n // max_pts
            usable = (n // step) * step
            seg = self.mono[:usable].reshape(-1, step)
            mn = seg.min(axis=1)
            mx = seg.max(axis=1)
            tt = t[:usable:step][:len(mn)]
            self.ax_wave.fill_between(tt, mn, mx, color="#2b7", linewidth=0)
        else:
            self.ax_wave.plot(t, self.mono, color="#2b7", linewidth=0.6)

        self.ax_wave.set_ylabel("진폭")
        self.ax_wave.set_ylim(-1.05, 1.05)
        self.ax_wave.grid(True, alpha=0.25)

        # 스펙트로그램: 주파수 성분 → 음악/음성/잡음/무음 구분에 도움
        if n > 256:
            nfft = 1024
            self.ax_spec.specgram(self.mono, NFFT=nfft, Fs=self.sr,
                                  noverlap=nfft // 2, cmap="magma")
        self.ax_spec.set_ylabel("주파수 (Hz)")
        self.ax_spec.set_xlabel("시간 (초)")

        # 재생 위치 선(초기 숨김)
        self.play_line = self.ax_wave.axvline(0, color="red", lw=1, visible=False)

        self.ax_wave.set_xlim(0, dur if dur > 0 else 1)
        self._update_info()
        self.canvas.draw_idle()

    def _update_info(self):
        dur = len(self.mono) / self.sr if self.sr else 0
        base = "%s | %d ch, %d-bit, %d Hz | 길이 %.2f초" % (
            os.path.basename(self.path) if self.path else "-",
            self.meta["n_channels"], self.meta["sampwidth"] * 8,
            self.sr, dur) if self.path else "파일을 열어 주세요."
        if self.sel:
            base += "  |  선택: %.3f초 ~ %.3f초 (%.3f초)" % (
                self.sel[0], self.sel[1], self.sel[1] - self.sel[0])
        self.info.config(text=base)

    # ---------------- 구간 선택 ----------------
    def on_select(self, xmin, xmax):
        if self.mono is None:
            return
        dur = len(self.mono) / self.sr
        a = max(0.0, min(xmin, xmax))
        b = min(dur, max(xmin, xmax))
        if b - a < 1e-4:
            self.sel = None
        else:
            self.sel = (a, b)
        self._update_info()

    def _sel_samples(self):
        if not self.sel:
            return None
        i0 = int(round(self.sel[0] * self.sr))
        i1 = int(round(self.sel[1] * self.sr))
        i0 = max(0, i0)
        i1 = min(len(self.mono), i1)
        if i1 <= i0:
            return None
        return i0, i1

    # ---------------- 저장(선택 구간) ----------------
    def save_selection(self):
        if self.path is None:
            return
        idx = self._sel_samples()
        if idx is None:
            messagebox.showinfo("안내", "먼저 파형에서 구간을 드래그해 선택하세요.")
            return
        i0, i1 = idx
        seg = self.multi[i0:i1] if self.multi.ndim == 1 else self.multi[i0:i1, :]

        base, _ = os.path.splitext(self.path)
        self.save_index += 1
        default = "%s_cut_%03d.wav" % (os.path.basename(base), self.save_index)
        out = filedialog.asksaveasfilename(
            title="선택 구간 저장", defaultextension=".wav",
            initialfile=default, filetypes=[("WAV 파일", "*.wav")])
        if not out:
            return
        try:
            write_wav(out, seg, self.sr, self.meta)
        except Exception as e:
            messagebox.showerror("저장 실패", str(e))
            return
        messagebox.showinfo("저장 완료", "선택 구간을 저장했습니다.\n%s" % out)

    # ---------------- 삭제(선택 구간 잘라내기) ----------------
    def delete_selection(self):
        if self.path is None:
            return
        idx = self._sel_samples()
        if idx is None:
            messagebox.showinfo("안내", "먼저 파형에서 삭제할 구간을 선택하세요.")
            return
        i0, i1 = idx
        # 되돌리기 저장
        self.undo_stack.append((self.mono.copy(), self.multi.copy()))
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)

        self.mono = np.concatenate([self.mono[:i0], self.mono[i1:]])
        if self.multi.ndim == 1:
            self.multi = np.concatenate([self.multi[:i0], self.multi[i1:]])
        else:
            self.multi = np.concatenate([self.multi[:i0, :], self.multi[i1:, :]], axis=0)
        self.sel = None
        self.draw()

    def undo(self):
        if not self.undo_stack:
            return
        self.mono, self.multi = self.undo_stack.pop()
        self.sel = None
        self.draw()

    # ---------------- 전체 저장 ----------------
    def save_all(self):
        if self.path is None:
            return
        base, _ = os.path.splitext(self.path)
        default = "%s_edited.wav" % os.path.basename(base)
        out = filedialog.asksaveasfilename(
            title="편집된 전체 오디오 저장", defaultextension=".wav",
            initialfile=default, filetypes=[("WAV 파일", "*.wav")])
        if not out:
            return
        try:
            write_wav(out, self.multi, self.sr, self.meta)
        except Exception as e:
            messagebox.showerror("저장 실패", str(e))
            return
        messagebox.showinfo("저장 완료", "편집된 전체 오디오를 저장했습니다.\n%s" % out)

    # ---------------- 재생 ----------------
    def toggle_play(self):
        if not HAS_SD:
            messagebox.showinfo(
                "재생 불가",
                "재생하려면 sounddevice가 필요합니다.\n\n"
                "명령창에서:  pip install sounddevice")
            return
        if self.playing:
            sd.stop()
            self.playing = False
            return
        if self.mono is None:
            return
        idx = self._sel_samples()
        if idx is None:
            seg = self.mono
        else:
            seg = self.mono[idx[0]:idx[1]]
        try:
            sd.play(seg, self.sr)
            self.playing = True
            # 재생 종료 감지
            self.root.after(int(len(seg) / self.sr * 1000) + 100, self._on_play_end)
        except Exception as e:
            messagebox.showerror("재생 실패", str(e))

    def _on_play_end(self):
        self.playing = False


def main():
    root = tk.Tk()
    app = WavCutterApp(root)
    if not HAS_SD:
        print("[안내] sounddevice가 없어 재생 기능은 비활성화됩니다. (편집/저장은 정상)")
    root.mainloop()


if __name__ == "__main__":
    main()
