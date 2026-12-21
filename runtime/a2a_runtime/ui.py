"""A small Windows desktop client for the experimental portable pipeline."""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from . import release_version
from .models.hy_local import available as hy_local_available
from .ui_session import (CHOICES_FILE, LoadingStages, ModelSetupProcess, PipelineProcess, SessionOptions,
                         download_prompt, enumerate_devices, gufo_supported, load_choices, preflight, retained_source,
                         save_choices, voice_progress_text)

BG = "#0e1421"
INK = "#e9eef8"
MUTED = "#a4b1c7"
ACCENT = "#6595ff"
CARD = "#192235"
BORDER = "#344158"
CONTROL = "#27344a"
PRIMARY = "#3267d6"


def window_size(work_width: int, work_height: int) -> tuple[int, int]:
    """Leave room for the window frame inside the current desktop work area."""
    return max(1, min(960, work_width - 32)), max(1, min(900, work_height - 64))


def work_area(root: tk.Tk) -> tuple[int, int]:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0):
            return rect.right - rect.left, rect.bottom - rect.top
    return root.winfo_screenwidth(), root.winfo_screenheight()


class A2AWindow:
    def __init__(self, root: tk.Tk, *, enumerate_on_start: bool = True, choices_file=None) -> None:
        self.root = root
        self.root.title(f"A2A v{release_version()} — Live translation")
        width, height = window_size(*work_area(root))
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(min(600, width), min(400, height))
        self.root.configure(bg=BG)
        self.root.option_add("*TCombobox*Listbox.background", CONTROL)
        self.root.option_add("*TCombobox*Listbox.foreground", INK)
        self.root.option_add("*TCombobox*Listbox.selectBackground", PRIMARY)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.source_var = tk.StringVar()
        self.output_var = tk.StringVar(value="System default")
        self.direction = tk.StringVar(value="Mandarin → English")
        self.mode = tk.StringVar(value="voice")
        self.playback = tk.StringVar(value="translated")
        self.gufo_available = enumerate_on_start and gufo_supported()
        self.device = tk.StringVar(value="AMD GPU (Gufo)" if self.gufo_available else "Automatic")
        self.timed_asr = tk.BooleanVar(value=True)
        self.multiple_speakers = tk.BooleanVar(value=True)
        hy = enumerate_on_start and hy_local_available()
        self.translator = tk.StringVar(value="Hy-SimulMT (direct audio)" if hy else "Qwen (text translation)")
        if hy and not self.gufo_available:
            self.mode.set("system")  # Hy has no cloned voice without Gufo
        self.status = tk.StringVar(value="Choose System audio or an application that is playing audio.")
        self.capture_status = tk.StringVar(value="Capture off")
        self.input_level = tk.StringVar()
        self.played = 0
        self.quality_first = tk.BooleanVar(value=False)
        self.background = tk.BooleanVar(value=False)
        self.choices_file = choices_file
        self.remembered = {"mode": self.mode, "direction": self.direction, "translator": self.translator,
                           "device": self.device, "timed_asr": self.timed_asr,
                           "multiple_speakers": self.multiple_speakers, "quality_first": self.quality_first,
                           "background": self.background}
        for name, value in (load_choices(choices_file) if choices_file else {}).items():
            self.remembered[name].set(value)
        self.picture = tk.BooleanVar(value=False)
        self.picture_delay = tk.StringVar(value="8")
        self.video_var = tk.StringVar()
        self.video_choices = []
        self.picture_window = None
        self.mode_hint = tk.StringVar()
        self.loading_started: float | None = None
        self.loading = LoadingStages()
        self.sources = []
        self.outputs = []
        self.session: PipelineProcess | None = None
        self.setup: ModelSetupProcess | None = None
        self.active_options: SessionOptions | None = None
        self.discovering = False
        self.stopping = False
        self.closing = False
        self.discovery: queue.Queue = queue.Queue()
        self._styles()
        self._layout()
        self._update_controls()
        self.root.after(100, self._poll)
        if enumerate_on_start:
            self.root.after(50, self.refresh)

    def _styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TCombobox", padding=(8, 7), font=("Segoe UI", 10), fieldbackground=CONTROL,
                        background=CONTROL, foreground=INK, arrowcolor=MUTED, bordercolor=BORDER,
                        lightcolor=BORDER, darkcolor=BORDER)
        style.map("TCombobox", fieldbackground=[("disabled", CARD), ("readonly", CONTROL)],
                  foreground=[("disabled", MUTED)], background=[("disabled", CARD), ("readonly", CONTROL)])
        style.configure("TProgressbar", background=ACCENT, troughcolor=CONTROL, borderwidth=0, thickness=4)
        style.configure("Vertical.TScrollbar", background=CONTROL, troughcolor=CARD, arrowcolor=MUTED,
                        bordercolor=CARD, lightcolor=CONTROL, darkcolor=CONTROL)

    def _label(self, parent, text: str, *, size=10, color=INK, weight="normal", bg=CARD, **kwargs):
        return tk.Label(parent, text=text, font=("Segoe UI", size, weight), fg=color, bg=bg, **kwargs)

    def _button(self, parent, text, command, *, primary=False, **kwargs):
        return tk.Button(parent, text=text, command=command, font=("Segoe UI", 10, "bold"),
                         bg=PRIMARY if primary else CONTROL, fg="white" if primary else INK,
                         activebackground="#4079ed" if primary else "#35445d",
                         activeforeground="white" if primary else INK, relief="flat", bd=0,
                         padx=17, pady=9, cursor="hand2", disabledforeground="#7f8ca1", **kwargs)

    def _section(self, parent, title: str, hint: str = ""):
        card = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", pady=(0, 12))
        inner = tk.Frame(card, bg=CARD)
        inner.pack(fill="both", padx=20, pady=15)
        self._label(inner, title, size=11, weight="bold", anchor="w").pack(fill="x")
        if hint:
            label = self._label(inner, hint, size=9, color=MUTED, anchor="w", justify="left")
            label.pack(fill="x", pady=(3, 0))
            label.bind("<Configure>", lambda event: event.widget.configure(wraplength=max(1, event.width)))
        return inner

    def _layout(self) -> None:
        # The scope and Stop button stay available even when settings scroll off screen.
        footer = tk.Frame(self.root, bg=BG, padx=20, pady=10)
        footer.pack(side="bottom", fill="x")
        viewport = tk.Frame(self.root, bg=BG)
        viewport.pack(fill="both", expand=True)
        self.page = tk.Canvas(viewport, bg=BG, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(viewport, orient="vertical", command=self.page.yview)
        scrollbar.pack(side="right", fill="y")
        self.page.pack(side="left", fill="both", expand=True)
        self.page.configure(yscrollcommand=scrollbar.set)
        outer = tk.Frame(self.page, bg=BG, padx=30, pady=22)
        content = self.page.create_window((0, 0), window=outer, anchor="nw")
        outer.bind("<Configure>", lambda _event: self.page.configure(scrollregion=self.page.bbox("all")))
        self.page.bind("<Configure>", lambda event: self.page.itemconfigure(content, width=event.width))
        self.root.bind_all("<MouseWheel>", self._scroll_page, add="+")
        heading = tk.Frame(outer, bg=BG)
        heading.pack(fill="x", pady=(0, 16))
        self._label(heading, "A2A", size=23, weight="bold", bg=BG).pack(side="left")
        self._label(heading, "LIVE TRANSLATION", size=9, color=ACCENT, weight="bold", bg=BG).pack(side="left", padx=12, pady=(8, 0))
        self._label(heading, "Windows preview", size=9, color=MUTED, bg=BG).pack(side="right")

        source = self._section(outer, "Audio source",
                               "Choose an app and its child processes or all system audio except A2A. "
                               "Only capture speech you have permission to process.")
        line = tk.Frame(source, bg=CARD)
        line.pack(fill="x", pady=(10, 0))
        self.source_box = ttk.Combobox(line, state="readonly", textvariable=self.source_var)
        self.source_box.pack(side="left", fill="x", expand=True)
        self.source_box.bind("<<ComboboxSelected>>", lambda _event: self._update_controls())
        self.refresh_button = self._button(line, "Refresh", self.refresh)
        self.refresh_button.pack(side="left", padx=(10, 0))

        settings = self._section(outer, "Translation")
        row = tk.Frame(settings, bg=CARD)
        row.pack(fill="x", pady=(10, 0))
        left = tk.Frame(row, bg=CARD)
        left.pack(side="left", fill="x", expand=True, padx=(0, 9))
        right = tk.Frame(row, bg=CARD)
        right.pack(side="left", fill="x", expand=True, padx=(9, 0))
        self._label(left, "Direction", size=9, color=MUTED, anchor="w").pack(fill="x", pady=(0, 5))
        self.direction_box = ttk.Combobox(left, state="readonly", textvariable=self.direction,
                                        values=("Mandarin → English", "English → Mandarin"))
        self.direction_box.pack(fill="x")
        self._label(right, "Output device", size=9, color=MUTED, anchor="w").pack(fill="x", pady=(0, 5))
        self.output_box = ttk.Combobox(right, state="readonly", textvariable=self.output_var,
                                     values=("System default",))
        self.output_box.pack(fill="x")

        row2 = tk.Frame(settings, bg=CARD)
        row2.pack(fill="x", pady=(12, 0))
        radio = dict(variable=self.mode, command=self._update_controls, bg=CARD, fg=INK, activebackground=CARD,
                     selectcolor=CARD, disabledforeground=MUTED, font=("Segoe UI", 10), highlightthickness=0)
        self.voice_radio = tk.Radiobutton(row2, text="Original voices", value="voice", **radio)
        self.voice_radio.pack(side="left")
        self.system_radio = tk.Radiobutton(row2, text="System voice", value="system", **radio)
        self.system_radio.pack(side="left", padx=(15, 0))
        self.caption_radio = tk.Radiobutton(row2, text="Captions only", value="captions", **radio)
        self.caption_radio.pack(side="left", padx=15)
        translator_row = tk.Frame(settings, bg=CARD)
        translator_row.pack(fill="x", pady=(8, 0))
        self._label(translator_row, "Translation", size=9, color=MUTED).pack(side="left", padx=(0, 7))
        self.translator_box = ttk.Combobox(translator_row, state="readonly", width=30, textvariable=self.translator,
                                            values=("Hy-SimulMT (direct audio)", "Qwen (text translation)"))
        self.translator_box.pack(side="left")
        self.translator_box.bind("<<ComboboxSelected>>", lambda _: self._update_controls())
        self.setup_button = self._button(translator_row, "Set up models", self.setup_models)
        self.setup_button.pack(side="right")
        compute_row = tk.Frame(settings, bg=CARD)
        compute_row.pack(fill="x", pady=(8, 0))
        self._label(compute_row, "Compute", size=9, color=MUTED).pack(side="left", padx=(0, 7))
        self.device_box = ttk.Combobox(compute_row, state="readonly", width=17, textvariable=self.device,
                                     values=("Automatic", "AMD GPU (Gufo)", "NVIDIA GPU", "CPU"))
        self.device_box.pack(side="left")
        self.device_box.bind("<<ComboboxSelected>>", lambda _: self._update_controls())
        self.timed_asr_check = tk.Checkbutton(settings, text="Use timed speech recognition on CPU (AMD GPU mode)",
                                             variable=self.timed_asr, bg=CARD, fg=INK, activebackground=CARD,
                                             activeforeground=INK, selectcolor=CARD, disabledforeground=MUTED,
                                             font=("Segoe UI", 10), highlightthickness=0, anchor="w")
        self.timed_asr_check.pack(fill="x", pady=(8, 0))
        self.speakers_check = tk.Checkbutton(settings, text="Learn a separate voice for each speaker (experimental)",
                                            variable=self.multiple_speakers, command=self._update_controls,
                                            bg=CARD, fg=INK, activebackground=CARD, activeforeground=INK,
                                            selectcolor=CARD, disabledforeground=MUTED,
                                            font=("Segoe UI", 10), highlightthickness=0, anchor="w")
        self.speakers_check.pack(fill="x", pady=(8, 0))
        self.quality_check = tk.Checkbutton(settings, text="Prioritize complete phrases (more delay, fewer skipped lines)",
                                            variable=self.quality_first, bg=CARD, fg=INK, activebackground=CARD,
                                            activeforeground=INK, selectcolor=CARD, disabledforeground=MUTED,
                                            font=("Segoe UI", 10), highlightthickness=0, anchor="w")
        self.quality_check.pack(fill="x", pady=(10, 0))
        mode_hint = self._label(settings, "", textvariable=self.mode_hint, size=9, color=MUTED,
                                anchor="w", justify="left")
        mode_hint.pack(fill="x", pady=(8, 0))
        mode_hint.bind("<Configure>", lambda event: event.widget.configure(wraplength=max(1, event.width)))

        playback = self._section(outer, "Playback settings",
                                 "Show a selected window late so translated speech meets the actor. "
                                 "Frames stay in memory and disappear when the session stops.")
        self.background_check = tk.Checkbutton(playback, text="Keep music and effects (experimental RNNoise bed)",
                                               variable=self.background, command=self._update_controls,
                                               bg=CARD, fg=INK, activebackground=CARD, activeforeground=INK,
                                               selectcolor=CARD, disabledforeground=MUTED,
                                               font=("Segoe UI", 10), highlightthickness=0, anchor="w")
        self.background_check.pack(fill="x", pady=(10, 0))
        self.picture_check = tk.Checkbutton(playback, text="Match picture to translated speech",
                                            variable=self.picture, command=self._toggle_picture,
                                            bg=CARD, fg=INK, activebackground=CARD, activeforeground=INK,
                                            selectcolor=CARD, disabledforeground=MUTED,
                                            font=("Segoe UI", 10), highlightthickness=0, anchor="w")
        self.picture_check.pack(fill="x", pady=(10, 0))
        picture_row = tk.Frame(playback, bg=CARD)
        picture_row.pack(fill="x", pady=(10, 0))
        self._label(picture_row, "Window", size=9, color=MUTED).pack(side="left", padx=(0, 7))
        self.video_box = ttk.Combobox(picture_row, state="readonly", textvariable=self.video_var)
        self.video_box.pack(side="left", fill="x", expand=True)
        self._label(picture_row, "Delay (s)", size=9, color=MUTED).pack(side="left", padx=(12, 7))
        self.delay_box = ttk.Combobox(picture_row, state="readonly", width=4, textvariable=self.picture_delay,
                                      values=("4", "6", "8", "10", "12"))
        self.delay_box.pack(side="left")

        capture_line = tk.Frame(footer, bg=BG)
        capture_line.pack(fill="x", pady=(0, 6))
        self._label(capture_line, "", textvariable=self.input_level, size=9, color=INK, bg=BG).pack(side="right")
        self.capture_label = self._label(capture_line, "", textvariable=self.capture_status, size=10, weight="bold",
                                         color=MUTED, bg=BG, anchor="w")
        self.capture_label.pack(side="left", fill="x", expand=True)
        actions = tk.Frame(footer, bg=BG)
        actions.pack(fill="x", pady=(0, 8))
        self.start_button = self._button(actions, "Start translation", self.start, primary=True)
        self.start_button.pack(side="left")
        self.stop_button = self._button(actions, "Stop", self.stop)
        self.stop_button.pack(side="left", padx=(8, 0))
        self._label(actions, "Listen to", size=9, color=MUTED, bg=BG).pack(side="left", padx=(24, 7))
        self.listen_box = ttk.Combobox(actions, state="readonly", width=13, textvariable=self.playback,
                                     values=("translated", "original"))
        self.listen_box.pack(side="left")
        self.listen_box.bind("<<ComboboxSelected>>", self.set_playback)

        statusline = tk.Frame(footer, bg=BG)
        statusline.pack(fill="x", pady=(0, 8))
        status = self._label(statusline, "", textvariable=self.status, color=MUTED, size=9, bg=BG,
                             anchor="w", justify="left")
        status.pack(fill="x")
        status.bind("<Configure>", lambda event: event.widget.configure(wraplength=max(1, event.width)))
        self.progress = ttk.Progressbar(footer, mode="indeterminate", style="TProgressbar")
        self.progress.pack(fill="x")

        caption_card = tk.Frame(outer, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        caption_card.pack(fill="both", expand=True)
        head = tk.Frame(caption_card, bg=CARD)
        head.pack(fill="x", padx=20, pady=(12, 4))
        self._label(head, "Live captions", size=11, weight="bold").pack(side="left")
        self._label(head, "Cleared when the session stops", size=9, color=MUTED).pack(side="right")
        caption_frame = tk.Frame(caption_card, bg=CARD)
        caption_frame.pack(fill="both", expand=True, padx=20, pady=(0, 12))
        scroll = ttk.Scrollbar(caption_frame)
        scroll.pack(side="right", fill="y")
        self.captions = tk.Text(caption_frame, wrap="word", bg=CARD, fg=INK, bd=0, relief="flat",
                                font=("Segoe UI", 11), cursor="arrow", yscrollcommand=scroll.set,
                                state="disabled", highlightthickness=0, spacing3=7, height=5)
        self.captions.pack(fill="both", expand=True)
        scroll.config(command=self.captions.yview)
        self.captions.tag_configure("source", foreground=MUTED)
        self.captions.tag_configure("target", foreground=INK, font=("Segoe UI", 11, "bold"))

    def _scroll_page(self, event) -> str | None:
        # Text and dropdown lists handle their own wheel events.
        if event.widget.winfo_class() in ("Text", "Listbox", "TCombobox"):
            return None
        self.page.yview_scroll(-int(event.delta / 120), "units")
        return "break"

    def refresh(self) -> None:
        if self.session or self.setup or self.closing or self.discovering:
            return
        self.discovering = True
        self._update_controls()
        self.status.set("Looking for audio sessions…")

        def work():
            try:
                self.discovery.put((enumerate_devices(), None))
            except Exception as error:
                self.discovery.put((None, str(error)))

        threading.Thread(target=work, daemon=True).start()

    def _apply_discovery(self, data, error) -> None:
        self.discovering = False
        if error:
            self.sources = []
            self.source_box["values"] = []
            self.source_var.set("")
            self.status.set("Could not list audio sources: " + error)
            self._update_controls()
            return
        old_source = self.sources[self.source_box.current()] if 0 <= self.source_box.current() < len(self.sources) else None
        old_output = self.outputs[self.output_box.current()].id if 0 <= self.output_box.current() < len(self.outputs) else ""
        self.sources, self.outputs = data
        self.source_box["values"] = [s.label for s in self.sources]
        self.output_box["values"] = [o.name for o in self.outputs]
        selected = retained_source(old_source, self.sources)
        if selected is not None:
            self.source_box.current(selected)
        else:
            self.source_var.set("")
        self.output_box.current(next((i for i, o in enumerate(self.outputs) if o.id == old_output), 0))
        if not self.session and not self.setup:
            if old_source is not None and selected is None:
                self.status.set("The previous source is unavailable. Choose a source again.")
            else:
                self.status.set("Choose a source, then start translation." if self.sources
                                else "No audio sessions found. Start playback in an app and press Refresh.")
        self._update_controls()

    def _toggle_picture(self) -> None:
        if self.picture.get():
            self.refresh_windows()
        self._update_controls()

    def refresh_windows(self) -> None:
        from .video.windows import enumerate_windows

        self.video_choices = enumerate_windows()
        self.video_box["values"] = [choice.label for choice in self.video_choices]
        self.video_var.set("" if self.video_choices else "No shareable windows found")

    def _require_window(self, options: SessionOptions) -> None:
        from .video.windows import enumerate_windows

        if any(w.hwnd == options.video_hwnd and w.pid == options.video_pid for w in enumerate_windows()):
            return
        self.refresh_windows()  # the closed window must not stay selectable
        raise RuntimeError("The source window closed or changed. Select it again.")

    def _stop_picture(self) -> None:
        if self.picture_window is not None:
            self.picture_window.stop()
            self.picture_window = None

    def _update_controls(self) -> None:
        busy = self.session is not None or self.setup is not None or self.discovering
        for box in (self.source_box, self.direction_box, self.output_box, self.device_box, self.translator_box):
            box.configure(state="disabled" if busy else "readonly")
        for radio in (self.voice_radio, self.system_radio, self.caption_radio, self.quality_check,
                      self.background_check, self.picture_check, self.timed_asr_check, self.speakers_check):
            radio.configure(state="disabled" if busy else "normal")
        if self._device() != "gufo" or self.translator.get() != "Qwen (text translation)":
            self.timed_asr_check.configure(state="disabled")
        if self.mode.get() != "voice":
            self.speakers_check.configure(state="disabled")
        for box in (self.video_box, self.delay_box):
            box.configure(state="disabled" if busy or self.mode.get() == "captions" or not self.picture.get() else "readonly")
        if self.mode.get() == "captions":
            self.picture_check.configure(state="disabled")
            self.background_check.configure(state="disabled")
        if self.mode.get() == "captions":
            self.quality_check.configure(state="disabled")
        valid_source = 0 <= self.source_box.current() < len(self.sources)
        self.start_button.configure(state="disabled" if busy or not valid_source else "normal")
        self.setup_button.configure(state="disabled" if busy else "normal")
        can_stop = (self.session is not None or self.setup is not None) and not self.stopping
        self.stop_button.configure(state="normal" if can_stop else "disabled",
                                   bg="#a43446" if can_stop else CONTROL)
        self.refresh_button.configure(state="disabled" if busy else "normal")
        self.listen_box.configure(state="disabled" if self.mode.get() == "captions" or self.stopping else "readonly")
        self.mode_hint.set({
            "captions": "Captions only: original audio stays on; no translated speech is played.",
            "system": "System voice: a Windows voice per speaker, cast by pitch. It does not sound like the speakers.",
        }.get(self.mode.get(), ("Original voices: initial silence while each speaker's voice is learned "
                               if self.multiple_speakers.get() else
                               "Original voices: learning one pinned voice for this session ")
                              + "(research-only model). Speaker consent is required."))

    def _device(self) -> str:
        """Automatic is the AMD GPU where Gufo supports it, as at launch. The workers' own "auto"
        knows only CUDA and the CPU, and cannot clone a voice for Hy."""
        automatic = "gufo" if self.gufo_available else "auto"
        return {"Automatic": automatic, "AMD GPU (Gufo)": "gufo", "NVIDIA GPU": "cuda", "CPU": "cpu"}[self.device.get()]

    def _options(self, source=None) -> SessionOptions:
        captions = self.mode.get() == "captions"
        picture = self.picture.get() and not captions
        window = None
        if picture and source is not None:
            index = self.video_box.current()
            if not 0 <= index < len(self.video_choices):
                raise RuntimeError("Choose a window for the delayed picture.")
            window = self.video_choices[index]
        if source and not source.global_mix and source.start_100ns is None:
            raise RuntimeError("Cannot verify the selected app. Press Refresh and choose an accessible app.")
        output_index = self.output_box.current()
        return SessionOptions(
            pid=source.pid if source else 0, global_mix=bool(source and source.global_mix),
            source_start_100ns=source.start_100ns if source else None,
            direction="zh-en" if self.direction.get().startswith("Mandarin") else "en-zh",
            captions_only=captions, playback=self.playback.get(),
            output_id=self.outputs[output_index].id if 0 <= output_index < len(self.outputs) else "",
            device=self._device(),
            timed_asr=self.timed_asr.get(), multiple_speakers=self.multiple_speakers.get(),
            translator="hy-local" if self.translator.get() == "Hy-SimulMT (direct audio)" else "llm",
            voice="system" if self.mode.get() == "system" else "clone", quality_first=self.quality_first.get(),
            picture_delay_ms=int(self.picture_delay.get()) * 1000 if picture else 0,
            video_hwnd=window.hwnd if window else None, video_pid=window.pid if window else None,
            background=self.background.get() and not captions)

    @staticmethod
    def _missing(options: SessionOptions) -> list[str]:
        return preflight(options.captions_only, options.voice, picture=bool(options.picture_delay_ms),
                         background=options.background, device=options.device, timed_asr=options.timed_asr,
                         translator=options.translator)

    def setup_models(self) -> None:
        if self.session or self.setup or self.discovering or self.closing:
            return
        try:
            missing = self._missing(self._options())
            if not missing:
                self.status.set("Models installed for these settings. Choose a source and start translation.")
                return
            if not messagebox.askyesno("Download models", download_prompt(missing), parent=self.root, default="no"):
                self.status.set("Setup canceled. No download started.")
                return
            self.setup = ModelSetupProcess(missing)
            self.status.set("Downloading selected models…")
            self.progress.start(12)
            self._update_controls()
        except Exception as error:
            messagebox.showerror("Cannot set up models", str(error), parent=self.root)

    def start(self) -> None:
        index = self.source_box.current()
        if self.session or self.setup or self.discovering or self.closing or not 0 <= index < len(self.sources):
            return
        try:
            options = self._options(self.sources[index])
            missing = self._missing(options)
            if missing:
                self.status.set("Choose Set up models before starting. Missing models include " + ", ".join(missing))
                return
            if options.picture_delay_ms:
                self._require_window(options)  # before minutes of model loading, and again at capture
            notices = []
            if options.global_mix:
                notices.append("System audio includes every app except A2A, including calls and notifications.")
                if not options.captions_only:
                    notices.append("Voice playback will lower the volume of other apps.")
            if not options.captions_only and options.voice == "clone":
                notices.append("Original voices learns and synthesizes voices from this session. "
                               "Each speaker must agree to voice cloning.")
            if notices:
                prompt = "\n\n".join([*notices, "Do you have permission to proceed with this session?"])
                if not messagebox.askyesno("Confirm capture", prompt, parent=self.root, default="no"):
                    self.status.set("Start canceled. Capture is off.")
                    return
            self._start_session(options)
        except Exception as error:
            if self.session is not None:
                self.stop()
            else:
                self.status.set("Unable to start. Check setup and try again.")
            messagebox.showerror("Cannot start A2A", str(error), parent=self.root)

    def _remember_choices(self) -> None:
        if self.choices_file:
            save_choices(self.choices_file, {name: variable.get() for name, variable in self.remembered.items()})

    def _start_session(self, options: SessionOptions) -> None:
        self._remember_choices()
        self.session = PipelineProcess(options)
        self.active_options = options
        self.played = 0
        self.capture_label.configure(fg=ACCENT)
        self.capture_status.set("Starting · " + self._scope())
        self._clear_captions()
        self.stopping = False
        self.loading_started = time.monotonic()
        self.loading = LoadingStages()
        self.status.set("Loading local models. This can take a few minutes…")
        self.progress.start(12)
        self._update_controls()

    def _scope(self) -> str:
        options = self.active_options
        if options.global_mix:
            return "All system audio except A2A"
        name = next((s.name for s in self.sources if s.pid == options.pid), "App")
        return f"{name} · PID {options.pid}"

    def _start_picture(self) -> None:
        from .video.capture import DelayedCapture
        from .video.tk import DelayedPictureWindow

        options = self.active_options
        self._require_window(options)
        capture = DelayedCapture(options.video_hwnd, options.picture_delay_ms)
        self.picture_window = DelayedPictureWindow(self.root, capture, self._video_error)

    def _video_error(self, message: str) -> None:
        self.status.set("Delayed picture stopped: " + message)

    def set_playback(self, _event=None) -> None:
        if self.session and not self.stopping and self.mode.get() != "captions":
            self.session.send(self.playback.get())
            if self.loading_started is None:
                self.status.set(self._live_status())

    def stop(self) -> None:
        if self.setup and not self.stopping:
            self.stopping = True
            self.status.set("Stopping model download…")
            self.setup.stop()
            self._update_controls()
            return
        if not self.session or self.stopping:
            return
        self.stopping = True
        self.capture_status.set("Stopping capture…")
        self.loading_started = None
        self.status.set("Stopping and restoring source audio…")
        self.session.stop()
        self._clear_captions()
        self._stop_picture()
        self._update_controls()

    def close(self) -> None:
        self._remember_choices()
        if self.session or self.setup:
            self.closing = True
            self.stop()
        else:
            self.root.destroy()

    def _clear_captions(self) -> None:
        self.captions.configure(state="normal")
        self.captions.delete("1.0", "end")
        self.captions.configure(state="disabled")

    def _caption(self, event: dict) -> None:
        kind, text = event.get("caption", ""), event.get("text", "")
        if not isinstance(text, str) or not text or kind not in ("source.final", "target.final"):
            return
        self.captions.configure(state="normal")
        self.captions.insert("end", text + "\n", "target" if kind == "target.final" else "source")
        # Captions are session-only and bounded even for a long-running session.
        if int(self.captions.index("end-1c").split(".")[0]) > 200:
            self.captions.delete("1.0", "51.0")
        self.captions.see("end")
        self.captions.configure(state="disabled")

    def _live_status(self) -> str:
        if self.mode.get() == "captions":
            status = "Captions live · Original audio remains on."
        elif self.playback.get() == "original":
            status = "Listening to original audio · Translation continues."
        elif self.mode.get() == "system":
            status = "System voice · Waiting for translated speech."
        else:
            status = "Waiting for a voice and translated speech."
        if self.played and self.playback.get() == "translated" and self.mode.get() != "captions":
            status = f"Translated phrases started · {self.played}"
        return self._with_warning(status)

    def _with_warning(self, status: str) -> str:
        warning = self.loading.warning
        return f"{warning} · {status}" if warning else status

    def _status_update(self, message: str) -> None:
        if self.loading.update(message):
            pass
        elif message.startswith("live:") and self.loading_started is not None:
            self.loading_started = None
            self.progress.stop()
            self.progress["value"] = 0
            self.capture_label.configure(fg="#ff958e")
            self.capture_status.set("● Capturing · " + self._scope())
            if self.active_options.picture_delay_ms and self.session.poll() is None:
                try:
                    self._start_picture()
                except Exception as error:
                    self.session.last_failure = "Picture capture failed. Select the window again and restart."
                    self.stop()
                    messagebox.showerror("Cannot start delayed picture", str(error), parent=self.root)
                    return
                self.capture_status.set("● Capturing window + " + self._scope())
            self.status.set(self._live_status())
        elif message.startswith("voice profile") and message.endswith("failed"):
            self.status.set(self._with_warning("Voice preparation failed. Try clearer speech or switch to System voice."))
        elif message.startswith("voice profile"):
            self.status.set(self._with_warning(voice_progress_text({"voice_status": "ready"})))
        elif message.startswith("stopping:"):
            self.status.set("Finishing translation…")

    def _poll(self) -> None:
        try:
            while True:
                data, error = self.discovery.get_nowait()
                self._apply_discovery(data, error)
        except queue.Empty:
            pass
        if self.setup:
            try:
                while True:
                    kind, value = self.setup.events.get_nowait()
                    if kind == "status" and not self.stopping:
                        self.status.set("Downloading models: " + str(value))
                    elif kind == "done":
                        code, last_line = value
                        self.setup = None
                        self.progress.stop()
                        self.progress["value"] = 0
                        if self.closing:
                            self.root.destroy()
                            return
                        if self.stopping:
                            self.stopping = False
                            self.status.set("Model download stopped. Choose Set up models to resume.")
                        elif code:
                            self.status.set("Model download failed. Choose Set up models to retry.")
                            messagebox.showerror("Cannot download models", str(last_line), parent=self.root)
                        else:
                            self.status.set("Models installed. Check the source and press Start translation.")
                        self._update_controls()
                        break
            except queue.Empty:
                pass
        if self.session:
            if self.picture_window and self.picture_window.closed:
                self.picture_window = None
                if not self.stopping:
                    self.capture_status.set("● Capturing · " + self._scope())
            try:
                while True:
                    kind, value = self.session.events.get_nowait()
                    if self.stopping:
                        continue
                    if kind == "status":
                        self._status_update(str(value))
                    elif kind == "event":
                        if value.get("caption"):
                            self._caption(value)
                        elif value.get("voice_status"):
                            self.status.set(self._with_warning(voice_progress_text(value)))
                        elif value.get("ev") == "input.level":
                            peak = value.get("peak_dbfs")
                            if peak is None:
                                self.input_level.set("Waiting for audio")
                            elif peak >= 0:
                                self.input_level.set("Peak 0 dBFS · Check for clipping")
                            else:
                                self.input_level.set(f"Input peak {peak} dBFS")
                        elif value.get("ev") == "play.start":
                            self.played += 1
                            self.status.set(self._live_status())
                        elif value.get("ev") == "fallback.enter":
                            self.status.set("Translation interrupted. Check the source or switch to original audio.")
                        elif value.get("ev") == "fallback.exit":
                            self.status.set(self._live_status())
                        elif value.get("ev") == "error":
                            self.status.set("Audio or model error: " + str(value.get("message", "unknown error")))
            except queue.Empty:
                pass
            code = self.session.poll()
            if code is not None:
                self.progress.stop()
                self.loading_started = None
                self._clear_captions()
                failure = self.session.last_failure
                self._stop_picture()
                self.session = None
                self.active_options = None
                self.capture_label.configure(fg=MUTED)
                self.capture_status.set("Capture off")
                self.input_level.set("")
                self.status.set(failure or ("Session stopped." if code == 0 else
                                            "Session ended with an error. Check the source volume and model setup."))
                self.stopping = False
                if self.closing:
                    self.root.destroy()
                    return
                self._update_controls()
            elif self.loading_started is not None and not self.stopping:
                elapsed = int(time.monotonic() - self.loading_started)
                self.status.set(f"{self.loading.text}… {elapsed}s · First startup may take a few minutes.")
        self.root.after(100, self._poll)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="open and close the window without capture or models")
    args = parser.parse_args()
    if sys.platform != "win32":
        raise SystemExit("The Windows desktop UI requires Windows; use the native A2A app on macOS.")
    root = tk.Tk()
    window = A2AWindow(root, enumerate_on_start=not args.smoke, choices_file=None if args.smoke else CHOICES_FILE)
    if args.smoke:
        # Exercise capture controls and captions without starting devices or workers.
        from types import SimpleNamespace
        from .ui_session import OutputChoice, SourceChoice, SYSTEM_AUDIO

        root.geometry("640x480")
        root.update()
        assert f"v{release_version()}" in root.title()
        assert window.mode.get() == "voice" and window.capture_status.get() == "Capture off"
        assert root.winfo_width() <= 640 and root.winfo_height() <= 480
        assert window.page.bbox("all")[3] > window.page.winfo_height()
        window.page.yview_moveto(1.0)
        root.update()
        assert window.captions.winfo_rooty() + window.captions.winfo_height() <= window.page.winfo_rooty() + window.page.winfo_height()
        for control in (window.source_box, window.refresh_button, window.device_box, window.setup_button,
                        window.start_button, window.stop_button, window.listen_box):
            assert control.winfo_rootx() + control.winfo_width() <= root.winfo_rootx() + root.winfo_width()
        assert window.page.winfo_rooty() + window.page.winfo_height() <= window.stop_button.winfo_rooty()
        assert window.stop_button.winfo_rooty() + window.stop_button.winfo_height() <= root.winfo_rooty() + root.winfo_height()
        assert root.cget("background") == BG and window.captions.cget("background") == CARD
        outputs = [OutputChoice("", "System default")]
        app = SourceChoice(123, "player.exe", True, start_100ns=456)
        window._apply_discovery(([SYSTEM_AUDIO, app], outputs), None)
        assert window.source_box.current() == -1 and window.start_button.cget("state") == "disabled"
        window.source_box.current(1)
        window._apply_discovery(([SYSTEM_AUDIO], outputs), None)
        assert window.source_box.current() == -1 and window.start_button.cget("state") == "disabled"
        window.source_box.current(0)
        window.active_options = window._options(SYSTEM_AUDIO)
        window.loading_started = time.monotonic()
        stopped = threading.Event()
        window.session = SimpleNamespace(events=queue.Queue(), last_failure=None, stop=stopped.set,
                                         poll=lambda: 0 if stopped.is_set() else None)
        window._update_controls()
        window.session.events.put(("status", "live: translating"))
        window.session.events.put(("event", {"ev": "input.level", "peak_dbfs": -12}))
        window.session.events.put(("event", {"ev": "play.start"}))
        window._poll()
        assert "All system audio" in window.capture_status.get() and "-12" in window.input_level.get()
        assert window.played == 1 and window.stop_button.cget("state") == "normal"
        window.loading.update("recognizer ready: cpu (int8; slow recognition, 6.4 s per decode)")
        window.session.events.put(("event", {"voice_status": "ready", "seconds": 3}))
        window._poll()
        root.update_idletasks()
        assert "lag" in window.status.get() and "Voice prepared" in window.status.get()
        assert window.stop_button.winfo_rooty() + window.stop_button.winfo_height() <= root.winfo_rooty() + root.winfo_height()
        window._caption({"caption": "target.final", "text": "Synthetic caption."})
        assert "Synthetic caption." in window.captions.get("1.0", "end")
        window.stop_button.invoke()
        assert stopped.is_set()
        assert not window.captions.get("1.0", "end").strip()
        window._poll()
        assert window.capture_status.get() == "Capture off" and not window.input_level.get()
        window.session = SimpleNamespace(events=queue.Queue(), last_failure="Synthetic failure", poll=lambda: 1)
        window._poll()
        assert window.status.get() == "Synthetic failure"
        root.after(500, root.destroy)
    root.mainloop()
    if args.smoke and sys.stdout is not None:
        print("Windows UI smoke passed")


if __name__ == "__main__":
    main()
