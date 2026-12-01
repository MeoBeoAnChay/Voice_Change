import ctypes
import glob
import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import sounddevice as sd

from voice_changer import (
    BLOCK_SIZE,
    STREAM_SR,
    RealtimeRVC,
)

APP_TITLE = "AI voice change - Mạnh đẹp trai bố đời quá"

# Ensure pythonw.exe (no console) never crashes when libraries print to stdout/stderr
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# Set Windows taskbar AppUserModelID so custom icon shows on taskbar
try:
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("antigravity.aivoicechange.manh.1")
except Exception:
    pass


def list_audio_devices() -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Return clean (input_devices, output_devices) preferring WASAPI/MME and skipping unstable WDM-KS."""
    inputs: list[tuple[int, str]] = []
    outputs: list[tuple[int, str]] = []
    hostapis = sd.query_hostapis()

    # Prefer Windows WASAPI first, then MME, then DirectSound; skip Windows WDM-KS (causes -9999 errors)
    preferred_order = {"Windows WASAPI": 0, "MME": 1, "Windows DirectSound": 2}

    raw_in: list[tuple[int, int, str]] = []
    raw_out: list[tuple[int, int, str]] = []

    for idx, dev in enumerate(sd.query_devices()):
        api_name = hostapis[dev["hostapi"]]["name"]
        if "WDM-KS" in api_name:
            continue
        rank = preferred_order.get(api_name, 3)
        short_api = "WASAPI" if "WASAPI" in api_name else api_name
        label = f"[{idx}] {dev['name']} ({short_api})"
        if dev["max_input_channels"] > 0 and "cable output" not in dev["name"].lower():
            raw_in.append((rank, idx, label))
        if dev["max_output_channels"] > 0:
            raw_out.append((rank, idx, label))

    raw_in.sort(key=lambda x: (x[0], x[1]))
    raw_out.sort(key=lambda x: (x[0], x[1]))
    inputs = [(idx, lbl) for _, idx, lbl in raw_in]
    outputs = [(idx, lbl) for _, idx, lbl in raw_out]
    return inputs, outputs


def pick_best_mic(inputs: list[tuple[int, str]]) -> str:
    """Pick a real physical microphone (avoid selecting CABLE Output as input)."""
    for _idx, lbl in inputs:
        low = lbl.lower()
        if "wasapi" in low and ("microphone" in low or "mic" in low) and "cable" not in low:
            return lbl
    for _idx, lbl in inputs:
        low = lbl.lower()
        if ("microphone" in low or "mic" in low) and "cable" not in low:
            return lbl
    return inputs[0][1] if inputs else ""


def pick_best_output(outputs: list[tuple[int, str]]) -> str:
    """Pick CABLE Input (VB-Audio Virtual Cable) by default for Discord/Mess/Zalo."""
    for _idx, lbl in outputs:
        low = lbl.lower()
        if "wasapi" in low and "cable input" in low:
            return lbl
    for _idx, lbl in outputs:
        if "cable input" in lbl.lower():
            return lbl
    return outputs[0][1] if outputs else ""


def scan_models(models_dir: str = "models") -> list[str]:
    """Return all .pth files inside models_dir."""
    if not os.path.isdir(models_dir):
        return []
    return sorted(glob.glob(os.path.join(models_dir, "**", "*.pth"), recursive=True))


def find_matching_index(pth_path: str) -> str:
    """Find a matching .index file in the same directory as pth_path."""
    folder = os.path.dirname(pth_path)
    indices = glob.glob(os.path.join(folder, "*.index"))
    return indices[0] if indices else ""


class VoiceChangerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("760x700")
        self.root.minsize(740, 680)
        self.root.configure(bg="#121217")

        ico_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "logo.ico")
        if os.path.isfile(ico_path):
            self.root.iconbitmap(ico_path)

        self.engine: RealtimeRVC | None = None
        self.loaded_model_key: tuple[str, str, str] | None = None
        self.running = False
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.in_stream: sd.InputStream | None = None
        self.out_stream: sd.OutputStream | None = None

        self.in_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.out_buffer = np.zeros(0, dtype=np.float32)
        self.out_lock = threading.Lock()
        self.current_rms = 0.0

        # Tk Variables
        self.mic_var = tk.StringVar()
        self.out_var = tk.StringVar()
        self.model_var = tk.StringVar()
        self.version_var = tk.StringVar(value="v2")
        self.device_var = tk.StringVar(value="cuda:0")
        self.f0_var = tk.StringVar(value="rmvpe")
        self.pitch_var = tk.IntVar(value=12)
        self.index_rate_var = tk.DoubleVar(value=0.50)
        self.threshold_var = tk.DoubleVar(value=0.002)
        self.hop_var = tk.DoubleVar(value=0.30)
        self.passthrough_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Sẵn sàng — Chọn Mic + Model rồi bấm BẬT GIỌNG AI")

        self.input_map: dict[str, int] = {}
        self.output_map: dict[str, int] = {}

        self._setup_style()
        self._build_ui()
        self._refresh_devices()
        self._refresh_models()
        self._poll_meter()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#121217")
        style.configure("Card.TFrame", background="#1e1e26")
        style.configure("Card.TLabelframe", background="#1e1e26", foreground="#e4e4e7", borderwidth=1)
        style.configure(
            "Card.TLabelframe.Label",
            background="#1e1e26",
            foreground="#38bdf8",
            font=("Segoe UI", 10, "bold"),
        )
        style.configure("TLabel", background="#1e1e26", foreground="#e4e4e7", font=("Segoe UI", 9))
        style.configure("Hint.TLabel", background="#1e1e26", foreground="#9ca3af", font=("Segoe UI", 8))
        style.configure("Header.TLabel", background="#121217", foreground="#f8fafc", font=("Segoe UI", 14, "bold"))
        style.configure("SubHeader.TLabel", background="#121217", foreground="#94a3b8", font=("Segoe UI", 9))
        style.configure("Status.TLabel", background="#121217", foreground="#cbd5e1", font=("Segoe UI", 9, "bold"))
        style.configure("TCheckbutton", background="#1e1e26", foreground="#e4e4e7", font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=5)

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=16)
        main.pack(fill="both", expand=True)

        # Header
        ttk.Label(main, text=APP_TITLE, style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            main,
            text="Chuyển đổi giọng nói thời gian thực (Mic thật → AI RVC → VB-Cable cho Mess / Discord / Zalo)",
            style="SubHeader.TLabel",
        ).pack(anchor="w", pady=(2, 12))

        # --- 1. Audio Devices ---
        dev_frame = ttk.LabelFrame(main, text="1. Thiết bị âm thanh", style="Card.TLabelframe", padding=12)
        dev_frame.pack(fill="x", pady=(0, 10))
        dev_frame.columnconfigure(1, weight=1)

        ttk.Label(dev_frame, text="Mic đầu vào (Giọng của bạn):").grid(row=0, column=0, sticky="w", pady=4)
        self.mic_cb = ttk.Combobox(dev_frame, textvariable=self.mic_var, state="readonly")
        self.mic_cb.grid(row=0, column=1, sticky="ew", padx=8, pady=4)

        ttk.Label(dev_frame, text="Đầu ra (Chọn CABLE Input):").grid(row=1, column=0, sticky="w", pady=4)
        self.out_cb = ttk.Combobox(dev_frame, textvariable=self.out_var, state="readonly")
        self.out_cb.grid(row=1, column=1, sticky="ew", padx=8, pady=4)

        ttk.Button(dev_frame, text="Làm mới", command=self._refresh_devices, width=11).grid(
            row=0, column=2, rowspan=2, padx=(4, 0)
        )

        # --- 2. Model & Presets ---
        mod_frame = ttk.LabelFrame(main, text="2. Chọn giọng AI & Chế độ nhanh", style="Card.TLabelframe", padding=12)
        mod_frame.pack(fill="x", pady=(0, 10))
        mod_frame.columnconfigure(1, weight=1)

        ttk.Label(mod_frame, text="File Model (.pth):").grid(row=0, column=0, sticky="w", pady=4)
        self.model_cb = ttk.Combobox(mod_frame, textvariable=self.model_var)
        self.model_cb.grid(row=0, column=1, sticky="ew", padx=8, pady=4)
        ttk.Button(mod_frame, text="Chọn file...", command=self._browse_model, width=11).grid(row=0, column=2, padx=(4, 0))

        opt_row = ttk.Frame(mod_frame, style="Card.TFrame")
        opt_row.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        ttk.Label(opt_row, text="Phiên bản:").pack(side="left")
        ttk.Combobox(opt_row, textvariable=self.version_var, values=["v2", "v1"], state="readonly", width=5).pack(
            side="left", padx=(4, 14)
        )
        ttk.Label(opt_row, text="Chạy trên:").pack(side="left")
        ttk.Combobox(opt_row, textvariable=self.device_var, values=["cuda:0", "cpu:0"], state="readonly", width=8).pack(
            side="left", padx=(4, 14)
        )
        ttk.Label(opt_row, text="Thuật toán:").pack(side="left")
        ttk.Combobox(
            opt_row, textvariable=self.f0_var, values=["rmvpe", "pm", "harvest", "crepe"], state="readonly", width=8
        ).pack(side="left", padx=(4, 16))

        ttk.Label(opt_row, text="Chọn nhanh:").pack(side="left")
        ttk.Button(opt_row, text="Nữ (+12)", command=lambda: self._apply_pitch(12), width=8).pack(side="left", padx=2)
        ttk.Button(opt_row, text="Nữ nhẹ (+8)", command=lambda: self._apply_pitch(8), width=10).pack(side="left", padx=2)
        ttk.Button(opt_row, text="Nam (-6)", command=lambda: self._apply_pitch(-6), width=8).pack(side="left", padx=2)

        # --- 3. Tuning Controls ---
        tune_frame = ttk.LabelFrame(
            main, text="3. Tinh chỉnh giọng (kéo trực tiếp ngay khi đang nói)", style="Card.TLabelframe", padding=12
        )
        tune_frame.pack(fill="x", pady=(0, 10))
        tune_frame.columnconfigure(1, weight=1)

        # Pitch
        ttk.Label(tune_frame, text="Độ cao giọng (Pitch):").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Scale(
            tune_frame, from_=-12, to=24, variable=self.pitch_var, orient="horizontal",
            command=lambda _v: self._update_live_params()
        ).grid(row=0, column=1, sticky="ew", padx=12, pady=4)
        self.pitch_val = ttk.Label(tune_frame, text="+12", width=7, anchor="e")
        self.pitch_val.grid(row=0, column=2, sticky="e")

        # Index Rate
        ttk.Label(tune_frame, text="Độ giống giọng mẫu (Index):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Scale(
            tune_frame, from_=0.0, to=1.0, variable=self.index_rate_var, orient="horizontal",
            command=lambda _v: self._update_live_params()
        ).grid(row=1, column=1, sticky="ew", padx=12, pady=4)
        self.idx_val = ttk.Label(tune_frame, text="0.50", width=7, anchor="e")
        self.idx_val.grid(row=1, column=2, sticky="e")

        # Noise Gate
        ttk.Label(tune_frame, text="Chống ồn nền (Noise Gate):").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Scale(
            tune_frame, from_=0.0, to=0.02, variable=self.threshold_var, orient="horizontal",
            command=lambda _v: self._update_live_params()
        ).grid(row=2, column=1, sticky="ew", padx=12, pady=4)
        self.thr_val = ttk.Label(tune_frame, text="0.002", width=7, anchor="e")
        self.thr_val.grid(row=2, column=2, sticky="e")

        # Hop Sec
        ttk.Label(tune_frame, text="Độ trễ / Nhịp (Hop):").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Scale(
            tune_frame, from_=0.20, to=0.80, variable=self.hop_var, orient="horizontal",
            command=lambda _v: self.hop_val.config(text=f"{self.hop_var.get():.2f}s")
        ).grid(row=3, column=1, sticky="ew", padx=12, pady=4)
        self.hop_val = ttk.Label(tune_frame, text="0.30s", width=7, anchor="e")
        self.hop_val.grid(row=3, column=2, sticky="e")

        ttk.Checkbutton(
            tune_frame, text="Tạm nghe giọng gốc (tắt AI tạm thời)", variable=self.passthrough_var
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))

        # --- 4. Meter & Big On/Off Button ---
        ctrl_frame = ttk.Frame(main)
        ctrl_frame.pack(fill="x", pady=(4, 8))
        ctrl_frame.columnconfigure(0, weight=1)

        self.meter = ttk.Progressbar(ctrl_frame, orient="horizontal", mode="determinate", maximum=100)
        self.meter.grid(row=0, column=0, sticky="ew", padx=(0, 14), ipady=6)

        self.toggle_btn = tk.Button(
            ctrl_frame,
            text="BẬT GIỌNG AI",
            command=self._toggle_stream,
            bg="#16a34a",
            fg="#ffffff",
            activebackground="#15803d",
            activeforeground="#ffffff",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            cursor="hand2",
            width=18,
            pady=8,
        )
        self.toggle_btn.grid(row=0, column=1, sticky="e")

        ttk.Label(main, textvariable=self.status_var, style="Status.TLabel").pack(anchor="w", pady=(0, 6))

        # --- Log Box ---
        self.log_box = tk.Text(
            main, height=6, bg="#09090b", fg="#a1a1aa", font=("Consolas", 8), state="disabled", bd=0, padx=8, pady=6
        )
        self.log_box.pack(fill="both", expand=True)

    def _apply_pitch(self, pitch: int) -> None:
        self.pitch_var.set(pitch)
        self._update_live_params()

    def _log(self, msg: str) -> None:
        self.log_queue.put(msg)

    def _drain_logs(self) -> None:
        lines: list[str] = []
        while not self.log_queue.empty():
            try:
                lines.append(self.log_queue.get_nowait())
            except queue.Empty:
                break
        if lines:
            self.log_box.configure(state="normal")
            self.log_box.insert("end", "\n".join(lines) + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

    def _refresh_devices(self) -> None:
        inputs, outputs = list_audio_devices()
        self.input_map = {lbl: idx for idx, lbl in inputs}
        self.output_map = {lbl: idx for idx, lbl in outputs}

        self.mic_cb["values"] = list(self.input_map.keys())
        self.out_cb["values"] = list(self.output_map.keys())

        best_in = pick_best_mic(inputs)
        best_out = pick_best_output(outputs)
        if best_in:
            self.mic_var.set(best_in)
        if best_out:
            self.out_var.set(best_out)

    def _refresh_models(self) -> None:
        models = scan_models("models")
        self.model_cb["values"] = models
        if models and not self.model_var.get():
            self.model_var.set(models[0])

    def _browse_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn file model RVC (.pth)",
            filetypes=[("RVC Model", "*.pth"), ("All Files", "*.*")],
        )
        if path:
            self.model_var.set(path)

    def _update_live_params(self) -> None:
        pitch = int(round(self.pitch_var.get()))
        idx_rate = round(self.index_rate_var.get(), 2)
        thr = round(self.threshold_var.get(), 3)
        self.pitch_val.config(text=f"{pitch:+d}")
        self.idx_val.config(text=f"{idx_rate:.2f}")
        self.thr_val.config(text=f"{thr:.3f}")
        if self.engine is not None:
            self.engine.pitch = pitch
            self.engine.index_rate = idx_rate
            self.engine.f0_method = self.f0_var.get()

    def _poll_meter(self) -> None:
        self._drain_logs()
        level = min(100.0, self.current_rms * 800.0) if self.running else 0.0
        self.meter["value"] = level
        self.root.after(50, self._poll_meter)

    def _toggle_stream(self) -> None:
        if self.running:
            self._stop_stream()
        else:
            self._start_stream()

    def _set_btn_state(self, text: str, bg: str, active_bg: str, enabled: bool = True) -> None:
        self.toggle_btn.configure(
            text=text,
            bg=bg,
            activebackground=active_bg,
            state="normal" if enabled else "disabled",
        )

    def _start_stream(self) -> None:
        model_path = self.model_var.get().strip()
        if not model_path or not os.path.isfile(model_path):
            messagebox.showerror("Thiếu model", "Vui lòng chọn file model giọng (.pth) hợp lệ trong thư mục models/.")
            return

        mic_lbl = self.mic_var.get()
        out_lbl = self.out_var.get()
        if mic_lbl not in self.input_map or out_lbl not in self.output_map:
            messagebox.showerror("Thiếu thiết bị", "Vui lòng chọn Mic đầu vào và Đầu ra (CABLE Input).")
            return

        mic_id = self.input_map[mic_lbl]
        out_id = self.output_map[out_lbl]
        version = self.version_var.get()
        device = self.device_var.get()

        self._set_btn_state("ĐANG NẠP AI...", "#ca8a04", "#a16207", enabled=False)
        self.status_var.set("Đang nạp mô hình AI RVC vào GPU (chờ vài giây)...")

        def _init_and_run() -> None:
            try:
                model_key = (model_path, version, device)
                if self.engine is None or self.loaded_model_key != model_key:
                    index_path = find_matching_index(model_path)
                    self._log(f"Nạp model: {model_path} ({version}, {device})")
                    if index_path:
                        self._log(f"Index: {index_path}")
                    self.engine = RealtimeRVC(
                        model_path=model_path,
                        index_path=index_path,
                        device=device,
                        pitch=int(round(self.pitch_var.get())),
                        f0_method=self.f0_var.get(),
                        index_rate=round(self.index_rate_var.get(), 2),
                        version=version,
                    )
                    self.loaded_model_key = model_key

                hop_samples = max(BLOCK_SIZE, int(STREAM_SR * self.hop_var.get()))
                context_samples = int(STREAM_SR * 0.60)
                crossfade_samples = min(hop_samples // 2, int(STREAM_SR * 0.06))

                # Warm up GPU
                _ = self.engine.convert_chunk(np.zeros(context_samples + hop_samples, dtype=np.float32))

                self.stop_event.clear()
                while not self.in_queue.empty():
                    self.in_queue.get_nowait()
                with self.out_lock:
                    self.out_buffer = np.zeros(0, dtype=np.float32)

                in_info = sd.query_devices(mic_id)
                out_info = sd.query_devices(out_id)
                in_ch = min(2, int(in_info["max_input_channels"]))
                out_ch = min(2, int(out_info["max_output_channels"]))

                def worker() -> None:
                    input_context = np.zeros(context_samples, dtype=np.float32)
                    pending = np.zeros(0, dtype=np.float32)
                    prev_tail = np.zeros(crossfade_samples, dtype=np.float32)

                    while not self.stop_event.is_set():
                        try:
                            block = self.in_queue.get(timeout=0.1)
                        except queue.Empty:
                            continue

                        pending = np.concatenate([pending, block])
                        while len(pending) >= hop_samples:
                            new_hop = pending[:hop_samples]
                            pending = pending[hop_samples:]

                            window = np.concatenate([input_context, new_hop])
                            input_context = window[-context_samples:].copy()

                            rms = float(np.sqrt(np.mean(new_hop ** 2)))
                            self.current_rms = rms

                            if self.passthrough_var.get():
                                out_hop = new_hop
                            elif rms < self.threshold_var.get():
                                out_hop = np.zeros(hop_samples, dtype=np.float32)
                                prev_tail = np.zeros(crossfade_samples, dtype=np.float32)
                            else:
                                assert self.engine is not None
                                self.engine.pitch = int(round(self.pitch_var.get()))
                                self.engine.index_rate = round(self.index_rate_var.get(), 2)
                                self.engine.f0_method = self.f0_var.get()

                                converted = self.engine.convert_chunk(window)
                                tail_needed = hop_samples + crossfade_samples
                                if len(converted) < tail_needed:
                                    converted = np.pad(converted, (tail_needed - len(converted), 0))
                                segment = converted[-tail_needed:].copy()

                                if crossfade_samples > 0:
                                    fade_in = np.linspace(0.0, 1.0, crossfade_samples, dtype=np.float32)
                                    fade_out = 1.0 - fade_in
                                    segment[crossfade_samples : 2 * crossfade_samples] = (
                                        prev_tail * fade_out
                                        + segment[crossfade_samples : 2 * crossfade_samples] * fade_in
                                    )
                                    prev_tail = segment[-crossfade_samples:].copy()
                                out_hop = segment[crossfade_samples : crossfade_samples + hop_samples]

                            with self.out_lock:
                                self.out_buffer = np.concatenate([self.out_buffer, out_hop])
                                max_buf = hop_samples * 2
                                if len(self.out_buffer) > max_buf:
                                    self.out_buffer = self.out_buffer[-max_buf:]

                def in_callback(indata, frames, time_info, status) -> None:
                    if status:
                        self._log(f"Mic warning: {status}")
                    mono_in = indata[:, 0].copy()
                    try:
                        self.in_queue.put_nowait(mono_in)
                    except queue.Full:
                        pass

                def out_callback(outdata, frames, time_info, status) -> None:
                    if status:
                        self._log(f"Out warning: {status}")
                    with self.out_lock:
                        if len(self.out_buffer) >= frames:
                            mono_out = self.out_buffer[:frames]
                            self.out_buffer = self.out_buffer[frames:]
                        else:
                            mono_out = np.zeros(frames, dtype=np.float32)
                            if len(self.out_buffer) > 0:
                                mono_out[: len(self.out_buffer)] = self.out_buffer
                                self.out_buffer = np.zeros(0, dtype=np.float32)

                    for ch in range(out_ch):
                        outdata[:, ch] = mono_out

                self.worker_thread = threading.Thread(target=worker, daemon=True)
                self.worker_thread.start()

                def _find_mme_fallback(dev_id: int, is_input: bool) -> int | None:
                    orig_name = sd.query_devices(dev_id)["name"][:18].lower()
                    hostapis = sd.query_hostapis()
                    for idx, d in enumerate(sd.query_devices()):
                        if "MME" in hostapis[d["hostapi"]]["name"]:
                            has_ch = d["max_input_channels"] > 0 if is_input else d["max_output_channels"] > 0
                            if has_ch and orig_name in d["name"].lower():
                                return idx
                    return None

                def _open_and_start_streams(in_id: int, out_id: int) -> tuple[sd.InputStream, sd.OutputStream]:
                    i_ch = min(2, int(sd.query_devices(in_id)["max_input_channels"]))
                    o_ch = min(2, int(sd.query_devices(out_id)["max_output_channels"]))

                    def _out_cb(outdata, frames, time_info, status) -> None:
                        if status:
                            self._log(f"Out warning: {status}")
                        with self.out_lock:
                            if len(self.out_buffer) >= frames:
                                mono_out = self.out_buffer[:frames]
                                self.out_buffer = self.out_buffer[frames:]
                            else:
                                mono_out = np.zeros(frames, dtype=np.float32)
                                if len(self.out_buffer) > 0:
                                    mono_out[: len(self.out_buffer)] = self.out_buffer
                                    self.out_buffer = np.zeros(0, dtype=np.float32)
                        for ch in range(o_ch):
                            outdata[:, ch] = mono_out

                    s_in = sd.InputStream(
                        device=in_id,
                        samplerate=STREAM_SR,
                        blocksize=BLOCK_SIZE,
                        channels=i_ch,
                        dtype="float32",
                        callback=in_callback,
                    )
                    s_out = sd.OutputStream(
                        device=out_id,
                        samplerate=STREAM_SR,
                        blocksize=BLOCK_SIZE,
                        channels=o_ch,
                        dtype="float32",
                        callback=_out_cb,
                    )
                    s_in.start()
                    s_out.start()
                    return s_in, s_out

                # Separate InputStream & OutputStream; auto-fallback to MME if WASAPI hits -9999
                cur_mic_id, cur_out_id = mic_id, out_id
                try:
                    self.in_stream, self.out_stream = _open_and_start_streams(cur_mic_id, cur_out_id)
                except sd.PortAudioError as first_err:
                    mme_in = _find_mme_fallback(cur_mic_id, True)
                    mme_out = _find_mme_fallback(cur_out_id, False)
                    if mme_in is not None and mme_out is not None:
                        self._log(f"WASAPI bận ({first_err}), tự chuyển sang MME [{mme_in}] -> [{mme_out}]...")
                        cur_mic_id, cur_out_id = mme_in, mme_out
                        self.in_stream, self.out_stream = _open_and_start_streams(cur_mic_id, cur_out_id)
                    else:
                        raise

                self.running = True
                self._log(f"Đang chạy: Mic [{cur_mic_id}] -> RVC -> Output [{cur_out_id}]")
                self.root.after(0, lambda: self.status_var.set("ĐANG BẬT — Hãy nói vào Mic!"))
                self.root.after(0, lambda: self._set_btn_state("TẮT GIỌNG AI", "#dc2626", "#b91c1c", True))
            except Exception as exc:
                self._log(f"Lỗi: {exc}")
                self.root.after(0, lambda: messagebox.showerror("Lỗi khởi chạy", str(exc)))
                self.root.after(0, lambda: self.status_var.set("Lỗi khởi chạy — Kiểm tra log bên dưới"))
                self.root.after(0, lambda: self._set_btn_state("BẬT GIỌNG AI", "#16a34a", "#15803d", True))

        threading.Thread(target=_init_and_run, daemon=True).start()

    def _stop_stream(self) -> None:
        self.running = False
        self.stop_event.set()
        for st in (self.in_stream, self.out_stream):
            if st is not None:
                try:
                    st.stop()
                    st.close()
                except Exception:
                    pass
        self.in_stream = None
        self.out_stream = None
        if self.worker_thread is not None:
            self.worker_thread.join(timeout=1.5)
            self.worker_thread = None
        self.current_rms = 0.0
        self.status_var.set("Đã tắt — Nhấn BẬT GIỌNG AI để chạy lại")
        self._set_btn_state("BẬT GIỌNG AI", "#16a34a", "#15803d", True)
        self._log("Đã tắt luồng âm thanh.")

    def _on_close(self) -> None:
        self._stop_stream()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    VoiceChangerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
