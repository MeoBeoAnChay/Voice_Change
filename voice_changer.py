import argparse
from collections import deque
import glob
import math
import os
import queue
import threading
import time
import faiss
import numpy as np
import sounddevice as sd
import torch
from scipy.signal import resample_poly

from rvc_python.infer import RVCInference
from rvc_python.modules.vc import pipeline as rvc_pipeline_mod
from rvc_python.modules.vc.utils import load_hubert


def chunk_peak_rms(audio: np.ndarray, frame_len: int = 2400) -> float:
    """Return max RMS across 50ms sub-frames so short/soft syllables are not missed."""
    n = len(audio)
    if n <= frame_len:
        return float(np.sqrt(np.mean(audio ** 2)))
    trim = (n // frame_len) * frame_len
    frames = audio[:trim].reshape(-1, frame_len)
    return float(np.sqrt(np.mean(frames ** 2, axis=1)).max())


class _CachedFaissIndex:
    """Proxy around a FAISS index that caches reconstruct_n in RAM across chunks."""

    def __init__(self, index: faiss.Index) -> None:
        self._index = index
        self.ntotal = index.ntotal
        self._big_npy = index.reconstruct_n(0, index.ntotal)

    def reconstruct_n(self, first: int, n: int) -> np.ndarray:
        if first == 0 and n == self.ntotal:
            return self._big_npy
        return self._index.reconstruct_n(first, n)

    def search(self, x: np.ndarray, k: int):
        return self._index.search(x, k)


_FAISS_CACHE: dict[str, _CachedFaissIndex] = {}
_ORIG_FAISS_READ_INDEX = faiss.read_index


def _cached_faiss_read_index(path: str):
    norm = os.path.abspath(path)
    if norm not in _FAISS_CACHE:
        _FAISS_CACHE[norm] = _CachedFaissIndex(_ORIG_FAISS_READ_INDEX(path))
    return _FAISS_CACHE[norm]


faiss.read_index = _cached_faiss_read_index


DEFAULT_MIC_ID = 31      # Microphone Array (Realtek(R) Audio) - WASAPI
DEFAULT_CABLE_ID = 24    # CABLE Input (VB-Audio Virtual Cable) - WASAPI
STREAM_SR = 48000
HUBERT_SR = 16000
BLOCK_SIZE = 1024


def find_matching_index(pth_path: str) -> str:
    """Find the .index file matching pth_path by stem prefix in the same folder."""
    folder = os.path.dirname(pth_path)
    indices = sorted(glob.glob(os.path.join(folder, "*.index")))
    if not indices:
        return ""
    pth_stem = os.path.splitext(os.path.basename(pth_path))[0].lower()
    # Prefer longest matching prefix (e.g. 'vothimytan' matches 'VoThiMyTan.index')
    best_idx = ""
    best_score = 0
    for idx_path in indices:
        idx_stem = os.path.splitext(os.path.basename(idx_path))[0].lower()
        prefix_len = len(os.path.commonprefix([pth_stem, idx_stem]))
        if prefix_len > best_score:
            best_score = prefix_len
            best_idx = idx_path
    if best_score >= 3:
        return best_idx
    pths_in_dir = glob.glob(os.path.join(folder, "*.pth"))
    return indices[0] if len(pths_in_dir) == 1 else ""


def find_voice_model(models_dir: str, model_arg: str | None) -> tuple[str | None, str]:
    """Find a .pth model file and its matching .index file."""
    if model_arg:
        if not os.path.isfile(model_arg):
            raise FileNotFoundError(f"Khong tim thay file model: {model_arg}")
        return model_arg, find_matching_index(model_arg)

    pth_files = sorted(glob.glob(os.path.join(models_dir, "**", "*.pth"), recursive=True), key=lambda p: p.lower())
    if not pth_files:
        return None, ""
    pth_path = pth_files[0]
    return pth_path, find_matching_index(pth_path)


def sola_crossfade(
    prev_tail: np.ndarray,
    converted: np.ndarray,
    hop_samples: int,
    crossfade_samples: int,
    search_samples: int = 240,
) -> tuple[np.ndarray, np.ndarray]:
    """Phase-aligned SOLA overlap-add with cosine-squared window to eliminate boundary clicks."""
    tail_needed = hop_samples + crossfade_samples + search_samples
    if len(converted) < tail_needed:
        converted = np.pad(converted, (tail_needed - len(converted), 0))

    if crossfade_samples <= 0 or np.max(np.abs(prev_tail)) < 1e-6:
        out_hop = converted[-hop_samples:].copy()
        new_tail = converted[-crossfade_samples:].copy() if crossfade_samples > 0 else np.zeros(0, dtype=np.float32)
        return out_hop, new_tail

    # Search around the nominal start of the new hop for best phase alignment with prev_tail
    nominal_start = len(converted) - hop_samples
    lo = max(0, nominal_start - search_samples)
    hi = min(len(converted) - hop_samples, nominal_start + search_samples)

    best_offset = nominal_start
    best_corr = -1e18
    tail_norm = float(np.linalg.norm(prev_tail)) + 1e-8

    if hi > lo:
        for idx in range(lo, hi + 1, 4):
            cand = converted[idx : idx + crossfade_samples]
            if len(cand) < crossfade_samples:
                break
            corr = float(np.dot(prev_tail, cand)) / (tail_norm * (float(np.linalg.norm(cand)) + 1e-8))
            if corr > best_corr:
                best_corr = corr
                best_offset = idx

    segment = converted[best_offset : best_offset + hop_samples].copy()
    if len(segment) < hop_samples:
        segment = np.pad(segment, (0, hop_samples - len(segment)))

    # Equal-power cosine-squared crossfade
    t = np.linspace(0.0, np.pi * 0.5, crossfade_samples, dtype=np.float32)
    fade_in = np.sin(t) ** 2
    fade_out = np.cos(t) ** 2
    segment[:crossfade_samples] = prev_tail * fade_out + segment[:crossfade_samples] * fade_in

    new_tail = segment[-crossfade_samples:].copy()
    return segment, new_tail


class AudioRingBuffer:
    """Zero-reallocation chunked FIFO buffer for real-time audio callbacks."""

    def __init__(self, max_samples: int) -> None:
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0
        self._size = 0
        self._max_samples = max_samples
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            self._size = 0

    def push(self, data: np.ndarray) -> None:
        if len(data) == 0:
            return
        with self._lock:
            self._chunks.append(data)
            self._size += len(data)
            while self._size > self._max_samples and len(self._chunks) > 1:
                head = self._chunks.popleft()
                self._size -= len(head) - self._offset
                self._offset = 0

    def pop(self, frames: int) -> np.ndarray:
        out = np.zeros(frames, dtype=np.float32)
        pos = 0
        with self._lock:
            while pos < frames and self._chunks:
                head = self._chunks[0]
                avail = len(head) - self._offset
                take = min(avail, frames - pos)
                out[pos : pos + take] = head[self._offset : self._offset + take]
                pos += take
                self._offset += take
                self._size -= take
                if self._offset >= len(head):
                    self._chunks.popleft()
                    self._offset = 0
        return out


class RealtimeRVC:
    """Real-time RVC voice conversion engine using in-memory pipeline and fast polyphase resampling."""

    def __init__(
        self,
        model_path: str,
        index_path: str = "",
        device: str = "cuda:0",
        pitch: int = 12,
        f0_method: str = "rmvpe",
        index_rate: float = 0.5,
        rms_mix_rate: float = 0.20,
        protect: float = 0.33,
        version: str = "v2",
    ):
        self.rvc = RVCInference(models_dir="models", device=device)
        self.rvc.load_model(model_path, version=version, index_path=index_path)
        self.vc = self.rvc.vc
        if self.vc.hubert_model is None:
            self.vc.hubert_model = load_hubert(self.vc.config, self.vc.lib_dir)

        # Avoid per-chunk CUDA allocator stalls caused by pipeline.py calling empty_cache()
        if hasattr(rvc_pipeline_mod, "torch") and torch.cuda.is_available():
            rvc_pipeline_mod.torch.cuda.empty_cache = lambda: None
            torch.backends.cudnn.benchmark = True

        self.index_path = index_path
        self.pitch = pitch
        self.f0_method = f0_method
        self.index_rate = index_rate
        self.rms_mix_rate = rms_mix_rate
        self.protect = protect

        tgt_sr = int(self.vc.tgt_sr)
        g = math.gcd(STREAM_SR, tgt_sr)
        self._up = STREAM_SR // g
        self._down = tgt_sr // g

    def convert_chunk(self, mono_48k: np.ndarray) -> np.ndarray:
        """Convert a 48kHz mono float32 chunk to 48kHz mono float32 converted audio."""
        # Fast 48kHz -> 16kHz (exact 1/3 ratio)
        audio_16k = resample_poly(mono_48k, 1, 3).astype(np.float32)
        audio_max = float(np.abs(audio_16k).max()) / 0.95
        if audio_max > 1.0:
            audio_16k = audio_16k / audio_max

        times = [0, 0, 0]
        # Pass resample_sr=0 so pipeline.py skips slow librosa.resample
        with torch.inference_mode():
            audio_int16 = self.vc.pipeline.pipeline(
                self.vc.hubert_model,
                self.vc.net_g,
                0,
                audio_16k,
                "",
                times,
                self.pitch,
                self.f0_method,
                self.index_path,
                self.index_rate,
                self.vc.if_f0,
                3,
                self.vc.tgt_sr,
                0,
                self.rms_mix_rate,
                self.vc.version,
                self.protect,
                "",
            )
        out = audio_int16.astype(np.float32) / 32768.0
        if self._up != self._down:
            out = resample_poly(out, self._up, self._down).astype(np.float32)
        return np.clip(out, -0.95, 0.95)


def run_realtime(args: argparse.Namespace) -> None:
    model_path, index_path = find_voice_model(args.models_dir, args.model)
    if not model_path:
        print(
            f"[CHUA CO MODEL GIONG NU] Thu muc '{args.models_dir}' dang trong.\n"
            "Hay chep file model giong nu (.pth, va .index neu co) vao thu muc:\n"
            f"  {os.path.abspath(args.models_dir)}\\<ten_model>\\model.pth\n"
            "Sau do chay lai lenh nay."
        )
        return

    print(f"Dang nap RVC core tren {args.device} voi model: {model_path}")
    if index_path:
        print(f"Index file: {index_path}")
    engine = RealtimeRVC(
        model_path=model_path,
        index_path=index_path,
        device=args.device,
        pitch=args.pitch,
        f0_method=args.f0_method,
        index_rate=args.index_rate,
        version=args.version,
    )

    hop_samples = max(BLOCK_SIZE, int(STREAM_SR * args.hop_sec))
    context_samples = int(STREAM_SR * args.context_sec)
    crossfade_samples = min(hop_samples // 3, int(STREAM_SR * args.crossfade_sec))
    window_samples = context_samples + hop_samples

    # Warm up GPU once so the first spoken word has no startup lag
    _ = engine.convert_chunk(np.zeros(window_samples, dtype=np.float32))

    in_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
    out_buffer = np.zeros(0, dtype=np.float32)
    out_lock = threading.Lock()
    stop_event = threading.Event()

    def worker() -> None:
        nonlocal out_buffer
        input_context = np.zeros(context_samples, dtype=np.float32)
        pending = np.zeros(0, dtype=np.float32)
        prev_tail = np.zeros(crossfade_samples, dtype=np.float32)
        hangover = 0

        while not stop_event.is_set():
            try:
                block = in_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            pending = np.concatenate([pending, block])
            if len(pending) > hop_samples * 4:
                pending = pending[-hop_samples * 2 :]
            while len(pending) >= hop_samples:
                new_hop = pending[:hop_samples]
                pending = pending[hop_samples:]

                window = np.concatenate([input_context, new_hop])
                input_context = window[-context_samples:].copy()

                rms = chunk_peak_rms(new_hop)
                if rms >= args.threshold:
                    hangover = 1
                elif hangover > 0:
                    hangover -= 1

                if hangover == 0:
                    out_hop = np.zeros(hop_samples, dtype=np.float32)
                    if crossfade_samples > 0 and np.max(np.abs(prev_tail)) > 1e-6:
                        fade_out = np.cos(np.linspace(0.0, np.pi * 0.5, crossfade_samples, dtype=np.float32)) ** 2
                        out_hop[:crossfade_samples] = prev_tail * fade_out
                    prev_tail = np.zeros(crossfade_samples, dtype=np.float32)
                else:
                    converted = engine.convert_chunk(window)
                    out_hop, prev_tail = sola_crossfade(prev_tail, converted, hop_samples, crossfade_samples)

                with out_lock:
                    out_buffer = np.concatenate([out_buffer, out_hop])
                    max_buf = hop_samples * 4
                    if len(out_buffer) > max_buf:
                        out_buffer = out_buffer[-max_buf:]

    def audio_callback(indata, outdata, frames, time_info, status):
        nonlocal out_buffer
        if status:
            print("Canh bao:", status)
        mono_in = indata[:, 0].copy()
        try:
            in_queue.put_nowait(mono_in)
        except queue.Full:
            pass

        with out_lock:
            if len(out_buffer) >= frames:
                mono_out = out_buffer[:frames]
                out_buffer = out_buffer[frames:]
            else:
                mono_out = np.zeros(frames, dtype=np.float32)
                if len(out_buffer) > 0:
                    mono_out[: len(out_buffer)] = out_buffer
                    out_buffer = np.zeros(0, dtype=np.float32)

        outdata[:, 0] = mono_out
        outdata[:, 1] = mono_out

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    print(
        f"San sang! Mic [{args.mic}] -> RVC (pitch={args.pitch:+d}, method={args.f0_method}, hop={args.hop_sec}s) -> Cable [{args.cable}]"
    )
    print("Hay noi vao Mic. Nhan Ctrl + C de dung.")

    try:
        with sd.Stream(
            device=(args.mic, args.cable),
            samplerate=STREAM_SR,
            blocksize=BLOCK_SIZE,
            channels=2,
            dtype="float32",
            callback=audio_callback,
        ):
            while True:
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nDa dung luong am thanh.")
    finally:
        stop_event.set()
        worker_thread.join(timeout=2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time AI Voice Changer (RVC)")
    parser.add_argument("--models-dir", default="models", help="Thu muc chua model giong (.pth)")
    parser.add_argument("--model", default=None, help="Duong dan truc tiep toi file .pth")
    parser.add_argument("--version", default="v2", choices=["v1", "v2"], help="Phien ban model RVC")
    parser.add_argument("--device", default="cuda:0", help="Thiet bi suy luan (vd: cuda:0 hoac cpu:0)")
    parser.add_argument("--pitch", type=int, default=12, help="Tang/giam cao do (semitones, vd +12 cho giong nu)")
    parser.add_argument("--f0-method", default="pm", choices=["pm", "rmvpe", "harvest", "crepe"])
    parser.add_argument("--index-rate", type=float, default=0.0)
    parser.add_argument("--mic", type=int, default=DEFAULT_MIC_ID)
    parser.add_argument("--cable", type=int, default=DEFAULT_CABLE_ID)
    parser.add_argument("--hop-sec", type=float, default=0.22, help="Do dai moi doan xu ly (giay)")
    parser.add_argument("--context-sec", type=float, default=0.45, help="Ngu canh qua khu giu lai (giay)")
    parser.add_argument("--crossfade-sec", type=float, default=0.06, help="Do dai crossfade (giay)")
    parser.add_argument("--threshold", type=float, default=0.002, help="Nguong noise gate (RMS)")
    args = parser.parse_args()
    run_realtime(args)


if __name__ == "__main__":
    main()
