import argparse
import glob
import os
import queue
import threading
import time
import librosa
import numpy as np
import sounddevice as sd

from rvc_python.infer import RVCInference
from rvc_python.modules.vc.utils import load_hubert


DEFAULT_MIC_ID = 31      # Microphone Array (Realtek(R) Audio) - WASAPI
DEFAULT_CABLE_ID = 24    # CABLE Input (VB-Audio Virtual Cable) - WASAPI
STREAM_SR = 48000
HUBERT_SR = 16000
BLOCK_SIZE = 1024


def find_voice_model(models_dir: str, model_arg: str | None) -> tuple[str | None, str]:
    """Find a .pth model file and optional .index file."""
    if model_arg:
        if not os.path.isfile(model_arg):
            raise FileNotFoundError(f"Khong tim thay file model: {model_arg}")
        model_dir = os.path.dirname(model_arg)
        idx_files = glob.glob(os.path.join(model_dir, "*.index"))
        return model_arg, idx_files[0] if idx_files else ""

    pth_files = glob.glob(os.path.join(models_dir, "**", "*.pth"), recursive=True)
    if not pth_files:
        return None, ""
    pth_path = pth_files[0]
    model_dir = os.path.dirname(pth_path)
    idx_files = glob.glob(os.path.join(model_dir, "*.index"))
    return pth_path, idx_files[0] if idx_files else ""


class RealtimeRVC:
    """Real-time RVC voice conversion engine using in-memory pipeline."""

    def __init__(
        self,
        model_path: str,
        index_path: str = "",
        device: str = "cuda:0",
        pitch: int = 12,
        f0_method: str = "rmvpe",
        index_rate: float = 0.5,
        rms_mix_rate: float = 0.25,
        protect: float = 0.33,
        version: str = "v2",
    ):
        self.rvc = RVCInference(models_dir="models", device=device)
        self.rvc.load_model(model_path, version=version, index_path=index_path)
        self.vc = self.rvc.vc
        if self.vc.hubert_model is None:
            self.vc.hubert_model = load_hubert(self.vc.config, self.vc.lib_dir)

        self.index_path = index_path
        self.pitch = pitch
        self.f0_method = f0_method
        self.index_rate = index_rate
        self.rms_mix_rate = rms_mix_rate
        self.protect = protect

    def convert_chunk(self, mono_48k: np.ndarray) -> np.ndarray:
        """Convert a 48kHz mono float32 chunk to 48kHz mono float32 converted audio."""
        audio_16k = librosa.resample(mono_48k, orig_sr=STREAM_SR, target_sr=HUBERT_SR)
        audio_max = np.abs(audio_16k).max() / 0.95
        if audio_max > 1.0:
            audio_16k = audio_16k / audio_max

        times = [0, 0, 0]
        audio_int16 = self.vc.pipeline.pipeline(
            self.vc.hubert_model,
            self.vc.net_g,
            0,
            audio_16k.astype(np.float32),
            "",
            times,
            self.pitch,
            self.f0_method,
            self.index_path,
            self.index_rate,
            self.vc.if_f0,
            3,
            self.vc.tgt_sr,
            STREAM_SR,
            self.rms_mix_rate,
            self.vc.version,
            self.protect,
            "",
        )
        return audio_int16.astype(np.float32) / 32768.0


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
    crossfade_samples = min(hop_samples // 2, int(STREAM_SR * args.crossfade_sec))
    window_samples = context_samples + hop_samples

    # Warm up GPU once so the first spoken word has no JIT/cuDNN startup lag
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

        while not stop_event.is_set():
            try:
                block = in_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            pending = np.concatenate([pending, block])
            while len(pending) >= hop_samples:
                new_hop = pending[:hop_samples]
                pending = pending[hop_samples:]

                window = np.concatenate([input_context, new_hop])
                input_context = window[-context_samples:].copy()

                rms = float(np.sqrt(np.mean(new_hop ** 2)))
                if rms < args.threshold:
                    out_hop = np.zeros(hop_samples, dtype=np.float32)
                    prev_tail = np.zeros(crossfade_samples, dtype=np.float32)
                else:
                    converted = engine.convert_chunk(window)
                    # Extract the newly converted hop from the end of the window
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

                with out_lock:
                    out_buffer = np.concatenate([out_buffer, out_hop])
                    max_buf = hop_samples * 2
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
    parser.add_argument("--f0-method", default="rmvpe", choices=["rmvpe", "pm", "harvest", "crepe"])
    parser.add_argument("--index-rate", type=float, default=0.5)
    parser.add_argument("--mic", type=int, default=DEFAULT_MIC_ID)
    parser.add_argument("--cable", type=int, default=DEFAULT_CABLE_ID)
    parser.add_argument("--hop-sec", type=float, default=0.3, help="Do dai moi doan xu ly (giay)")
    parser.add_argument("--context-sec", type=float, default=0.6, help="Ngu canh qua khu giu lai (giay)")
    parser.add_argument("--crossfade-sec", type=float, default=0.06, help="Do dai crossfade (giay)")
    parser.add_argument("--threshold", type=float, default=0.005, help="Nguong noise gate (RMS)")
    args = parser.parse_args()
    run_realtime(args)


if __name__ == "__main__":
    main()
