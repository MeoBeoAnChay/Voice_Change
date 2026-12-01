# AI voice change - Mạnh đẹp trai bố đời quá

Ứng dụng chuyển đổi giọng nói thời gian thực (Real-time AI Voice Changer) sử dụng lõi **RVC v2** (`rvc-python`), hỗ trợ GPU NVIDIA CUDA và định tuyến âm thanh qua **VB-Audio Virtual Cable** cho Messenger, Discord, Zalo, OBS.

## Tính năng chính
- Giao diện desktop Tkinter (`app.py`) kèm logo riêng (`assets/logo.ico`).
- Tự động nhận diện thiết bị **Windows WASAPI** và tự fallback sang **MME** nếu thiết bị bận (`PaErrorCode -9999`).
- Xử lý thời gian thực theo cửa sổ trượt (`hop = 0.30s`, `context = 0.60s`, `crossfade = 0.06s`) với độ trễ thấp trên GPU.
- Chỉnh trực tiếp **Pitch**, **Index Rate**, **Noise Gate**, **Hop** ngay khi đang nói, kèm chế độ tạm nghe giọng gốc.

## Cấu trúc thư mục
- `app.py`: Ứng dụng giao diện chính.
- `voice_changer.py`: Lõi suy luận `RealtimeRVC` và bản chạy dòng lệnh CLI.
- `test_audio.py`, `test_passthrough.py`: Công cụ kiểm tra thiết bị và luồng âm thanh.
- `run_app.bat`: Script khởi chạy nhanh giao diện bằng `pythonw.exe`.
- `models/`: Đặt file model giọng nói `.pth` và `.index` vào đây.
- `weights/`: Đặt `hubert_base.pt` và `rmvpe.pt` vào đây.

## Cách chạy
```powershell
.\venv\Scripts\python.exe app.py
```
Hoặc nháy đúp vào `run_app.bat`.
