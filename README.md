# AI Voice Changer

Ứng dụng chuyển đổi giọng nói thời gian thực bằng RVC v2 trên Windows. Có giao diện desktop, hỗ trợ GPU NVIDIA CUDA hoặc CPU, và có thể gửi âm thanh đã đổi giọng sang Messenger, Discord, Zalo, OBS qua thiết bị âm thanh ảo như VB-Audio Virtual Cable.

## Yêu cầu

- Windows 10/11.
- Python **3.10** (đã thêm vào `PATH` khi cài đặt).
- Kết nối Internet trong lúc cài thư viện.
- GPU NVIDIA có driver tương thích CUDA 12.1 để dùng GPU. Có thể chọn `cpu:0` trong ứng dụng, nhưng xử lý sẽ chậm hơn.
- Model RVC giọng nói (`.pth`); file `.index` tương ứng là tùy chọn.
- Để định tuyến âm thanh sang ứng dụng gọi thoại, cài VB-Audio Virtual Cable hoặc thiết bị âm thanh ảo tương tự.

## 1. Tải mã nguồn

Tải ZIP từ GitHub và giải nén, hoặc dùng Git:

```powershell
git clone <URL-repository>
cd ai-voice-changer
```

## 2. Tạo môi trường và cài thư viện

Mở PowerShell hoặc Command Prompt tại thư mục dự án. Kiểm tra Python 3.10:

```powershell
python --version
```

Nếu máy có nhiều phiên bản Python, dùng `py -3.10 --version` để kiểm tra. File `setup.bat` gọi lệnh `python`, nên hãy bảo đảm lệnh này trỏ tới Python 3.10. Sau đó chạy:

```powershell
setup.bat
```

Script tạo thư mục `venv` riêng cho dự án và cài PyTorch CUDA 12.1, các thư viện trong `requirements.txt`, cùng `fairseq`. Quá trình này cần Internet và có thể mất một lúc. Không cần tải hay đưa `venv` lên Git; mỗi máy tạo môi trường riêng.

### Cài thủ công từng bước (nếu không chạy `setup.bat`)

Chạy lần lượt trong PowerShell tại thư mục dự án:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
$env:READTHEDOCS = "True"
python -m pip install --no-deps fairseq==0.12.2
```

Lệnh cài PyTorch ở trên dành cho CUDA 12.1, tương tự `setup.bat`. Sau khi cài xong, có thể thoát môi trường ảo bằng `deactivate`. Khi mở terminal mới, kích hoạt lại môi trường bằng:

```powershell
.\venv\Scripts\Activate.ps1
```

Nếu cài đặt bị lỗi, hãy kiểm tra Python 3.10 và kết nối Internet, rồi xóa thư mục `venv` vừa tạo và chạy lại `setup.bat`.

## 3. Tải và cài model giọng nói

Model giọng nói RVC là file checkpoint `.pth`. Repository không kèm model giọng nói, vì mỗi người cần chọn model mình có quyền sử dụng. Có thể dùng model RVC v2 đã được chia sẻ hợp pháp hoặc tự huấn luyện bằng bộ dữ liệu giọng nói mà bạn có quyền sử dụng. Hãy tải file model từ nguồn phát hành của tác giả và đọc điều khoản sử dụng của model đó.

1. Tải model RVC v2, thường có đuôi `.pth`. Nếu nguồn cung cấp thêm file `.index`, tải file đó cùng model. `.index` giúp dùng đặc trưng giọng nói của tập huấn luyện; ứng dụng vẫn có thể chạy nếu model không có `.index`.
2. Tạo thư mục riêng cho model bên trong `models/`, ví dụ:

   ```text
   models/
   └── TenModel/
       ├── model.pth
       └── added_IVF.index   (nếu được cung cấp)
   ```

3. Đảm bảo `.pth` và `.index` tương ứng nằm cùng thư mục. Không đổi đuôi file thành `.zip`; nếu tải file nén, giải nén trước.
4. Mở ứng dụng. Model `.pth` trong `models/` sẽ xuất hiện trong danh sách chọn model. Nếu chưa thấy, dùng nút duyệt model để chọn trực tiếp file `.pth`, hoặc đóng rồi mở lại ứng dụng.
5. Chọn model và thiết bị xử lý (`cuda:0` cho NVIDIA hoặc `cpu:0`), rồi bắt đầu. Nếu model không nạp được, xác nhận file tải xong đầy đủ, là model RVC tương thích (v1/v2 đúng với lựa chọn trong app), và chọn đúng phiên bản model.

Các trọng số nền HuBERT/RMVPE không cần chép thủ công vào `weights/`: thư viện `rvc-python` tải chúng vào thư mục cài thư viện ở lần khởi chạy đầu tiên. Máy cần Internet lần đầu nạp model. Những file nền này cũng không nằm trong Git.

## 4. Chạy ứng dụng

Chạy bằng lệnh:

```powershell
.\venv\Scripts\python.exe app.py
```

Hoặc nháy đúp `run_app.bat`. Trong giao diện:

1. Chọn model `.pth` đã đặt trong `models/`.
2. Chọn microphone làm thiết bị đầu vào và thiết bị đầu ra mong muốn.
3. Chọn `cuda:0` để dùng GPU NVIDIA hoặc `cpu:0` để dùng CPU.
4. Điều chỉnh Pitch, Index Rate, Noise Gate và Hop theo nhu cầu, rồi bắt đầu chuyển giọng.

Để dùng trong Discord/Messenger/Zalo/OBS, chọn thiết bị **CABLE Input** làm đầu ra trong ứng dụng này; trong ứng dụng gọi thoại, chọn **CABLE Output** làm microphone. Tên có thể khác đôi chút tùy phiên bản VB-Audio.

## Kiểm tra thiết bị âm thanh

Có thể chạy các tiện ích sau trong PowerShell:

```powershell
.\venv\Scripts\python.exe test_audio.py
.\venv\Scripts\python.exe test_passthrough.py
```

## Cấu trúc chính

- `app.py`: giao diện ứng dụng.
- `voice_changer.py`: lõi xử lý và giao diện dòng lệnh.
- `setup.bat`: tạo môi trường và cài thư viện.
- `run_app.bat`: khởi chạy ứng dụng.
- `models/`: model giọng nói RVC (`.pth`, `.index`).
- `weights/`: các trọng số HuBERT/RMVPE khi cần.
