import sounddevice as sd

MIC_ID = 31      # Microphone Array (Realtek(R) Audio) - WASAPI
CABLE_ID = 24    # CABLE Input (VB-Audio Virtual Cable) - WASAPI
SAMPLE_RATE = 48000
BLOCK_SIZE = 1024

def audio_callback(indata, outdata, frames, time, status):
    if status:
        print("Canh bao:", status)
    # Truyền thẳng âm thanh từ Mic sang VB-Cable
    outdata[:] = indata

print(f"Dang truyen am thanh tu ID [{MIC_ID}] sang ID [{CABLE_ID}]...")
print("Hay noi thu vao Mic. Nhan Ctrl + C o Terminal de dung.")

try:
    with sd.Stream(
        device=(MIC_ID, CABLE_ID),
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=2,
        dtype='float32',
        callback=audio_callback
    ):
        while True:
            sd.sleep(1000)
except KeyboardInterrupt:
    print("\nDa dung luong am thanh.")
except Exception as e:
    print("\nLoi mo thiet bi:", e)
    