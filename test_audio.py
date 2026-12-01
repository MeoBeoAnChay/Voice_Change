import sounddevice as sd

print("=== THIET BI DAU VAO (MICROPHONE) ===")
for idx, dev in enumerate(sd.query_devices()):
    if dev['max_input_channels'] > 0 and ("Microphone" in dev['name'] or "Mic" in dev['name']):
        print(f"[{idx}] {dev['name']}")

print("\n=== THIET BI DAU RA AO (VB-CABLE) ===")
for idx, dev in enumerate(sd.query_devices()):
    if dev['max_output_channels'] > 0 and "CABLE" in dev['name']:
        print(f"[{idx}] {dev['name']}")