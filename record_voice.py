import sounddevice as sd
import wavio

filename = "test_voice.wav"
duration = 5  # seconds
fs = 16000  # sampling rate

print("🎙️ Recording... Speak now!")
recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
sd.wait()
wavio.write(filename, recording, fs, sampwidth=2)
print(f"Recording saved as {filename}")
