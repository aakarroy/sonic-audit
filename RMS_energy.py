import matplotlib.pyplot as plt
import numpy as np
import librosa

debussy = r"audio_resources\debussy.wav"
redhot = r"audio_resources\redhot.wav"
duke = r"audio_resources\duke.wav"

debussy, _ = librosa.load(debussy)
redhot, _ = librosa.load(redhot)
duke, _ = librosa.load(duke)

FRAME_LENGTH = 1024
HOP_LENGTH = 512

rms_debussy = librosa.feature.rms(y=debussy,frame_length=FRAME_LENGTH,hop_length=HOP_LENGTH)[0]
rms_redhot = librosa.feature.rms(y=redhot,frame_length=FRAME_LENGTH,hop_length=HOP_LENGTH)[0]
rms_duke = librosa.feature.rms(y=duke,frame_length=FRAME_LENGTH,hop_length=HOP_LENGTH)[0]

# print(rms_debussy.shape)
# plt.figure(figsize=(15,17))

frames = range(len(rms_debussy))
print(frames)
t = librosa.frames_to_time(frames,hop_length=HOP_LENGTH)
ax = plt.subplot(3,1,1)
librosa.display.waveshow(debussy)
# plt.plot(t,rms_debussy,color = "r")
plt.show()

print(rms_debussy)
