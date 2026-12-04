"""
Descarga en la imagen los modelos que normalmente se bajan al primer uso
(asi el servidor no depende de internet ni tarda al arrancar).
"""

import torch
from faster_whisper import WhisperModel

# YOLOv5 de audifonos (VIDEO lo carga con torch.hub)
torch.hub.load("ultralytics/yolov5", "custom", path="video/modelo_audifonos/best_audifonos.pt",
               trust_repo=True, force_reload=False)

# Whisper "small" de AUDIO (perfil de CPU)
WhisperModel("small", device="cpu", compute_type="int8")

print("Modelos precargados")
