# ============================================================
# Sistema de Supervision Inteligente - imagen para el VPS
# Un solo contenedor: pagina (Streamlit :8501), video (:8502)
# y AUDIO (:8443, sin TLS: el https lo pone Traefik).
# ============================================================
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 \
    HF_HOME=/opt/modelos/hf \
    TORCH_HOME=/opt/modelos/torch \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    SDL_AUDIODRIVER=dummy \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libportaudio2 libsndfile1 ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch solo CPU (la version con CUDA pesa varios GB mas)
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.1 torchvision==0.29.1 torchaudio

COPY requisitos.txt ./
COPY video/requisitos.txt video/
COPY audio/servidor/requirements.txt audio/servidor/
COPY audio/modelo_asistencia/requirements.txt audio/modelo_asistencia/
RUN pip install -r requisitos.txt \
        -r audio/servidor/requirements.txt \
        -r audio/modelo_asistencia/requirements.txt \
        psutil qrcode[pil] \
    && pip uninstall -y opencv-python opencv-contrib-python \
    && pip install opencv-python-headless opencv-contrib-python-headless

# Modelos que se bajan de internet la primera vez: se dejan en la imagen
# (antes de copiar el codigo, para que un cambio de codigo no los baje otra vez)
COPY video/modelo_audifonos/best_audifonos.pt video/modelo_audifonos/
COPY docker/precargar_modelos.py docker/
RUN python docker/precargar_modelos.py

RUN useradd --create-home --uid 1000 sistema \
    && mkdir -p /tmp/ultralytics \
    && chown -R sistema:sistema /app /opt/modelos /tmp/ultralytics

COPY --chown=sistema:sistema . .
# Titulo, descripcion y logo al compartir el link (en vez de "Streamlit")
RUN python docker/personalizar_pagina.py
RUN mkdir -p resultados video/alertas && chown sistema:sistema resultados video/alertas
USER sistema

EXPOSE 8501 8502 8443
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD curl -fs http://127.0.0.1:8501/_stcore/health || exit 1

CMD ["bash", "docker/iniciar.sh"]
