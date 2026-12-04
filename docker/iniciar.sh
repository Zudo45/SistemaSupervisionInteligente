#!/usr/bin/env bash
# Arranca AUDIO (sin microfono propio: solo celulares) y la pagina.
set -euo pipefail

: "${SSI_CLAVE_DOCENTE:?Falta SSI_CLAVE_DOCENTE en el .env}"
: "${SSI_AUDIO_PIN:?Falta SSI_AUDIO_PIN en el .env}"

export SSI_MODO=servidor
export SSI_AUDIO_URL="http://127.0.0.1:8443"
export SSI_BUS_AUDIO="ws://127.0.0.1:8443/bus?pin=${SSI_AUDIO_PIN}"
export REGISTRO_PIN_VIVO="${SSI_AUDIO_PIN}"
export USAR_MICROFONO_LAPTOP=0

# La base de asistencia vive en el volumen (sobrevive a reinicios)
ln -sf /app/audio/servidor/datos_vps/asistencia.db /app/audio/servidor/asistencia.db

(
  cd /app/audio
  exec python -m uvicorn servidor.app:app --host 0.0.0.0 --port 8443 \
       --proxy-headers --forwarded-allow-ips='*'
) &

exec python -m streamlit run /app/app.py \
     --server.address=0.0.0.0 --server.port=8501 --server.headless=true
