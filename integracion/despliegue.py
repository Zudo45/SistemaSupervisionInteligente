# ============================================================
# MODO DE DESPLIEGUE
#  - Local (por defecto): la pagina corre en la laptop del docente
#    (INICIAR.bat), con su camara y, si se quiere, link de Cloudflare.
#  - Servidor (SSI_MODO=servidor): la pagina corre en el VPS con un
#    dominio propio. No hay camara ni "laptop anfitriona": se entra
#    con clave (docente o visita) y las camaras son las de los
#    dispositivos conectados (laptop, celular...).
# Todo se configura con variables de entorno (ver .env.vps.ejemplo).
# ============================================================

import os
import hmac


MODO_SERVIDOR = os.environ.get("SSI_MODO", "").strip().lower() == "servidor"

# Claves del modo servidor
CLAVE_DOCENTE = os.environ.get("SSI_CLAVE_DOCENTE", "").strip()
CLAVE_VISITA = os.environ.get("SSI_CLAVE_VISITA", "").strip()

# Direcciones publicas (las ve el navegador)
#   SSI_VIDEO_PUBLICO: prefijo del servidor de video en el mismo dominio, p. ej. "/video"
#   SSI_AUDIO_PUBLICO: direccion de AUDIO para los celulares, p. ej. https://audio.midominio
#   SSI_DOMINIO:       dominio de la pagina (solo para mostrarlo)
URL_VIDEO_PUBLICO = os.environ.get("SSI_VIDEO_PUBLICO", "").rstrip("/")
URL_AUDIO_PUBLICO = os.environ.get("SSI_AUDIO_PUBLICO", "").rstrip("/")
DOMINIO = os.environ.get("SSI_DOMINIO", "").strip()


def _igual(a, b):
    """
    Comparacion en tiempo constante (no revela la clave por tiempos).
    """

    return bool(a) and bool(b) and hmac.compare_digest(a.strip().upper(), b.strip().upper())


def rol_de_clave(clave):
    """
    'docente', 'visita' o None segun la clave escrita (modo servidor).
    """

    if _igual(clave or "", CLAVE_DOCENTE):
        return "docente"

    if _igual(clave or "", CLAVE_VISITA):
        return "visita"

    return None


def clave_puede_ver(clave):

    return rol_de_clave(clave) is not None


def clave_puede_transmitir(clave):
    """
    Solo el docente conecta camaras al sistema.
    """

    return rol_de_clave(clave) == "docente"
