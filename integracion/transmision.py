# ============================================================
# TRANSMISION DE LA CAMARA (MJPEG)
# Servidor HTTP minimo que envia los fotogramas de la sesion de
# camara como un flujo MJPEG (como una camara IP). El navegador lo
# reproduce de forma nativa en una etiqueta <img>, sin recargar la
# pagina en cada fotograma.
# ============================================================

import os
import json
import time
import threading
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from integracion import camaras_remotas, despliegue


PUERTO_VIDEO = 8502
PAGINA_CAMARA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "estaticos", "camara.html")
FPS_TRANSMISION = 10
FRONTERA = "fotograma"


def cartel(texto, detalle=""):
    """
    Fotograma de relleno cuando la camara no esta transmitiendo.
    """

    imagen = np.full((480, 640, 3), (32, 18, 11), dtype=np.uint8)

    for i, (linea, escala) in enumerate(((texto, 0.9), (detalle, 0.6))):

        if not linea:
            continue

        (ancho, _), _ = cv2.getTextSize(linea, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
        cv2.putText(imagen, linea, ((640 - ancho) // 2, 230 + i * 40),
                    cv2.FONT_HERSHEY_SIMPLEX, escala, (200, 200, 200), 2, cv2.LINE_AA)

    return cv2.imencode(".jpg", imagen)[1].tobytes()


RUTA_TUNEL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resultados", "tunel.json"
)


def clave_valida(ruta):

    try:
        with open(RUTA_TUNEL, "r", encoding="utf-8") as f:
            clave = json.load(f)["clave"]
    except (OSError, ValueError, KeyError):
        return False

    consulta = parse_qs(urlparse(ruta).query)

    return consulta.get("k", [""])[0].upper() == clave


def _clave_tunel():

    try:
        with open(RUTA_TUNEL, "r", encoding="utf-8") as f:
            return json.load(f)["clave"]
    except (OSError, ValueError, KeyError):
        return None


def puede_ver(manejador):
    """
    Video y medidor de audio: en el servidor, con clave de docente o de
    visita; en local, libre salvo por el tunel (clave del tunel).
    """

    if despliegue.MODO_SERVIDOR:
        consulta = parse_qs(urlparse(manejador.path).query)
        return despliegue.clave_puede_ver(consulta.get("k", [""])[0])

    if manejador.headers.get("Cf-Connecting-Ip"):
        return clave_valida(manejador.path)

    return True


def puede_transmitir(manejador):
    """
    Enviar la camara de un dispositivo: en el servidor solo el docente;
    en local, libre en la laptop/wifi y con la clave del tunel por internet.
    """

    clave = manejador.headers.get("X-Clave", "")

    if despliegue.MODO_SERVIDOR:
        return despliegue.clave_puede_transmitir(clave)

    if manejador.headers.get("Cf-Connecting-Ip"):
        esperada = _clave_tunel()
        return bool(esperada) and clave.strip().upper() == esperada

    return True


_cache_nivel = {"t": 0.0, "datos": {"canales": []}}
_lock_nivel = threading.Lock()


def niveles_audio():
    """
    Lee /api/canales de AUDIO como mucho cada 60 ms (varios navegadores
    pueden estar mirando a la vez).
    """

    from integracion.panel_audio import _api

    with _lock_nivel:
        if time.time() - _cache_nivel["t"] > 0.06:
            _cache_nivel["datos"] = _api("/api/canales") or {"canales": [], "sin_audio": True}
            _cache_nivel["t"] = time.time()
        return _cache_nivel["datos"]


class ServidorVideo:

    def __init__(self, sesion, puerto=PUERTO_VIDEO):

        self.sesion = sesion
        self.puerto = None

        carteles = {
            "apagada": cartel("Camara apagada", "Pulsa Iniciar camara"),
            "modelo": cartel("Iniciando...", "Cargando el modelo de VIDEO"),
            "abriendo": cartel("Iniciando...", "Abriendo la camara")
        }

        def fotograma_actual():

            if sesion.fotograma_jpeg:
                return sesion.fotograma_jpeg
            if not sesion.activa:
                return carteles["apagada"]
            if not sesion.modelo_listo.is_set():
                return carteles["modelo"]
            return carteles["abriendo"]

        class Manejador(BaseHTTPRequestHandler):

            def log_message(self, *args):
                pass

            def _nivel(self):
                """
                Nivel de los microfonos de AUDIO para el medidor en vivo de la
                pagina (se consulta ~12 veces por segundo).
                """

                if not puede_ver(self):
                    self.send_response(403)
                    self.end_headers()
                    return

                cuerpo = json.dumps(niveles_audio()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(cuerpo)))
                self.end_headers()
                self.wfile.write(cuerpo)

            def _responder(self, codigo, cuerpo=b"", tipo="text/plain; charset=utf-8"):

                self.send_response(codigo)
                self.send_header("Content-Type", tipo)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(cuerpo)))
                self.end_headers()
                self.wfile.write(cuerpo)

            def _pagina_camara(self):
                """
                Pagina para usar la camara de este dispositivo.
                """

                try:
                    with open(PAGINA_CAMARA, "rb") as f:
                        cuerpo = f.read()
                except OSError:
                    self._responder(500, b"Falta integracion/estaticos/camara.html")
                    return

                # En el servidor la pagina pide la clave del docente; por
                # el tunel, la clave del tunel; en la laptop/wifi, nada.
                modo = "servidor" if despliegue.MODO_SERVIDOR or self.headers.get("Cf-Connecting-Ip") else "local"
                self._responder(200, cuerpo.replace(b"__MODO__", modo.encode()), "text/html; charset=utf-8")

            def do_POST(self):
                """
                POST /camara/fotograma?id=...&nombre=...  (cuerpo: JPEG)
                """

                if not self.path.startswith("/camara/fotograma"):
                    self._responder(404)
                    return

                if not puede_transmitir(self):
                    self._responder(403, b"Clave incorrecta")
                    return

                try:
                    largo = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    largo = 0

                if largo <= 0 or largo > camaras_remotas.MAX_BYTES_FOTOGRAMA:
                    self._responder(413, b"Fotograma invalido")
                    return

                consulta = parse_qs(urlparse(self.path).query)
                aceptado = camaras_remotas.publicar(
                    consulta.get("id", [""])[0],
                    consulta.get("nombre", [""])[0],
                    self.rfile.read(largo)
                )

                if aceptado:
                    self._responder(200, b"ok")
                else:
                    self._responder(409, b"No se acepto el fotograma")

            def do_GET(self):

                if self.path.startswith("/nivel.json"):
                    self._nivel()
                    return

                if self.path.split("?")[0] in ("/camara", "/camara/"):
                    self._pagina_camara()
                    return

                if not self.path.startswith("/video.mjpg"):
                    self.send_response(404)
                    self.end_headers()
                    return

                # En el servidor o por el tunel se exige la clave en el link
                if not puede_ver(self):
                    self.send_response(403)
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={FRONTERA}")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                try:
                    while True:
                        jpeg = fotograma_actual()
                        self.wfile.write(
                            f"--{FRONTERA}\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        )
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        time.sleep(1 / FPS_TRANSMISION)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        try:
            servidor = ThreadingHTTPServer(("0.0.0.0", puerto), Manejador)
            servidor.daemon_threads = True
        except OSError:
            return

        self.puerto = puerto
        threading.Thread(target=servidor.serve_forever, daemon=True).start()
