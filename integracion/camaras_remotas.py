# ============================================================
# CAMARAS REMOTAS (DISPOSITIVOS CONECTADOS)
# Cualquier dispositivo (laptop, celular, tablet) abre la pagina
# /camara, da permiso a su camara y envia fotogramas JPEG al servidor
# de video. Aqui se guardan; la sesion de VIDEO lee la camara que el
# docente elija como si fuera una camara local.
# ============================================================

import time
import threading

import cv2
import numpy as np


SEGUNDOS_ACTIVA = 6          # sin fotogramas por mas tiempo = desconectada
MAX_CAMARAS = 8              # evita que alguien llene la memoria
MAX_BYTES_FOTOGRAMA = 2_500_000
LARGO_MAXIMO_NOMBRE = 30

_camaras = {}
_candado = threading.Lock()
_nuevo = threading.Condition(_candado)


def _limpiar_nombre(nombre):

    limpio = "".join(c for c in (nombre or "") if c.isalnum() or c in " -_.()áéíóúÁÉÍÓÚñÑ").strip()

    return (limpio or "Dispositivo")[:LARGO_MAXIMO_NOMBRE]


def _limpiar_id(identificador):

    return "".join(c for c in (identificador or "") if c.isalnum() or c in "-_")[:40]


def publicar(identificador, nombre, jpeg):
    """
    Guarda el ultimo fotograma de un dispositivo. Devuelve False si no
    se acepta (id invalido, demasiadas camaras o archivo invalido).
    """

    identificador = _limpiar_id(identificador)

    if not identificador or not jpeg or len(jpeg) > MAX_BYTES_FOTOGRAMA:
        return False

    if jpeg[:2] != b"\xff\xd8":  # solo JPEG
        return False

    ahora = time.time()

    with _nuevo:

        vigentes = {k: v for k, v in _camaras.items() if ahora - v["t"] <= SEGUNDOS_ACTIVA}

        if identificador not in vigentes and len(vigentes) >= MAX_CAMARAS:
            return False

        anterior = _camaras.get(identificador, {})
        _camaras.clear()
        _camaras.update(vigentes)
        _camaras[identificador] = {
            "nombre": _limpiar_nombre(nombre),
            "jpeg": jpeg,
            "t": ahora,
            "n": anterior.get("n", 0) + 1,
            "desde": anterior.get("desde", ahora)
        }
        _nuevo.notify_all()

    return True


def activas():
    """
    Camaras que enviaron fotogramas hace poco: [{id, nombre, segundos}].
    """

    ahora = time.time()

    with _candado:
        return [
            {"id": k, "nombre": v["nombre"], "segundos": int(ahora - v["desde"])}
            for k, v in sorted(_camaras.items(), key=lambda par: par[1]["desde"])
            if ahora - v["t"] <= SEGUNDOS_ACTIVA
        ]


def nombre_de(identificador):

    with _candado:
        camara = _camaras.get(identificador)
        return camara["nombre"] if camara else identificador


class LectorRemoto:
    """
    Misma interfaz que cv2.VideoCapture (isOpened/read/release) para que
    la sesion de VIDEO no cambie su logica.
    """

    def __init__(self, identificador, espera_maxima=SEGUNDOS_ACTIVA):

        self.identificador = identificador
        self.espera_maxima = espera_maxima
        self._ultimo_n = 0
        self._abierto = True

    def isOpened(self):  # noqa: N802 (misma interfaz que OpenCV)

        return self._abierto

    def read(self):
        """
        Espera el siguiente fotograma nuevo del dispositivo.
        """

        limite = time.time() + self.espera_maxima

        with _nuevo:
            while self._abierto:
                camara = _camaras.get(self.identificador)
                if camara and camara["n"] != self._ultimo_n:
                    self._ultimo_n = camara["n"]
                    jpeg = camara["jpeg"]
                    break
                restante = limite - time.time()
                if restante <= 0:
                    return False, None
                _nuevo.wait(timeout=min(restante, 0.5))
            else:
                return False, None

        imagen = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)

        return imagen is not None, imagen

    def release(self):

        self._abierto = False

        with _nuevo:
            _nuevo.notify_all()
