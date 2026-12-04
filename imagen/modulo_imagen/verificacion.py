# ============================================================
# VERIFICACION DE DETECCIONES
# IMAGEN no detecta: mide si su procesamiento ayuda a VIDEO.
#   1. Se toman las detecciones de VIDEO sobre el frame capturado.
#   2. Se ejecuta el MISMO modelo de VIDEO (best.pt, sin cambios)
#      sobre el frame procesado por IMAGEN.
#   3. Se emparejan ambas salidas con las detecciones originales de
#      VIDEO y se compara la confianza (ver verificar()).
#   4. Verificacion cruzada del telefono (ver verificar_telefono()):
#      un telefono real lo corrobora otro modelo independiente o se
#      mantiene en varias vistas de la imagen (TTA); un falso positivo
#      (pizarra, pared, torso) no. Los no corroborados se descartan.
#   5. Busqueda de telefonos que VIDEO no reporto, a la resolucion
#      nativa del fotograma (VIDEO reduce a 416 px).
# ============================================================

import cv2
import numpy as np

from modulo_imagen.config_imagen import (
    GRUPO_CLASE,
    IOU_COINCIDENCIA,
    CONSENSO_COCO_MINIMO,
    ESTABILIDAD_MINIMA,
    IMGSZ_NATIVO,
    CONF_BUSQUEDA_TELEFONO,
    IOU_MISMA_REGION
)
from modulo_imagen.recepcion import detectar_objetos, _candado_modelo, _video
from modulo_imagen.caracteristicas import iou


# Nombres de la clase telefono en los modelos de VIDEO
NOMBRES_TELEFONO = {"cell phone", "phone", "telefono", "celular", "mobile phone"}

# Clase "cell phone" del modelo COCO (yolov8n) que usa VIDEO
ID_CELULAR_COCO = 67

# Confianza minima con la que se piden cajas en las vistas extra
# (se quiere saber si el modelo "ve algo" ahi, aunque sea debil)
CONF_VISTAS = 0.05

# Margen del recorte ampliado (proporcion de la caja por lado)
MARGEN_ZOOM = 0.5

# Clases que VIDEO prioriza sobre el telefono (su propia regla) y que
# no se descartan por compartir region con uno
CLASES_SIN_REGLA_REGION = {"persona", "telefono", "audifonos"}


def grupo(clase):

    return GRUPO_CLASE.get(clase, clase)


def emparejar(antes, despues):
    """
    Empareja detecciones del mismo grupo de clase por IoU (greedy,
    de mayor a menor IoU). Devuelve {indice_antes: indice_despues}.
    """

    pares = sorted(
        (
            (iou(a, d), i, j)
            for i, a in enumerate(antes)
            for j, d in enumerate(despues)
            if grupo(a["clase"]) == grupo(d["clase"])
        ),
        reverse=True
    )

    asignados = {}
    usados = set()

    for valor, i, j in pares:

        if valor < IOU_COINCIDENCIA:
            break

        if i in asignados or j in usados:
            continue

        asignados[i] = j
        usados.add(j)

    return asignados


# ============================================================
# VISTAS EXTRA DE LA IMAGEN (TTA) Y SEGUNDO MODELO
# ============================================================

def _predecir(modelo, imagen, imgsz, clases=None):
    """
    Cajas de un modelo YOLO (ultralytics) de VIDEO en formato VIDEO.
    Usa el mismo candado que la deteccion de VIDEO (hilos).
    """

    with _candado_modelo:
        resultados = modelo.predict(
            source=imagen, conf=CONF_VISTAS, iou=0.45, imgsz=imgsz,
            classes=clases, verbose=False
        )

    cajas = []

    for resultado in resultados:

        if resultado.boxes is None:
            continue

        for caja in resultado.boxes:
            x1, y1, x2, y2 = map(int, caja.xyxy[0])
            cajas.append({
                "clase": str(modelo.names[int(caja.cls[0])]).lower(),
                "confianza": float(caja.conf[0]),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2
            })

    return cajas


def _espejar(cajas, ancho):
    """Devuelve las cajas de la imagen espejada a la imagen original."""

    return [{**c, "x1": ancho - c["x2"], "x2": ancho - c["x1"]} for c in cajas]


def _mejor_coincidencia(cajas, deteccion):
    """Mayor confianza de telefono que coincide (IoU) con la deteccion."""

    valores = [
        c["confianza"] for c in cajas
        if c["clase"] in NOMBRES_TELEFONO and iou(c, deteccion) >= IOU_COINCIDENCIA
    ]

    return round(max(valores), 4) if valores else 0.0


class VistasTelefono:
    """
    Calcula una sola vez por fotograma las vistas que necesita la
    verificacion del telefono:
      COCO (yolov8n, clase cell phone): original 416, espejo 416 y
        resolucion nativa 640.
      Especializado de VIDEO (phone/laptop): espejo 416 y nativa 640,
        mas un recorte ampliado por cada deteccion.
    """

    def __init__(self, frame):

        self.frame = frame
        self.ancho = frame.shape[1]
        self.espejo = cv2.flip(frame, 1)
        self._cache = {}

    def _vista(self, clave, calcular):

        if clave not in self._cache:
            self._cache[clave] = calcular()

        return self._cache[clave]

    def coco(self):

        modelo = _video.modelo_general
        clases = [ID_CELULAR_COCO]

        return {
            "coco_original": self._vista("coco_original", lambda: _predecir(
                modelo, self.frame, _video.IMGSZ, clases)),
            "coco_espejo": self._vista("coco_espejo", lambda: _espejar(_predecir(
                modelo, self.espejo, _video.IMGSZ, clases), self.ancho)),
            "coco_nativo": self.coco_nativo()
        }

    def coco_nativo(self):

        return self._vista("coco_nativo", lambda: _predecir(
            _video.modelo_general, self.frame, IMGSZ_NATIVO, [ID_CELULAR_COCO]))

    def especializado(self, deteccion):

        modelo = _video.modelo_phone_laptop

        return {
            "especializado_espejo": self._vista("esp_espejo", lambda: _espejar(_predecir(
                modelo, self.espejo, _video.IMGSZ), self.ancho)),
            "especializado_nativo": self._vista("esp_nativo", lambda: _predecir(
                modelo, self.frame, IMGSZ_NATIVO)),
            "especializado_zoom": self._zoom(modelo, deteccion)
        }

    def _zoom(self, modelo, d):
        """Recorte con margen alrededor de la caja: el modelo lo ve ampliado."""

        alto, ancho = self.frame.shape[:2]
        mx = int((d["x2"] - d["x1"]) * MARGEN_ZOOM)
        my = int((d["y2"] - d["y1"]) * MARGEN_ZOOM)
        x1, y1 = max(0, d["x1"] - mx), max(0, d["y1"] - my)
        x2, y2 = min(ancho, d["x2"] + mx), min(alto, d["y2"] + my)

        cajas = _predecir(modelo, self.frame[y1:y2, x1:x2], _video.IMGSZ)

        return [
            {**c, "x1": c["x1"] + x1, "x2": c["x2"] + x1,
             "y1": c["y1"] + y1, "y2": c["y2"] + y1}
            for c in cajas
        ]


def verificar_telefono(vistas, deteccion):
    """
    Verificacion cruzada de un telefono reportado por VIDEO.
      consenso_coco: mejor confianza del modelo COCO en alguna vista
      estabilidad_especializado: peor confianza del modelo especializado
        entre sus vistas (un objeto real se mantiene al espejar, cambiar
        de escala y ampliar; una alucinacion desaparece en alguna)
    Es plausible si lo corrobora COCO o si el especializado es estable.
    """

    por_vista = {
        nombre: _mejor_coincidencia(cajas, deteccion)
        for nombre, cajas in vistas.coco().items()
    }

    consenso = max(por_vista.values())

    estabilidad = None

    # El modelo especializado solo se revisa si el telefono vino de el
    # (o si VIDEO no indica el modelo)
    if consenso < CONSENSO_COCO_MINIMO and hasattr(_video, "modelo_phone_laptop") \
            and deteccion.get("modelo", "phone_laptop") == "phone_laptop":

        vistas_esp = {
            nombre: _mejor_coincidencia(cajas, deteccion)
            for nombre, cajas in vistas.especializado(deteccion).items()
        }
        por_vista.update(vistas_esp)
        estabilidad = min(vistas_esp.values())

    if consenso >= CONSENSO_COCO_MINIMO:
        plausible = True
        motivo = f"Corroborado por el modelo COCO (confianza {consenso:.2f})"
    elif estabilidad is not None and estabilidad >= ESTABILIDAD_MINIMA:
        plausible = True
        motivo = (f"Estable en espejo, escala y zoom (confianza minima "
                  f"{estabilidad:.2f})")
    else:
        plausible = False
        motivo = (
            "Descartado: ningun otro modelo lo corrobora"
            + (f" y el especializado no es estable (minima {estabilidad:.2f})"
               if estabilidad is not None else "")
        )

    return {
        "plausible": plausible,
        "motivo": motivo,
        "consenso_coco": round(consenso, 4),
        "estabilidad_especializado": (
            round(estabilidad, 4) if estabilidad is not None else None
        ),
        "vistas": por_vista
    }


def buscar_telefonos(vistas, referencia):
    """
    Telefonos que VIDEO no reporto: el modelo COCO a resolucion nativa
    los ve con confianza suficiente y no coinciden con ninguna caja de
    telefono o audifonos de VIDEO (VIDEO prioriza los audifonos).
    Se exige que tambien aparezcan en la vista espejada.
    """

    ocupadas = [d for d in referencia if d["clase"] in ("telefono", "audifonos")]

    espejo = None
    nuevos = []

    for caja in sorted(vistas.coco_nativo(), key=lambda c: -c["confianza"]):

        if caja["confianza"] < CONF_BUSQUEDA_TELEFONO:
            continue

        if any(iou(caja, d) >= IOU_COINCIDENCIA for d in ocupadas + nuevos):
            continue

        if espejo is None:
            espejo = _espejar(_predecir(
                _video.modelo_general, vistas.espejo, IMGSZ_NATIVO,
                [ID_CELULAR_COCO]), vistas.ancho)

        en_espejo = _mejor_coincidencia(espejo, caja)

        if en_espejo < CONSENSO_COCO_MINIMO:
            continue

        nuevos.append({
            "clase": "telefono",
            "confianza": round(caja["confianza"], 4),
            "x1": caja["x1"], "y1": caja["y1"],
            "x2": caja["x2"], "y2": caja["y2"],
            "modelo": "imagen_coco_nativo",
            "track_id": None,
            "verificacion": {
                "plausible": True,
                "motivo": (f"VIDEO no lo reporto; COCO a {IMGSZ_NATIVO} px lo ve "
                           f"({caja['confianza']:.2f}) y tambien en espejo "
                           f"({en_espejo:.2f})"),
                "consenso_coco": round(max(caja["confianza"], en_espejo), 4),
                "estabilidad_especializado": None,
                "vistas": {"coco_nativo": round(caja["confianza"], 4),
                           "coco_nativo_espejo": en_espejo}
            }
        })

    return nuevos


def verificar(frame_procesado, referencia, detecciones_capturado, frame_referencia=None):
    """
    frame_procesado: frame tras preprocesamiento y mejora
    referencia: detecciones originales de VIDEO (lo que entrego VIDEO)
    frame_referencia: frame sobre el que VIDEO entrego `referencia` (el
                      original). La verificacion cruzada de sus telefonos
                      se hace ahi; si no se da, se usa frame_procesado.
    detecciones_capturado: salida de VIDEO sobre el frame que recibe
                           IMAGEN (igual a `referencia` si no hay
                           simulacion de condiciones de captura)

    Para cada objeto de la referencia se busca si VIDEO lo sigue viendo
    en el frame recibido (antes) y en el frame procesado (despues):
      confirmada:    lo ve antes y despues
      no_confirmada: lo ve antes, pero no despues del procesamiento
      recuperada:    no lo ve antes, pero si despues del procesamiento
                     (tambien: telefono que VIDEO no reporto y que IMAGEN
                     encuentra a resolucion nativa, con origen "imagen")
      no_detectada:  no lo ve ni antes ni despues
      descartada:    telefono que no supera la verificacion cruzada, u
                     objeto de otra clase en la misma caja que un
                     telefono verificado (confusion de clase de VIDEO)

    Devuelve (verificadas, detecciones_despues).
    """

    detecciones_despues = [
        {**d, "confianza": round(float(d["confianza"]), 4)}
        for d in detectar_objetos(frame_procesado.copy())
    ]

    pares_antes = emparejar(referencia, detecciones_capturado)
    pares_despues = emparejar(referencia, detecciones_despues)

    verificadas = []

    for i, original in enumerate(referencia):

        antes = detecciones_capturado[pares_antes[i]]["confianza"] if i in pares_antes else 0.0
        despues = detecciones_despues[pares_despues[i]] if i in pares_despues else None
        conf_despues = despues["confianza"] if despues else 0.0

        if antes and despues:
            estado = "confirmada"
        elif antes:
            estado = "no_confirmada"
        elif despues:
            estado = "recuperada"
        else:
            estado = "no_detectada"

        verificadas.append({
            **original,
            "confianza_video": original["confianza"],
            "confianza_capturada": antes,
            "confianza_procesada": conf_despues,
            "variacion_confianza": round(conf_despues - antes, 4),
            "estado": estado,
            "iou_verificacion": round(iou(original, despues), 3) if despues else 0.0,
            "origen": "video"
        })

    vistas = VistasTelefono(frame_procesado)

    # Los telefonos de VIDEO se juzgan sobre la imagen en la que VIDEO
    # los vio (con una degradacion simulada, el procesado es otro frame)
    vistas_referencia = (
        vistas if frame_referencia is None
        or np.array_equal(frame_referencia, frame_procesado)
        else VistasTelefono(frame_referencia)
    )

    # Verificacion cruzada de cada telefono de VIDEO
    for objeto in verificadas:

        if objeto["clase"] != "telefono":
            continue

        objeto["verificacion"] = verificar_telefono(vistas_referencia, objeto)

        if not objeto["verificacion"]["plausible"]:
            objeto["estado"] = "descartada"

    # Telefonos que VIDEO no reporto
    for nuevo in buscar_telefonos(vistas, referencia):

        verificadas.append({
            **nuevo,
            "confianza_video": 0.0,
            "confianza_capturada": 0.0,
            "confianza_procesada": nuevo["confianza"],
            "variacion_confianza": nuevo["confianza"],
            "estado": "recuperada",
            "iou_verificacion": 0.0,
            "origen": "imagen"
        })

    descartar_confusiones(verificadas)

    return verificadas, detecciones_despues


def descartar_confusiones(verificadas):
    """
    VIDEO a veces etiqueta el mismo telefono dos veces (p. ej. "telefono"
    y "mochila" con casi la misma caja). Se descarta la etiqueta de menor
    confianza si comparte la region con un telefono verificado.
    """

    telefonos = [
        o for o in verificadas
        if o["clase"] == "telefono" and o["estado"] != "descartada"
    ]

    for objeto in verificadas:

        if objeto["clase"] in CLASES_SIN_REGLA_REGION or objeto["estado"] == "descartada":
            continue

        for telefono in telefonos:

            if iou(objeto, telefono) >= IOU_MISMA_REGION and \
                    max(telefono["confianza_video"], telefono["confianza_procesada"]) >= objeto["confianza_video"]:
                objeto["estado"] = "descartada"
                objeto["verificacion"] = {
                    "plausible": False,
                    "motivo": (f"Misma region que un telefono verificado "
                               f"(IoU {iou(objeto, telefono):.2f}): confusion de clase"),
                }
                break


def comparar_salidas(antes, despues):
    """
    Metricas agregadas de la salida de VIDEO antes y despues del
    procesamiento de IMAGEN.
    """

    def media(lista):
        return round(sum(d["confianza"] for d in lista) / len(lista), 4) if lista else 0.0

    pares = emparejar(antes, despues)

    emparejadas_antes = [antes[i] for i in pares]
    emparejadas_despues = [despues[j] for j in pares.values()]

    return {
        "detecciones_antes": len(antes),
        "detecciones_despues": len(despues),
        "confianza_media_antes": media(antes),
        "confianza_media_despues": media(despues),
        "mantenidas": len(pares),
        "perdidas": len(antes) - len(pares),
        "solo_tras_procesamiento": len(despues) - len(pares),
        "variacion_confianza_mantenidas": round(
            media(emparejadas_despues) - media(emparejadas_antes), 4
        )
    }
