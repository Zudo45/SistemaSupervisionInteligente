# ============================================================
# SEGMENTACION
# Separa cada objeto detectado por VIDEO del fondo dentro de
# su region (caja delimitadora).
# ============================================================

import cv2
import numpy as np

from modulo_imagen.config_imagen import MARGEN_RECORTE


# Lado maximo al que se reduce una region antes de GrabCut
# (GrabCut es costoso en regiones grandes)
LADO_MAXIMO_GRABCUT = 400

# Objetos rigidos (casi rectangulares) que se sostienen con la mano:
# la mano no es parte del objeto y su forma es convexa
CLASES_RIGIDAS = {"telefono", "cuaderno", "libro", "laptop"}

# Nucleo central de la caja que se toma como objeto seguro (proporcion
# del ancho/alto de la caja)
NUCLEO_CAJA = 0.4

# Si la mascara cubre menos que esto de la caja, la segmentacion fallo
COBERTURA_MINIMA = 0.15

# Piel en YCrCb (rango clasico de Chai y Ngan)
PIEL_MIN = (0, 135, 85)
PIEL_MAX = (255, 180, 135)


# ============================================================
# RECORTE DE REGIONES
# ============================================================

def caja_con_margen(deteccion, ancho, alto, margen=MARGEN_RECORTE):

    x1, y1 = deteccion["x1"], deteccion["y1"]
    x2, y2 = deteccion["x2"], deteccion["y2"]

    mx = int((x2 - x1) * margen)
    my = int((y2 - y1) * margen)

    return (
        max(0, x1 - mx),
        max(0, y1 - my),
        min(ancho, x2 + mx),
        min(alto, y2 + my)
    )


def recortar(imagen, deteccion, margen=MARGEN_RECORTE):
    """
    Devuelve el recorte y su desplazamiento (ox, oy) dentro
    de la imagen completa.
    """

    alto, ancho = imagen.shape[:2]

    x1, y1, x2, y2 = caja_con_margen(deteccion, ancho, alto, margen)

    return imagen[y1:y2, x1:x2].copy(), (x1, y1)


# ============================================================
# METODOS DE SEGMENTACION
# ============================================================

def segmentar_otsu(region):
    """
    Umbral de Otsu sobre la imagen en gris suavizada. Se elige la
    polaridad cuyo componente toca menos el borde de la region
    (el fondo suele tocar los bordes).
    """

    gris = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)

    _, mascara = cv2.threshold(
        gris, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    def proporcion_borde(m):
        borde = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
        return (borde > 0).mean()

    if proporcion_borde(mascara) > proporcion_borde(255 - mascara):
        mascara = 255 - mascara

    return mascara


def segmentar_grabcut(region, rect, iteraciones=3):
    """
    GrabCut inicializado con el rectangulo de la deteccion:
    todo lo de fuera del rectangulo es fondo seguro.
    """

    alto, ancho = region.shape[:2]

    escala = min(1.0, LADO_MAXIMO_GRABCUT / max(alto, ancho))

    if escala < 1.0:
        pequena = cv2.resize(region, None, fx=escala, fy=escala,
                             interpolation=cv2.INTER_AREA)
        rect = tuple(int(v * escala) for v in rect)
    else:
        pequena = region

    x, y, w, h = rect

    if w < 5 or h < 5:
        return segmentar_otsu(region)

    mascara = np.zeros(pequena.shape[:2], np.uint8)
    fondo = np.zeros((1, 65), np.float64)
    frente = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(pequena, mascara, (x, y, w, h), fondo, frente,
                    iteraciones, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return segmentar_otsu(region)

    binaria = np.where(
        (mascara == cv2.GC_FGD) | (mascara == cv2.GC_PR_FGD),
        255, 0
    ).astype(np.uint8)

    if escala < 1.0:
        binaria = cv2.resize(binaria, (ancho, alto),
                             interpolation=cv2.INTER_NEAREST)

    return binaria


def mascara_piel(region):
    """
    Pixeles de piel por umbral en YCrCb (robusto al brillo porque
    separa la luminancia Y de la crominancia Cr/Cb).
    """

    ycc = cv2.cvtColor(region, cv2.COLOR_BGR2YCrCb)
    piel = cv2.inRange(ycc, PIEL_MIN, PIEL_MAX)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    return cv2.morphologyEx(piel, cv2.MORPH_OPEN, kernel)


def mascara_inicial(forma, rect, piel):
    """
    Mascara de inicio de GrabCut para un objeto rigido:
      fuera de la caja          -> fondo seguro
      dentro de la caja         -> objeto probable
      piel dentro de la caja    -> fondo probable (la mano)
      nucleo central sin piel   -> objeto seguro
    """

    x, y, w, h = rect
    mascara = np.full(forma, cv2.GC_BGD, np.uint8)
    mascara[y:y + h, x:x + w] = cv2.GC_PR_FGD

    caja = np.zeros(forma, bool)
    caja[y:y + h, x:x + w] = True
    es_piel = (piel > 0) & caja

    # Si la caja es casi toda piel (telefono tapado por la mano), la
    # piel no se marca: no quedaria objeto que segmentar
    if es_piel.sum() < 0.6 * caja.sum():
        mascara[es_piel] = cv2.GC_PR_BGD

    mx, my = int(w * (1 - NUCLEO_CAJA) / 2), int(h * (1 - NUCLEO_CAJA) / 2)
    nucleo = np.zeros(forma, bool)
    nucleo[y + my:y + h - my, x + mx:x + w - mx] = True
    nucleo &= ~es_piel

    if nucleo.sum() >= 0.05 * caja.sum():
        mascara[nucleo] = cv2.GC_FGD

    return mascara


def segmentar_grabcut_guiado(region, rect, piel, iteraciones=5):
    """
    GrabCut inicializado con mascara (no solo con el rectangulo): sabe
    que el centro de la caja es el objeto y que la piel probablemente
    es la mano que lo sostiene.
    """

    alto, ancho = region.shape[:2]
    escala = min(1.0, LADO_MAXIMO_GRABCUT / max(alto, ancho))

    if escala < 1.0:
        pequena = cv2.resize(region, None, fx=escala, fy=escala,
                             interpolation=cv2.INTER_AREA)
        piel = cv2.resize(piel, (pequena.shape[1], pequena.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
        rect = tuple(int(v * escala) for v in rect)
    else:
        pequena = region

    x, y, w, h = rect

    if w < 5 or h < 5:
        return None

    mascara = mascara_inicial(pequena.shape[:2], rect, piel)

    # GrabCut necesita muestras de fondo y de objeto
    if not np.isin(mascara, (cv2.GC_BGD, cv2.GC_PR_BGD)).any():
        return None

    fondo = np.zeros((1, 65), np.float64)
    frente = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(pequena, mascara, None, fondo, frente,
                    iteraciones, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None

    binaria = np.where(
        (mascara == cv2.GC_FGD) | (mascara == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    if escala < 1.0:
        binaria = cv2.resize(binaria, (ancho, alto),
                             interpolation=cv2.INTER_NEAREST)

    return binaria


def elegir_componente(mascara, rect):
    """
    Entre los componentes conexos se elige el que mas se superpone con
    el centro de la caja (no el mas grande: el mas grande puede ser la
    mano o el fondo).
    """

    contornos, _ = cv2.findContours(
        mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contornos:
        return None

    x, y, w, h = rect
    centro = np.zeros_like(mascara)
    mx, my = int(w * (1 - NUCLEO_CAJA) / 2), int(h * (1 - NUCLEO_CAJA) / 2)
    centro[y + my:y + h - my, x + mx:x + w - mx] = 255

    def puntaje(contorno):
        capa = np.zeros_like(mascara)
        cv2.drawContours(capa, [contorno], -1, 255, cv2.FILLED)
        return (
            cv2.countNonZero(cv2.bitwise_and(capa, centro)),
            cv2.contourArea(contorno)
        )

    return max(contornos, key=puntaje)


def regularizar_rigido(mascara, rect, piel):
    """
    Objeto rigido: componente central -> envolvente convexa (rellena
    reflejos y bordes mordidos) -> se quita de nuevo la piel (dedos
    delante del objeto) -> componente central.
    """

    contorno = elegir_componente(mascara, rect)

    if contorno is None:
        return mascara

    casco = np.zeros_like(mascara)
    cv2.drawContours(casco, [cv2.convexHull(contorno)], -1, 255, cv2.FILLED)

    sin_piel = cv2.bitwise_and(casco, cv2.bitwise_not(piel))

    # Si quitar la piel se lleva casi todo (funda color piel), se
    # conserva la envolvente
    if cv2.countNonZero(sin_piel) < 0.5 * cv2.countNonZero(casco):
        return casco

    return sin_piel


def cobertura_caja(mascara, rect):

    x, y, w, h = rect
    dentro = mascara[max(0, y):y + h, max(0, x):x + w]

    return cv2.countNonZero(dentro) / float(max(1, w * h))


def mascara_de_caja(forma, rect, piel=None):
    """Respaldo: la caja de VIDEO (menos la piel si queda suficiente)."""

    x, y, w, h = rect
    mascara = np.zeros(forma, np.uint8)
    mascara[max(0, y):y + h, max(0, x):x + w] = 255

    if piel is not None:
        sin_piel = cv2.bitwise_and(mascara, cv2.bitwise_not(piel))
        if cv2.countNonZero(sin_piel) >= 0.5 * cv2.countNonZero(mascara):
            return sin_piel

    return mascara


def limpiar_mascara(mascara, rect=None):
    """
    Apertura + cierre morfologico y se conserva solo el
    componente conexo mas grande.
    """

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)

    if rect is not None:
        mayor = elegir_componente(mascara, rect)
        if mayor is None:
            return mascara, None
    else:
        contornos, _ = cv2.findContours(
            mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contornos:
            return mascara, None

        mayor = max(contornos, key=cv2.contourArea)

    limpia = np.zeros_like(mascara)
    cv2.drawContours(limpia, [mayor], -1, 255, cv2.FILLED)

    return limpia, mayor


# ============================================================
# SEGMENTAR UN OBJETO DETECTADO
# ============================================================

def segmentar_objeto(imagen, deteccion, metodo="grabcut"):
    """
    Devuelve un diccionario con:
      recorte: region con margen alrededor de la caja
      origen: (ox, oy) del recorte en la imagen completa
      mascara: mascara binaria del objeto (tamano del recorte)
      contorno: contorno principal (coordenadas del recorte)
      bordes: bordes Canny de la region
      metodo: tecnica que produjo la mascara final
      cobertura_caja: fraccion de la caja cubierta por la mascara

    Objetos rigidos (telefono, cuaderno, libro, laptop) con GrabCut:
    se inicializa con mascara (nucleo = objeto, piel = mano probable) y
    se regulariza con la envolvente convexa sin la piel.
    """

    recorte, (ox, oy) = recortar(imagen, deteccion)

    # Rectangulo de la caja original dentro del recorte
    rect = (
        deteccion["x1"] - ox,
        deteccion["y1"] - oy,
        deteccion["x2"] - deteccion["x1"],
        deteccion["y2"] - deteccion["y1"]
    )

    rigido = deteccion.get("clase") in CLASES_RIGIDAS
    usado = metodo

    if metodo == "grabcut" and rigido:
        piel = mascara_piel(recorte)
        mascara = segmentar_grabcut_guiado(recorte, rect, piel)
        if mascara is None:
            mascara, usado = segmentar_grabcut(recorte, rect), "grabcut"
        else:
            mascara = regularizar_rigido(mascara, rect, piel)
            usado = "grabcut_guiado"
    elif metodo == "grabcut":
        piel = None
        mascara = segmentar_grabcut(recorte, rect)
    else:
        piel = mascara_piel(recorte) if rigido else None
        mascara = segmentar_otsu(recorte)

    mascara, contorno = limpiar_mascara(mascara, rect)

    # Respaldo si la segmentacion fallo (mascara vacia o diminuta)
    if contorno is None or cobertura_caja(mascara, rect) < COBERTURA_MINIMA:
        mascara, contorno = limpiar_mascara(
            mascara_de_caja(mascara.shape, rect, piel), rect
        )
        usado = "caja_de_video"

    gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
    bordes = cv2.Canny(cv2.GaussianBlur(gris, (5, 5), 0), 50, 150)

    return {
        "recorte": recorte,
        "origen": (ox, oy),
        "rect": rect,
        "mascara": mascara,
        "contorno": contorno,
        "bordes": bordes,
        "metodo": usado,
        "cobertura_caja": round(cobertura_caja(mascara, rect), 3)
    }


def aislar_objeto(recorte, mascara, atenuacion=0.25):
    """
    Resalta el objeto atenuando el fondo (para visualizar).
    """

    fondo = (recorte * atenuacion).astype(np.uint8)

    return np.where(mascara[:, :, None] > 0, recorte, fondo)
