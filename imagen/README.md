# Módulo IMAGEN

Continuación del sistema del grupo VIDEO. **VIDEO detecta; IMAGEN mejora, analiza y caracteriza lo detectado**, y mide con métricas si su procesamiento mejora los resultados de VIDEO.

El código de VIDEO (`principal.py`, `modulos/`, `modelo_ia/best.pt`) no se modifica: el módulo IMAGEN solo importa su función `detectar_objetos`.

## Flujo

```
fotograma ─► VIDEO (best.pt) ─► recepción ─► preprocesamiento adaptativo ─► mejoramiento
                                                                              │
     JSON / CSV para PREDICCIÓN ◄─ características ◄─ segmentación ◄─ verificación
```

| Etapa | Archivo | Técnicas |
|---|---|---|
| 1. Recepción | `modulo_imagen/recepcion.py` | Fotogramas de imágenes o video + detecciones de VIDEO (clase, confianza, caja) |
| 2. Preprocesamiento | `modulo_imagen/preprocesamiento.py` | Mediana, gaussiano, bilateral, Non-Local Means, gamma automática, CLAHE, ecualización |
| 3. Mejoramiento | `modulo_imagen/mejoramiento.py` | Estiramiento de contraste, brillo/contraste lineal, unsharp masking, ampliación bicúbica |
| Modo adaptativo | `modulo_imagen/pipeline.py` | Elige los filtros según el ruido, brillo, contraste y nitidez medidos |
| 4. Segmentación | `modulo_imagen/segmentacion.py` | GrabCut (guiado por máscara para objetos rígidos), Otsu, piel en YCrCb, envolvente convexa, morfología, contornos, Canny |
| 5. Características | `modulo_imagen/caracteristicas.py` | Tamaño, posición, forma, color (HSV), textura y relación con la persona |
| 6. Verificación | `modulo_imagen/verificacion.py` | Mismo modelo de VIDEO antes y después del procesamiento; verificación cruzada del teléfono (consenso de modelos + TTA: espejo, escala, zoom); búsqueda a resolución nativa |
| Calidad | `modulo_imagen/calidad.py` | Brillo, contraste, nitidez (var. Laplaciano), ruido (Immerkær), entropía, PSNR, SSIM |
| 7. Visualización | `../app.py` (sección Imágenes) | Página web del sistema |
| Conexión | `modulo_imagen/vigilante.py` | Procesa automáticamente las capturas de la alarma de VIDEO |
| 8. Exportación | `modulo_imagen/exportacion.py` | JSON por fotograma y CSV por objeto |

## Mejoras para el teléfono (medidas sobre las 28 alertas reales)

| Métrica | Antes | Después |
|---|---|---|
| Teléfonos falsos de VIDEO (pizarra, pared, torso) aceptados | 10 de 10 | 0 de 10 (estado `descartada`) |
| Teléfonos reales de VIDEO aceptados | 9 de 9 | 9 de 9 |
| Teléfonos visibles que VIDEO no reportó y IMAGEN encuentra | 0 | 2 (estado `recuperada`, `origen: imagen`) |
| Máscaras de teléfono vacías o diminutas (<15 % de la caja) | 2 | 0 |
| Piel (mano) dentro de la máscara del teléfono, media | 0,20 | 0,11 |
| Cobertura media de la caja por la máscara | 0,46 | 0,68 |
| Variación de confianza del detector tras el procesamiento (peor caso) | −0,33 | −0,01 |
| Detecciones espurias creadas por el procesamiento | 6 | 0 |

Técnicas:

1. **Verificación cruzada (consenso de modelos + TTA).** Volver a pasar el mismo modelo sobre casi la misma imagen no detecta errores. Ahora un teléfono de VIDEO se acepta si lo corrobora un segundo modelo independiente (YOLOv8n COCO, clase *cell phone*) en alguna vista (original, espejo, 640 px) con confianza ≥ 0,10, o si el modelo especializado lo mantiene en **todas** sus vistas (espejo, 640 px, recorte ampliado) con confianza ≥ 0,30. Un objeto real resiste estas transformaciones; una alucinación desaparece en alguna. Si no, el estado es `descartada` y `motivo_verificacion` explica por qué.
2. **Búsqueda a resolución nativa.** VIDEO reduce el fotograma a 416 px y pierde teléfonos pequeños. IMAGEN pasa el modelo COCO a 640 px; si encuentra un teléfono que VIDEO no reportó (confianza ≥ 0,25 y visible también en espejo) lo agrega como `recuperada` con `origen: imagen`.
3. **Confusión de clase.** Si VIDEO marca la misma región como teléfono y como otra clase (p. ej. mochila, IoU ≥ 0,5), se descarta la otra etiqueta.
4. **Preprocesamiento «primero no hacer daño».** Si la captura ya es limpia (ruido σ < 1,5), nítida y bien iluminada, el modo adaptativo no aplica filtros: la mediana 3×3 + enfoque bajaba la confianza (hasta −0,33) y creaba detecciones espurias.
5. **GrabCut guiado para objetos rígidos** (teléfono, cuaderno, libro, laptop). Se inicializa con máscara: fuera de la caja = fondo, núcleo central = objeto seguro, piel (YCrCb) = fondo probable (la mano). Luego se elige el componente que cubre el centro de la caja (no el más grande), se toma la envolvente convexa (rellena reflejos de la pantalla) y se quitan los dedos. Si la máscara falla (<15 % de la caja) se usa la caja de VIDEO como respaldo (`metodo_segmentacion: caja_de_video`).

La imagen `procesada` de cada alerta muestra los teléfonos descartados en gris y los encontrados por IMAGEN en verde. Los umbrales están en `config_imagen.py`. Son 28 capturas de un mismo salón: los umbrales deben revisarse con capturas nuevas.

## Conexión con VIDEO (alertas)

Cuando la alarma de VIDEO se dispara, su programa guarda la captura en `video/alertas/alerta_<objeto>_<fecha>_<hora>.jpg`. La página de IMAGEN vigila esa carpeta cada 2 segundos y procesa automáticamente cada captura nueva:

- imágenes anotadas en `../resultados/alertas/imagenes/`
- resultado por alerta en `../resultados/alertas/datos/`
- salida acumulada en `../resultados/alertas/resultados_alertas.json` y `.csv`

La página permite recorrer las alertas con las flechas ◀ ▶ o con las miniaturas. También se puede vigilar la carpeta sin interfaz con `vigilar_alertas.py`.

`calibrar_video.py` mide, con la cámara y sin guardar imágenes, cómo responde el modelo de VIDEO a cada objeto; sus resultados (`calibracion/calibracion_video.json`) muestran que la detección parpadea entre fotogramas en una webcam.

## Uso

El módulo se usa desde la página del sistema (ver el `README.md` principal). Herramientas propias de IMAGEN, desde esta carpeta:

```
..\.venv\Scripts\python vigilar_alertas.py      # procesa las alertas de VIDEO sin la página
..\.venv\Scripts\python calibrar_video.py       # mide la respuesta del modelo de VIDEO con la cámara
```
