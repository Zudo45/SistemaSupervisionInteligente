"""
Cambia la cabecera HTML de Streamlit (titulo "Streamlit") por la del sistema,
para que WhatsApp, Telegram, etc. muestren el nombre, la descripcion y el
logo al compartir el link. Se ejecuta al construir la imagen Docker.
"""

import os
import re
import shutil

import streamlit

DOMINIO = os.environ.get("SSI_DOMINIO", "aula-inteligente-upao.duckdns.org")
TITULO = "Sistema de Supervisión Inteligente"
DESCRIPCION = "Supervisión de exámenes con visión computacional · UPAO · Percepción Computacional"

carpeta = os.path.join(os.path.dirname(streamlit.__file__), "static")
ruta = os.path.join(carpeta, "index.html")

# Logo servido en la raiz del sitio: https://<dominio>/vista-previa.jpg
shutil.copyfile(os.path.join("assets", "logo.jpg"), os.path.join(carpeta, "vista-previa.jpg"))

html = open(ruta, encoding="utf-8").read()
etiquetas = f"""
    <meta name="description" content="{DESCRIPCION}" />
    <meta property="og:type" content="website" />
    <meta property="og:title" content="{TITULO}" />
    <meta property="og:description" content="{DESCRIPCION}" />
    <meta property="og:url" content="https://{DOMINIO}/" />
    <meta property="og:image" content="https://{DOMINIO}/vista-previa.jpg" />
    <meta property="og:locale" content="es_PE" />
    <meta name="twitter:card" content="summary" />"""

html = re.sub(r"<title>.*?</title>", f"<title>{TITULO}</title>", html, count=1, flags=re.S)
html = html.replace('<html lang="en">', '<html lang="es">', 1)
if 'property="og:title"' not in html:
    html = html.replace("<head>", "<head>" + etiquetas, 1)

open(ruta, "w", encoding="utf-8").write(html)
print("Cabecera de la pagina personalizada")
