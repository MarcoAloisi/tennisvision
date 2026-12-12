# Análisis de Tenis mediante Computer Vision

Este proyecto implementa un sistema de análisis de partidos de tenis utilizando técnicas de computer vision. El sistema detecta jugadores, la pelota, y genera estadísticas de juego en tiempo real. Posteriormente un modelo LLM analiza el punto.

## Características

- Detección y seguimiento de jugadores
- Detección y seguimiento de la pelota
- Detección de líneas de la cancha
- Visualización de mini-cancha con posiciones en tiempo real
- Cálculo de estadísticas:
  - Velocidad de los tiros
  - Velocidad de movimiento de los jugadores
  - Velocidades promedio
  - Posiciones en la cancha
- Analisis del punto usando LLM de Google Gemini
  
## Modelos Pre-entrenados

El proyecto utiliza los siguientes modelos:

- **YOLO para detección de jugadores**: Modelo entrenado para detectar y seguir a los jugadores en la cancha.
- **YOLO para detección de pelota**: Modelo especializado en detectar la pelota de tenis, aunque presenta algunos desafíos:
 - El entrenamiento fue complejo debido al pequeño tamaño de la pelota
 - La alta velocidad de la pelota causó dificultades en la detección
 - Se requirió un extenso conjunto de datos de entrenamiento para mejorar la precisión
- **Modelo personalizado para detección de líneas de la cancha**: Detector de puntos clave para identificar las líneas y dimensiones de la cancha.

### Desafíos Técnicos

#### Detección de la Pelota
- La pelota de tenis es muy pequeña en el frame del video
- El movimiento rápido causa motion blur
- Las sombras y cambios de iluminación afectan la detección
- Se necesitó entrenar durante dias el modelo y hacer mucho post processing.

#### Visualización en Mini-Court
- El seguimiento de la pelota en la vista miniatura presenta inconsistencias
- La conversión de coordenadas entre la cancha real y la miniatura requirió ajustes de perspectiva
- El movimiento de la pelota puede aparecer errático debido a:
 - Errores en la detección original
 - Imprecisiones en la transformación de coordenadas
 - Desafíos en el manejo de la perspectiva de la cancha

## Descarga de Recursos Necesarios

Antes de ejecutar el proyecto, es necesario descargar los recursos (video y modelos entrenados) desde el siguiente enlace:

[Descargar Recursos](https://drive.google.com/drive/folders/1kXu_O8Yg2R90vxw_ddSkUSCTt5j_bmA6?usp=sharing)

Tambien es necesario hacer credenciales de google cloud para usar vertexapi , bucket y gemini.

Una vez te crees tu proyecto tienes que hacer credenciales de un Service Accounts. 
Luego dentro de tu service account te vas al apartado de Keys y generas tu Json. Ese Json lo pones en la raiz del directorio /app
Luego el nombre de tu archivo json tiene que ponerlo en el compose.yaml (en la raiz del repo) en la linea: - ./app/rich-suprstate-442213-c5-77b993f9b67b.json:/app/rich-suprstate-442213-c5-77b993f9b67b.json
cambias el (rich-suprstate-442213-c5-77b993f9b67b) por el tuyo y tambien en el main.py en la linea de CREDENTIALS_PATH = os.path.join(os.path.dirname(__file__), "rich-suprstate-442213-c5-77b993f9b67b.json")


Los notebooks de entrenamiento están en `app/training/`.


### Instrucciones de instalación

1. Descarga todos los archivos del enlace proporcionado
2. Coloca las carpetas descargadas dentro del directorio `app/` de tu proyecto:

## Instalación y Ejecución

### 1. Clonar el Repositorio
```bash
git clone https://github.com/MarcoAloisi/tennisvision.git
cd tennisvision
```

Todos los comandos de abajo se ejecutan desde la raíz del repositorio (donde están `pyproject.toml` y `compose.yaml`), no desde `app/`.

### 2. Construir y Ejecutar con Docker Compose
```bash
docker compose up --build
```

Este comando:
* Construirá la imagen Docker (`Dockerfile` de la raíz) con las dependencias exactas de `uv.lock`.
* Iniciará los servicios definidos en el `compose.yaml`.
* Montará solo los datos (`app/models`, `app/input_files`, `app/output_files`, `app/static`) y el JSON de credenciales. El código va dentro de la imagen, así que si lo cambias vuelve a ejecutar con `--build`.

En Linux, crea antes las carpetas de datos con tu usuario (`mkdir -p app/models app/input_files app/output_files app/static`). El contenedor no corre como root y si Docker las crea por ti no podrá escribir en `app/output_files`.

### 2b. Ejecutar sin Docker (uv)
Necesitas [uv](https://docs.astral.sh/uv/). Instala las dependencias (Python 3.13, torch en versión CPU) con:
```bash
uv sync
```

Luego, desde `app/`:
```bash
cd app
uv run python pipeline.py           # pipeline completo de visión
mkdir -p static output_files        # main.py los necesita al arrancar
uv run uvicorn main:app --port 8000 # app web
```

### 3. Acceder a la Aplicación
Una vez que el contenedor esté en ejecución:
1. Abre tu navegador web.
2. Visita [http://localhost:8000](http://localhost:8000).

### Uso de la Aplicación
1. En tu navegador, accede a [http://localhost:8000](http://localhost:8000).
2. La interfaz te permitirá:
   * Seleccionar un video de tenis para analizar
3. Sube el video de la carperta input y haz click en analizar.
4. Esperar el resultado.
```

### NOTA

El pipeline completo de visión (detección, seguimiento, mini-court y estadísticas) está en `app/pipeline.py` y se ejecuta desde la carpeta `app/`. El `app/main.py` solo sirve la app web de Docker, que sube el vídeo y pide el análisis a Gemini. Están separados porque el pipeline completo daba problemas de memoria dentro del contenedor.

El estado original del proyecto (2024) está guardado en el tag [`v1.0-2024`](https://github.com/MarcoAloisi/tennisvision/releases/tag/v1.0-2024).

