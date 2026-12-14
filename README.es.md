# tennisvision

[![CI](https://github.com/MarcoAloisi/tennisvision/actions/workflows/ci.yml/badge.svg)](https://github.com/MarcoAloisi/tennisvision/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](.python-version)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)

[English](README.md)

Análisis de puntos de tenis a partir de vídeo de retransmisión. Subes un vídeo y obtienes el vídeo anotado y las estadísticas del punto:
- jugadores, pelota y líneas de la pista;
- una mini-pista vista desde arriba;
- golpes, velocidad de cada tiro y distancia y velocidad de cada jugador.

Empezó como mi proyecto final de Deep Learning (2024) y lo estoy modernizando por fases. El estado original está en el tag [`v1.0-2024`](https://github.com/MarcoAloisi/tennisvision/releases/tag/v1.0-2024).

| | 2024 (`v1.0-2024`) | Ahora |
|---|---|---|
| Tests | ninguno | 166, 98 % de cobertura de líneas y ramas, mutation testing |
| CI | ninguna | lint, tipos (ty), tests, build de Docker y health check |
| Detector de la pelota, mAP50 en las imágenes de test del dataset | 0,00 (receta de 2024 reentrenada: YOLO11x a 640 px no aprende) | 0,90 |
| Detección de la pelota, F1 en retransmisión | sin medir | 0,92 [0,87–0,95] con el filtro de movimiento |
| Calibración de la pista, error sobre el suelo | 0,35 m (modelo de 2024, medido ahora) | **0,02 m**, el límite de la lente |
| Dependencias | `requirements.txt` | lockfile de uv, imágenes base fijadas por digest |

## Inicio rápido

```bash
git clone https://github.com/MarcoAloisi/tennisvision && cd tennisvision
mkdir -p models data
curl -L -o models/yolo11x.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt
uvx hf download marcoaloisi/tennisvision-ball ball_v2_1280.pt --local-dir models
# keypoints_model_v5.pth: de la carpeta de 2024 enlazada en "Modelos", a models/
docker compose up --build
```

Abre http://localhost:8000 y sube un punto grabado con una cámara de retransmisión fija.

## Cómo funciona

```
vídeo ──► detección ──► calibración ──► analítica ──► render ──► vídeo anotado + estadísticas
          (YOLO,        (homografía     (jugadores,   (overlays,
           ResNet50)     píxeles→metros) golpes, tiros) mini-pista)
```

| Módulo (`src/tennisvision/`) | Qué hace |
|---|---|
| `domain.py` | Los tipos que comparten todas las etapas |
| `court.py` | La geometría de la pista ITF en metros |
| `detection.py` | Una pasada por el vídeo: personas (YOLO + BoT-SORT), pelota (YOLO26 y un filtro de movimiento) y keypoints de la pista (ResNet50) |
| `court_lines.py` | Encaja cada keypoint de la pista en el cruce de sus líneas pintadas, con precisión sub-píxel |
| `calibration.py` | La homografía imagen → pista con RANSAC, a partir de los keypoints |
| `analytics.py` | Elige a los dos jugadores entre todas las personas, limpia la trayectoria de la pelota, detecta golpes y calcula tiros y estadísticas |
| `render.py`, `video.py` | Dibuja los overlays y escribe WebM (VP9), que se reproduce en el navegador |
| `pipeline.py` | Une las etapas |
| `web/` | App FastAPI: subida, análisis en segundo plano, resultados |

Dos decisiones de diseño:
- **Las distancias se miden sobre el suelo.** La homografía solo es exacta para puntos del plano de la pista. Por eso la velocidad de un tiro se calcula entre los pies del jugador que golpea y los del que recibe, no con la pelota en el aire.
- **El vídeo nunca se carga entero en memoria.** Se lee frame a frame, una vez para detectar y otra para dibujar.

## Modelos

Los pesos no están en el repositorio. Colócalos en `models/`:

```
models/
├── yolo11x.pt              # personas (oficial de Ultralytics)
├── ball_v2_1280.pt         # pelota: YOLO26x reentrenado a 1280 px
└── keypoints_model_v5.pth  # keypoints de la pista (2024)
```

- `yolo11x.pt`: [release v8.3.0 de Ultralytics](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt).
- `ball_v2_1280.pt`: [marcoaloisi/tennisvision-ball](https://huggingface.co/marcoaloisi/tennisvision-ball) en Hugging Face, público, con su model card (datos, métricas y limitaciones). Licencia AGPL-3.0. Está entrenado con [tennis ball detection](https://universe.roboflow.com/viren-dhanwani/tennis-ball-detection) de Viren Dhanwani (CC BY 4.0).
- `keypoints_model_v5.pth`: [carpeta de 2024](https://drive.google.com/drive/folders/1kXu_O8Yg2R90vxw_ddSkUSCTt5j_bmA6?usp=sharing).

El entrenamiento se hace en Colab con `training/colab/train.ipynb`; el modelo de la pista está en `training/court.py`, que el notebook clona y ejecuta; cada entrenamiento guarda junto a los pesos su receta, el commit, las versiones y el checksum del dataset. Los notebooks originales de 2024 siguen en el tag [`v1.0-2024`](https://github.com/MarcoAloisi/tennisvision/tree/v1.0-2024/app/training).

## Ejecutar

### Con Docker

```bash
docker compose up --build
```

Abre http://localhost:8000. Compose monta `models/` en solo lectura y `data/` para los vídeos subidos y los resultados. En Linux crea antes `data/` con tu usuario (`mkdir data`): el contenedor no corre como root.

### Sin Docker

Necesitas [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                          # Python 3.13, torch CPU
uv run uvicorn tennisvision.web:app --port 8000  # app web
uv run tennisvision punto.mp4 -o anotado  # un vídeo desde la terminal (.webm o .mp4)
```

### Configuración

| Variable | Por defecto | Qué controla |
|---|---|---|
| `TENNISVISION_MODELS_DIR` | `./models` | Carpeta de los pesos |
| `TENNISVISION_DATA_DIR` | `./data` | Vídeos subidos y resultados. Se vacía al arrancar |
| `TENNISVISION_MAX_UPLOAD_MB` | `500` | Tamaño máximo de una subida |
| `TENNISVISION_MAX_ACTIVE_JOBS` | `3` | Análisis en cola o en curso antes de rechazar subidas nuevas |
| `TENNISVISION_MAX_FINISHED_JOBS` | `20` | Análisis terminados que se guardan; los más antiguos se borran con su vídeo |

Un valor no válido detiene la app al arrancar con un mensaje que nombra la variable.

Es una app local para un usuario: no tiene autenticación, analiza los vídeos de uno en uno y guarda los análisis en memoria (se pierden al reiniciar). Compose solo la publica en `127.0.0.1`. Ver [SECURITY.md](SECURITY.md).

## Desarrollo

```bash
uv run pytest                                      # tests
uv run ty check                                    # tipos
uv run ruff check && uv run ruff format            # lint y formato
uv run coverage run -m pytest && uv run coverage report
scripts/mutation.sh                                # mutation testing (Docker, contenedor Linux)
```

Hay un test de extremo a extremo (`tests/test_pipeline.py`) con un punto sintético filmado por una cámara virtual cuyas respuestas se conocen. Los detectores devuelven la verdad, y el test comprueba todo lo que va después de las redes neuronales: calibración, elección de jugadores, golpes, velocidades, render y vídeo.

## Precisión medida

Medida en 22 puntos de una retransmisión real (semifinal del Open de Australia 2026), con etiquetas propias. El vídeo y las etiquetas no se publican porque el vídeo tiene derechos. Los scripts para repetir la medida con tus propios clips están en `eval/`.

**Pelota** (`eval/ball.py`, 129 frames de prueba en 11 puntos). Los umbrales se eligieron en los otros 11 puntos. Entre corchetes, el intervalo de confianza del 95 %, remuestreando puntos enteros: los frames de un mismo punto se parecen y remuestrearlos por separado daría un intervalo demasiado estrecho.

| | Precisión | Recall | F1 |
|---|---|---|---|
| Solo el modelo | 0,77 | 0,85 | 0,81 [0,71–0,86] |
| Modelo + filtro de movimiento | 0,94 | 0,90 | **0,92** [0,87–0,95] |

La mejora del filtro, comparada por pares en los mismos puntos, es de +0,11 de F1 [+0,07, +0,17]. Todo es un solo partido con una sola cámara.

En el split de test del propio dataset (50 imágenes, nunca usadas para entrenar ni para elegir la época), el modelo publicado saca un mAP50 de 0,90 y un mAP50-95 de 0,50. La receta de 2024, YOLO11x a 640 px, saca 0,00 en las mismas imágenes: la mayoría de las pelotas son más pequeñas que su stride mínimo, así que nunca aprende. Los detalles están en la [model card](https://huggingface.co/marcoaloisi/tennisvision-ball).

**Pista** (`eval/court.py`, 3.578 keypoints en 256 frames). El error está medido sobre el suelo, en metros. Entre corchetes, el intervalo de confianza del 95 % de la mediana, remuestreando puntos enteros.

| | Error del keypoint | Suelo, inicio del punto (máx.) | Suelo, keypoint fuera del ajuste (máx.) | Suelo, resto del punto (p95) |
|---|---|---|---|---|
| Modelo de 2024 | 7,1 px | 0,35 m [0,32–0,38] (0,81) | 0,35 m (0,81) | 1,08 m |
| Modelo + ajuste a las líneas | 1,0 px | **0,02 m** [0,02–0,02] (0,09) | 0,03 m (0,16) | 0,72 m |

- **Keypoint fuera del ajuste:** la calibración se ajusta con 13 keypoints y se mide en el que falta. Una homografía con 14 puntos se dobla hacia cada uno de ellos; el punto que no vio dice cómo mapea el resto de la pista.
- **El límite de la lente es 0,02 m:** es el error de la mejor homografía posible sobre las etiquetas.
- **El resto del punto:** el error que queda viene de la cámara, que se mueve en 8 de los 22 puntos mientras la calibración se hace solo al principio.
- **Cómo se hicieron las etiquetas:** con el mismo ajuste a las líneas, partiendo de 4 esquinas marcadas a mano, así que la fila "+ ajuste a las líneas" mide en parte coherencia con ese método. La tabla de abajo lo comprueba con etiquetas hechas sin él.

**Pista, contra etiquetas independientes** (primer frame de cada punto, 305 keypoints). Dos pasadas de IA (Claude Sonnet y Opus) marcaron cada cruce a ojo sobre recortes ampliados, sin ver las etiquetas de arriba. En 282 coincidieron a menos de 2 px, un umbral fijado de antemano, y la etiqueta es su media. Las otras 23 se marcaron a mano y 1 estaba tapada por un jugador. En esas 23, los clics a mano quedan a 0,54 px de las etiquetas del ajuste (mediana).

| | Error del keypoint | Suelo, inicio del punto (máx.) | Suelo, keypoint fuera del ajuste (máx.) |
|---|---|---|---|
| Modelo de 2024 | 7,3 px | 0,38 m [0,32–0,39] (0,82) | 0,38 m (0,82) |
| Modelo + ajuste a las líneas | 0,6 px | **0,02 m** [0,02–0,03] (0,11) | 0,04 m [0,03–0,04] (0,12) |

Para repetirlo con tus clips: `eval/court.py clicks` genera la página de etiquetado y `score --truth` mide contra su CSV.

## Limitaciones conocidas

- La pista se calibra con los 5 primeros frames y se supone que la cámara no se mueve. En 8 de los 22 puntos medidos la cámara se desplaza entre 14 y 79 px, y ahí el error sobre el suelo llega a 2,4 m. Los cortes de cámara no están soportados.
- La velocidad del tiro es la media del vuelo, bote incluido. Es menor que la del radar de la retransmisión, que mide la velocidad de salida.
- El saque del jugador cercano no suele detectarse como golpe.

## Agradecimientos

- La versión de 2024 partió del tutorial [tennis_analysis](https://github.com/abdullahtarek/tennis_analysis) de Abdullah Tarek (YOLO para jugadores y pelota, keypoints de la pista con ResNet50, mini-pista). Todo lo que hay en `src/` se ha reescrito desde entonces.
- [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO y su tracker BoT-SORT.
- El dataset [tennis ball detection](https://universe.roboflow.com/viren-dhanwani/tennis-ball-detection) de Viren Dhanwani (CC BY 4.0).
- [TennisCourtDetector](https://github.com/yastrebksv/TennisCourtDetector) de yastrebksv, con cuyo dataset se entrena el modelo de la pista.

## Licencia

[AGPL-3.0](LICENSE). Es la licencia de [Ultralytics](https://github.com/ultralytics/ultralytics), de la que depende la detección. Quien ofrezca una versión modificada como servicio web tiene que publicar su código fuente.
