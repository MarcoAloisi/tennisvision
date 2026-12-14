# tennisvision

Análisis de puntos de tenis a partir de vídeo de retransmisión. Subes un vídeo y obtienes el vídeo anotado y las estadísticas del punto:
- jugadores, pelota y líneas de la pista;
- una mini-pista vista desde arriba;
- golpes, velocidad de cada tiro y distancia y velocidad de cada jugador.

Empezó como mi proyecto final de Deep Learning (2024) y lo estoy modernizando por fases. El estado original está en el tag [`v1.0-2024`](https://github.com/MarcoAloisi/tennisvision/releases/tag/v1.0-2024).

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

- `yolo11x.pt` y `keypoints_model_v5.pth`: [carpeta de 2024](https://drive.google.com/drive/folders/1kXu_O8Yg2R90vxw_ddSkUSCTt5j_bmA6?usp=sharing).
- `ball_v2_1280.pt`: [marcoaloisi/tennisvision-ball](https://huggingface.co/marcoaloisi/tennisvision-ball) en Hugging Face, público, con su model card (datos, métricas y limitaciones).

  ```bash
  hf download marcoaloisi/tennisvision-ball ball_v2_1280.pt --local-dir models
  ```

  Licencia AGPL-3.0. Está entrenado con [tennis ball detection](https://universe.roboflow.com/viren-dhanwani/tennis-ball-detection) de Viren Dhanwani (CC BY 4.0).

Los notebooks de entrenamiento están en `training/`.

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
uv run python -m tennisvision punto.mp4 -o anotado.webm  # un vídeo desde la terminal
```

### Configuración

| Variable | Por defecto | Qué controla |
|---|---|---|
| `TENNISVISION_MODELS_DIR` | `./models` | Carpeta de los pesos |
| `TENNISVISION_DATA_DIR` | `./data` | Vídeos subidos y resultados. Se vacía al arrancar |
| `TENNISVISION_MAX_UPLOAD_MB` | `500` | Tamaño máximo de una subida |
| `TENNISVISION_MAX_ACTIVE_JOBS` | `3` | Análisis en cola o en curso antes de rechazar subidas nuevas |

Es una app local para un usuario: no tiene autenticación, analiza los vídeos de uno en uno y guarda los análisis en memoria (se pierden al reiniciar). Compose solo la publica en `127.0.0.1`.

## Desarrollo

```bash
uv run pytest            # tests
uv run ruff check        # lint
uv run ruff format       # formato
```

Hay un test de extremo a extremo (`tests/test_pipeline.py`) con un punto sintético filmado por una cámara virtual cuyas respuestas se conocen. Los detectores devuelven la verdad, y el test comprueba todo lo que va después de las redes neuronales: calibración, elección de jugadores, golpes, velocidades, render y vídeo.

## Precisión medida

Medida en 22 puntos de una retransmisión real (semifinal del Open de Australia 2026), con etiquetas propias. El vídeo y las etiquetas no se publican porque el vídeo tiene derechos. Los scripts para repetir la medida con tus propios clips están en `eval/`.

**Pelota** (`eval/ball.py`, 129 frames de prueba). Los umbrales se eligieron en otros 11 puntos.

| | Precisión | Recall | F1 |
|---|---|---|---|
| Solo el modelo | 0,77 | 0,85 | 0,81 |
| Modelo + filtro de movimiento | 0,94 | 0,90 | **0,92** |

**Pista** (`eval/court.py`, 3.578 keypoints en 256 frames). El error está medido sobre el suelo, en metros.

| | Error del keypoint | Suelo, inicio del punto (máx.) | Suelo, resto del punto (p95) |
|---|---|---|---|
| Modelo de 2024 | 7,1 px | 0,35 m (0,81) | 1,08 m |
| Modelo + ajuste a las líneas | 1,0 px | **0,02 m** (0,09) | 0,72 m |

El límite de la lente es 0,02 m: es el error de la mejor homografía posible. El error que queda en el resto del punto viene de la cámara, que se mueve en 8 de los 22 puntos mientras la calibración se hace solo al principio.

## Limitaciones conocidas

- La pista se calibra con los 5 primeros frames y se supone que la cámara no se mueve. En 8 de los 22 puntos medidos la cámara se desplaza entre 14 y 79 px, y ahí el error sobre el suelo llega a 2,4 m. Los cortes de cámara no están soportados.
- La velocidad del tiro es la media del vuelo, bote incluido. Es menor que la del radar de la retransmisión, que mide la velocidad de salida.
- El saque del jugador cercano no suele detectarse como golpe.

## Licencia

[AGPL-3.0](LICENSE). Es la licencia de [Ultralytics](https://github.com/ultralytics/ultralytics), de la que depende la detección. Quien ofrezca una versión modificada como servicio web tiene que publicar su código fuente.
