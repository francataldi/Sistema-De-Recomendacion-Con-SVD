# 🎬 Sistema de Recomendación Híbrido con SVD

[![tests](https://github.com/francataldi/Sistema-De-Recomendacion-Con-SVD/actions/workflows/tests.yml/badge.svg)](https://github.com/francataldi/Sistema-De-Recomendacion-Con-SVD/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![licencia](https://img.shields.io/badge/licencia-MIT-lightgrey)

> Proyecto de portafolio · Licenciatura en Ciencias de Datos · UBA · 3er año

**Demo en vivo:** [sistema-de-recomendacion-con-svd.streamlit.app](https://sistema-de-recomendacion-con-svd.streamlit.app/)

---

## ¿Qué hace este proyecto?

Dado el historial de ratings de un usuario, el sistema predice qué películas le van a gustar — incluyendo películas que nunca vio y para las que no existe ningún dato previo.

El desafío central: la mayoría de los usuarios no vio la mayoría de las películas. El **93,7% de los datos posibles no existen**. Ese vacío es el verdadero problema a resolver, y es exactamente para lo que SVD fue diseñado.

---

## Interfaz

La app de Streamlit tiene **dos catálogos** que se eligen en el sidebar:

- **🆕 Moderno (MovieLens 32M):** películas hasta 2023, para que cualquiera que abra la app reconozca lo que ve (Marvel, Pixar, Nolan…). Se entrena con `entrenar_moderno.bat` (ver [Catálogo moderno](#catálogo-moderno-movielens-32m)).
- **📼 Clásico (MovieLens 100k):** el catálogo original del proyecto, películas hasta 1998. Es el que documenta el notebook paso a paso.

Si el modelo moderno no está en `modelo/`, la app muestra solo el clásico. Al cambiar de catálogo se borran las semillas y los resultados, porque los ids de películas y usuarios de un dataset no significan nada en el otro.

Dentro de cada catálogo hay dos pestañas según quién use la app:

- **👤 Usuario del dataset:** elegís un usuario (o tocás **🎲 Al azar**) y recibís su Top-N híbrido. Antes de recomendar podés desplegar tu historial de películas vistas y un gráfico de tu perfil de gustos por género.
- **✨ Usuario nuevo:** si el sistema no te conoce, armás tu perfil puntuando al menos 3 películas ("semillas") y con eso se recomienda por contenido (ver [Cold start](#modelo-híbrido)). Para elegirlas hay un **buscador por título**: escribís el nombre y aparecen los resultados con póster y géneros, así reconocés la película antes de puntuarla en vez de adivinar sobre un texto plano. El buscador tolera el formato de MovieLens, donde el artículo va al final (buscar *"The Godfather"* encuentra *"Godfather, The (1972)"*). Lo que vas puntuando queda en un **carrito editable** —podés sacar cualquier puntuación con su botón **❌ Sacar**— y si el buscador está vacío se muestran las películas más populares como punto de partida.

  > ⚠️ **Límite del catálogo clásico:** MovieLens 100k solo tiene películas hasta abril de 1998, así que ahí no hay forma de puntuar películas modernas: no existen en los datos. Para eso está el catálogo moderno.

Cada recomendación se muestra como una **tarjeta** con:

- **Póster de la película** (vía la API de TMDb). Los pósters son *opcionales*: si no hay API key configurada, la app avisa y sigue funcionando en modo texto, con un placeholder en lugar de la imagen.
- **Tags de género de colores**, con un color fijo por género para reconocer patrones de un vistazo.
- **Explicación del "por qué"**: para usuarios del dataset, la película de tu historial más parecida a la recomendada (ej. *"Similar a Cinema Paradiso, que calificaste con 5★"*, o *4,5★* en el catálogo moderno, que tiene medias estrellas); para usuarios nuevos, la semilla que más pesó en esa recomendación.
- **Score visual** con una barra de progreso.

En el **sidebar** están los controles de configuración: el catálogo, la cantidad de recomendaciones y el slider de alpha, que permite experimentar en vivo con el balance entre los dos modelos.

### Pósters vía TMDb — configuración de la API key

Los pósters usan la [API de TMDb](https://www.themoviedb.org/settings/api). La key **nunca se sube al repo** ni se escribe en el código: se lee exclusivamente de `st.secrets["TMDB_API_KEY"]`. Configurala según dónde corras la app:

- **Local:** creá el archivo `.streamlit/secrets.toml` (ya está en `.gitignore`) con:
  ```toml
  TMDB_API_KEY = "tu_key_aca"
  ```
- **Streamlit Community Cloud:** cargala en el panel *Settings → Secrets* de la app, con el mismo nombre `TMDB_API_KEY`.

Sin key configurada, la app funciona igual: solo se muestra en modo texto, sin pósters.

En el catálogo moderno cada película trae su `tmdbId` (MovieLens lo publica en `links.csv`), así que el póster se pide directo por id y no hay errores de búsqueda por título. Si TMDb no responde, la app no guarda ese fallo: la próxima vez lo vuelve a intentar.

---

## Dataset

Los dos catálogos son de **MovieLens** — GroupLens Research, Universidad de Minnesota.

| Característica | Clásico: MovieLens 100K | Moderno: MovieLens 32M (completo) |
|---|---|---|
| Total de ratings | 100.000 | 32 millones |
| Usuarios únicos | 943 | 200.948 |
| Películas únicas | 1.682 | 87.585 |
| Escala | 1 a 5 estrellas | 0,5 a 5 (medias estrellas) |
| Período de los ratings | Septiembre 1997 – Abril 1998 | Enero 1995 – Octubre 2023 |
| Géneros | 19 | 19 + IMAX |

32 millones de ratings no entran cómodos ni en memoria ni en un archivo que se pueda subir a GitHub, así que el catálogo moderno usa un **subconjunto**: ratings desde 2018, películas con al menos 50 ratings, usuarios con al menos 20, y una muestra al azar de hasta 10.000 usuarios. Esos números se cambian como opciones de `entrenar_moderno.py`.

---

## Cómo funciona

El sistema combina dos enfoques complementarios:

### Filtrado Colaborativo (SVD)

Encuentra patrones entre usuarios con gustos similares. Si Franco y Martín coincidieron en 5 estrellas para Toy Story e Interstellar, y Franco también amó The Matrix, el sistema recomienda The Matrix a Martín — sin saber nada sobre la película en sí.

**Punto débil:** no funciona con usuarios nuevos sin historial (*cold start*).

### Filtrado Basado en Contenido

Cada película está representada como un vector de 19 géneros binarios. La similitud entre dos películas se mide con el coseno del ángulo entre sus vectores — álgebra lineal pura.

**Punto débil:** tiende a recomendar siempre lo mismo (*sobre-especialización*).

### Modelo Híbrido

La combinación es:

```
score_final = α × score_colaborativo + (1 - α) × score_contenido
```

El valor óptimo de α se encontró maximizando NDCG@10 (ver la nota sobre validación en [Resultados](#resultados)).

**Qué resuelve el híbrido y qué no** (esto es importante decirlo con precisión):

- **Cold start de películas nuevas**: lo resuelve el modelo de contenido, porque solo necesita los géneros de la película — no hace falta que nadie la haya rateado todavía.
- **Cold start de usuarios nuevos**: *no* se resuelve automáticamente por ser híbrido. Ambos scores necesitan historial del usuario: el colaborativo necesita que el usuario haya estado en el entrenamiento, y el de contenido necesita saber qué películas le gustaron. Para usuarios nuevos, la app implementa un flujo de **películas semilla**: el usuario busca y puntúa al menos 3 películas que haya visto (ver el [buscador](#interfaz)) y con eso se calculan recomendaciones usando solo el modelo de contenido (el colaborativo no tiene factores aprendidos para un usuario que nunca vio).
- **Sobre-especialización del contenido**: en el ranking Top-N, la mezcla 70/30 le gana a cada modelo por separado, aportando diversidad real.

---

## Por qué SVD (y cuál SVD)

La matriz usuario × película tiene 943 filas y 1.682 columnas — pero el **93.7% de las celdas están vacías**. Una matriz así se llama *sparse* (dispersa) y no se puede usar directamente para recomendar.

La idea de la factorización es representar a cada usuario y a cada película con un vector de `k` **factores latentes** — patrones que el algoritmo descubre solo, nadie los nombra ni los define — y predecir cada rating como:

```
rating estimado = media global + sesgo del usuario + sesgo de la película + (usuario · película)
```

Este proyecto usa el algoritmo `SVD` de `scikit-surprise` (el "Funk SVD" del Netflix Prize), que ajusta esos factores por descenso de gradiente regularizado **solo sobre los ratings observados**.

**Nota pedagógica:** la primera versión del proyecto usaba `scipy.sparse.linalg.svds` sobre la matriz densa, rellenando las celdas vacías con la media de cada usuario. Eso es un error metodológico (el modelo termina aprendiendo a reproducir el relleno artificial, no los gustos reales) y el notebook lo documenta paso a paso como contraejemplo, junto con la corrección.

---

## Resultados

El proyecto evalúa dos tareas distintas, cada una con su métrica correcta:

**Tarea 1 — Predicción de rating** (¿cuántas estrellas le pondría el usuario a esta película?), evaluada con RMSE sobre un 20% de test que el modelo nunca vio:

| Modelo | RMSE test |
|---|---|
| Baseline: media global | 1,130 |
| Baseline: media + sesgo de usuario + sesgo de película | 0,965 |
| **SVD scikit-surprise (k = 10, el óptimo)** | **0,933** |

**Tarea 2 — Ranking Top-10** (¿qué 10 películas le muestro primero?), evaluada con métricas de ranking (relevante = rating ≥ 4 en test):

| Configuración | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| Solo contenido (alpha = 0) | 0,018 | 0,018 | 0,022 |
| Solo colaborativo (alpha = 1) | 0,066 | 0,045 | 0,072 |
| **Híbrido (alpha = 0,7, el óptimo)** | **0,072** | **0,057** | **0,087** |

> Para predecir ratings el colaborativo hace casi todo el trabajo; para rankear el Top-10, la mezcla 70% colaborativo / 30% contenido le gana a ambos modelos por separado. Los detalles y el porqué de cada decisión están documentados paso a paso en el notebook.

> 📏 **Nota honesta sobre estas tablas (catálogo clásico):** en el notebook, `k` y `alpha` se eligieron mirando el mismo 20% de test que después se reporta. Eso hace que los números salgan un poco optimistas: elegir el valor al que mejor le fue en esos datos y reportar ese mismo resultado es como corregir un examen con las respuestas a la vista. La forma correcta es separar un tercer conjunto de **validación** para elegir hiperparámetros y usar test una sola vez al final. El pipeline del catálogo moderno ya lo hace así.

### Catálogo moderno (MovieLens 32M)

`entrenar_moderno.py` hace todo el camino con la metodología corregida:

1. Descarga MovieLens 32M (~240 MB) la primera vez y arma el subconjunto descripto en [Dataset](#dataset).
2. Divide los ratings en **train 80% · validación 10% · test 10%**.
3. Elige `k` por RMSE y `alpha` por NDCG@10 **sobre validación**.
4. Reentrena con train + validación y mide **una sola vez** sobre test.
5. Compara también contra un **baseline de popularidad** (recomendarle a todos lo más visto que no vio). En MovieLens ese baseline es difícil de superar en ranking, así que es la vara honesta contra la que medir el híbrido.
6. Reentrena con el 100% y guarda `modelo/modelo_moderno.pkl` y `modelo/metricas_moderno.json`.

Las métricas de test del catálogo moderno quedan en `modelo/metricas_moderno.json` y el script las imprime al terminar.

---

## Estructura del repositorio

```
Sistema-De-Recomendacion-Con-SVD/
│
├── Data/                        ← NO está en el repo (se descarga aparte)
│   ├── ml-100k/
│   └── ml-32m/                  ← lo baja entrenar_moderno.py
│
├── modelo/
│   ├── modelo_hibrido.pkl       ← catálogo clásico (lo genera el notebook)
│   ├── modelo_moderno.pkl       ← catálogo moderno (lo genera entrenar_moderno.bat)
│   └── metricas_moderno.json    ← métricas del catálogo moderno
│
├── main.ipynb                   ← desarrollo completo paso a paso (catálogo clásico)
├── entrenar_moderno.py          ← pipeline del catálogo moderno (train/val/test)
├── entrenar_moderno.bat         ← lo corre en Windows con doble click
├── recomendador.py              ← lógica de recomendación compartida (notebook + app + pipeline)
├── app.py                       ← interfaz Streamlit
├── test_app_flujos.py           ← tests de los flujos de la app (pytest + AppTest)
├── test_recomendador.py         ← tests de la lógica de recomendación
├── test_entrenar_moderno.py     ← tests del pipeline con datos inventados (no entrenan nada)
├── .github/workflows/tests.yml  ← corre ruff y los tests en cada push
├── requirements.txt             ← lo que necesita la app (es lo que instala Streamlit Cloud)
├── requirements-dev.txt         ← lo anterior, más el notebook y los tests
├── pyproject.toml               ← configuración de pytest y ruff
├── LICENSE
└── README.md
```

---

## Correr localmente

```bash
git clone https://github.com/francataldi/Sistema-De-Recomendacion-Con-SVD.git
cd Sistema-De-Recomendacion-Con-SVD

# Solo la app
pip install -r requirements.txt

# La app, el notebook y los tests
pip install -r requirements-dev.txt

# Descargar el dataset desde https://grouplens.org/datasets/movielens/100k/
# y colocarlo en Data/ml-100k/

# (Opcional) Ejecutar el notebook para regenerar el modelo.
# El repo ya incluye modelo/modelo_hibrido.pkl, así que la app
# funciona directo; el notebook está en la raíz del repo.
jupyter notebook main.ipynb

# Entrenar el catálogo moderno (descarga MovieLens 32M la primera vez).
# En Windows: doble click en entrenar_moderno.bat, o desde la terminal:
entrenar_moderno.bat
# Para probar que todo anda antes de la corrida completa:
entrenar_moderno.bat --rapido

# Lanzar la app
streamlit run app.py

# Correr todos los tests
pytest -v
```

---

## Stack

| Herramienta | Uso |
|---|---|
| Python 3.11 | Lenguaje base |
| pandas | Carga y manipulación de datos |
| numpy | Álgebra lineal |
| scikit-surprise | SVD por gradiente descendente (modelo colaborativo) |
| scipy | `svds` — usado en la versión inicial (contraejemplo pedagógico) |
| scikit-learn | Similitud coseno, split train/test |
| matplotlib / seaborn | Gráficos del notebook |
| Streamlit | Interfaz web y deploy |
| requests | Llamadas a la API de TMDb (pósters) |
| TMDb API | Pósters de las películas (opcional) |

---

## Referencias

- [MovieLens 100K — GroupLens](https://grouplens.org/datasets/movielens/100k/)
- [MovieLens 32M — GroupLens](https://grouplens.org/datasets/movielens/32m/)
- F. Maxwell Harper y Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems 5, 4. — la cita que GroupLens pide para quien use los datos
- [Matrix Factorization Techniques for Recommender Systems — Koren, Bell & Volinsky (2009)](https://datajobs.com/data-science-repo/Recommender-Systems-%5BNetflix%5D.pdf) — el paper del Netflix Prize que popularizó SVD en recomendación
- [Streamlit Docs](https://docs.streamlit.io/)

---

## Licencia

El código se puede usar libremente bajo la [licencia MIT](LICENSE). El dataset MovieLens no viene en el repo: se descarga de GroupLens, que tiene sus propias condiciones de uso.

<div align="center"><sub>Hecho por <a href="https://www.linkedin.com/in/franco-cataldi-gagliardi-2347a9268">Franco Cataldi Gagliardi</a> · también hice <a href="https://github.com/francataldi/truco-senas">agentes de truco que inventan sus propias señas</a> y <a href="https://github.com/francataldi/clima-ensambles">un pronóstico del clima global por ensambles</a></sub></div>
