# 🎬 Sistema de Recomendación Híbrido con SVD

[![tests](https://github.com/francataldi/Sistema-De-Recomendacion-Con-SVD/actions/workflows/tests.yml/badge.svg)](https://github.com/francataldi/Sistema-De-Recomendacion-Con-SVD/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![licencia](https://img.shields.io/badge/licencia-MIT-lightgrey)

> Proyecto de portafolio · Licenciatura en Ciencias de Datos · UBA · 3er año

**Demo en vivo:** [sistema-de-recomendacion-con-svd.streamlit.app](https://sistema-de-recomendacion-con-svd.streamlit.app/)

---

## ¿Qué hace este proyecto?

Dado el historial de ratings de un usuario, el sistema predice qué películas le van a gustar — incluyendo películas que nunca vio y para las que no existe ningún dato previo.

El desafío central: la mayoría de los usuarios no vio la mayoría de las películas. En los datos que usa la app, **el 96,5% de los pares persona-película no tiene rating**. Ese vacío es el verdadero problema a resolver, y es exactamente para lo que SVD fue diseñado.

---

## Interfaz

La app está pensada para que la use cualquiera, sin saber nada de recomendadores. Tiene dos pestañas:

**🍿 Recomendame películas** (la principal) va en tres pasos numerados:

1. **Puntuá al menos 3 películas que hayas visto.** Arranca mostrando las 12 películas más vistas del dataset (Inception, Matrix, El caballero de la noche…), cada una con su póster y un selector *¿Qué te pareció?* con opciones en palabras: *No la vi · Malísima · Floja · Está bien · Muy buena · Excelente*. Si no ves ninguna que conozcas, hay un **buscador por título** que tolera el formato de MovieLens, donde el artículo va al final (buscar *"The Godfather"* encuentra *"Godfather, The (1972)"*).
2. **Tus películas:** la lista de lo que ya puntuaste, con un botón **❌ Sacar** en cada una y un aviso de cuántas te faltan.
3. **Recomendame películas:** con 3 o más, aparecen 10 recomendaciones ordenadas. Un botón **🔄 Empezar de nuevo** borra todo.

Como la app no te conoce, acá recomienda **solo por contenido**: busca películas de géneros parecidos a lo que puntuaste (ver [Cold start](#modelo-híbrido)).

**🔬 Cómo funciona por dentro** muestra el modelo híbrido completo con una persona real del dataset (anónima, solo tiene un número): elegís una (o tocás **🎲 Al azar**), ves las películas que puntuó y qué géneros le gustan, y pedís sus recomendaciones. En **⚙️ Opciones avanzadas** está el slider de alpha, para probar en vivo el balance entre los dos modelos, y la cantidad de recomendaciones.

Cada recomendación se muestra como una **tarjeta** con:

- **Póster de la película** (vía la API de TMDb). Los pósters son *opcionales*: sin API key la app funciona igual, con un dibujo genérico en lugar de la imagen.
- **Géneros en castellano y de colores**, con un color fijo por género para reconocer patrones de un vistazo.
- **El "por qué"**: la película que puntuaste que más pesó en esa recomendación (ej. *"Parecida a Inception (2010), que puntuaste con 5★"*). En la pestaña de cómo funciona también se muestra el puntaje del modelo.

### Pósters vía TMDb — configuración de la API key

Los pósters usan la [API de TMDb](https://www.themoviedb.org/settings/api). La key **nunca se sube al repo** ni se escribe en el código: se lee exclusivamente de `st.secrets["TMDB_API_KEY"]`. Configurala según dónde corras la app:

- **Local:** creá el archivo `.streamlit/secrets.toml` (ya está en `.gitignore`) con:
  ```toml
  TMDB_API_KEY = "tu_key_aca"
  ```
- **Streamlit Community Cloud:** cargala en el panel *Settings → Secrets* de la app, con el mismo nombre `TMDB_API_KEY`.

Sin key configurada, la app funciona igual, sin pósters.

Cada película trae su `tmdbId` (MovieLens lo publica en `links.csv`), así que el póster se pide directo por id y no hay errores de búsqueda por título. Si TMDb no responde, la app no guarda ese fallo: la próxima vez lo vuelve a intentar.

---

## Dataset

**MovieLens 32M** — GroupLens Research, Universidad de Minnesota.

| Característica | MovieLens 32M completo | Subconjunto que usa la app |
|---|---|---|
| Total de ratings | 32 millones | 1.573.558 |
| Usuarios | 200.948 | 9.913 |
| Películas | 87.585 | 4.489 (de 1902 a 2023) |
| Escala | 0,5 a 5 (medias estrellas) | igual |
| Período de los ratings | Enero 1995 – Octubre 2023 | 2018 – Octubre 2023 |
| Géneros | 19 + IMAX | igual |

32 millones de ratings no entran cómodos ni en memoria ni en un archivo que se pueda subir a GitHub, así que la app usa un **subconjunto**: ratings desde 2018, películas con al menos 50 ratings, usuarios con al menos 20, y una muestra al azar de hasta 10.000 usuarios. Esos números se cambian como opciones de `entrenar_moderno.py`.

> La primera versión del proyecto usaba **MovieLens 100K** (943 usuarios, 1.682 películas, todas hasta abril de 1998). Ese estudio original sigue en `main.ipynb`, pero la app ya no lo usa: nadie de hoy reconoce un catálogo que termina en 1998.

---

## Cómo funciona

El sistema combina dos enfoques complementarios:

### Filtrado Colaborativo (SVD)

Encuentra patrones entre usuarios con gustos similares. Si Franco y Martín coincidieron en 5 estrellas para Toy Story e Interstellar, y Franco también amó The Matrix, el sistema recomienda The Matrix a Martín — sin saber nada sobre la película en sí.

**Punto débil:** no funciona con usuarios nuevos sin historial (*cold start*).

### Filtrado Basado en Contenido

Cada película está representada como un vector de géneros (1 si la película es de ese género, 0 si no). La similitud entre dos películas se mide con el coseno del ángulo entre sus vectores — álgebra lineal pura.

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

La matriz usuario × película tiene 9.913 filas y 4.489 columnas — pero el **96,5% de las celdas están vacías**. Una matriz así se llama *sparse* (dispersa) y no se puede usar directamente para recomendar.

La idea de la factorización es representar a cada usuario y a cada película con un vector de `k` **factores latentes** — patrones que el algoritmo descubre solo, nadie los nombra ni los define — y predecir cada rating como:

```
rating estimado = media global + sesgo del usuario + sesgo de la película + (usuario · película)
```

Este proyecto usa el algoritmo `SVD` de `scikit-surprise` (el "Funk SVD" del Netflix Prize), que ajusta esos factores por descenso de gradiente regularizado **solo sobre los ratings observados**.

**Nota pedagógica:** la primera versión del proyecto usaba `scipy.sparse.linalg.svds` sobre la matriz densa, rellenando las celdas vacías con la media de cada usuario. Eso es un error metodológico (el modelo termina aprendiendo a reproducir el relleno artificial, no los gustos reales) y el notebook (con MovieLens 100K) lo documenta paso a paso como contraejemplo, junto con la corrección.

---

## Resultados

`entrenar_moderno.py` entrena y evalúa todo con una metodología que no hace trampa:

1. Descarga MovieLens 32M (~240 MB) la primera vez y arma el subconjunto descripto en [Dataset](#dataset).
2. Divide los ratings en **train 80% · validación 10% · test 10%**.
3. Elige `k` (cantidad de factores) por RMSE y `alpha` por NDCG@10 **sobre validación**.
4. Reentrena con train + validación y mide **una sola vez** sobre test, que no se usó para elegir nada.
5. Compara también contra un **baseline de popularidad**: recomendarle a todos lo más visto que todavía no vio.
6. Reentrena con el 100% y guarda `modelo/modelo_moderno.pkl` y `modelo/metricas_moderno.json`.

Los números de abajo son los de test y salen de `modelo/metricas_moderno.json`.

**Tarea 1 — Predicción de rating** (¿cuántas estrellas le pondría esta persona a esta película?), evaluada con RMSE (el error típico, en estrellas):

| Modelo | RMSE test |
|---|---|
| Baseline: media global | 1,030 |
| Baseline: media + sesgo de usuario + sesgo de película | 0,842 |
| **SVD scikit-surprise (k = 50, elegido en validación)** | **0,756** |

**Tarea 2 — Ranking Top-10** (¿qué 10 películas le muestro primero?), medida sobre 3.000 usuarios de test (relevante = rating ≥ 4):

| Configuración | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| Solo contenido (alpha = 0) | 0,007 | 0,010 | 0,010 |
| Solo colaborativo (alpha = 1) | 0,019 | 0,022 | 0,027 |
| **Híbrido (alpha = 0,7, elegido en validación)** | **0,031** | **0,046** | **0,050** |
| Baseline: lo más visto | 0,081 | 0,116 | 0,131 |

> Para predecir ratings el SVD le gana claro a los baselines. Para rankear, la mezcla 70% colaborativo / 30% contenido le gana a cada modelo por separado.
>
> 📏 **Lo que hay que decir:** recomendarle a todos **lo más visto le gana al híbrido**, por más del doble en NDCG@10. Es un resultado conocido en MovieLens: la gente puntúa sobre todo películas populares, así que en el test "lo que le gustó" casi siempre es algo popular, y esta forma de medir premia a quien apuesta por lo popular. El híbrido personaliza (no le recomienda lo mismo a todos), pero con esta métrica no le gana a esa vara.

Los números del estudio original con MovieLens 100K están en `main.ipynb`. Ahí `k` y `alpha` se eligieron mirando el mismo test que después se reporta, así que salen un poco optimistas; este pipeline corrige eso con un conjunto de validación aparte.

---

## Estructura del repositorio

```
Sistema-De-Recomendacion-Con-SVD/
│
├── Data/                        ← NO está en el repo (se descarga aparte)
│   ├── ml-100k/                 ← solo para el notebook
│   └── ml-32m/                  ← lo baja entrenar_moderno.py
│
├── modelo/
│   ├── modelo_moderno.pkl       ← el modelo que usa la app (lo genera entrenar_moderno.bat)
│   └── metricas_moderno.json    ← sus métricas de validación y test
│
├── main.ipynb                   ← estudio original paso a paso, con MovieLens 100K
├── entrenar_moderno.py          ← pipeline del modelo de la app (train/val/test)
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

# Lanzar la app (el repo ya trae el modelo entrenado en modelo/)
streamlit run app.py

# (Opcional) Reentrenar el modelo: descarga MovieLens 32M la primera vez.
# En Windows: doble click en entrenar_moderno.bat, o desde la terminal:
entrenar_moderno.bat
# Para probar que todo anda antes de la corrida completa:
entrenar_moderno.bat --rapido

# (Opcional) El estudio original: bajar MovieLens 100K de
# https://grouplens.org/datasets/movielens/100k/ a Data/ml-100k/ y abrir
jupyter notebook main.ipynb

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

El código se puede usar libremente bajo la [licencia MIT](LICENSE).

Los datos de MovieLens **no** están bajo la MIT: son de GroupLens y tienen sus propias condiciones de uso.

- Los archivos originales del dataset (los `.csv` de MovieLens) no vienen en el repo: se descargan de GroupLens.
- `modelo/modelo_moderno.pkl` sí trae datos derivados de MovieLens 32M (los ratings filtrados del subconjunto, los títulos y los géneros). Ese archivo se distribuye bajo la [licencia de MovieLens 32M](https://files.grouplens.org/datasets/movielens/ml-32m-README.html), que permite redistribuir los datos y sus transformaciones con la misma licencia, sin uso comercial y citando a GroupLens (la cita está en [Referencias](#referencias)).
- El repo ya no trae ningún archivo con datos de MovieLens 100K: la licencia de ese dataset no permite redistribuirlos. Para correr el notebook hay que bajarlo de GroupLens.

Los pósters vienen de [TMDb](https://www.themoviedb.org/). Esta app usa la API de TMDb, pero TMDb no la avala ni la certifica.

<div align="center"><sub>Hecho por <a href="https://www.linkedin.com/in/franco-cataldi-gagliardi-2347a9268">Franco Cataldi Gagliardi</a> · también hice <a href="https://github.com/francataldi/truco-senas">agentes de truco que inventan sus propias señas</a> y <a href="https://github.com/francataldi/clima-ensambles">un pronóstico del clima global por ensambles</a></sub></div>
