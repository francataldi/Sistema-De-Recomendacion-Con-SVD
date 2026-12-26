<div align="center">

# 🎬 ¿Qué película veo?

**Puntuás tres películas que viste y un recomendador te sugiere diez más. Por dentro mezcla un SVD, los géneros y la popularidad, con todo elegido y medido con datos que el modelo no vio.**

[![tests](https://github.com/francataldi/Sistema-De-Recomendacion-Con-SVD/actions/workflows/tests.yml/badge.svg)](https://github.com/francataldi/Sistema-De-Recomendacion-Con-SVD/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![datos](https://img.shields.io/badge/MovieLens-32M-e4572e)
![licencia](https://img.shields.io/badge/licencia-MIT-lightgrey)

### [▶ Probar la app](https://sistema-de-recomendacion-con-svd.streamlit.app/)

<sub>No hay que instalar nada. Si la app estaba dormida, tarda unos segundos en despertarse.</sub>

<sub>Proyecto de portfolio · Licenciatura en Ciencias de Datos · UBA</sub>

</div>

---

## En 30 segundos

- Usa **1,57 millones de ratings** de MovieLens 32M: 9.913 personas y 4.489 películas, de 1902 a 2023. El **96,5%** de los pares persona-película no tiene rating: ese vacío es el problema.
- Para predecir **cuántas estrellas** le pondrías a una película, el SVD tiene un error típico (RMSE) de 0,756 estrellas, contra 0,842 de un modelo que solo mira promedios.
- Para armar el **top 10**, el SVD solo pierde por lejos contra recomendarle a todos lo más visto (NDCG@10 de 0,027 contra 0,131). La gente puntúa sobre todo películas conocidas, y lo popular acierta mucho.
- Mezclando **40% SVD, 10% géneros y 50% popularidad** se gana a las dos cosas: NDCG@10 de **0,178** (entre 0,170 y 0,186), y a 3.000 personas les recomienda 251 películas distintas en total, contra 102 de "lo más visto".
- Para alguien **nuevo**, que solo puntuó 3 películas, se le estima un vector de gustos en el momento. Le gana a lo más visto por 0,028 de NDCG@10 (entre 0,016 y 0,040).
- `k`, los pesos y la regularización se eligieron con datos de **validación**, separados de los de test con los que se reportan estos números.

Las palabras técnicas están explicadas en el [glosario](#glosario).

---

## ¿Qué hace este proyecto?

Puntuás algunas películas que ya viste y el sistema te recomienda otras que te pueden gustar, con datos de **MovieLens 32M** (películas hasta 2023).

El desafío central: la mayoría de las personas no vio la mayoría de las películas. En los datos que uso, **el 96,5% de los pares persona-película no tiene rating**. Ese vacío es el verdadero problema a resolver, y es para lo que SVD fue pensado.

> **De dónde viene.** La primera versión la hice con MovieLens 100K (943 personas, 1.682 películas, todas hasta 1998). Funcionaba, pero nadie que abriera la app reconocía las películas. En diciembre de 2026 pasé todo a MovieLens 32M y aproveché para corregir dos cosas: cómo se recomienda a alguien nuevo y cómo se ordenan las recomendaciones (ver [Qué cambió](#qué-cambió-respecto-de-la-primera-versión)).

---

## La app

Está pensada para que la use cualquiera, sin saber nada de recomendadores. Tiene dos pestañas.

**🍿 Recomendame películas** (la principal) va en tres pasos:

1. **Puntuá al menos 3 películas que hayas visto.** Arranca con las 12 más vistas (Inception, Matrix, El caballero de la noche…), cada una con su póster y un selector *¿Qué te pareció?*: *No la vi · Malísima · Floja · Está bien · Muy buena · Excelente*. Si no ves ninguna que conozcas, hay un buscador por título (tolera el formato de MovieLens, donde el artículo va al final: buscar *"The Godfather"* encuentra *"Godfather, The (1972)"*).
2. **Tus películas:** lo que ya puntuaste, con un botón **❌ Sacar** en cada una y un aviso de cuántas te faltan.
3. **Recomendame películas:** aparecen 10 recomendaciones ordenadas, cada una con su póster, sus géneros en castellano y el porqué (*"A quienes les gustó Inception también les gusta esta"*). Ninguna es de las 12 que se mostraron al principio, para no recomendarte lo que ya tuviste adelante. **🔄 Empezar de nuevo** borra todo.

**🔬 Cómo funciona por dentro** explica la mezcla con la que se ordena y deja elegir a una persona real de los datos (anónima, solo tiene un número) para ver qué películas puntuó, qué géneros le gustan y qué le recomendaría el sistema. En **⚙️ Opciones avanzadas** se pueden mover los pesos de la mezcla en vivo.

### Pósters (API de TMDb)

Los pósters usan la [API de TMDb](https://www.themoviedb.org/settings/api). La key **nunca se sube al repo**: se lee de `st.secrets["TMDB_API_KEY"]`.

- **Local:** creá `.streamlit/secrets.toml` (ya está en `.gitignore`) con:
  ```toml
  TMDB_API_KEY = "tu_key_aca"
  ```
- **Streamlit Community Cloud:** cargala en *Settings → Secrets*, con el mismo nombre.

Sin key la app funciona igual, con un dibujo genérico en lugar del póster. Cada película trae su `tmdbId` (MovieLens lo publica en `links.csv`), así que el póster se pide directo por id. Si TMDb no responde, la app no guarda el fallo y lo vuelve a intentar la próxima vez.

---

## Datos

**MovieLens 32M**, de GroupLens Research (Universidad de Minnesota). 32 millones de ratings no entran cómodos en memoria ni en un archivo que se pueda subir a GitHub, así que uso un recorte:

| | MovieLens 32M completo | Recorte que usa el proyecto |
|---|---|---|
| Ratings | 32 millones | 1.573.558 |
| Personas | 200.948 | 9.913 |
| Películas | 87.585 | 4.489 (de 1902 a 2023) |
| Escala | 0,5 a 5 (medias estrellas) | igual |
| Período de los ratings | 1995 – octubre 2023 | 2018 – octubre 2023 |

El recorte: ratings desde 2018, películas con al menos 50 ratings, personas con al menos 20, y 10.000 personas elegidas al azar (al azar y no "las que más puntuaron", porque las que puntuaron miles de películas no se parecen a una persona normal). Esos números se cambian como opciones de `entrenar.py`.

---

## Cómo funciona

Cada película candidata recibe un puntaje que mezcla tres ingredientes, cada uno llevado a [0, 1]:

```
puntaje = 0,4 × SVD + 0,1 × géneros + 0,5 × popularidad
```

### 1. Filtrado colaborativo (SVD)

Encuentra patrones entre personas con gustos parecidos. Si Franco y Martín coincidieron en 5 estrellas para Toy Story e Interstellar, y Franco también amó Matrix, el sistema le recomienda Matrix a Martín, sin saber nada de la película en sí. Es el que predice **cuántas estrellas** le pondrías a cada película.

### 2. Filtrado por contenido (géneros)

Cada película es un vector de géneros (1 si es de ese género, 0 si no), y el parecido entre dos películas es el coseno entre sus vectores. El puntaje de una candidata es su parecido con lo que puntuaste, ponderado por cuánto te gustó cada una.

### 3. Popularidad

`log(1 + cantidad de ratings)`. El SVD predice estrellas, no qué vas a ver: lo que más alto predice suelen ser joyitas que vio poca gente y que a esa poca gente le encantaron. Sumarle popularidad hace que las recomendaciones sean películas que tenés chances de conocer o de querer ver.

Los pesos (0,4 / 0,1 / 0,5) no son a ojo: se probaron las 66 combinaciones de a 0,1 y se eligió la que mejor ordenó las recomendaciones en un conjunto de validación (ver [Resultados](#resultados)).

### Personas nuevas (cold start)

El SVD tiene un vector de gustos para cada persona que estaba en los datos, pero no para quien abre la app. Para esa persona se **estima en el momento**: con los puntajes que dio, se buscan el sesgo y el vector de gustos que mejor los explican, dejando fijo lo que el modelo ya aprendió de cada película. Es una regresión ridge chiquita con solución cerrada, y la regularización (λ = 3, elegida con datos) evita que con 3 puntajes el vector se vaya a cualquier lado. Con ese vector se usa la misma mezcla que para cualquier otra persona.

### Por qué SVD (y cuál SVD)

La idea de la factorización es representar a cada persona y a cada película con un vector de `k` **factores latentes** (patrones que el algoritmo descubre solo, nadie los nombra) y predecir cada rating como:

```
rating estimado = media global + sesgo de la persona + sesgo de la película + (persona · película)
```

El proyecto usa el `SVD` de `scikit-surprise` (el "Funk SVD" del Netflix Prize), que ajusta esos factores por descenso de gradiente regularizado **solo sobre los ratings que existen**, con `k = 50`.

La primera versión usaba `scipy.sparse.linalg.svds` sobre la matriz rellenando los vacíos con el promedio de cada persona. Eso es un error de método: el modelo termina aprendiendo a reproducir el relleno y no los gustos. El notebook lo muestra paso a paso como contraejemplo, junto con la corrección.

---

## Resultados

Los ratings se dividen al azar en **train 80% · validación 10% · test 10%**. `k`, los pesos de la mezcla y λ se eligen mirando validación; test se usa solo para reportar. Una aclaración: este mismo test ya se había medido con la versión anterior, antes de sumar la popularidad, así que no llegó sin mirar. Que lo más visto le ganaba a la mezcla vieja también se veía en validación, y los pesos salen solo de ahí. Los números son los de test y salen de `modelo/metricas.json`.

**Predicción de rating** (¿cuántas estrellas le pondría esta persona a esta película?), con RMSE, el error típico en estrellas:

| Modelo | RMSE test |
|---|---|
| Predecir siempre el promedio | 1,030 |
| Promedio + sesgo de la persona + sesgo de la película | 0,842 |
| **SVD (k = 50)** | **0,756** |

**Top 10 para personas que estaban en los datos**, medido en 3.000 personas (entre paréntesis, el intervalo del 95%) (relevante = algo que puntuó con 4 o más en los datos escondidos). "Películas distintas" es cuántas películas aparecen sumando los top 10 de las 3.000: si da poco, se le recomienda lo mismo a todos.

| Cómo se ordena | Precision@10 | Recall@10 | NDCG@10 | Películas distintas |
|---|---|---|---|---|
| Solo géneros | 0,008 | 0,011 | 0,011 | 984 |
| Solo SVD | 0,019 | 0,022 | 0,027 | 901 |
| SVD 0,7 + géneros 0,3 (la mezcla de la primera versión) | 0,030 | 0,046 | 0,050 | 1.163 |
| Lo más visto (lo mismo para todos) | 0,081 | 0,116 | 0,131 (0,125 a 0,138) | 102 |
| **Mezcla con popularidad (0,4 / 0,1 / 0,5)** | **0,111** | **0,161** | **0,178 (0,170 a 0,186)** | **251** |

**Top 10 para personas nuevas**: 500 personas que el modelo nunca vio, cada una con solo 3 películas puntuadas.

| Cómo se recomienda | Precision@10 | NDCG@10 | Películas distintas |
|---|---|---|---|
| Lo más visto | 0,379 | 0,400 | 13 |
| Solo géneros (lo que hacía la primera versión) | 0,093 | 0,101 | 1.404 |
| **Vector de gustos estimado + la misma mezcla** | **0,405** | **0,428** | **88** |

**Lo que la app hace distinto: no repetir la pantalla inicial.** La tabla de arriba deja recomendar cualquier película, pero la app saca las 12 que ya mostró para puntuar. Sin eso, a una persona que puntúa 3 de esas 12 le volvían a aparecer 5,5 de las otras 9 entre sus 10 recomendaciones. Sacarlas tiene un costo: son las más vistas, justo las que más aciertos dan en esta medición.

| 500 personas con 3 películas puntuadas | Lo más visto | Mezcla | Ventaja de la mezcla (intervalo del 95%) |
|---|---|---|---|
| Pudiendo repetir las 12 | 0,400 | 0,431 | +0,031 (+0,019 a +0,042) |
| Sin las 12 (lo que hace la app) | 0,267 | 0,328 | +0,060 (+0,044 a +0,077) |

Los números son NDCG@10. El acierto baja para los dos, pero la mezcla sigue ganando. Esta comparación usa el modelo final, que sí vio a esas personas al entrenar: sirve para comparar las filas entre sí, y no como medida limpia (por eso da 0,431 y no el 0,428 de arriba).

**¿Puede ser casualidad?** Volvimos a sortear 2.000 veces a las personas medidas (bootstrap) para ver cuánto se mueve la ventaja de la mezcla sobre recomendar lo más visto. En los dos casos el intervalo del 95% queda lejos del cero:

| Ventaja de la mezcla en NDCG@10 | Diferencia | Intervalo del 95% |
|---|---|---|
| Personas que estaban en los datos (3.000) | +0,046 | +0,041 a +0,052 |
| Personas nuevas (500) | +0,028 | +0,016 a +0,040 |

Repetimos con otras cuatro semillas del SVD y la mezcla dio entre 0,174 y 0,177, siempre arriba del 0,131 de lo más visto. Con otros cuatro grupos de 500 personas nuevas la ventaja fue de 0,019 a 0,030, y en ninguno el intervalo tocó el cero. En el RMSE, el SVD le saca 0,086 estrellas a los sesgos (entre 0,083 y 0,090). Nada de esto se usó para elegir el modelo. Las cuentas las hace `intervalos.py` y quedan en `modelo/intervalos.json`.

Cómo leerlo:

- Para predecir estrellas, el SVD le gana claro a los dos baselines.
- Para armar el top 10, **recomendarle a todos lo más visto le ganaba por lejos a la mezcla SVD + géneros**. En MovieLens la gente puntúa sobre todo películas conocidas, así que lo popular acierta mucho. Sumar la popularidad como tercer ingrediente da lo mejor de los dos: un 35% más de NDCG que lo más visto, y recomendaciones personalizadas (251 películas distintas contra 102).
- Para alguien nuevo, recomendar solo por géneros era la peor opción: 4 veces menos NDCG que la mezcla. Con 3 puntajes hay cientos de películas con la misma combinación de géneros, y salían recomendaciones medio clonadas.
- Los valores absolutos parecen bajos porque el protocolo es exigente: se rankean las ~4.400 películas que la persona no vio y solo cuentan como acierto las que justo puntuó en los datos escondidos. En personas nuevas dan más altos porque ahí quedan escondidas casi todas sus películas.

---

## Qué cambió respecto de la primera versión

| | Primera versión | Ahora |
|---|---|---|
| Datos | MovieLens 100K (hasta 1998) | MovieLens 32M, recorte desde 2018 (películas hasta 2023) |
| Elección de `k` y de los pesos | mirando el mismo test que después se reportaba | con un conjunto de validación aparte; test solo para reportar |
| Cómo se ordena | 70% SVD + 30% géneros | 40% SVD + 10% géneros + 50% popularidad |
| Personas nuevas | solo géneros | vector de gustos estimado con sus puntajes + la misma mezcla |
| El "por qué" de cada recomendación | la película más parecida en géneros | la película que te gustó más parecida según el SVD (les gusta a las mismas personas) |
| App | dos pestañas técnicas, sliders en la barra lateral | tres pasos numerados, puntajes en palabras, lo técnico en una pestaña aparte |

---

## Glosario

| Palabra | Qué quiere decir |
|---|---|
| **Rating** | Las estrellas (de 0,5 a 5) que una persona le puso a una película. |
| **Filtrado colaborativo** | Recomendar mirando qué les gustó a personas con gustos parecidos, sin saber nada de la película. |
| **SVD / factorización de matrices** | Resumir a cada persona y a cada película en un vector de `k` números ("factores latentes") de forma que el producto de los dos se parezca al rating. |
| **Factores latentes** | Los `k` números de cada vector. Nadie les pone nombre: el algoritmo los descubre solo. |
| **Cold start** | El problema de recomendarle a alguien que el modelo nunca vio. |
| **Regularización (λ)** | Un freno que no deja que los números del modelo se vayan a cualquier lado cuando hay pocos datos. |
| **Train / validación / test** | Tres partes de los datos: con una se entrena, con otra se eligen las perillas y con la última se mide al final, con datos que no se usaron para elegir nada. |
| **RMSE** | El error típico de la predicción, en estrellas. Más bajo es mejor. |
| **Precision@10 / Recall@10** | De las 10 recomendadas, qué parte acertó / de las que le gustaron a la persona, qué parte apareció en las 10. |
| **NDCG@10** | Como Precision@10, pero premia más los aciertos que aparecen arriba de todo. Va de 0 a 1. |
| **Baseline** | Una solución simple contra la que medirse. Acá: el promedio para las estrellas, y lo más visto para el top 10. |
| **Bootstrap / intervalo del 95%** | Volver a sortear muchas veces a las personas medidas para ver cuánto se movería el resultado por azar. |

---

## Estructura del repositorio

```
Sistema-De-Recomendacion-Con-SVD/
│
├── Data/                        ← NO está en el repo (lo baja entrenar.py)
│   └── ml-32m/
│
├── modelo/
│   ├── modelo.pkl               ← el modelo que usa la app (lo genera entrenar.py)
│   ├── metricas.json            ← sus métricas de validación y test
│   └── intervalos.json          ← los intervalos de confianza (los genera intervalos.py)
│
├── main.ipynb                   ← todo el desarrollo, explicado paso a paso
├── entrenar.py                  ← hace de corrido lo del notebook y guarda el modelo
├── entrenar.bat                 ← lo corre en Windows con doble click
├── intervalos.py                ← mide cuánto pueden variar esas métricas
├── recomendador.py              ← la lógica de recomendar (la usan la app, entrenar.py y el notebook)
├── app.py                       ← interfaz Streamlit
├── test_app_flujos.py           ← tests de la app (pytest + AppTest)
├── test_recomendador.py         ← tests de la lógica de recomendar
├── test_entrenar.py             ← tests de entrenar.py con datos inventados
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

# Solo la app (el repo ya trae el modelo entrenado)
pip install -r requirements.txt
streamlit run app.py

# Reentrenar el modelo: descarga MovieLens 32M la primera vez (~240 MB) y tarda unos 5 minutos.
# En Windows: doble click en entrenar.bat, o desde la terminal:
entrenar.bat
# para probar que todo anda antes de la corrida completa:
entrenar.bat --rapido

# El notebook y los tests
pip install -r requirements-dev.txt
jupyter notebook main.ipynb
pytest -v
```

---

## Stack

| Herramienta | Uso |
|---|---|
| Python 3.11 | Lenguaje base |
| pandas / numpy | Datos y álgebra lineal |
| scikit-surprise | SVD por descenso de gradiente (modelo colaborativo) |
| scipy | `svds`, en el notebook (el contraejemplo de la primera versión) |
| scikit-learn | Similitud coseno en el notebook |
| matplotlib / seaborn | Gráficos del notebook |
| Streamlit | Interfaz web y deploy |
| requests + API de TMDb | Pósters de las películas (opcional) |

---

## Referencias

- [MovieLens 32M — GroupLens](https://grouplens.org/datasets/movielens/32m/)
- F. Maxwell Harper y Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems 5, 4. (La cita que GroupLens pide a quien use los datos.)
- [Matrix Factorization Techniques for Recommender Systems — Koren, Bell & Volinsky (2009)](https://datajobs.com/data-science-repo/Recommender-Systems-%5BNetflix%5D.pdf), el paper del Netflix Prize que popularizó SVD en recomendación.
- [Streamlit Docs](https://docs.streamlit.io/)

---

## Licencia

El código se puede usar libremente bajo la [licencia MIT](LICENSE).

Los datos de MovieLens **no** están bajo la MIT: son de GroupLens y tienen sus propias condiciones.

- Los archivos originales (los `.csv`) no vienen en el repo: se descargan de GroupLens.
- `modelo/modelo.pkl` trae datos derivados de MovieLens 32M (los ratings del recorte, los títulos y los géneros). Se distribuye bajo la [licencia de MovieLens 32M](https://files.grouplens.org/datasets/movielens/ml-32m-README.html), que permite redistribuir los datos y sus transformaciones con la misma licencia, sin uso comercial y citando a GroupLens (la cita está en [Referencias](#referencias)).

Los pósters vienen de [TMDb](https://www.themoviedb.org/). Esta app usa la API de TMDb, pero TMDb no la avala ni la certifica.

<div align="center"><sub>Hecho por <a href="https://www.linkedin.com/in/franco-cataldi-gagliardi-2347a9268">Franco Cataldi Gagliardi</a> · también hice <a href="https://github.com/francataldi/truco-senas">agentes de truco que inventan sus propias señas</a> y <a href="https://github.com/francataldi/clima-ensambles">un pronóstico del clima global por ensambles</a></sub></div>
