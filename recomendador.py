"""
Lógica de recomendación compartida entre la app (app.py), el script que
entrena el modelo (entrenar.py) y el notebook (main.ipynb).

Todo lo que la app usa para recomendar vive acá. Las funciones reciben
explícitamente el modelo y los datos (no usan variables globales), así se
pueden probar sueltas desde el notebook. Ojo: para medir miles de personas
rápido, entrenar.py y el notebook repiten la cuenta de la mezcla con numpy;
si se cambia la fórmula acá, hay que cambiarla también allá.

El puntaje de cada película mezcla tres señales, cada una llevada a [0, 1]
para que ninguna pese más solo por estar en otra escala:

- svd:         el rating que el SVD predice para esa persona (filtrado
               colaborativo: qué les gustó a personas con gustos parecidos),
- generos:     qué tanto se parece en géneros a lo que la persona puntuó,
- popularidad: cuánta gente la vio (en escala logarítmica).

    puntaje = w_svd * svd + w_generos * generos + w_popularidad * popularidad

La popularidad está porque el SVD aprende a predecir CUÁNTAS ESTRELLAS le
pondría alguien a una película, no QUÉ película va a ver: sin ella el Top-10
se llena de joyitas de nicho que casi nadie vio. Los pesos se eligen en
entrenar.py sobre un conjunto de validación y quedan guardados en el modelo.
"""

import re
from collections import namedtuple

import numpy as np
import pandas as pd

PESOS_POR_DEFECTO = {'svd': 0.4, 'generos': 0.1, 'popularidad': 0.5}
REG_USUARIO_NUEVO = 3.0

# Artículos que MovieLens mueve al final del título ("Matrix, The").
_ARTICULOS = r'The|A|An|La|Le|Les|Los|El|Il|Das|Der|Die'


def anio_de_titulo(titulo):
    """
    Año de estreno que MovieLens pone al final del título:
    "Toy Story (1995)" -> 1995. Devuelve None si el título no lo trae.
    """
    m = re.search(r'\((\d{4})\)\s*$', str(titulo))
    return int(m.group(1)) if m else None


def titulo_normalizado(titulo):
    """
    Devuelve la forma "natural" de un título de MovieLens, lista para
    buscar o mostrar:

    - saca el año final "(1994)",
    - saca un título alternativo entre paréntesis al final
      (ej. "Like Water For Chocolate (Como agua para chocolate)"),
    - mueve el artículo que MovieLens pone al final al principio
      ("Matrix, The" -> "The Matrix").

    Es utilidad COMPARTIDA: la usa tanto buscar_peliculas() (para tolerar
    el artículo al buscar) como limpiar_titulo() en app.py (para armar la
    query de TMDb). Vive acá, junto a la búsqueda, para no duplicarla.
    """
    limpio = re.sub(r'\s*\(\d{4}\)\s*$', '', titulo)
    limpio = re.sub(r'\s*\([^)]*\)\s*$', '', limpio)
    m = re.match(rf'^(?P<resto>.+),\s+(?P<articulo>{_ARTICULOS})$', limpio)
    if m:
        limpio = f"{m.group('articulo')} {m.group('resto')}"
    return limpio.strip()


def buscar_peliculas(movies, query, n=12):
    """
    Busca películas por título, tolerando el formato de MovieLens donde el
    artículo va al final (ej. "Matrix, The (1999)" debe encontrarse
    buscando "Matrix" o "The Matrix"). Devuelve hasta n resultados
    ordenados por popularidad (si movies trae esa info en una columna
    'cantidad') o alfabéticamente si no.

    No es fuzzy matching: normaliza el artículo y hace un contains
    case-insensitive contra el título tal cual Y contra su forma
    normalizada, así "Matrix" y "The Matrix" encuentran lo mismo.
    """
    q = str(query).strip().lower()
    if not q:
        return movies.head(0)

    titulos = movies['title']
    mask = (titulos.str.lower().str.contains(q, regex=False)
            | titulos.map(titulo_normalizado).str.lower().str.contains(q, regex=False))
    resultado = movies[mask]

    # popularidad si el dataframe la trae; si no, orden alfabético estable
    if 'cantidad' in resultado.columns:
        resultado = resultado.sort_values('cantidad', ascending=False)
    else:
        resultado = resultado.sort_values('title')
    return resultado.head(n)


# ── Piezas compactas para catálogos grandes ─────────────────
# Con las ~4.500 películas del recorte de MovieLens 32M, guardar la matriz
# de similitud entera y el SVD de surprise con su trainset adentro haría el
# .pkl enorme: solo la matriz película x película ocuparía ~160 MB. Estas dos
# clases guardan solo lo que hace falta para recomendar y calculan el resto
# en el momento. Exponen la misma "forma" que lo que reemplazan (la matriz
# como DataFrame y el SVD de surprise), así las funciones de abajo aceptan
# cualquiera de las dos versiones.

class SimilitudGeneros:
    """
    Similitud coseno de géneros calculada a demanda.

    En vez de guardar la matriz película x película (n² números), guarda
    los vectores de géneros ya normalizados (largo 1). El coseno entre dos
    vectores de largo 1 es su producto punto, así que cualquier bloque de la
    matriz de similitud sale con una sola multiplicación de matrices:

        sim(filas, columnas) = G[filas] @ G[columnas].T

    Una película sin ningún género queda como vector cero y tiene similitud
    0 con todas (igual que cosine_similarity de scikit-learn).
    """

    def __init__(self, movie_ids, matriz_generos):
        ids = pd.Index(np.asarray(movie_ids))
        g = np.asarray(matriz_generos, dtype=np.float64)
        normas = np.linalg.norm(g, axis=1, keepdims=True)
        self.index = ids
        self._g = g / np.where(normas == 0, 1.0, normas)
        self._pos = pd.Series(np.arange(len(ids)), index=ids)

    @property
    def vectores(self):
        """Vectores de géneros normalizados, en el orden de self.index."""
        return self._g

    def entre(self, filas, columnas):
        """Bloque de similitudes: array (len(filas), len(columnas))."""
        a = self._g[self._pos.loc[list(filas)].to_numpy()]
        b = self._g[self._pos.loc[list(columnas)].to_numpy()]
        return a @ b.T


def _similitudes(similitud, filas, columnas):
    """
    Bloque de la matriz de similitud como array de numpy, sea `similitud`
    un DataFrame película x película o un SimilitudGeneros (el que guarda
    el modelo).
    """
    if isinstance(similitud, pd.DataFrame):
        return similitud.loc[list(filas), list(columnas)].to_numpy()
    return similitud.entre(filas, columnas)


Prediccion = namedtuple('Prediccion', ['uid', 'iid', 'est'])


class FactoresSVD:
    """
    Los parámetros aprendidos de un SVD de scikit-surprise, sin nada más.

    El objeto SVD de surprise guarda adentro su `trainset` (todos los
    ratings de entrenamiento en diccionarios de Python), que es lo que más
    pesa. Para predecir alcanza con lo aprendido:

        r̂(u, i) = μ + b_u + b_i + q_i · p_u

    Con eso calculamos la predicción de TODAS las candidatas de una persona
    en un solo producto matricial (`estimar`), en vez de llamar a predict()
    película por película. `predict` queda con la misma firma que el de
    surprise para que el resto del código no note la diferencia.

    Mismas reglas que surprise: si la persona no estaba en el entrenamiento
    no suma b_u ni p_u; si la película no estaba, no suma b_i ni q_i; y el
    resultado se recorta a la escala de ratings (salvo que se pida
    recortar=False, que se usa para rankear: recortar a 5 empataría a todas
    las que el modelo cree que son de 5 estrellas o más).

    Para alguien que no estaba en el entrenamiento, `factores_de_usuario_nuevo`
    le estima un p_u en el momento a partir de unas pocas películas puntuadas.
    """

    def __init__(self, media_global, ids_usuarios, ids_peliculas,
                 bu, bi, pu, qi, escala=(0.5, 5.0)):
        self.media_global = float(media_global)
        self.escala = (float(escala[0]), float(escala[1]))
        self.bu = np.asarray(bu, dtype=np.float32)
        self.bi = np.asarray(bi, dtype=np.float32)
        self.pu = np.asarray(pu, dtype=np.float32)
        self.qi = np.asarray(qi, dtype=np.float32)
        self._pos_u = {u: p for p, u in enumerate(ids_usuarios)}
        self._pos_i = pd.Series(np.arange(len(ids_peliculas)),
                                index=pd.Index(ids_peliculas))

    @property
    def n_factores(self):
        return self.pu.shape[1]

    @classmethod
    def desde_surprise(cls, algo):
        """Extrae los parámetros de un SVD de surprise ya entrenado."""
        ts = algo.trainset
        ids_u = [ts.to_raw_uid(u) for u in range(ts.n_users)]
        ids_i = [ts.to_raw_iid(i) for i in range(ts.n_items)]
        return cls(ts.global_mean, ids_u, ids_i,
                   algo.bu, algo.bi, algo.pu, algo.qi,
                   escala=ts.rating_scale)

    def _posiciones(self, iids):
        pos = self._pos_i.reindex(list(iids)).to_numpy()
        conocidas = ~np.isnan(pos)
        return conocidas, pos[conocidas].astype(int)

    def _estimar(self, bu, pu, iids, recortar):
        est = np.full(len(iids), self.media_global + bu, dtype=np.float64)
        conocidas, idx = self._posiciones(iids)
        est[conocidas] += self.bi[idx]
        if pu is not None:
            est[conocidas] += self.qi[idx] @ pu
        return np.clip(est, *self.escala) if recortar else est

    def estimar(self, uid, iids, recortar=True):
        """Rating predicho de la persona `uid` para cada película de `iids`."""
        iids = list(iids)
        if uid in self._pos_u:
            p = self._pos_u[uid]
            return self._estimar(float(self.bu[p]), self.pu[p], iids, recortar)
        return self._estimar(0.0, None, iids, recortar)

    def factores_de_usuario_nuevo(self, semillas, reg=REG_USUARIO_NUEVO):
        """
        Para alguien que no estaba en el entrenamiento: busca el b_u y el p_u
        que mejor explican los puntajes que dio, dejando fijas las películas.
        Es una regresión ridge chiquita (una incógnita por factor, más el
        sesgo); `reg` evita que con 3 puntajes el vector se vaya a cualquier lado.
        """
        semillas = pd.Series(semillas, dtype=float)
        conocidas, idx = self._posiciones(semillas.index)
        if not conocidas.any():
            return 0.0, None
        r = semillas.to_numpy()[conocidas]
        X = np.hstack([np.ones((len(idx), 1)), self.qi[idx].astype(np.float64)])
        y = r - self.media_global - self.bi[idx]
        w = np.linalg.solve(X.T @ X + reg * np.eye(X.shape[1]), X.T @ y)
        return float(w[0]), w[1:]

    def estimar_usuario_nuevo(self, semillas, iids, reg=REG_USUARIO_NUEVO, recortar=True):
        bu, pu = self.factores_de_usuario_nuevo(semillas, reg)
        return self._estimar(bu, pu, list(iids), recortar)

    def estimar_pares(self, uids, iids):
        """
        Rating predicho para pares (usuario, película) sueltos, todos de una:
        es lo que hace falta para medir el RMSE sobre un conjunto de test.
        """
        pos_u = np.array([self._pos_u.get(u, -1) for u in uids])
        pos_i = self._pos_i.reindex(list(iids)).fillna(-1).to_numpy().astype(int)
        conoce_u, conoce_i = pos_u >= 0, pos_i >= 0
        ambos = conoce_u & conoce_i

        est = np.full(len(pos_u), self.media_global, dtype=np.float64)
        est[conoce_u] += self.bu[pos_u[conoce_u]]
        est[conoce_i] += self.bi[pos_i[conoce_i]]
        est[ambos] += np.einsum('ij,ij->i', self.pu[pos_u[ambos]], self.qi[pos_i[ambos]])
        return np.clip(est, *self.escala)

    def predict(self, uid, iid):
        return Prediccion(uid, iid, float(self.estimar(uid, [iid])[0]))

    def parecido_entre_peliculas(self, movieId, otras):
        """Coseno entre el vector q de `movieId` y el de cada una de `otras`."""
        conocidas, idx = self._posiciones([movieId] + list(otras))
        sims = np.full(len(otras), np.nan)
        if not conocidas[0]:
            return sims
        q = self.qi[idx].astype(np.float64)
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
        sims[conocidas[1:]] = q[1:] @ q[0]
        return sims


# ── Los tres puntajes ─────────────────────────────────────────

def score_colaborativo(modelo_svd, userId, candidatas):
    """
    Rating predicho por el SVD para cada película candidata, SIN recortar a
    la escala de ratings: solo sirve para ordenar (si se recortara a 5,
    todas las que el modelo cree de 5 estrellas o más quedarían empatadas).

    Acepta el SVD de surprise o un FactoresSVD (que lo hace vectorizado).

    Devuelve una Series indexada por movieId.
    """
    if hasattr(modelo_svd, 'estimar'):
        return pd.Series(modelo_svd.estimar(userId, candidatas, recortar=False), index=candidatas)
    return pd.Series({m: modelo_svd.predict(userId, m).est for m in candidatas})


def score_contenido(similitud_df, ratings_usuario, candidatas):
    """
    Score de contenido para cada película candidata: similitud de género
    con las películas que el usuario ya vio, ponderada por el rating que
    les dio. NO está en escala de rating — solo sirve para ordenar.

    - similitud_df: DataFrame movieId x movieId con similitud coseno, o un
      SimilitudGeneros que la calcula a demanda
    - ratings_usuario: Series indexada por movieId con los ratings del
      usuario (su historial, o sus películas "semilla" si es nuevo)
    - candidatas: lista de movieIds a puntuar

    Devuelve una Series indexada por movieId.
    """
    vistas = ratings_usuario[ratings_usuario.index.isin(similitud_df.index)]
    sims = _similitudes(similitud_df, candidatas, vistas.index)
    scores = sims @ vistas.values / (vistas.values.sum() + 1e-8)
    return pd.Series(scores, index=candidatas)


def score_popularidad(popularidad, candidatas):
    """log(1 + cantidad de ratings): que 5.000 contra 4.000 no pese como 1.000 contra 0."""
    return pd.Series(np.log1p(popularidad.reindex(candidatas).fillna(0).to_numpy(dtype=float)),
                     index=candidatas)


def _normalizar_01(s):
    """Lleva una Series a [0, 1]. Transformación monótona: no cambia el orden."""
    return (s - s.min()) / (s.max() - s.min() + 1e-8)


def mezclar(scores, pesos):
    """
    Suma ponderada de los puntajes, cada uno llevado antes a [0, 1].
    `scores` y `pesos` son diccionarios con las mismas claves.
    """
    total = sum(pesos.values())
    return sum(pesos[k] / total * _normalizar_01(scores[k]) for k in scores if pesos.get(k, 0) > 0)


def _top_n(scores, n, desempate=None):
    """
    Las n películas de mayor score, con un orden de empates explícito.

    Los empates aparecen cuando pesa mucho el puntaje de géneros: todas las
    películas con la misma combinación de géneros sacan exactamente el mismo
    número (si solo cuentan los géneros, puede haber cientos empatadas en el
    primer puesto). Sin una regla, el Top-N entre empatadas queda librado al
    algoritmo de ordenamiento. La regla es:

    1. score (redondeado a 9 decimales, para que diferencias de redondeo
       de la última cifra no cuenten como "distintos"),
    2. `desempate` (por ejemplo, cantidad de ratings: entre dos películas
       igual de parecidas a tus gustos, primero la que más gente vio),
    3. movieId, para que el resultado sea siempre el mismo.
    """
    tabla = pd.DataFrame({'score': scores.round(9), 'movieId': scores.index})
    columnas, ascendente = ['score'], [False]
    if desempate is not None:
        tabla['desempate'] = tabla['movieId'].map(desempate).fillna(0).to_numpy()
        columnas.append('desempate')
        ascendente.append(False)
    columnas.append('movieId')
    ascendente.append(True)
    orden = tabla.sort_values(columnas, ascending=ascendente).head(n)['movieId']
    return scores.loc[orden.to_numpy()]


def _tabla_resultado(top_n, movies):
    return (pd.DataFrame({'movieId': top_n.index, 'score_final': top_n.values})
            .merge(movies[['movieId', 'title']], on='movieId')
            [['movieId', 'title', 'score_final']])


def recomendar_hibrido(modelo_svd, similitud_df, movies, ratings_usuario, userId,
                       popularidad, pesos=PESOS_POR_DEFECTO, n=10):
    """
    Top-n de películas para una persona que SÍ estaba en el entrenamiento,
    mezclando las tres señales (SVD, géneros y popularidad) con `pesos`.
    El puntaje final ordena, no predice ratings.

    - ratings_usuario: Series indexada por movieId con el historial de la
      persona (lo que ya vio no se recomienda, y alimenta el score de géneros)
    - popularidad: Series movieId -> cantidad de ratings (también desempata,
      ver _top_n)

    Devuelve un DataFrame con ['movieId', 'title', 'score_final'], o None si
    la persona no tiene historial.
    """
    if ratings_usuario is None or ratings_usuario.empty:
        return None
    candidatas = [m for m in similitud_df.index if m not in ratings_usuario.index]
    scores = {
        'svd': score_colaborativo(modelo_svd, userId, candidatas),
        'generos': score_contenido(similitud_df, ratings_usuario, candidatas),
        'popularidad': score_popularidad(popularidad, candidatas),
    }
    return _tabla_resultado(_top_n(mezclar(scores, pesos), n, popularidad), movies)


def recomendar_para_usuario_nuevo(modelo_svd, similitud_df, movies, semillas, popularidad,
                                  pesos=PESOS_POR_DEFECTO, reg=REG_USUARIO_NUEVO, n=10, excluir=()):
    """
    Recomendaciones para alguien que NO existe en el dataset (cold start).

    El SVD no tiene factores aprendidos para una persona que nunca vio en el
    entrenamiento, pero las películas sí los tienen. Entonces, con las pocas
    películas que puntuó (`semillas`), se le arma un vector de gustos en el
    momento (ver FactoresSVD.factores_de_usuario_nuevo) y se usa la misma
    mezcla de tres señales que recomendar_hibrido.

    - semillas: dict o Series movieId -> rating con lo que puntuó de arranque
    - reg: cuánto se frena ese vector de gustos; con 3 puntajes, sin freno,
      se iría a cualquier lado
    - excluir: movieIds que no se recomiendan aunque tengan buen puntaje. La
      app pasa las películas que mostró para puntuar: la persona ya las tuvo
      adelante, así que recomendárselas no le descubre nada. Se sacan DESPUÉS
      de calcular la mezcla, para que el orden de las demás no cambie.

    Devuelve un DataFrame con ['movieId', 'title', 'score_final'], o None si
    no hay semillas.
    """
    if semillas is None or len(semillas) == 0:
        return None
    semillas = pd.Series(semillas, dtype=float)
    candidatas = [m for m in similitud_df.index if m not in semillas.index]
    scores = {
        'svd': pd.Series(modelo_svd.estimar_usuario_nuevo(semillas, candidatas, reg, recortar=False),
                         index=candidatas),
        'generos': score_contenido(similitud_df, semillas, candidatas),
        'popularidad': score_popularidad(popularidad, candidatas),
    }
    puntajes = mezclar(scores, pesos)
    puntajes = puntajes[~puntajes.index.isin(list(excluir))]
    return _tabla_resultado(_top_n(puntajes, n, popularidad), movies)


def cantidad_de_ratings(ratings):
    """Cuántos ratings tiene cada película (Series movieId -> cantidad)."""
    return ratings.groupby('movieId').size()


def peliculas_populares(ratings, movies, n=20, min_ratings=100, anio_min=None,
                        orden='rating_promedio'):
    """
    Las n películas más populares del dataset: entre las que tienen al menos
    min_ratings ratings, las de mejor rating promedio. Se usan como lista de
    "semillas" para que un usuario nuevo puntúe algo conocido (cold start).

    - anio_min: si se pasa, solo considera películas estrenadas desde ese
      año (según el año del título). Sirve para que la lista no sean solo
      clásicos de los 70. La app hoy no lo usa: arranca con las más vistas.
    - orden: 'rating_promedio' (las mejor puntuadas, por defecto) o
      'cantidad' (las más vistas: las que más gente puntuó). La app usa
      'cantidad' para la lista de arranque, porque son las que una persona
      cualquiera tiene más chances de haber visto.

    Devuelve un DataFrame con ['movieId', 'title', 'rating_promedio', 'cantidad'].
    """
    if orden not in ('rating_promedio', 'cantidad'):
        raise ValueError(f"orden tiene que ser 'rating_promedio' o 'cantidad', no {orden!r}")
    stats = (ratings.groupby('movieId')['rating']
             .agg(rating_promedio='mean', cantidad='count')
             .reset_index())
    stats = stats[stats['cantidad'] >= min_ratings]
    if anio_min is not None:
        anios = pd.to_numeric(movies.set_index('movieId')['title'].map(anio_de_titulo),
                              errors='coerce')
        stats = stats[stats['movieId'].isin(anios[anios >= anio_min].index)]
    populares = (stats.sort_values([orden, 'movieId'], ascending=[False, True])
                 .head(n)
                 .merge(movies[['movieId', 'title']], on='movieId'))
    return populares[['movieId', 'title', 'rating_promedio', 'cantidad']]


def explicar_recomendacion(modelo_svd, similitud_df, ratings_usuario, movieId):
    """
    Explica una recomendación: de las películas que la persona ya puntuó,
    ¿cuál es la que justifica esta recomendación?

    Se busca entre las que puntuó bien (4 o más, o las mejor puntuadas si no
    hay ninguna así) la que más se parece a la recomendada. El parecido es el
    coseno entre los vectores q del SVD: dos películas con vectores parecidos
    son películas que les gustan a las mismas personas, aunque no compartan
    géneros. Si el SVD no conoce la película, se usa el parecido de géneros.

    Devuelve (movieId_parecida, parecido, rating_que_le_dio), o None si no
    hay con qué explicar.
    """
    vistas = ratings_usuario[ratings_usuario.index.isin(similitud_df.index)]
    if len(vistas) == 0 or movieId not in similitud_df.index:
        return None
    gustadas = vistas[vistas >= 4] if (vistas >= 4).any() else vistas[vistas == vistas.max()]

    sims = None
    if hasattr(modelo_svd, 'parecido_entre_peliculas'):
        sims = pd.Series(modelo_svd.parecido_entre_peliculas(movieId, gustadas.index),
                         index=gustadas.index)
    if sims is None or sims.isna().all():
        sims = pd.Series(_similitudes(similitud_df, [movieId], gustadas.index)[0],
                         index=gustadas.index)
    mejor = sims.fillna(-np.inf).round(9).idxmax()
    return mejor, float(sims.loc[mejor]), float(gustadas.loc[mejor])
