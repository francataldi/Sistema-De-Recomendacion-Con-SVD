"""
Lógica de recomendación compartida entre el notebook (main.ipynb) y la app
de Streamlit (app.py).

Toda la lógica de scoring vive acá para no tener dos copias que puedan
desincronizarse. Las funciones reciben explícitamente el modelo y los datos
(no usan variables globales), así se pueden probar sueltas desde el notebook.
"""

import re
from collections import namedtuple

import numpy as np
import pandas as pd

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
    normalizados = titulos.map(titulo_normalizado)
    mask = (
        titulos.str.lower().str.contains(q, regex=False)
        | normalizados.str.lower().str.contains(q, regex=False)
    )
    resultado = movies[mask]

    # popularidad si el dataframe la trae; si no, orden alfabético estable
    if 'cantidad' in resultado.columns:
        resultado = resultado.sort_values('cantidad', ascending=False)
    else:
        resultado = resultado.sort_values('title')
    return resultado.head(n)


# ── Piezas compactas para catálogos grandes ─────────────────
# Con MovieLens 100k (1.682 películas) guardar la matriz de similitud entera
# y el SVD de surprise con su trainset adentro entra cómodo en el .pkl. Con
# un catálogo moderno de ~10.000 películas ya no: la matriz película x
# película pasaría a ocupar ~800 MB. Estas dos clases guardan solo lo que
# hace falta para recomendar y calculan el resto en el momento. Exponen la
# misma "forma" que lo que reemplazan, así las funciones de abajo aceptan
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
    un DataFrame película x película (catálogo clásico) o un
    SimilitudGeneros (catálogo moderno).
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

    Con eso calculamos la predicción de TODAS las candidatas de un usuario
    en un solo producto matricial (`estimar`), en vez de llamar a
    predict() película por película. `predict` queda con la misma firma que
    el de surprise para que el resto del código no note la diferencia.

    Mismas reglas que surprise: si el usuario no estaba en el
    entrenamiento no suma b_u ni p_u; si la película no estaba, no suma
    b_i ni q_i; y el resultado se recorta a la escala de ratings.
    """

    def __init__(self, media_global, ids_usuarios, ids_peliculas,
                 bu, bi, pu, qi, escala=(1.0, 5.0)):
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

    def estimar(self, uid, iids):
        """Rating predicho para cada película de `iids` (array de numpy)."""
        iids = list(iids)
        est = np.full(len(iids), self.media_global, dtype=np.float64)
        pu = None
        if uid in self._pos_u:
            p = self._pos_u[uid]
            est += self.bu[p]
            pu = self.pu[p]
        pos = self._pos_i.reindex(iids).to_numpy()
        conocidas = ~np.isnan(pos)
        idx = pos[conocidas].astype(int)
        est[conocidas] += self.bi[idx]
        if pu is not None:
            est[conocidas] += self.qi[idx] @ pu
        return np.clip(est, *self.escala)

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


def score_colaborativo(modelo_svd, userId, candidatas):
    """
    Rating predicho (escala real 1-5) por el modelo SVD de scikit-surprise
    para cada película candidata.

    - modelo_svd: modelo SVD de surprise ya entrenado
    - userId: id del usuario (el "raw id" del dataset)
    - candidatas: lista de movieIds a puntuar

    Acepta el SVD de surprise o un FactoresSVD (que lo hace vectorizado).

    Devuelve una Series indexada por movieId.
    """
    if hasattr(modelo_svd, 'estimar'):
        return pd.Series(modelo_svd.estimar(userId, candidatas), index=candidatas)
    return pd.Series(
        {m: modelo_svd.predict(userId, m).est for m in candidatas}
    )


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


def _normalizar_01(s):
    """Lleva una Series a [0, 1]. Transformación monótona: no cambia el orden."""
    return (s - s.min()) / (s.max() - s.min() + 1e-8)


def _top_n(scores, n, desempate=None):
    """
    Las n películas de mayor score, con un orden de empates explícito.

    Los empates son muy comunes: el score de contenido sale solo de los
    géneros, así que todas las películas con la misma combinación de géneros
    sacan exactamente el mismo número (con 3 semillas puede haber cientos
    empatadas en el primer puesto). Sin una regla, el Top-N entre empatadas
    queda librado al algoritmo de ordenamiento. La regla es:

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


def recomendar_hibrido(modelo_svd, similitud_df, movies, ratings_usuario,
                       userId, alpha=0.7, n=10, desempate=None):
    """
    Top-n de películas para un usuario CON historial, combinando ambos
    modelos: score = alpha * colaborativo + (1-alpha) * contenido, con los
    dos scores normalizados a [0, 1]. El score final ordena, no predice
    ratings.

    - ratings_usuario: Series indexada por movieId con el historial del usuario
    - desempate: Series opcional movieId -> número (ej. cantidad de ratings)
      para ordenar películas con el mismo score (ver _top_n)

    Devuelve un DataFrame con columnas ['title', 'score_final'], o None si
    el usuario no tiene historial.
    """
    if ratings_usuario is None or ratings_usuario.empty:
        return None

    candidatas = [m for m in similitud_df.index if m not in ratings_usuario.index]

    colab = score_colaborativo(modelo_svd, userId, candidatas)
    cont = score_contenido(similitud_df, ratings_usuario, candidatas)

    score_final = alpha * _normalizar_01(colab) + (1 - alpha) * _normalizar_01(cont)
    top_n = _top_n(score_final, n, desempate)

    return (
        pd.DataFrame({'movieId': top_n.index, 'score_final': top_n.values})
        .merge(movies[['movieId', 'title']], on='movieId')
        [['movieId', 'title', 'score_final']]
    )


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
      año (según el año del título). Sirve en el catálogo moderno para que
      la lista de arranque no sean solo clásicos de los 70.
    - orden: 'rating_promedio' (las mejor puntuadas, por defecto) o
      'cantidad' (las más vistas: las que más gente puntuó). La app usa
      'cantidad' para la lista de arranque, porque son las que una persona
      cualquiera tiene más chances de haber visto.

    Devuelve un DataFrame con ['movieId', 'title', 'rating_promedio', 'cantidad'].
    """
    if orden not in ('rating_promedio', 'cantidad'):
        raise ValueError(f"orden tiene que ser 'rating_promedio' o 'cantidad', no {orden!r}")
    stats = (
        ratings.groupby('movieId')['rating']
        .agg(rating_promedio='mean', cantidad='count')
        .reset_index()
    )
    stats = stats[stats['cantidad'] >= min_ratings]
    if anio_min is not None:
        anios = pd.to_numeric(
            movies.set_index('movieId')['title'].map(anio_de_titulo),
            errors='coerce',
        )
        recientes = anios[anios >= anio_min].index
        stats = stats[stats['movieId'].isin(recientes)]
    populares = (
        stats
        .sort_values([orden, 'movieId'], ascending=[False, True])
        .head(n)
        .merge(movies[['movieId', 'title']], on='movieId')
    )
    return populares[['movieId', 'title', 'rating_promedio', 'cantidad']]


def recomendar_para_usuario_nuevo(similitud_df, movies, semillas, n=10,
                                  desempate=None):
    """
    Recomendaciones para un usuario que NO existe en el dataset (cold start),
    usando SOLO el modelo de contenido: el colaborativo no tiene factores
    aprendidos para un usuario que nunca vio en el entrenamiento, así que no
    puede aportar nada útil acá.

    - semillas: Series (o dict) movieId -> rating (1-5) con las pocas
      películas que el usuario nuevo puntuó de arranque.
    - desempate: Series opcional movieId -> número para ordenar empates.
      Acá importa mucho: con pocas semillas hay cientos de películas con el
      mismo score de contenido, y usar la popularidad como desempate hace
      que aparezcan primero las que la persona tiene chances de conocer.

    Devuelve un DataFrame con ['title', 'score_final'] (score de contenido
    normalizado a [0, 1]), o None si no hay semillas.
    """
    if semillas is None or len(semillas) == 0:
        return None
    semillas = pd.Series(semillas)

    candidatas = [m for m in similitud_df.index if m not in semillas.index]
    cont = score_contenido(similitud_df, semillas, candidatas)

    top_n = _top_n(_normalizar_01(cont), n, desempate)

    return (
        pd.DataFrame({'movieId': top_n.index, 'score_final': top_n.values})
        .merge(movies[['movieId', 'title']], on='movieId')
        [['movieId', 'title', 'score_final']]
    )


def explicar_recomendacion(similitud_df, ratings_usuario, movieId,
                           por_peso=False):
    """
    Explica una recomendación: de las películas que el usuario ya puntuó,
    ¿cuál es la que justifica esta recomendación?

    - por_peso=False (híbrido): devuelve la película vista MÁS SIMILAR en
      género a la recomendada.
    - por_peso=True (usuario nuevo): devuelve la semilla que MÁS PESÓ en el
      score de contenido, es decir la que maximiza similitud x rating —
      exactamente el término más grande de la suma que calcula
      score_contenido().

    Devuelve (movieId_similar, similitud, rating_dado), o None si no hay
    con qué explicar.
    """
    vistas = ratings_usuario[ratings_usuario.index.isin(similitud_df.index)]
    if len(vistas) == 0 or movieId not in similitud_df.index:
        return None

    sims = pd.Series(
        _similitudes(similitud_df, [movieId], vistas.index)[0],
        index=vistas.index,
    )
    # redondeamos para que un empate real no se rompa por la última cifra
    # decimal (si hay empate gana la primera del historial)
    if por_peso:
        mejor = (sims * vistas).round(9).idxmax()
    else:
        mejor = sims.round(9).idxmax()
    return mejor, float(sims.loc[mejor]), float(vistas.loc[mejor])
