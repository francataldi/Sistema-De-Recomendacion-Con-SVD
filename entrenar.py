"""
Entrena el recomendador con MovieLens 32M y guarda lo que usa la app.

Hace de corrido lo mismo que el notebook (main.ipynb), que lo explica paso a paso:

 1. Descarga MovieLens 32M si no está en Data/ml-32m/ (~240 MB).
 2. Arma el recorte: ratings desde 2018, películas con al menos 50 ratings,
    personas con al menos 20, y una muestra de 10.000 personas.
 3. Divide los ratings en train (80%), validación (10%) y test (10%).
 4. Elige k (cantidad de factores del SVD) por RMSE en validación.
 5. Elige los pesos de la mezcla SVD / géneros / popularidad por NDCG@10 en validación.
 6. Mide una sola vez en test.
 7. Prueba la recomendación para personas nuevas con 1.000 personas que el
    modelo nunca vio (con la mitad elige la regularización, con la otra mide).
 8. Entrena con el 100% y guarda modelo/modelo.pkl y modelo/metricas.json.

Uso (lo normal es hacer doble click en entrenar.bat):

    python entrenar.py
    python entrenar.py --rapido      # un solo k, para ver que todo anda
"""

import argparse
import json
import os
import pickle
import ssl
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from recomendador import FactoresSVD, SimilitudGeneros, anio_de_titulo

RAIZ = os.path.dirname(os.path.abspath(__file__))
CARPETA_DATOS = os.path.join(RAIZ, 'Data')
CARPETA_ML32M = os.path.join(CARPETA_DATOS, 'ml-32m')
URL_ML32M = 'https://files.grouplens.org/datasets/movielens/ml-32m.zip'
RUTA_PKL = os.path.join(RAIZ, 'modelo', 'modelo.pkl')
RUTA_METRICAS = os.path.join(RAIZ, 'modelo', 'metricas.json')

# géneros de MovieLens 32M: los 18 de siempre, IMAX, y "(no genres listed)"
# para las que no tienen ninguno
GENEROS = ['Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime',
           'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'IMAX',
           'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War',
           'Western', '(no genres listed)']

UMBRAL_RELEVANTE = 4.0    # "le gustó" = la puntuó con 4 o más
K_RANKING = 10
REGS_USUARIO_NUEVO = [1.0, 3.0, 10.0, 30.0]


def log(msg=''):
    print(msg, flush=True)


def _ruta_legible(ruta):
    try:
        return os.path.relpath(ruta, RAIZ)
    except ValueError:
        return ruta


# ── 1 y 2. Datos y recorte ────────────────────────────────────

def descargar_si_falta(carpeta=CARPETA_ML32M, url=URL_ML32M):
    """Baja y descomprime MovieLens 32M si todavía no está en disco (~240 MB)."""
    if os.path.exists(os.path.join(carpeta, 'ratings.csv')):
        return
    os.makedirs(CARPETA_DATOS, exist_ok=True)
    zip_path = os.path.join(CARPETA_DATOS, 'ml-32m.zip')
    if not os.path.exists(zip_path):
        log(f"Descargando MovieLens 32M desde {url} (~240 MB, puede tardar)...")
        # en algunas PCs con Windows files.grouplens.org no valida con los
        # certificados del sistema; con los de certifi sí
        try:
            import certifi
            contexto = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            contexto = None
        with urllib.request.urlopen(url, context=contexto) as resp, \
                open(zip_path + '.parcial', 'wb') as f:
            total = int(resp.headers.get('Content-Length') or 0)
            bajado = 0
            while bloque := resp.read(1 << 20):
                f.write(bloque)
                bajado += len(bloque)
                if total > 0:
                    print(f"\r  {bajado * 100 // total:3d}%", end='', flush=True)
        os.replace(zip_path + '.parcial', zip_path)
        log()
    log("Descomprimiendo...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(CARPETA_DATOS)


def cargar(carpeta=CARPETA_ML32M, desde=None):
    """
    Lee ratings.csv, movies.csv y links.csv. Para no tener 32 millones de
    filas en memoria más de lo necesario, ratings.csv se lee de a 4 millones
    y el filtro por fecha se aplica apenas se lee cada pedazo.
    """
    trozos = pd.read_csv(
        os.path.join(carpeta, 'ratings.csv'),
        dtype={'userId': 'int32', 'movieId': 'int32', 'rating': 'float32', 'timestamp': 'int64'},
        chunksize=4_000_000,
    )
    partes = []
    for trozo in trozos:
        if desde is not None:
            trozo = trozo[trozo['timestamp'] >= desde]
        partes.append(trozo[['userId', 'movieId', 'rating']])
    ratings = pd.concat(partes, ignore_index=True)
    movies = pd.read_csv(os.path.join(carpeta, 'movies.csv'))
    links = pd.read_csv(os.path.join(carpeta, 'links.csv'))
    return ratings, movies, links


def _nucleo(ratings, min_pelicula, min_usuario, max_vueltas=20):
    """
    Saca películas con pocos ratings y personas con pocos ratings, y repite:
    al sacar películas algunas personas bajan del mínimo, y al revés. Se
    repite hasta que no cambie nada (lo que en la literatura se llama
    "k-core").
    """
    for _ in range(max_vueltas):
        n_antes = len(ratings)
        por_peli = ratings.groupby('movieId')['userId'].transform('size')
        ratings = ratings[por_peli >= min_pelicula]
        por_usuario = ratings.groupby('userId')['movieId'].transform('size')
        ratings = ratings[por_usuario >= min_usuario]
        if len(ratings) == n_antes:
            break
    return ratings


def filtrar(ratings, min_pelicula=50, min_usuario=20, max_usuarios=10_000, semilla=42):
    """
    Recorte manejable de los ratings:

    - películas con al menos min_pelicula ratings (con menos, ni el SVD
      aprende algo útil de ellas ni nadie las reconoce),
    - personas con al menos min_usuario ratings,
    - si quedan más de max_usuarios personas, una muestra al azar de ellas
      (al azar y no "las que más puntuaron", para no sesgar hacia gente rara
      que puntuó miles de películas).
    """
    ratings = _nucleo(ratings, min_pelicula, min_usuario)
    usuarios = ratings['userId'].unique()
    if len(usuarios) > max_usuarios:
        rng = np.random.default_rng(semilla)
        elegidos = rng.choice(usuarios, size=max_usuarios, replace=False)
        ratings = _nucleo(ratings[ratings['userId'].isin(elegidos)], min_pelicula, min_usuario)
    return ratings.reset_index(drop=True)


def armar_movies(movies, links, ids):
    """
    Tabla de películas con el formato que usa la app: movieId, title, una
    columna 0/1 por género, el año y el tmdbId (con el tmdbId la app pide el
    póster exacto, sin buscar por título).
    """
    m = movies[movies['movieId'].isin(ids)].copy()
    dummies = m['genres'].str.get_dummies(sep='|').reindex(columns=GENEROS, fill_value=0)
    m = pd.concat([m[['movieId', 'title']], dummies.astype('int8')], axis=1)
    m['anio'] = m['title'].map(anio_de_titulo).astype('Int64')
    m = m.merge(links[['movieId', 'tmdbId']], on='movieId', how='left')
    m['tmdbId'] = m['tmdbId'].astype('Int64')
    return m.sort_values('movieId').reset_index(drop=True)


def dividir(ratings, frac_val=0.1, frac_test=0.1, semilla=42):
    """Split al azar de los ratings en train / validación / test."""
    rng = np.random.default_rng(semilla)
    orden = rng.permutation(len(ratings))
    n_test = int(len(ratings) * frac_test)
    n_val = int(len(ratings) * frac_val)
    test = ratings.iloc[orden[:n_test]]
    val = ratings.iloc[orden[n_test:n_test + n_val]]
    train = ratings.iloc[orden[n_test + n_val:]]
    return (train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True))


# ── 3. Modelos y métricas ─────────────────────────────────────

def entrenar_svd(ratings, k, semilla=42, escala=(0.5, 5.0)):
    """SVD de scikit-surprise (Funk SVD) sobre los ratings, devuelto compacto."""
    from surprise import SVD, Dataset, Reader

    datos = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], Reader(rating_scale=escala))
    algo = SVD(n_factors=k, random_state=semilla)
    algo.fit(datos.build_full_trainset())
    return FactoresSVD.desde_surprise(algo)


def rmse(reales, predichos):
    reales, predichos = np.asarray(reales), np.asarray(predichos)
    return float(np.sqrt(np.mean((reales - predichos) ** 2)))


def rmse_baselines(train, evaluacion, escala=(0.5, 5.0)):
    """Los dos números a vencer: la media global, y la media + sesgos."""
    mu = train['rating'].mean()
    sesgo_u = train.groupby('userId')['rating'].mean() - mu
    sesgo_i = train.groupby('movieId')['rating'].mean() - mu
    pred = (mu + evaluacion['userId'].map(sesgo_u).fillna(0)
            + evaluacion['movieId'].map(sesgo_i).fillna(0)).clip(*escala)
    return {
        'media_global': rmse(evaluacion['rating'], np.full(len(evaluacion), mu)),
        'media_mas_sesgos': rmse(evaluacion['rating'], pred),
    }


def rmse_modelo(modelo, evaluacion):
    pred = modelo.estimar_pares(evaluacion['userId'].to_numpy(), evaluacion['movieId'].to_numpy())
    return rmse(evaluacion['rating'], pred)


def grilla_de_pesos(paso=0.1):
    """Todas las combinaciones (svd, generos, popularidad) que suman 1, de a `paso`."""
    n = int(round(1 / paso))
    return [{'svd': round(a * paso, 2), 'generos': round(b * paso, 2),
             'popularidad': round((n - a - b) * paso, 2)}
            for a in range(n + 1) for b in range(n + 1 - a)]


def nombre_de(pesos):
    return f"svd={pesos['svd']:.1f} generos={pesos['generos']:.1f} popularidad={pesos['popularidad']:.1f}"


def _normalizar_01(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def _mejores(score, k):
    """Posiciones de los k puntajes más altos; ante un empate, la de menor movieId."""
    return np.argsort(-score, kind='stable')[:k]


class Medidor:
    """
    Acumula Precision@10, Recall@10 y NDCG@10 de varias formas de recomendar,
    más cuántas películas distintas aparecen en todos los top 10 juntos (si
    es muy poco, se le está recomendando lo mismo a todo el mundo).
    """

    def __init__(self, ids):
        self.ids = ids
        self.descuentos = 1 / np.log2(np.arange(2, K_RANKING + 2))
        self.idcg = np.cumsum(self.descuentos)
        self.acum = {}

    def anotar(self, nombre, score, candidatas, relevantes):
        top = candidatas[_mejores(score, K_RANKING)]
        aciertos = np.array([self.ids[t] in relevantes for t in top], dtype=float)
        a = self.acum.setdefault(nombre, {'p': [], 'r': [], 'ndcg': [], 'pelis': set()})
        a['p'].append(aciertos.sum() / K_RANKING)
        a['r'].append(aciertos.sum() / len(relevantes))
        a['ndcg'].append((aciertos * self.descuentos[:len(aciertos)]).sum()
                         / self.idcg[min(len(relevantes), K_RANKING) - 1])
        a['pelis'].update(self.ids[top].tolist())

    def tabla(self):
        return pd.DataFrame([
            {'modelo': n, 'Precision@10': float(np.mean(a['p'])), 'Recall@10': float(np.mean(a['r'])),
             'NDCG@10': float(np.mean(a['ndcg'])), 'peliculas_distintas': len(a['pelis'])}
            for n, a in self.acum.items()
        ])


def _scores_normalizados(svd, cont, pop):
    return {'svd': _normalizar_01(svd), 'generos': _normalizar_01(cont), 'popularidad': _normalizar_01(pop)}


def _anotar_configuraciones(medidor, s, configuraciones, cand, rel):
    for nombre, pesos in configuraciones.items():
        total = sum(pesos.values())
        score = sum(pesos[k] / total * s[k] for k in s if pesos.get(k, 0) > 0)
        medidor.anotar(nombre, score, cand, rel)


def evaluar_ranking(modelo, similitud, historial, evaluacion, configuraciones,
                    max_usuarios=3000, semilla=42):
    """
    Métricas de ranking para personas que ya estaban en el entrenamiento.

    - historial: lo que ya sabemos que vio cada persona (no se le recomienda,
      y es de donde salen el perfil de géneros y la popularidad).
    - evaluacion: ratings escondidos; relevante = rating >= 4.
    - configuraciones: nombre -> pesos de la mezcla.
    """
    ids = np.asarray(similitud.index)
    pos = pd.Series(np.arange(len(ids)), index=ids)
    g = similitud.vectores
    popularidad = np.log1p(historial.groupby('movieId').size().reindex(ids, fill_value=0).to_numpy(float))

    relevantes = (evaluacion[evaluacion['rating'] >= UMBRAL_RELEVANTE]
                  .groupby('userId')['movieId'].apply(set))
    vistos_por_usuario = historial.groupby('userId')
    usuarios = [u for u in relevantes.index if u in vistos_por_usuario.groups]
    if len(usuarios) > max_usuarios:
        rng = np.random.default_rng(semilla)
        usuarios = list(rng.choice(usuarios, size=max_usuarios, replace=False))

    medidor = Medidor(ids)
    for uid in usuarios:
        vistos = vistos_por_usuario.get_group(uid)
        p = pos.reindex(vistos['movieId']).to_numpy(dtype=float)
        en_catalogo = ~np.isnan(p)
        pos_vistos = p[en_catalogo].astype(int)
        r_vistos = vistos['rating'].to_numpy(dtype=float)[en_catalogo]
        libre = np.ones(len(ids), dtype=bool)
        libre[pos_vistos] = False
        cand = np.where(libre)[0]

        svd = modelo.estimar(uid, ids[cand], recortar=False)
        cont = g[cand] @ (g[pos_vistos].T @ r_vistos / (r_vistos.sum() + 1e-8))
        s = _scores_normalizados(svd, cont, popularidad[cand])
        _anotar_configuraciones(medidor, s, configuraciones, cand, relevantes[uid])
    return medidor.tabla(), len(usuarios)


def evaluar_usuarios_nuevos(ratings, k, similitud, pesos, regs=REGS_USUARIO_NUEVO,
                            n_semillas=3, n_usuarios=1000, semilla=42):
    """
    Simula personas nuevas: saca n_usuarios personas enteras del
    entrenamiento, y de cada una toma n_semillas ratings al azar como si
    fueran lo que puntuó en la app. Relevantes = el resto de lo que puntuó con 4 o más.

    Con la primera mitad elige la regularización del vector de gustos; con
    la segunda mide. Compara contra recomendar lo más visto y contra
    recomendar solo por géneros.
    """
    rng = np.random.default_rng(semilla)
    todos = ratings['userId'].unique()
    nuevos = rng.choice(todos, size=min(n_usuarios, len(todos) // 2), replace=False)
    resto = ratings[~ratings['userId'].isin(nuevos)]
    modelo = entrenar_svd(resto, k, semilla)

    ids = np.asarray(similitud.index)
    pos = pd.Series(np.arange(len(ids)), index=ids)
    g = similitud.vectores
    popularidad = np.log1p(resto.groupby('movieId').size().reindex(ids, fill_value=0).to_numpy(float))

    casos = []
    por_usuario = ratings[ratings['userId'].isin(nuevos)].groupby('userId')
    for uid in nuevos:
        suyos = por_usuario.get_group(uid)
        orden = rng.permutation(len(suyos))
        semillas = suyos.iloc[orden[:n_semillas]]
        escondidos = suyos.iloc[orden[n_semillas:]]
        rel = set(escondidos.loc[escondidos['rating'] >= UMBRAL_RELEVANTE, 'movieId'])
        if rel:
            casos.append((pd.Series(semillas['rating'].to_numpy(float), index=semillas['movieId'].to_numpy()), rel))
    mitad = len(casos) // 2

    def medir(subconjunto, regs_a_probar, con_comparaciones):
        medidor = Medidor(ids)
        for sem, rel in subconjunto:
            ps = pos[sem.index].to_numpy()
            libre = np.ones(len(ids), dtype=bool)
            libre[ps] = False
            cand = np.where(libre)[0]
            cont = g[cand] @ (g[ps].T @ sem.to_numpy() / sem.sum())
            if con_comparaciones:
                medidor.anotar('popularidad', popularidad[cand], cand, rel)
                # solo géneros, y ante un empate la más vista (como en la versión anterior de la app)
                medidor.anotar('solo generos', _normalizar_01(cont) + 1e-6 * _normalizar_01(popularidad[cand]), cand, rel)
            for reg in regs_a_probar:
                svd = modelo.estimar_usuario_nuevo(sem, ids[cand], reg, recortar=False)
                s = _scores_normalizados(svd, cont, popularidad[cand])
                _anotar_configuraciones(medidor, s, {f'mezcla reg={reg:g}': pesos}, cand, rel)
        return medidor.tabla()

    eleccion = medir(casos[:mitad], regs, con_comparaciones=False)
    mejor = eleccion.loc[eleccion['NDCG@10'].idxmax(), 'modelo']
    reg = float(mejor.split('=')[1])
    final = medir(casos[mitad:], [reg], con_comparaciones=True)
    return reg, eleccion, final, mitad, len(casos) - mitad


# ── Programa principal ────────────────────────────────────────

def _tabla_log(df):
    return df.to_string(index=False, float_format=lambda x: f'{x:.4f}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--desde', default='2018-01-01', help='solo ratings desde esta fecha (AAAA-MM-DD)')
    ap.add_argument('--min-pelicula', type=int, default=50)
    ap.add_argument('--min-usuario', type=int, default=20)
    ap.add_argument('--max-usuarios', type=int, default=10_000)
    ap.add_argument('--ks', default='10,20,50,100', help='valores de k a probar, separados por coma')
    ap.add_argument('--usuarios-nuevos', type=int, default=1000)
    ap.add_argument('--rapido', action='store_true', help='prueba solo k=20 (para ver que todo anda)')
    ap.add_argument('--semilla', type=int, default=42)
    args = ap.parse_args(argv)

    ks = [20] if args.rapido else [int(k) for k in args.ks.split(',')]
    t0 = time.time()

    descargar_si_falta(CARPETA_ML32M)
    desde_ts = int(pd.Timestamp(args.desde, tz='UTC').timestamp())
    log(f"Leyendo MovieLens 32M (ratings desde {args.desde})...")
    ratings, movies_raw, links = cargar(CARPETA_ML32M, desde=desde_ts)
    log(f"  {len(ratings):,} ratings desde {args.desde}")

    ratings = filtrar(ratings, args.min_pelicula, args.min_usuario, args.max_usuarios, args.semilla)
    movies = armar_movies(movies_raw, links, ratings['movieId'].unique())
    similitud = SimilitudGeneros(movies['movieId'], movies[GENEROS].to_numpy())
    densidad = len(ratings) / (ratings['userId'].nunique() * len(movies))
    log(f"  recorte: {len(ratings):,} ratings · {ratings['userId'].nunique():,} personas · "
        f"{len(movies):,} películas · {(1 - densidad) * 100:.1f}% de la matriz vacía")

    train, val, test = dividir(ratings, semilla=args.semilla)
    log(f"\nSplit: train {len(train):,} · validación {len(val):,} · test {len(test):,}")

    base_val = rmse_baselines(train, val)
    log(f"\n[Validación] RMSE media global {base_val['media_global']:.4f} · "
        f"media + sesgos {base_val['media_mas_sesgos']:.4f}")
    rmse_por_k = {}
    for k in ks:
        t = time.time()
        rmse_por_k[k] = rmse_modelo(entrenar_svd(train, k, args.semilla), val)
        log(f"  k = {k:4d}  ->  RMSE {rmse_por_k[k]:.4f}   ({time.time() - t:.0f} s)")
    k_opt = min(rmse_por_k, key=rmse_por_k.get)
    log(f"  mejor k: {k_opt}")

    log("\n[Validación] pesos de la mezcla (NDCG@10)...")
    modelo_train = entrenar_svd(train, k_opt, args.semilla)
    grilla = {nombre_de(p): p for p in grilla_de_pesos()}
    rank_val, n_u = evaluar_ranking(modelo_train, similitud, train, val, grilla, semilla=args.semilla)
    rank_val = rank_val.sort_values('NDCG@10', ascending=False).reset_index(drop=True)
    pesos = grilla[rank_val.loc[0, 'modelo']]
    log(f"  ({n_u} personas) las 5 mejores:")
    log(_tabla_log(rank_val.head(5)))
    log(f"  elegidos: {nombre_de(pesos)}")

    log("\n[Test] reentreno con train + validación y mido una sola vez...")
    train_val = pd.concat([train, val], ignore_index=True)
    modelo_tv = entrenar_svd(train_val, k_opt, args.semilla)
    base_test = rmse_baselines(train_val, test)
    rmse_test = rmse_modelo(modelo_tv, test)
    comparar = {
        'solo generos': {'svd': 0, 'generos': 1, 'popularidad': 0},
        'solo svd': {'svd': 1, 'generos': 0, 'popularidad': 0},
        'svd 0.7 + generos 0.3': {'svd': 0.7, 'generos': 0.3, 'popularidad': 0},
        'solo popularidad': {'svd': 0, 'generos': 0, 'popularidad': 1},
        'mezcla elegida': pesos,
    }
    rank_test, n_u_test = evaluar_ranking(modelo_tv, similitud, train_val, test, comparar, semilla=args.semilla)
    log(f"  RMSE media global {base_test['media_global']:.4f} · media + sesgos "
        f"{base_test['media_mas_sesgos']:.4f} · SVD (k={k_opt}) {rmse_test:.4f}")
    log(_tabla_log(rank_test))

    log(f"\n[Personas nuevas] {args.usuarios_nuevos} personas fuera del entrenamiento, 3 semillas cada una...")
    reg, nuevos_eleccion, nuevos_test, n_eleccion, n_nuevos = evaluar_usuarios_nuevos(
        ratings, k_opt, similitud, pesos, n_usuarios=args.usuarios_nuevos, semilla=args.semilla)
    log(_tabla_log(nuevos_eleccion))
    log(f"  regularización elegida: {reg:g}. Medido con las otras {n_nuevos} personas:")
    log(_tabla_log(nuevos_test))

    log("\nEntreno el modelo final con el 100% de los datos...")
    modelo_final = entrenar_svd(ratings, k_opt, args.semilla)
    metricas = {
        'dataset': 'MovieLens 32M (GroupLens)',
        'filtro': {'desde': args.desde, 'min_pelicula': args.min_pelicula,
                   'min_usuario': args.min_usuario, 'max_usuarios': args.max_usuarios,
                   'semilla': args.semilla},
        'tamano': {'ratings': int(len(ratings)), 'usuarios': int(ratings['userId'].nunique()),
                   'peliculas': int(len(movies)), 'anio_min': int(movies['anio'].min()),
                   'anio_max': int(movies['anio'].max()),
                   'vacio': float(1 - densidad)},
        'k': int(k_opt), 'pesos': pesos, 'reg_usuario_nuevo': reg,
        'validacion': {'rmse_baselines': base_val,
                       'rmse_por_k': {str(k): v for k, v in rmse_por_k.items()},
                       'usuarios_ranking': n_u,
                       'ranking': rank_val.to_dict(orient='records')},
        'test': {'rmse_baselines': base_test, 'rmse_svd': rmse_test,
                 'usuarios_ranking': n_u_test, 'ranking': rank_test.to_dict(orient='records')},
        'usuarios_nuevos': {'semillas': 3, 'usuarios_eleccion': n_eleccion,
                            'eleccion_reg': nuevos_eleccion.to_dict(orient='records'),
                            'usuarios_test': n_nuevos,
                            'test': nuevos_test.to_dict(orient='records')},
    }
    objetos = {
        'nombre_dataset': 'MovieLens 32M',
        'link_dataset': 'https://grouplens.org/datasets/movielens/32m/',
        'min_ratings_populares': 200,
        'modelo_svd': modelo_final,
        'similitud_df': similitud,
        'movies': movies,
        'ratings': ratings[['userId', 'movieId', 'rating']],
        'pesos': pesos,
        'reg_usuario_nuevo': reg,
        'k': int(k_opt),
        'metricas': metricas,
    }
    os.makedirs(os.path.dirname(RUTA_PKL), exist_ok=True)
    with open(RUTA_PKL, 'wb') as f:
        pickle.dump(objetos, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(RUTA_METRICAS, 'w', encoding='utf-8') as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)

    mb = os.path.getsize(RUTA_PKL) / 1e6
    log(f"\nGuardado {_ruta_legible(RUTA_PKL)} ({mb:.1f} MB) y {_ruta_legible(RUTA_METRICAS)}")
    if mb > 95:
        log("  OJO: pesa más de 100 MB, GitHub no lo acepta. Bajá --max-usuarios.")
    log(f"Listo en {(time.time() - t0) / 60:.1f} minutos. k={k_opt}, {nombre_de(pesos)}, reg={reg:g}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
