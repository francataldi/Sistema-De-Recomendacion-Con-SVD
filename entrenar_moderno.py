"""
Entrena el modelo que usa la app del recomendador, con MovieLens 32M.

MovieLens 100k (el dataset del estudio original, en main.ipynb) llega hasta abril de 1998: alguien de
20 años que abre la app no reconoce casi nada. MovieLens 32M tiene ratings
hasta octubre de 2023 y películas hasta ese año, así que el catálogo pasa a
tener lo que la gente vio de verdad (Marvel, Pixar, Nolan, etc.).

Este script hace TODO el camino, con la misma metodología que el notebook
pero corrigiendo una cosa: los hiperparámetros (k y alpha) se eligen sobre
un conjunto de VALIDACIÓN, y el conjunto de TEST se usa una sola vez al
final para reportar. Si elegís k mirando el test y después reportás el
error de ese mismo test, el número sale un poco optimista (elegiste el k al
que justo le fue bien en esos datos).

Pasos:

 1. Descarga MovieLens 32M (si no está en Data/ml-32m/).
 2. Arma un subconjunto manejable: ratings desde --desde, películas con al
    menos --min-pelicula ratings, usuarios con al menos --min-usuario, y como
    mucho --max-usuarios usuarios (32 millones de ratings no entran cómodos
    ni en RAM con surprise ni en un .pkl que se pueda subir a GitHub).
 3. Divide los ratings en train (80%), validación (10%) y test (10%).
 4. Baselines de RMSE + barrido de k sobre validación  -> elige k.
 5. Barrido de alpha (NDCG@10) sobre validación        -> elige alpha.
 6. Reentrena con train+validación y mide UNA vez sobre test.
 7. Reentrena con el 100% y guarda modelo/modelo_moderno.pkl, más las
    métricas en modelo/metricas_moderno.json.

Uso (lo normal es correr entrenar_moderno.bat, que llama a esto):

    python entrenar_moderno.py
    python entrenar_moderno.py --rapido          # menos valores de k, para probar
    python entrenar_moderno.py --max-usuarios 10000

La app levanta el modelo nuevo sola en cuanto existe el .pkl.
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
RUTA_PKL = os.path.join(RAIZ, 'modelo', 'modelo_moderno.pkl')
RUTA_METRICAS = os.path.join(RAIZ, 'modelo', 'metricas_moderno.json')

# géneros de los MovieLens nuevos (20M en adelante): los de 100k + IMAX,
# y "(no genres listed)" para las que no tienen ninguno
GENEROS = ['Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime',
           'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'IMAX',
           'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War',
           'Western', '(no genres listed)']

UMBRAL_RELEVANTE = 4.0   # en ranking, "le gustó" = rating >= 4 (igual que en 100k)
K_RANKING = 10


def _ruta_legible(ruta):
    try:
        return os.path.relpath(ruta, RAIZ)
    except ValueError:
        return ruta


def log(msg=''):
    print(msg, flush=True)


# ── 1. Datos ──────────────────────────────────────────────────

def descargar_si_falta(carpeta=CARPETA_ML32M, url=URL_ML32M):
    """Baja y descomprime MovieLens 32M si todavía no está en disco (~240 MB)."""
    if os.path.exists(os.path.join(carpeta, 'ratings.csv')):
        return
    os.makedirs(CARPETA_DATOS, exist_ok=True)
    zip_path = os.path.join(CARPETA_DATOS, 'ml-32m.zip')
    if not os.path.exists(zip_path):
        log(f"Descargando MovieLens 32M desde {url} (~240 MB, puede tardar)...")

        # files.grouplens.org no valida con los certificados de Windows en
        # algunas PCs; con los de certifi (viene con requests) sí.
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
    filas en memoria más de lo necesario, el filtro por fecha se aplica
    apenas se lee.
    """
    trozos = pd.read_csv(
        os.path.join(carpeta, 'ratings.csv'),
        dtype={'userId': 'int32', 'movieId': 'int32',
               'rating': 'float32', 'timestamp': 'int64'},
        chunksize=4_000_000,
    )
    partes = []
    for trozo in trozos:              # se lee de a 4 millones de filas
        if desde is not None:
            trozo = trozo[trozo['timestamp'] >= desde]
        partes.append(trozo[['userId', 'movieId', 'rating']])
    ratings = pd.concat(partes, ignore_index=True)
    movies = pd.read_csv(os.path.join(carpeta, 'movies.csv'))
    links = pd.read_csv(os.path.join(carpeta, 'links.csv'))
    return ratings, movies, links


# ── 2. Subconjunto ────────────────────────────────────────────

def _nucleo(ratings, min_pelicula, min_usuario, max_vueltas=20):
    """
    Saca películas con pocos ratings y usuarios con pocos ratings, y repite:
    al sacar películas algunos usuarios bajan del mínimo, y al revés. Se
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
    Subconjunto manejable de los ratings:

    - películas con al menos min_pelicula ratings (con menos, ni el SVD
      aprende algo útil de ellas ni nadie las reconoce),
    - usuarios con al menos min_usuario ratings,
    - si quedan más de max_usuarios usuarios, una muestra al azar de ellos
      (al azar y no "los más activos", para no sesgar hacia usuarios raros
      que ratearon miles de películas).
    """
    ratings = _nucleo(ratings, min_pelicula, min_usuario)
    usuarios = ratings['userId'].unique()
    if len(usuarios) > max_usuarios:
        rng = np.random.default_rng(semilla)
        elegidos = rng.choice(usuarios, size=max_usuarios, replace=False)
        ratings = _nucleo(ratings[ratings['userId'].isin(elegidos)],
                          min_pelicula, min_usuario)
    return ratings.reset_index(drop=True)


def armar_movies(movies, links, ids):
    """
    Tabla de películas del catálogo con el mismo formato que usa la app:
    movieId, title, una columna 0/1 por género, el año y el tmdbId (con el
    tmdbId la app pide el póster exacto, sin buscar por título).
    """
    m = movies[movies['movieId'].isin(ids)].copy()
    dummies = m['genres'].str.get_dummies(sep='|').reindex(columns=GENEROS, fill_value=0)
    m = pd.concat([m[['movieId', 'title']], dummies.astype('int8')], axis=1)
    m['anio'] = m['title'].map(anio_de_titulo).astype('Int64')
    m = m.merge(links[['movieId', 'tmdbId']], on='movieId', how='left')
    m['tmdbId'] = m['tmdbId'].astype('Int64')
    return m.sort_values('movieId').reset_index(drop=True)


def dividir(ratings, frac_val=0.1, frac_test=0.1, semilla=42):
    """Split aleatorio de ratings en train / validación / test."""
    rng = np.random.default_rng(semilla)
    orden = rng.permutation(len(ratings))
    n_test = int(len(ratings) * frac_test)
    n_val = int(len(ratings) * frac_val)
    test = ratings.iloc[orden[:n_test]]
    val = ratings.iloc[orden[n_test:n_test + n_val]]
    train = ratings.iloc[orden[n_test + n_val:]]
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


# ── 3. Modelos y métricas ─────────────────────────────────────

def entrenar_svd(ratings, k, semilla=42, escala=(0.5, 5.0)):
    """SVD de scikit-surprise (Funk SVD) sobre los ratings, devuelto compacto."""
    from surprise import SVD, Dataset, Reader

    datos = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']],
                                 Reader(rating_scale=escala))
    algo = SVD(n_factors=k, random_state=semilla)
    algo.fit(datos.build_full_trainset())
    return FactoresSVD.desde_surprise(algo)


def rmse(reales, predichos):
    reales, predichos = np.asarray(reales), np.asarray(predichos)
    return float(np.sqrt(np.mean((reales - predichos) ** 2)))


def rmse_baselines(train, evaluacion, escala=(0.5, 5.0)):
    """Los dos números a vencer: media global, y media + sesgos."""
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
    pred = modelo.estimar_pares(evaluacion['userId'].to_numpy(),
                                evaluacion['movieId'].to_numpy())
    return rmse(evaluacion['rating'], pred)


def _normalizar_01(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def _mejores(score, k):
    """Posiciones de los k scores más altos, de mayor a menor."""
    if len(score) <= k:
        return np.argsort(-score, kind='stable')
    top = np.argpartition(-score, k)[:k]
    return top[np.argsort(-score[top], kind='stable')]


def evaluar_ranking(modelo, similitud, historial, evaluacion, alphas,
                    max_usuarios=3000, semilla=42):
    """
    Precision@10, Recall@10 y NDCG@10 del híbrido para cada alpha, y de un
    baseline de POPULARIDAD (recomendar a todos las 10 películas con más
    ratings que no vieron). El baseline de popularidad es el que hay que
    ganarle en ranking: en MovieLens es sorprendentemente difícil.

    - historial: ratings que "ya conocemos" (lo que el usuario vio). Sus
      películas no se recomiendan y alimentan el score de contenido.
    - evaluacion: ratings escondidos; relevante = rating >= 4.
    - Se evalúa sobre una muestra de hasta max_usuarios usuarios, para que
      tarde segundos y no minutos.

    Es la misma cuenta que el notebook (scores normalizados a [0, 1] y
    mezclados con alpha), vectorizada sobre todo el catálogo.
    """
    ids = np.asarray(similitud.index)
    pos = pd.Series(np.arange(len(ids)), index=ids)
    g = similitud.vectores               # vectores de géneros normalizados
    popularidad = (historial.groupby('movieId').size()
                   .reindex(ids, fill_value=0).to_numpy().astype(float))

    relevantes = (evaluacion[evaluacion['rating'] >= UMBRAL_RELEVANTE]
                  .groupby('userId')['movieId'].apply(lambda s: set(s)))
    vistos_por_usuario = historial.groupby('userId')
    usuarios = [u for u in relevantes.index if u in vistos_por_usuario.groups]
    if len(usuarios) > max_usuarios:
        rng = np.random.default_rng(semilla)
        usuarios = list(rng.choice(usuarios, size=max_usuarios, replace=False))

    idcg = np.cumsum(1 / np.log2(np.arange(2, K_RANKING + 2)))
    descuentos = 1 / np.log2(np.arange(2, K_RANKING + 2))
    nombres = [f'alpha={a:.1f}' for a in alphas] + ['popularidad']
    acum = {n: {'p': [], 'r': [], 'ndcg': []} for n in nombres}

    for uid in usuarios:
        vistos = vistos_por_usuario.get_group(uid)
        p = pos.reindex(vistos['movieId']).to_numpy(dtype=float)
        en_catalogo = ~np.isnan(p)
        pos_vistos = p[en_catalogo].astype(int)
        r_vistos = vistos['rating'].to_numpy(dtype=float)[en_catalogo]
        candidatas = np.ones(len(ids), dtype=bool)
        candidatas[pos_vistos] = False
        cand = np.where(candidatas)[0]

        colab = _normalizar_01(modelo.estimar(uid, ids[cand]))
        perfil = g[pos_vistos].T @ r_vistos / (r_vistos.sum() + 1e-8)
        cont = _normalizar_01(g[cand] @ perfil)
        rel = relevantes[uid]

        rankings = {f'alpha={a:.1f}': a * colab + (1 - a) * cont for a in alphas}
        rankings['popularidad'] = popularidad[cand]
        for nombre, score in rankings.items():
            top = _mejores(score, K_RANKING)
            aciertos = np.array([ids[cand[t]] in rel for t in top], dtype=float)
            acum[nombre]['p'].append(aciertos.sum() / K_RANKING)
            acum[nombre]['r'].append(aciertos.sum() / len(rel))
            acum[nombre]['ndcg'].append(
                (aciertos * descuentos[:len(aciertos)]).sum() / idcg[min(len(rel), K_RANKING) - 1])

    return pd.DataFrame([
        {'modelo': n,
         'Precision@10': float(np.mean(v['p'])),
         'Recall@10': float(np.mean(v['r'])),
         'NDCG@10': float(np.mean(v['ndcg']))}
        for n, v in acum.items()
    ]), len(usuarios)


# ── 4. Programa principal ─────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--desde', default='2018-01-01',
                    help='solo ratings desde esta fecha (AAAA-MM-DD)')
    ap.add_argument('--min-pelicula', type=int, default=50)
    ap.add_argument('--min-usuario', type=int, default=20)
    ap.add_argument('--max-usuarios', type=int, default=10_000)
    ap.add_argument('--ks', default='10,20,50,100',
                    help='valores de k a probar, separados por coma')
    ap.add_argument('--rapido', action='store_true',
                    help='prueba solo k=20 (para ver que todo anda)')
    ap.add_argument('--semilla', type=int, default=42)
    args = ap.parse_args(argv)

    ks = [20] if args.rapido else [int(k) for k in args.ks.split(',')]
    alphas = [round(a, 1) for a in np.arange(0.0, 1.01, 0.1)]
    t0 = time.time()

    # 1. datos
    descargar_si_falta(CARPETA_ML32M)
    desde_ts = int(pd.Timestamp(args.desde, tz='UTC').timestamp())
    log(f"Leyendo MovieLens 32M (ratings desde {args.desde})...")
    ratings, movies_raw, links = cargar(CARPETA_ML32M, desde=desde_ts)
    log(f"  {len(ratings):,} ratings desde {args.desde}")

    # 2. subconjunto
    ratings = filtrar(ratings, args.min_pelicula, args.min_usuario,
                      args.max_usuarios, args.semilla)
    movies = armar_movies(movies_raw, links, ratings['movieId'].unique())
    similitud = SimilitudGeneros(movies['movieId'], movies[GENEROS].to_numpy())
    densidad = len(ratings) / (ratings['userId'].nunique() * len(movies))
    log(f"  subconjunto: {len(ratings):,} ratings · "
        f"{ratings['userId'].nunique():,} usuarios · {len(movies):,} películas · "
        f"{(1 - densidad) * 100:.1f}% de la matriz vacía")
    log(f"  películas de {int(movies['anio'].min())} a {int(movies['anio'].max())}")

    # 3. split
    train, val, test = dividir(ratings, semilla=args.semilla)
    log(f"\nSplit: train {len(train):,} · validación {len(val):,} · test {len(test):,}")

    # 4. k sobre validación
    base_val = rmse_baselines(train, val)
    log("\n[Validación] RMSE de los baselines:")
    log(f"  media global      {base_val['media_global']:.4f}")
    log(f"  media + sesgos    {base_val['media_mas_sesgos']:.4f}")
    log("\n[Validación] barrido de k:")
    rmse_por_k = {}
    for k in ks:
        t = time.time()
        rmse_por_k[k] = rmse_modelo(entrenar_svd(train, k, args.semilla), val)
        log(f"  k = {k:4d}  ->  RMSE {rmse_por_k[k]:.4f}   ({time.time() - t:.0f} s)")
    k_opt = min(rmse_por_k, key=rmse_por_k.get)
    log(f"  mejor k: {k_opt}")

    # 5. alpha sobre validación
    log("\n[Validación] barrido de alpha (NDCG@10)...")
    modelo_train = entrenar_svd(train, k_opt, args.semilla)
    rank_val, n_u = evaluar_ranking(modelo_train, similitud, train, val, alphas,
                                    semilla=args.semilla)
    log(f"  ({n_u} usuarios evaluados)")
    log(rank_val.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    solo_alphas = rank_val[rank_val['modelo'] != 'popularidad']
    alpha_opt = float(solo_alphas.loc[solo_alphas['NDCG@10'].idxmax(), 'modelo'].split('=')[1])
    log(f"  mejor alpha: {alpha_opt}")

    # 6. test, una sola vez
    log("\n[Test] reentreno con train + validación y mido una sola vez...")
    train_val = pd.concat([train, val], ignore_index=True)
    modelo_tv = entrenar_svd(train_val, k_opt, args.semilla)
    base_test = rmse_baselines(train_val, test)
    rmse_test = rmse_modelo(modelo_tv, test)
    rank_test, n_u_test = evaluar_ranking(
        modelo_tv, similitud, train_val, test,
        alphas=sorted({0.0, alpha_opt, 1.0}), semilla=args.semilla)
    log(f"  RMSE media global   {base_test['media_global']:.4f}")
    log(f"  RMSE media + sesgos {base_test['media_mas_sesgos']:.4f}")
    log(f"  RMSE SVD (k={k_opt})    {rmse_test:.4f}")
    log(rank_test.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    # 7. modelo final con el 100% y guardado
    log("\nEntreno el modelo final con el 100% de los datos...")
    modelo_final = entrenar_svd(ratings, k_opt, args.semilla)
    metricas = {
        'dataset': 'MovieLens 32M (GroupLens)',
        'filtro': {'desde': args.desde, 'min_pelicula': args.min_pelicula,
                   'min_usuario': args.min_usuario, 'max_usuarios': args.max_usuarios,
                   'semilla': args.semilla},
        'tamano': {'ratings': int(len(ratings)),
                   'usuarios': int(ratings['userId'].nunique()),
                   'peliculas': int(len(movies)),
                   'anio_min': int(movies['anio'].min()),
                   'anio_max': int(movies['anio'].max())},
        'k': int(k_opt), 'alpha': alpha_opt,
        'validacion': {'rmse_baselines': base_val,
                       'rmse_por_k': {str(k): v for k, v in rmse_por_k.items()},
                       'ranking': rank_val.to_dict(orient='records')},
        'test': {'rmse_baselines': base_test, 'rmse_svd': rmse_test,
                 'usuarios_ranking': n_u_test,
                 'ranking': rank_test.to_dict(orient='records')},
    }
    anio_max = int(movies['anio'].max())
    objetos = {
        'catalogo': 'moderno',
        'nombre_catalogo': f"Moderno · MovieLens 32M (hasta {anio_max})",
        'nota_catalogo': f"El catálogo es de MovieLens 32M: películas hasta {anio_max}.",
        'link_dataset': 'https://grouplens.org/datasets/movielens/32m/',
        'nombre_dataset': 'MovieLens 32M',
        'anio_populares': 2010,          # semillas de arranque: estrenos desde 2010
        'min_ratings_populares': 200,
        'modelo_svd': modelo_final,      # FactoresSVD (solo lo aprendido)
        'similitud_df': similitud,       # SimilitudGeneros (a demanda)
        'movies': movies,
        'ratings': ratings[['userId', 'movieId', 'rating']],
        'alpha': alpha_opt,
        'k': int(k_opt),
        'metricas': metricas,
    }
    os.makedirs(os.path.dirname(RUTA_PKL), exist_ok=True)
    with open(RUTA_PKL, 'wb') as f:
        pickle.dump(objetos, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(RUTA_METRICAS, 'w', encoding='utf-8') as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)

    mb = os.path.getsize(RUTA_PKL) / 1e6
    log(f"\nGuardado {_ruta_legible(RUTA_PKL)} ({mb:.1f} MB) y "
        f"{_ruta_legible(RUTA_METRICAS)}")
    if mb > 95:
        log("  OJO: pesa más de 100 MB, GitHub no lo acepta. Bajá --max-usuarios.")
    elif mb > 50:
        log("  Aviso: pesa más de 50 MB; GitHub lo acepta pero avisa.")
    log(f"Listo en {(time.time() - t0) / 60:.1f} minutos. k={k_opt}, alpha={alpha_opt}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
