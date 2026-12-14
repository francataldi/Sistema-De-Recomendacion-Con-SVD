"""
Tests de entrenar.py con datos inventados chiquitos.

Ninguno descarga MovieLens ni entrena un modelo de verdad: el SVD se arma a
mano con FactoresSVD, así los tests tardan poco y no dependen de internet.
"""

import numpy as np
import pandas as pd
import pytest

import entrenar as em
from recomendador import FactoresSVD, SimilitudGeneros


def _ratings(pares):
    return pd.DataFrame(pares, columns=['userId', 'movieId', 'rating'])


def test_nucleo_saca_peliculas_y_usuarios_con_pocos_ratings():
    # la película 9 tiene un solo rating; al sacarla, el usuario 3 queda con 1
    r = _ratings([(1, 1, 4), (1, 2, 3), (2, 1, 5), (2, 2, 2),
                  (3, 1, 4), (3, 9, 5)])
    out = em._nucleo(r, min_pelicula=2, min_usuario=2)
    assert set(out['movieId']) == {1, 2}
    assert set(out['userId']) == {1, 2}


def test_filtrar_respeta_max_usuarios():
    rng = np.random.default_rng(0)
    filas = [(u, m, float(rng.integers(1, 6))) for u in range(1, 101) for m in range(1, 11)]
    out = em.filtrar(_ratings(filas), min_pelicula=5, min_usuario=5, max_usuarios=30)
    assert out['userId'].nunique() == 30
    assert out['movieId'].nunique() == 10


def test_armar_movies_generos_anio_y_tmdb():
    movies = pd.DataFrame({
        'movieId': [1, 2, 3],
        'title': ['Toy Story (1995)', 'Dune: Part Two (2024)', 'Sin año'],
        'genres': ['Animation|Children|Comedy', 'Sci-Fi|IMAX', '(no genres listed)'],
    })
    links = pd.DataFrame({'movieId': [1, 2, 3], 'imdbId': [1, 2, 3],
                          'tmdbId': [862, 693134, np.nan]})
    m = em.armar_movies(movies, links, [1, 2, 3])
    assert list(m.columns[:2]) == ['movieId', 'title']
    assert all(g in m.columns for g in em.GENEROS)
    fila = m.set_index('movieId')
    assert fila.loc[2, 'IMAX'] == 1 and fila.loc[2, 'Sci-Fi'] == 1 and fila.loc[2, 'Drama'] == 0
    assert fila.loc[3, '(no genres listed)'] == 1
    assert fila.loc[1, 'anio'] == 1995 and pd.isna(fila.loc[3, 'anio'])
    assert fila.loc[1, 'tmdbId'] == 862 and pd.isna(fila.loc[3, 'tmdbId'])


def test_dividir_es_disjunto_y_completo():
    r = _ratings([(u, m, 3.0) for u in range(20) for m in range(10)])
    train, val, test = em.dividir(r, semilla=1)
    assert (len(train), len(val), len(test)) == (160, 20, 20)
    claves = [set(zip(d['userId'], d['movieId'])) for d in (train, val, test)]
    assert not (claves[0] & claves[1]) and not (claves[0] & claves[2]) and not (claves[1] & claves[2])
    assert len(claves[0] | claves[1] | claves[2]) == 200


def test_rmse_baselines():
    train = _ratings([(1, 1, 4.0), (1, 2, 2.0), (2, 1, 5.0), (2, 2, 3.0)])
    evaluacion = _ratings([(1, 1, 4.0)])
    b = em.rmse_baselines(train, evaluacion)
    # media global 3.5 -> error 0.5; con sesgos: 3.5 + (3-3.5) + (4.5-3.5) = 4.0 -> error 0
    assert b['media_global'] == pytest.approx(0.5)
    assert b['media_mas_sesgos'] == pytest.approx(0.0)


def test_cargar_filtra_por_fecha(tmp_path):
    pd.DataFrame({'userId': [1, 1, 2], 'movieId': [10, 20, 10],
                  'rating': [4.5, 3.0, 5.0], 'timestamp': [100, 200, 300]}
                 ).to_csv(tmp_path / 'ratings.csv', index=False)
    pd.DataFrame({'movieId': [10, 20], 'title': ['A (2020)', 'B (2021)'],
                  'genres': ['Drama', 'Comedy']}).to_csv(tmp_path / 'movies.csv', index=False)
    pd.DataFrame({'movieId': [10, 20], 'imdbId': [1, 2], 'tmdbId': [5, 6]}
                 ).to_csv(tmp_path / 'links.csv', index=False)
    ratings, movies, links = em.cargar(tmp_path, desde=200)
    assert list(ratings.columns) == ['userId', 'movieId', 'rating']
    assert len(ratings) == 2 and set(ratings['movieId']) == {10, 20}


def _modelo_a_mano(usuarios, peliculas, gustos):
    """FactoresSVD sin entrenar: un factor; gusto > 0 = le gusta."""
    n_u, n_i = len(usuarios), len(peliculas)
    return FactoresSVD(
        media_global=3.0, ids_usuarios=usuarios, ids_peliculas=peliculas,
        bu=np.zeros(n_u), bi=np.zeros(n_i),
        pu=np.ones((n_u, 1)), qi=np.asarray(gustos, dtype=float).reshape(n_i, 1),
        escala=(0.5, 5.0),
    )


def test_evaluar_ranking_modelo_que_acierta_y_popularidad():
    peliculas = list(range(1, 31))
    # las películas 1..10 son "buenas" según el modelo, el resto malas
    gustos = [2.0] * 10 + [-2.0] * 20
    modelo = _modelo_a_mano([1, 2], peliculas, gustos)
    sim = SimilitudGeneros(peliculas, np.eye(30)[:, :5])   # 6..30 sin géneros

    # historial: ambos vieron 20..30 (malas). Escondidas: 1..10, todas con 5.
    # La popularidad (que sale del historial) premia a 11..19, que nadie
    # esconde: de su top 10 solo el décimo puesto cae en 1..10.
    historial = _ratings([(u, m, 2.0) for u in (1, 2) for m in range(20, 31)]
                         + [(9, m, 3.0) for m in range(11, 20) for _ in range(3)])
    evaluacion = _ratings([(u, m, 5.0) for u in (1, 2) for m in range(1, 11)])

    configs = {'svd': {'svd': 1, 'generos': 0, 'popularidad': 0},
               'pop': {'svd': 0, 'generos': 0, 'popularidad': 1}}
    tabla, n = em.evaluar_ranking(modelo, sim, historial, evaluacion, configs)
    tabla = tabla.set_index('modelo')
    assert n == 2
    assert tabla.loc['svd', 'Precision@10'] == pytest.approx(1.0)
    assert tabla.loc['svd', 'NDCG@10'] == pytest.approx(1.0)
    assert tabla.loc['pop', 'Precision@10'] == pytest.approx(0.1)
    # a las dos personas se les recomienda lo mismo
    assert tabla.loc['pop', 'peliculas_distintas'] == 10


def test_grilla_de_pesos_suma_uno():
    grilla = em.grilla_de_pesos(0.1)
    assert len(grilla) == 66
    assert all(abs(sum(p.values()) - 1) < 1e-9 for p in grilla)
    assert {'svd': 1.0, 'generos': 0.0, 'popularidad': 0.0} in grilla


def test_mejores_con_menos_candidatas_que_k():
    assert list(em._mejores(np.array([0.1, 0.9, 0.5]), 10)) == [1, 2, 0]
    assert list(em._mejores(np.array([0.1, 0.9, 0.5, 0.7]), 2)) == [1, 3]


def test_main_de_punta_a_punta_sin_entrenar(tmp_path, monkeypatch):
    """
    Corre el programa entero sobre un MovieLens inventado. El entrenamiento
    se reemplaza por factores al azar (no se ajusta nada): lo que se prueba
    es que todos los pasos encajen y que el .pkl salga con lo que la app lee.
    """
    rng = np.random.default_rng(0)
    n_u, n_i = 60, 40
    filas = [(u, m, float(rng.integers(1, 11)) / 2, 1_600_000_000)
             for u in range(1, n_u + 1) for m in range(1, n_i + 1) if rng.random() < 0.6]
    datos = tmp_path / 'ml-32m'
    datos.mkdir()
    pd.DataFrame(filas, columns=['userId', 'movieId', 'rating', 'timestamp']
                 ).to_csv(datos / 'ratings.csv', index=False)
    generos = ['Action', 'Comedy', 'Drama|Romance', 'Sci-Fi|IMAX']
    pd.DataFrame({'movieId': range(1, n_i + 1),
                  'title': [f'Peli {i} ({1990 + i})' for i in range(1, n_i + 1)],
                  'genres': [generos[i % 4] for i in range(n_i)]}
                 ).to_csv(datos / 'movies.csv', index=False)
    pd.DataFrame({'movieId': range(1, n_i + 1), 'imdbId': range(n_i),
                  'tmdbId': range(100, 100 + n_i)}).to_csv(datos / 'links.csv', index=False)

    def factores_al_azar(ratings, k, semilla=42, escala=(0.5, 5.0)):
        r = np.random.default_rng(k)
        us, its = ratings['userId'].unique(), ratings['movieId'].unique()
        return FactoresSVD(ratings['rating'].mean(), us, its,
                           r.normal(0, .1, len(us)), r.normal(0, .1, len(its)),
                           r.normal(0, .1, (len(us), k)), r.normal(0, .1, (len(its), k)),
                           escala=escala)

    monkeypatch.setattr(em, 'CARPETA_ML32M', str(datos))
    monkeypatch.setattr(em, 'RUTA_PKL', str(tmp_path / 'modelo.pkl'))
    monkeypatch.setattr(em, 'RUTA_METRICAS', str(tmp_path / 'metricas.json'))
    monkeypatch.setattr(em, 'entrenar_svd', factores_al_azar)

    assert em.main(['--desde', '2000-01-01', '--min-pelicula', '5',
                    '--min-usuario', '5', '--ks', '2,3', '--usuarios-nuevos', '20']) == 0

    import pickle
    with open(tmp_path / 'modelo.pkl', 'rb') as f:
        obj = pickle.load(f)
    for clave in ['modelo_svd', 'similitud_df', 'movies', 'ratings', 'pesos', 'k',
                  'reg_usuario_nuevo', 'metricas']:
        assert clave in obj
    assert obj['k'] in (2, 3)
    assert sum(obj['pesos'].values()) == pytest.approx(1.0)
    assert obj['reg_usuario_nuevo'] in em.REGS_USUARIO_NUEVO
    assert set(obj['movies']['movieId']) == set(obj['ratings']['movieId'])
    assert (tmp_path / 'metricas.json').exists()
