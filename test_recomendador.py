# -*- coding: utf-8 -*-
"""
Tests de la lógica de recomendación (recomendador.py), sin interfaz.

Lo central: las dos piezas compactas que usa el modelo de la app
(SimilitudGeneros y FactoresSVD) tienen que dar EXACTAMENTE lo mismo que
las versiones "grandes": la matriz de similitud completa y el SVD de
scikit-surprise. Para comprobarlo se arma un dataset chico inventado y se
entrena un SVD de surprise sobre él (tarda menos de un segundo).

Se corren con:  pytest test_recomendador.py -v
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics.pairwise import cosine_similarity

RUTA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUTA)

from recomendador import (  # noqa: E402
    FactoresSVD,
    SimilitudGeneros,
    anio_de_titulo,
    explicar_recomendacion,
    peliculas_populares,
    recomendar_hibrido,
    recomendar_para_usuario_nuevo,
)

GENEROS = ['Action', 'Adventure', 'Comedy', 'Drama', 'Romance', 'Sci-Fi', 'Thriller']
N_PELIS, N_USUARIOS = 80, 60


@pytest.fixture(scope="module")
def datos():
    """
    Catálogo inventado: 80 películas con géneros al azar (algunas sin
    ninguno), 60 usuarios con ids salteados y ratings de 1 a 5, más un SVD
    de surprise entrenado sobre esos ratings y la matriz de similitud
    completa (DataFrame movieId x movieId), como la guardaba el modelo viejo.
    """
    from surprise import SVD, Dataset, Reader

    rng = np.random.default_rng(0)
    ids_pelis = np.arange(1, N_PELIS + 1) * 10
    movies = pd.DataFrame({'movieId': ids_pelis,
                           'title': [f'Peli {i} ({1980 + i % 40})' for i in range(N_PELIS)]})
    generos = (rng.random((N_PELIS, len(GENEROS))) < 0.3).astype(int)
    generos[:3] = 0                       # películas sin ningún género
    for j, g in enumerate(GENEROS):
        movies[g] = generos[:, j]

    ids_usuarios = np.arange(1, N_USUARIOS + 1) * 7
    filas = [(u, m, int(rng.integers(1, 6)))
             for u in ids_usuarios for m in ids_pelis if rng.random() < 0.3]
    ratings = pd.DataFrame(filas, columns=['userId', 'movieId', 'rating'])

    reader = Reader(rating_scale=(1, 5))
    trainset = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader).build_full_trainset()
    svd = SVD(n_factors=5, n_epochs=10, random_state=0)
    svd.fit(trainset)

    completa = pd.DataFrame(cosine_similarity(generos), index=ids_pelis, columns=ids_pelis)
    return {'movies': movies, 'ratings': ratings, 'modelo_svd': svd, 'similitud_df': completa}


@pytest.fixture(scope="module")
def similitud_compacta(datos):
    movies = datos['movies']
    return SimilitudGeneros(movies['movieId'], movies[GENEROS].values)


# ── SimilitudGeneros ──────────────────────────────────────────

def test_similitud_compacta_igual_a_la_matriz_completa(datos, similitud_compacta):
    completa = datos['similitud_df']
    ids = list(completa.index[:40])
    otros = list(completa.index[-30:])
    np.testing.assert_allclose(
        similitud_compacta.entre(ids, otros),
        completa.loc[ids, otros].values,
        atol=1e-6,
    )


def test_similitud_pelicula_sin_generos_da_cero():
    sim = SimilitudGeneros([10, 20], [[0, 0, 0], [1, 1, 0]])
    assert sim.entre([10], [20])[0, 0] == 0.0
    assert sim.entre([20], [20])[0, 0] == pytest.approx(1.0)


# ── FactoresSVD ───────────────────────────────────────────────

def test_factores_predicen_igual_que_surprise(datos):
    svd = datos['modelo_svd']
    compacto = FactoresSVD.desde_surprise(svd)
    pares = [(7, 10), (7, 500), (14, 30), (420, 800), (210, 250)]
    for uid, iid in pares:
        assert compacto.predict(uid, iid).est == pytest.approx(
            svd.predict(uid, iid).est, abs=1e-4)


def test_factores_usuario_o_pelicula_desconocidos(datos):
    svd = datos['modelo_svd']
    compacto = FactoresSVD.desde_surprise(svd)
    # surprise cae a la media global (+ el sesgo que sí conozca)
    for uid, iid in [(99999, 10), (7, 99999), (99999, 99999)]:
        assert compacto.predict(uid, iid).est == pytest.approx(
            svd.predict(uid, iid).est, abs=1e-4)


def test_factores_estimar_pares_igual_a_predict(datos):
    svd = datos['modelo_svd']
    compacto = FactoresSVD.desde_surprise(svd)
    uids = [7, 7, 14, 420, 99999, 210]
    iids = [10, 500, 30, 800, 10, 99999]
    esperado = [svd.predict(u, i).est for u, i in zip(uids, iids)]
    np.testing.assert_allclose(compacto.estimar_pares(uids, iids), esperado, atol=1e-4)


def test_factores_respetan_la_escala():
    f = FactoresSVD(4.9, [1], [7], bu=[2.0], bi=[2.0],
                    pu=[[1.0]], qi=[[1.0]], escala=(0.5, 5.0))
    assert f.predict(1, 7).est == 5.0


# ── Las funciones de alto nivel dan lo mismo con piezas compactas ──

def test_hibrido_identico_con_piezas_compactas(datos, similitud_compacta):
    ratings, movies = datos['ratings'], datos['movies']
    historial = ratings[ratings['userId'] == 7].set_index('movieId')['rating']
    original = recomendar_hibrido(datos['modelo_svd'], datos['similitud_df'],
                                  movies, historial, userId=7, alpha=0.7)
    compacto = recomendar_hibrido(FactoresSVD.desde_surprise(datos['modelo_svd']),
                                  similitud_compacta, movies, historial,
                                  userId=7, alpha=0.7)
    assert list(original['movieId']) == list(compacto['movieId'])
    np.testing.assert_allclose(original['score_final'], compacto['score_final'], atol=1e-4)
    # nunca recomienda algo que el usuario ya vio
    assert not set(original['movieId']) & set(historial.index)


def test_usuario_nuevo_y_explicacion_identicos(datos, similitud_compacta):
    movies = datos['movies']
    semillas = {100: 5, 200: 4, 300: 5}
    original = recomendar_para_usuario_nuevo(datos['similitud_df'], movies, semillas)
    compacto = recomendar_para_usuario_nuevo(similitud_compacta, movies, semillas)
    assert list(original['movieId']) == list(compacto['movieId'])

    serie = pd.Series(semillas)
    for mid in original['movieId']:
        a = explicar_recomendacion(datos['similitud_df'], serie, mid, por_peso=True)
        b = explicar_recomendacion(similitud_compacta, serie, mid, por_peso=True)
        assert a[0] == b[0] and a[2] == b[2]
        assert a[1] == pytest.approx(b[1], abs=1e-6)


# ── Utilidades ────────────────────────────────────────────────

def test_anio_de_titulo():
    assert anio_de_titulo("Toy Story (1995)") == 1995
    assert anio_de_titulo("Godfather, The (1972)") == 1972
    assert anio_de_titulo("Sin año") is None


def test_populares_filtra_por_anio(datos):
    pop = peliculas_populares(datos['ratings'], datos['movies'], n=10, min_ratings=5, anio_min=2000)
    assert len(pop) > 0
    assert all(anio_de_titulo(t) >= 2000 for t in pop['title'])


def test_populares_por_cantidad_son_las_mas_vistas(datos):
    pop = peliculas_populares(datos['ratings'], datos['movies'], n=5, min_ratings=1, orden='cantidad')
    cantidades = datos['ratings'].groupby('movieId').size()
    assert list(pop['cantidad']) == sorted(cantidades, reverse=True)[:5]
    assert pop['cantidad'].is_monotonic_decreasing


def test_populares_orden_invalido(datos):
    with pytest.raises(ValueError):
        peliculas_populares(datos['ratings'], datos['movies'], orden='otra cosa')
