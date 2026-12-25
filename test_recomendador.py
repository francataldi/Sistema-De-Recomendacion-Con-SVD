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
    cantidad_de_ratings,
    explicar_recomendacion,
    mezclar,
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


# ── Personas nuevas ───────────────────────────────────────────

def test_usuario_nuevo_recupera_el_vector_de_gustos():
    """
    Si los puntajes de una persona salen exactamente de la fórmula del SVD,
    con muy poca regularización la cuenta tiene que devolver su b_u y su p_u.
    """
    rng = np.random.default_rng(1)
    qi = rng.normal(0, 1, (30, 3))
    bi = rng.normal(0, 0.3, 30)
    modelo = FactoresSVD(3.5, [1], list(range(30)), [0.0], bi, [[0, 0, 0]], qi, escala=(-100, 100))
    bu, pu = 0.4, np.array([0.5, -1.0, 0.25])
    puntajes = pd.Series(3.5 + bi + bu + qi @ pu, index=range(30))
    bu_est, pu_est = modelo.factores_de_usuario_nuevo(puntajes.iloc[:12], reg=1e-6)
    assert bu_est == pytest.approx(bu, abs=1e-3)
    np.testing.assert_allclose(pu_est, pu, atol=1e-3)
    np.testing.assert_allclose(modelo.estimar_usuario_nuevo(puntajes.iloc[:12], range(12, 30), reg=1e-6),
                               puntajes.iloc[12:], atol=1e-3)


def test_usuario_nuevo_sin_peliculas_conocidas_da_la_media_mas_sesgos(datos):
    compacto = FactoresSVD.desde_surprise(datos['modelo_svd'])
    pelis = [10, 20]
    est = compacto.estimar_usuario_nuevo({99999: 5.0}, pelis)
    np.testing.assert_allclose(est, compacto.estimar(-1, pelis))


def test_recomendar_para_usuario_nuevo(datos, similitud_compacta):
    compacto = FactoresSVD.desde_surprise(datos['modelo_svd'])
    popularidad = cantidad_de_ratings(datos['ratings'])
    semillas = {100: 5, 200: 4, 300: 5}
    rec = recomendar_para_usuario_nuevo(compacto, similitud_compacta, datos['movies'],
                                        semillas, popularidad, n=10)
    assert len(rec) == 10
    assert not set(rec['movieId']) & set(semillas)
    assert rec['score_final'].is_monotonic_decreasing
    assert recomendar_para_usuario_nuevo(compacto, similitud_compacta, datos['movies'], {},
                                         popularidad) is None


def test_excluir_saca_esas_y_no_cambia_el_orden_del_resto(datos, similitud_compacta):
    compacto = FactoresSVD.desde_surprise(datos['modelo_svd'])
    popularidad = cantidad_de_ratings(datos['ratings'])
    argumentos = (compacto, similitud_compacta, datos['movies'], {100: 5, 200: 4, 300: 5}, popularidad)
    todas = list(recomendar_para_usuario_nuevo(*argumentos, n=15)['movieId'])
    excluidas = todas[:5]
    rec = recomendar_para_usuario_nuevo(*argumentos, n=10, excluir=excluidas)
    assert list(rec['movieId']) == todas[5:]


def test_solo_popularidad_recomienda_las_mas_vistas(datos, similitud_compacta):
    compacto = FactoresSVD.desde_surprise(datos['modelo_svd'])
    popularidad = cantidad_de_ratings(datos['ratings'])
    rec = recomendar_para_usuario_nuevo(compacto, similitud_compacta, datos['movies'], {100: 5},
                                        popularidad, pesos={'svd': 0, 'generos': 0, 'popularidad': 1})
    vistas = list(popularidad.reindex(rec['movieId']))
    assert vistas == sorted(vistas, reverse=True)
    assert vistas[0] == popularidad.drop(100).max()


# ── Las funciones de alto nivel dan lo mismo con piezas compactas ──

def test_hibrido_identico_con_piezas_compactas(datos, similitud_compacta):
    ratings, movies = datos['ratings'], datos['movies']
    popularidad = cantidad_de_ratings(ratings)
    historial = ratings[ratings['userId'] == 7].set_index('movieId')['rating']
    original = recomendar_hibrido(datos['modelo_svd'], datos['similitud_df'],
                                  movies, historial, 7, popularidad)
    compacto = recomendar_hibrido(FactoresSVD.desde_surprise(datos['modelo_svd']),
                                  similitud_compacta, movies, historial, 7, popularidad)
    assert list(original['movieId']) == list(compacto['movieId'])
    np.testing.assert_allclose(original['score_final'], compacto['score_final'], atol=1e-4)
    # nunca recomienda algo que ya vio
    assert not set(original['movieId']) & set(historial.index)


def test_mezclar_normaliza_y_respeta_los_pesos():
    a = pd.Series([0.0, 10.0, 5.0])
    b = pd.Series([3.0, 1.0, 2.0])
    np.testing.assert_allclose(mezclar({'x': a, 'y': b}, {'x': 1, 'y': 0}), [0, 1, 0.5], atol=1e-6)
    np.testing.assert_allclose(mezclar({'x': a, 'y': b}, {'x': 2, 'y': 2}), [0.5, 0.5, 0.5], atol=1e-6)


def test_explicacion_usa_las_que_le_gustaron(datos, similitud_compacta):
    compacto = FactoresSVD.desde_surprise(datos['modelo_svd'])
    historial = pd.Series({100: 5.0, 200: 1.0, 300: 4.5})
    for mid in [400, 500, 600]:
        parecida, _, rating = explicar_recomendacion(compacto, similitud_compacta, historial, mid)
        assert parecida in (100, 300) and rating >= 4
    # si el modelo no conoce la película, explica por géneros
    assert explicar_recomendacion(compacto, similitud_compacta, historial, 99999) is None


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
