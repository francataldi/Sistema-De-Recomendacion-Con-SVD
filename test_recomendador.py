# -*- coding: utf-8 -*-
"""
Tests de la lógica de recomendación (recomendador.py), sin interfaz.

Lo central: las dos piezas compactas que se usan en el catálogo moderno
(SimilitudGeneros y FactoresSVD) tienen que dar EXACTAMENTE lo mismo que
las versiones "grandes" que usa el catálogo clásico. Lo comprobamos contra
el modelo ya entrenado de MovieLens 100k que viene en el repo: no se entrena
nada, solo se compara.

Se corren con:  pytest test_recomendador.py -v
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import pytest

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

GENEROS_100K = ['unknown', 'Action', 'Adventure', 'Animation', 'Children',
                'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy',
                'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance',
                'Sci-Fi', 'Thriller', 'War', 'Western']


@pytest.fixture(scope="module")
def clasico():
    with open(os.path.join(RUTA, 'modelo', 'modelo_hibrido.pkl'), 'rb') as f:
        return pickle.load(f)


@pytest.fixture(scope="module")
def similitud_compacta(clasico):
    movies = clasico['movies']
    return SimilitudGeneros(movies['movieId'], movies[GENEROS_100K].values)


# ── SimilitudGeneros ──────────────────────────────────────────

def test_similitud_compacta_igual_a_la_matriz_completa(clasico, similitud_compacta):
    completa = clasico['similitud_df']
    ids = list(completa.index[:200])
    otros = list(completa.index[-150:])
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

def test_factores_predicen_igual_que_surprise(clasico):
    svd = clasico['modelo_svd']
    compacto = FactoresSVD.desde_surprise(svd)
    pares = [(1, 1), (1, 50), (196, 242), (943, 1330), (5, 1682)]
    for uid, iid in pares:
        assert compacto.predict(uid, iid).est == pytest.approx(
            svd.predict(uid, iid).est, abs=1e-4)


def test_factores_usuario_o_pelicula_desconocidos(clasico):
    svd = clasico['modelo_svd']
    compacto = FactoresSVD.desde_surprise(svd)
    # surprise cae a la media global (+ el sesgo que sí conozca)
    for uid, iid in [(99999, 1), (1, 99999), (99999, 99999)]:
        assert compacto.predict(uid, iid).est == pytest.approx(
            svd.predict(uid, iid).est, abs=1e-4)


def test_factores_estimar_pares_igual_a_predict(clasico):
    svd = clasico['modelo_svd']
    compacto = FactoresSVD.desde_surprise(svd)
    uids = [1, 1, 196, 943, 99999, 5]
    iids = [1, 50, 242, 1330, 1, 99999]
    esperado = [svd.predict(u, i).est for u, i in zip(uids, iids)]
    np.testing.assert_allclose(compacto.estimar_pares(uids, iids), esperado, atol=1e-4)


def test_factores_respetan_la_escala():
    f = FactoresSVD(4.9, [1], [7], bu=[2.0], bi=[2.0],
                    pu=[[1.0]], qi=[[1.0]], escala=(0.5, 5.0))
    assert f.predict(1, 7).est == 5.0


# ── Las funciones de alto nivel dan lo mismo con piezas compactas ──

def test_hibrido_identico_con_piezas_compactas(clasico, similitud_compacta):
    ratings, movies = clasico['ratings'], clasico['movies']
    historial = ratings[ratings['userId'] == 1].set_index('movieId')['rating']
    original = recomendar_hibrido(clasico['modelo_svd'], clasico['similitud_df'],
                                  movies, historial, userId=1, alpha=0.7)
    compacto = recomendar_hibrido(FactoresSVD.desde_surprise(clasico['modelo_svd']),
                                  similitud_compacta, movies, historial,
                                  userId=1, alpha=0.7)
    assert list(original['movieId']) == list(compacto['movieId'])
    np.testing.assert_allclose(original['score_final'], compacto['score_final'], atol=1e-4)


def test_usuario_nuevo_y_explicacion_identicos(clasico, similitud_compacta):
    movies = clasico['movies']
    semillas = {50: 5, 172: 4, 181: 5}   # la trilogía de Star Wars
    original = recomendar_para_usuario_nuevo(clasico['similitud_df'], movies, semillas)
    compacto = recomendar_para_usuario_nuevo(similitud_compacta, movies, semillas)
    assert list(original['movieId']) == list(compacto['movieId'])

    serie = pd.Series(semillas)
    for mid in original['movieId']:
        a = explicar_recomendacion(clasico['similitud_df'], serie, mid, por_peso=True)
        b = explicar_recomendacion(similitud_compacta, serie, mid, por_peso=True)
        assert a[0] == b[0] and a[2] == b[2]
        assert a[1] == pytest.approx(b[1], abs=1e-6)


# ── Utilidades ────────────────────────────────────────────────

def test_anio_de_titulo():
    assert anio_de_titulo("Toy Story (1995)") == 1995
    assert anio_de_titulo("Godfather, The (1972)") == 1972
    assert anio_de_titulo("Sin año") is None


def test_populares_filtra_por_anio(clasico):
    pop = peliculas_populares(clasico['ratings'], clasico['movies'], n=10, anio_min=1995)
    assert len(pop) > 0
    assert all(anio_de_titulo(t) >= 1995 for t in pop['title'])
