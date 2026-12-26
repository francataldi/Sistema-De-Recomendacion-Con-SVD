# -*- coding: utf-8 -*-
"""
Tests de flujo de la app de Streamlit (app.py) con AppTest, sobre el modelo
real que viene en el repo (modelo/modelo.pkl).

Cubre las dos pestañas:
  - "🍿 Recomendame películas": puntuar las más vistas o buscar, la lista
    editable y las recomendaciones para alguien nuevo.
  - "🔬 Cómo funciona por dentro": recomendaciones híbridas para una persona
    del dataset.

Se corren con:  pytest test_app_flujos.py -v

Nota: en los tests desactivamos la API key de TMDb (at.secrets vacío) para
que los pósters no se busquen. Así los tests no dependen de la red ni de
tener una key. La lógica de recomendación es la misma con o sin pósters.
"""
import os
import pickle
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

RUTA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUTA)
os.chdir(RUTA)
APP = os.path.join(RUTA, "app.py")
RUTA_MODELO = os.path.join(RUTA, "modelo", "modelo.pkl")

GODFATHER = 858   # "Godfather, The (1972)" en MovieLens


@pytest.fixture(scope="module")
def ids_usuarios():
    with open(RUTA_MODELO, "rb") as f:
        return set(pickle.load(f)["ratings"]["userId"].unique().tolist())


# ── Helpers ───────────────────────────────────────────────────

def app_fresca(app=APP):
    """Instancia y corre la app desde cero, sin API key de TMDb."""
    at = AppTest.from_file(app, default_timeout=120)
    at.secrets["TMDB_API_KEY"] = ""   # pósters desactivados: tests sin red
    at.run()
    assert not at.exception, f"La app lanzó una excepción al cargar: {at.exception}"
    return at


def selector(at, key):
    for s in at.selectbox:
        if s.key == key:
            return s
    return None


def keys_de_tarjetas(at):
    """Keys de los selectores de puntaje de las tarjetas mostradas."""
    return [s.key for s in at.selectbox if str(s.key).startswith("sem_punt_")]


def mid_de_key(key):
    return int(str(key).split("_")[-1])


def puntuar(at, key, valor):
    selector(at, key).set_value(valor).run()
    assert not at.exception


def texto_markdown(at):
    return " ".join(str(m.value) for m in at.markdown)


def carrito(at):
    return at.session_state["carrito_semillas"]


# ── Carga base ────────────────────────────────────────────────

def test_carga_inicial_sin_excepcion():
    at = app_fresca()
    assert any("¿Qué película veo?" in str(t.value) for t in at.title)


# ── Pestaña "Recomendame películas" ───────────────────────────

def test_arranca_con_las_mas_vistas():
    at = app_fresca()
    tarjetas = keys_de_tarjetas(at)
    assert len(tarjetas) == 12, f"Se esperaban 12 películas para puntuar, hay {len(tarjetas)}"
    # las más vistas del catálogo son conocidas: Inception está en el subconjunto
    assert "Inception (2010)" in texto_markdown(at)
    # los títulos se muestran con el artículo adelante, no como en MovieLens
    assert "Matrix, The" not in texto_markdown(at)


def test_puntuar_agrega_a_la_lista():
    at = app_fresca()
    key = keys_de_tarjetas(at)[0]
    puntuar(at, key, "5")
    assert carrito(at).get(mid_de_key(key)) == 5


def test_busqueda_conserva_lo_puntuado_y_encuentra():
    at = app_fresca()
    key = keys_de_tarjetas(at)[0]
    mid = mid_de_key(key)
    puntuar(at, key, "4")

    at.text_input(key="busqueda_semillas").set_value("Godfather").run()
    assert not at.exception
    assert "The Godfather (1972)" in texto_markdown(at)
    assert carrito(at).get(mid) == 4, "Se perdió el puntaje al buscar"


def test_puntuar_desde_la_busqueda_suma_a_la_lista():
    at = app_fresca()
    key_pop = keys_de_tarjetas(at)[0]
    puntuar(at, key_pop, "5")

    at.text_input(key="busqueda_semillas").set_value("Godfather").run()
    puntuar(at, f"sem_punt_{GODFATHER}", "4")
    assert carrito(at).get(mid_de_key(key_pop)) == 5
    assert carrito(at).get(GODFATHER) == 4


def test_sacar_de_la_lista():
    at = app_fresca()
    key = keys_de_tarjetas(at)[0]
    mid = mid_de_key(key)
    puntuar(at, key, "5")
    assert len(carrito(at)) == 1

    at.button(key=f"quitar_{mid}").click().run()
    assert not at.exception
    assert mid not in carrito(at)
    # el selector de esa película vuelve a "No la vi"
    assert selector(at, key).value == "No puntuar"


def test_menos_de_3_avisa_y_no_recomienda():
    at = app_fresca()
    tarjetas = keys_de_tarjetas(at)
    puntuar(at, tarjetas[0], "5")
    puntuar(at, tarjetas[1], "4")
    assert any("Te falta 1" in str(i.value) for i in at.info)

    at.button(key="btn_nuevo").click().run()
    assert not at.exception
    assert any("al menos 3" in str(w.value) for w in at.warning)
    assert "resultado_nuevo" not in at.session_state


def test_3_o_mas_recomienda_con_explicacion():
    at = app_fresca()
    tarjetas = keys_de_tarjetas(at)
    for key, val in zip(tarjetas[:3], ["5", "4", "3"]):
        puntuar(at, key, val)
    assert any("Listo" in str(s.value) for s in at.success)

    at.button(key="btn_nuevo").click().run()
    assert not at.exception
    recomendaciones = at.session_state["resultado_nuevo"]["recomendaciones"]
    assert len(recomendaciones) == 10
    # no recomienda las que ya puntuaste
    assert not set(recomendaciones["movieId"]) & set(carrito(at))
    # ni las otras que tuvo en pantalla para puntuar
    assert not set(recomendaciones["movieId"]) & {mid_de_key(k) for k in tarjetas}
    assert any("Te recomendamos" in s.value for s in at.subheader)
    assert [c for c in at.caption if "también les gusta" in str(c.value)], "Faltan los 'por qué'"


def test_busqueda_sin_resultados_avisa():
    at = app_fresca()
    at.text_input(key="busqueda_semillas").set_value("zzqqxx").run()
    assert not at.exception
    assert any("No encontré" in str(i.value) for i in at.info)


def test_empezar_de_nuevo_borra_todo():
    at = app_fresca()
    tarjetas = keys_de_tarjetas(at)
    for key in tarjetas[:3]:
        puntuar(at, key, "5")
    at.button(key="btn_nuevo").click().run()
    assert "resultado_nuevo" in at.session_state

    at.button(key="btn_reset").click().run()
    assert not at.exception
    assert len(carrito(at)) == 0
    assert "resultado_nuevo" not in at.session_state
    assert all(selector(at, k).value == "No puntuar" for k in keys_de_tarjetas(at))


# ── Pestaña "Cómo funciona por dentro" ────────────────────────

def test_usuario_del_dataset_recomienda():
    at = app_fresca()
    at.button(key="btn_existente").click().run()
    assert not at.exception
    assert any("Recomendaciones para el usuario" in s.value for s in at.subheader)
    assert [c for c in at.caption if "también les gusta" in str(c.value)]
    recomendaciones = at.session_state["resultado_existente"]["recomendaciones"]
    with open(RUTA_MODELO, "rb") as f:
        ratings = pickle.load(f)["ratings"]
    vistas = set(ratings.loc[ratings["userId"] == at.session_state["user_id"], "movieId"])
    assert not set(recomendaciones["movieId"]) & vistas


def test_las_recomendaciones_sobreviven_a_mover_los_pesos():
    at = app_fresca()
    at.button(key="btn_existente").click().run()
    at.slider(key="peso_svd").set_value(1.0).run()
    assert not at.exception
    assert "resultado_existente" in at.session_state, "Las recomendaciones desaparecieron tras un rerun"


def test_pesos_en_cero_no_rompen():
    at = app_fresca()
    for key in ("peso_svd", "peso_generos", "peso_popularidad"):
        at.slider(key=key).set_value(0.0).run()
    assert any("todo en 0" in str(w.value) for w in at.warning)
    at.button(key="btn_existente").click().run()
    assert not at.exception
    assert "resultado_existente" in at.session_state


def test_usuario_al_azar(ids_usuarios):
    at = app_fresca()
    at.button(key="btn_azar").click().run()
    assert not at.exception
    assert at.session_state["user_id"] in ids_usuarios


# ── Sin modelo ────────────────────────────────────────────────

def test_sin_modelo_explica_como_generarlo(tmp_path):
    shutil.copy(APP, tmp_path)
    shutil.copy(os.path.join(RUTA, "recomendador.py"), tmp_path)
    at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=60)
    at.secrets["TMDB_API_KEY"] = ""
    at.run()
    assert not at.exception
    assert any("entrenar.bat" in str(e.value) for e in at.error)


# ── Modelo chico inventado: géneros raros y sin tmdbId ────────

def test_modelo_sin_tmdb_ni_imax(tmp_path):
    from recomendador import FactoresSVD, SimilitudGeneros

    shutil.copy(APP, tmp_path)
    shutil.copy(os.path.join(RUTA, "recomendador.py"), tmp_path)
    (tmp_path / "modelo").mkdir()

    rng = np.random.default_rng(0)
    generos = ['Action', 'Comedy', 'Drama', 'IMAX', '(no genres listed)']
    ids_pelis = np.arange(1000, 1030)
    movies = pd.DataFrame({'movieId': ids_pelis,
                           'title': [f'Peli {i} ({1990 + i})' for i in range(30)]})
    for g in generos:
        movies[g] = (rng.random(30) < 0.4).astype('int8')
    usuarios = np.array([7, 42, 99999])
    ratings = pd.DataFrame([(u, m, float(rng.integers(1, 11)) / 2)
                            for u in usuarios for m in ids_pelis if rng.random() < 0.5],
                           columns=['userId', 'movieId', 'rating'])
    k = 3
    modelo = FactoresSVD(3.5, usuarios, ids_pelis, np.zeros(3), np.zeros(30),
                         rng.normal(0, .3, (3, k)), rng.normal(0, .3, (30, k)),
                         escala=(0.5, 5.0))
    obj = {
        'modelo_svd': modelo,
        'similitud_df': SimilitudGeneros(movies['movieId'], movies[generos].to_numpy()),
        'movies': movies, 'ratings': ratings, 'k': k,
    }
    with open(tmp_path / "modelo" / "modelo.pkl", "wb") as f:
        pickle.dump(obj, f)

    at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=60)
    at.secrets["TMDB_API_KEY"] = ""
    at.run()
    assert not at.exception
    for key in keys_de_tarjetas(at)[:3]:
        puntuar(at, key, "5")
    at.button(key="btn_nuevo").click().run()
    assert not at.exception
    assert "resultado_nuevo" in at.session_state
    # IMAX no se muestra como género
    assert "IMAX" not in texto_markdown(at)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
