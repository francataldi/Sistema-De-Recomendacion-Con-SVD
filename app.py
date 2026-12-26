import os
import pickle
import random
import re

import pandas as pd
import requests
import streamlit as st

from recomendador import (
    PESOS_POR_DEFECTO,
    REG_USUARIO_NUEVO,
    anio_de_titulo,
    buscar_peliculas,
    cantidad_de_ratings,
    explicar_recomendacion,
    peliculas_populares,
    recomendar_hibrido,
    recomendar_para_usuario_nuevo,
    titulo_normalizado,
)

# ── Configuración de la página ───────────────────────────────
st.set_page_config(
    page_title="¿Qué película veo?",
    page_icon="🎬",
    layout="centered",
)

RUTA_MODELO = os.path.join(os.path.dirname(__file__), 'modelo', 'modelo.pkl')
MINIMO_SEMILLAS = 3        # cuántas películas hay que puntuar para recomendar
CANTIDAD_POPULARES = 12    # películas que se ofrecen para puntuar de arranque
CANTIDAD_RECOMENDACIONES = 10

if not os.path.exists(RUTA_MODELO):
    st.error(
        "No se encontró el modelo entrenado (`modelo/modelo.pkl`).\n\n"
        "Generalo con `entrenar.bat` y después volvé a lanzar la app."
    )
    st.stop()


# ── Carga del modelo pre-entrenado ───────────────────────────
# La app NO entrena nada: carga el modelo que generó entrenar.py.
# @st.cache_resource hace que el pickle se lea una sola vez.
@st.cache_resource
def cargar_modelo(ruta):
    with open(ruta, 'rb') as f:
        return pickle.load(f)


with st.spinner("Cargando el modelo..."):
    datos = cargar_modelo(RUTA_MODELO)
modelo_svd = datos['modelo_svd']      # factores del SVD ya entrenado
similitud_df = datos['similitud_df']  # similitud coseno de géneros entre películas
movies = datos['movies']              # títulos y géneros
ratings = datos['ratings']            # historial de ratings
PESOS = datos.get('pesos', PESOS_POR_DEFECTO)           # mezcla svd / géneros / popularidad
REG_NUEVO = datos.get('reg_usuario_nuevo', REG_USUARIO_NUEVO)
K_FACTORES = datos['k']               # cantidad de factores latentes del SVD
NOMBRE_DATASET = datos.get('nombre_dataset', 'MovieLens 32M')
LINK_DATASET = datos.get('link_dataset', 'https://grouplens.org/datasets/movielens/32m/')
ANIO_MAX = int(pd.to_numeric(movies['title'].map(anio_de_titulo), errors='coerce').max())


@st.cache_resource
def popularidad_de(ruta):
    """Cantidad de ratings por película: es un ingrediente de la mezcla y además desempata."""
    return cantidad_de_ratings(ratings)


@st.cache_resource
def mas_vistas_de(ruta, n):
    """Las películas que más gente puntuó: las que alguien tiene más chances de conocer."""
    return peliculas_populares(ratings, movies, n=n,
                               min_ratings=datos.get('min_ratings_populares', 1),
                               orden='cantidad')


POPULARIDAD = popularidad_de(RUTA_MODELO)


# ── Pósters vía API de TMDb ──────────────────────────────────
# La API key NUNCA va en el código: se lee de st.secrets, que Streamlit
# toma de .streamlit/secrets.toml en local (ignorado por git) o del panel
# de Secrets en Streamlit Cloud. Sin key, la app funciona sin pósters.

def obtener_api_key_tmdb():
    try:
        return st.secrets["TMDB_API_KEY"] or None
    except Exception:
        # sin secrets.toml o sin la key: modo sin pósters, no es un error
        return None


def limpiar_titulo(titulo):
    """
    Convierte un título de MovieLens en (título limpio, año) para buscarlo
    en TMDb. Ej: "Shawshank Redemption, The (1994)" -> ("The Shawshank
    Redemption", 1994).
    """
    m = re.search(r'\((\d{4})\)\s*$', titulo)
    anio = int(m.group(1)) if m else None
    return titulo_normalizado(titulo), anio


class TMDbNoRespondio(Exception):
    """Falla de red o de la API: no se cachea, se reintenta la próxima."""


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _poster_tmdb(titulo, api_key, tmdb_id=None):
    """
    Pide el póster a TMDb. Con tmdb_id (MovieLens lo trae para casi todas
    las películas) va directo a la película exacta; sin él busca por título
    y año. Devuelve la URL o None si TMDb no tiene póster. Si la request
    falla lanza TMDbNoRespondio: st.cache_data no guarda excepciones, así
    que un corte de red no deja la película sin póster por 24 horas.
    """
    try:
        if tmdb_id:
            r = requests.get(f'https://api.themoviedb.org/3/movie/{int(tmdb_id)}',
                             params={'api_key': api_key}, timeout=5)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            poster = r.json().get('poster_path')
        else:
            query, anio = limpiar_titulo(titulo)
            params = {'api_key': api_key, 'query': query}
            if anio:
                params['year'] = anio
            r = requests.get('https://api.themoviedb.org/3/search/movie',
                             params=params, timeout=5)
            r.raise_for_status()
            resultados = r.json().get('results', [])
            poster = resultados[0].get('poster_path') if resultados else None
    except (requests.RequestException, ValueError) as e:
        raise TMDbNoRespondio(str(e)) from e
    return f"https://image.tmdb.org/t/p/w342{poster}" if poster else None


def buscar_poster(titulo, api_key, tmdb_id=None):
    """
    URL del póster de una película, o None si no hay key, TMDb no la tiene
    o la request falla (nunca tira excepción: los pósters son un plus
    visual). El caché de 24 h de _poster_tmdb evita repetir llamadas.
    """
    if not api_key:
        return None
    try:
        return _poster_tmdb(titulo, api_key, tmdb_id)
    except TMDbNoRespondio:
        return None


API_KEY_TMDB = obtener_api_key_tmdb()


# ── Cómo se muestra cada película ────────────────────────────
# Un color fijo por género (los badges de Streamlit tienen una paleta
# limitada, así que algunos géneros comparten color, pero cada género
# tiene SIEMPRE el mismo) y su nombre en castellano.
GENEROS = {
    'Action': ('Acción', 'red'),          'Adventure': ('Aventura', 'orange'),
    'Animation': ('Animación', 'violet'), 'Children': ('Infantil', 'green'),
    'Comedy': ('Comedia', 'orange'),      'Crime': ('Policial', 'gray'),
    'Documentary': ('Documental', 'gray'), 'Drama': ('Drama', 'blue'),
    'Fantasy': ('Fantasía', 'violet'),    'Film-Noir': ('Cine negro', 'gray'),
    'Horror': ('Terror', 'red'),          'Musical': ('Musical', 'green'),
    'Mystery': ('Misterio', 'blue'),      'Romance': ('Romance', 'red'),
    'Sci-Fi': ('Ciencia ficción', 'blue'), 'Thriller': ('Suspenso', 'orange'),
    'War': ('Bélica', 'gray'),            'Western': ('Western', 'orange'),
}
# columnas de género que usa el modelo (IMAX y "sin género" también están,
# pero no son géneros que a alguien le digan algo, así que no se muestran)
GENERO_COLS = [c for c in movies.columns if c in GENEROS]

generos_por_id = movies.set_index('movieId')[GENERO_COLS]
titulo_de = movies.set_index('movieId')['title']
tmdb_de = (movies.set_index('movieId')['tmdbId'].dropna().to_dict()
           if 'tmdbId' in movies.columns else {})


def titulo_lindo(titulo):
    """'Matrix, The (1999)' -> 'The Matrix (1999)'."""
    anio = anio_de_titulo(titulo)
    limpio = titulo_normalizado(titulo)
    return f"{limpio} ({anio})" if anio else limpio


def estrellas(rating):
    """4.0 -> '4★', 4.5 -> '4,5★' (MovieLens 32M tiene medias estrellas)."""
    return f"{float(rating):g}".replace('.', ',') + "★"


def posters_de(peliculas):
    """Pósters de un DataFrame de películas, como dict movieId -> URL."""
    if not API_KEY_TMDB:
        return {}
    with st.spinner("Buscando pósters..."):
        return {
            fila['movieId']: buscar_poster(fila['title'], API_KEY_TMDB,
                                           tmdb_de.get(fila['movieId']))
            for _, fila in peliculas.iterrows()
        }


def badges_de_generos(movieId):
    """Markdown con un badge de color por género de la película."""
    if movieId not in generos_por_id.index:
        return ""
    fila = generos_por_id.loc[movieId]
    return " ".join(f":{GENEROS[g][1]}-badge[{GENEROS[g][0]}]"
                    for g in GENERO_COLS if fila[g] == 1)


PLACEHOLDER_POSTER = """
<div style="aspect-ratio:2/3; display:flex; align-items:center;
            justify-content:center; background:rgba(128,128,128,0.15);
            border-radius:8px; font-size:2.5rem;">🎬</div>
"""


def mostrar_poster(url):
    if url:
        st.image(url, width='stretch')
    else:
        st.markdown(PLACEHOLDER_POSTER, unsafe_allow_html=True)


def perfil_de_generos(ratings_usuario):
    """
    Puntaje promedio que se le dio a cada género, según un historial (o las
    películas que puntuó un usuario nuevo). Devuelve una Series
    género -> promedio, o None si no hay nada que graficar.
    """
    ids = generos_por_id.index.intersection(ratings_usuario.index)
    if len(ids) == 0:
        return None
    generos_vistos = generos_por_id.loc[ids]
    promedios = {}
    for g in GENERO_COLS:
        ids_genero = generos_vistos.index[generos_vistos[g] == 1]
        if len(ids_genero) > 0:
            promedios[GENEROS[g][0]] = ratings_usuario.loc[ids_genero].mean()
    if not promedios:
        return None
    return pd.Series(promedios).sort_values(ascending=False)


def mostrar_perfil_de_generos(ratings_usuario, titulo_expander):
    perfil = perfil_de_generos(ratings_usuario)
    if perfil is None:
        return
    with st.expander(titulo_expander):
        st.caption("Puntaje promedio por género. Con esto el sistema sabe qué tipo de películas buscar.")
        st.bar_chart(
            perfil, horizontal=True,
            height=max(220, 26 * len(perfil)),
            x_label="Puntaje promedio (de 1 a 5)", y_label="",
        )


def explicaciones_para(recomendaciones, ratings_usuario):
    """
    Texto de 'por qué te recomiendo esto' para cada película recomendada: con
    explicar_recomendacion() se busca, entre las que la persona puntuó bien,
    la que más se le parece. Devuelve un dict movieId -> texto.
    """
    textos = {}
    for m in recomendaciones['movieId']:
        exp = explicar_recomendacion(modelo_svd, similitud_df, ratings_usuario, m)
        if exp is not None:
            textos[m] = f"A quienes les gustó **{titulo_lindo(titulo_de[exp[0]])}** también les gusta esta"
    return textos


def mostrar_recomendaciones(resultado, con_puntaje=False):
    recomendaciones = resultado['recomendaciones']
    explicaciones = resultado['explicaciones']
    st.subheader(resultado['titulo'])
    st.markdown(resultado['subtitulo'])

    # todos los pósters primero (con caché: solo la primera vez por
    # película se le pide de verdad a TMDb)
    posters = posters_de(recomendaciones)

    POR_FILA = 5
    filas = list(recomendaciones.reset_index(drop=True).iterrows())
    for inicio in range(0, len(filas), POR_FILA):
        columnas = st.columns(POR_FILA)
        for col, (puesto, fila) in zip(columnas, filas[inicio:inicio + POR_FILA]):
            with col:
                mostrar_poster(posters.get(fila['movieId']))
                st.markdown(f"**{puesto + 1}. {titulo_lindo(fila['title'])}**")
                badges = badges_de_generos(fila['movieId'])
                if badges:
                    st.markdown(badges)
                if con_puntaje:
                    st.progress(min(max(float(fila['score_final']), 0.0), 1.0),
                                text=f"Puntaje {fila['score_final']:.2f}")
                if fila['movieId'] in explicaciones:
                    st.caption(explicaciones[fila['movieId']])


# ── Puntuar películas (usuario nuevo) ────────────────────────
# Las opciones guardan el número (lo que usa el modelo) y se muestran con
# palabras, que se entienden sin pensar en escalas.
OPCIONES_PUNTAJE = ['No puntuar', '1', '2', '3', '4', '5']
ETIQUETAS_PUNTAJE = {
    'No puntuar': 'No la vi',
    '1': '😖 Malísima',
    '2': '😕 Floja',
    '3': '🙂 Está bien',
    '4': '😀 Muy buena',
    '5': '🤩 Excelente',
}


def quitar_del_carrito(movieId):
    """
    Callback del botón 'Sacar': saca la película de la lista y vuelve su
    selector a 'No la vi'. Va en un callback (corre ANTES del rerun) para
    poder cambiar el estado del widget sin que Streamlit se queje.
    """
    st.session_state['carrito_semillas'].pop(movieId, None)
    clave = f"sem_punt_{movieId}"
    if clave in st.session_state:
        st.session_state[clave] = 'No puntuar'


def empezar_de_nuevo():
    """Borra todo lo que puntuó el usuario nuevo y sus recomendaciones."""
    for clave in list(st.session_state.keys()):
        if (clave in ('carrito_semillas', 'resultado_nuevo', 'busqueda_semillas')
                or str(clave).startswith(('sem_punt_', 'quitar_'))):
            del st.session_state[clave]


def mostrar_tarjetas_puntuables(peliculas):
    """
    Muestra películas como tarjetas (póster + título + géneros) con un
    selector debajo para decir qué te pareció. La lista de puntuadas en
    st.session_state es la fuente de verdad: el selector arranca desde ahí y
    la actualiza en cada rerun, así un puntaje no se pierde aunque la
    película deje de mostrarse (por ejemplo, al buscar otra cosa).
    """
    carrito = st.session_state['carrito_semillas']
    posters = posters_de(peliculas)

    POR_FILA = 4
    filas = list(peliculas.iterrows())
    for inicio in range(0, len(filas), POR_FILA):
        columnas = st.columns(POR_FILA)
        for col, (_, fila) in zip(columnas, filas[inicio:inicio + POR_FILA]):
            mid = int(fila['movieId'])
            clave = f"sem_punt_{mid}"
            # el selector arranca desde la lista la primera vez que aparece
            # (después manda su propio estado)
            if clave not in st.session_state:
                st.session_state[clave] = str(carrito[mid]) if mid in carrito else 'No puntuar'
            with col:
                mostrar_poster(posters.get(fila['movieId']))
                st.markdown(f"**{titulo_lindo(fila['title'])}**")
                valor = st.selectbox(
                    "¿Qué te pareció?", options=OPCIONES_PUNTAJE, key=clave,
                    format_func=ETIQUETAS_PUNTAJE.get,
                )
                if valor == 'No puntuar':
                    carrito.pop(mid, None)
                else:
                    carrito[mid] = int(valor)


# ── Interfaz ─────────────────────────────────────────────────

st.title("🎬 ¿Qué película veo?")
st.markdown(
    "Contanos qué te parecieron algunas películas que ya viste "
    "y te recomendamos otras que te pueden gustar."
)

tab_nuevo, tab_existente = st.tabs(["🍿 Recomendame películas", "🔬 Cómo funciona por dentro"])

with tab_nuevo:
    # ── Usuario nuevo (cold start) ───────────────────────────
    # El SVD no tiene un vector de gustos para alguien que no estaba en el
    # entrenamiento, así que le pedimos que puntúe algunas películas
    # ("semillas"), le estimamos ese vector en el momento y recomendamos con
    # la misma mezcla que para cualquiera (ver recomendar_para_usuario_nuevo).
    if 'carrito_semillas' not in st.session_state:
        st.session_state['carrito_semillas'] = {}
    carrito = st.session_state['carrito_semillas']

    st.markdown(f"#### 1. Puntuá al menos {MINIMO_SEMILLAS} películas que hayas visto")

    query = st.text_input(
        "🔎 ¿No ves ninguna que conozcas? Buscala por su nombre",
        placeholder="Por ejemplo: Toy Story, Titanic, Batman…",
        key="busqueda_semillas",
    )
    if query.strip():
        resultados = buscar_peliculas(movies, query, n=12)
        if resultados.empty:
            st.info(
                f"No encontré películas con «{query}». Probá escribirla en inglés "
                f"o con otras palabras (hay películas hasta {ANIO_MAX})."
            )
        else:
            st.caption("Esto es lo que encontré. Elegí qué te pareció cada una que hayas visto:")
            mostrar_tarjetas_puntuables(resultados)
    else:
        st.caption("Estas son las películas más vistas. Si viste alguna, elegí qué te pareció:")
        mostrar_tarjetas_puntuables(mas_vistas_de(RUTA_MODELO, CANTIDAD_POPULARES))

    # ── La lista de lo que ya puntuó (venga de donde venga) ──
    st.markdown("#### 2. Tus películas")
    faltan = MINIMO_SEMILLAS - len(carrito)
    if not carrito:
        st.caption("Todavía no puntuaste ninguna.")
    else:
        for mid in list(carrito.keys()):
            c1, c2, c3 = st.columns([6, 3, 2], vertical_alignment='center')
            c1.write(titulo_lindo(titulo_de[mid]))
            c2.write(ETIQUETAS_PUNTAJE[str(carrito[mid])])
            c3.button("❌ Sacar", key=f"quitar_{mid}",
                      on_click=quitar_del_carrito, args=(mid,))
    if faltan > 0:
        st.info(f"Puntuaste {len(carrito)} de {MINIMO_SEMILLAS}. "
                f"Te falta{'n' if faltan > 1 else ''} {faltan}.")
    else:
        st.success("¡Listo! Ya podés pedir tus recomendaciones.")

    st.markdown("#### 3. Pedí tus recomendaciones")
    c_pedir, c_borrar = st.columns([3, 1])
    pedir = c_pedir.button("🍿 Recomendame películas", type="primary",
                           width='stretch', key="btn_nuevo")
    c_borrar.button("🔄 Empezar de nuevo", width='stretch', key="btn_reset",
                    on_click=empezar_de_nuevo)

    if pedir:
        if len(carrito) < MINIMO_SEMILLAS:
            st.warning(f"Puntuá al menos {MINIMO_SEMILLAS} películas para que podamos recomendarte algo.")
        else:
            semillas = dict(carrito)
            # las más vistas ya se las mostramos en el paso 1: si no las
            # puntuó es que no las vio o no le interesaron, así que usamos los
            # 10 lugares para películas que todavía no tuvo en pantalla
            ya_en_pantalla = mas_vistas_de(RUTA_MODELO, CANTIDAD_POPULARES)['movieId']
            recomendaciones = recomendar_para_usuario_nuevo(
                modelo_svd, similitud_df, movies, semillas, POPULARIDAD,
                pesos=PESOS, reg=REG_NUEVO, n=CANTIDAD_RECOMENDACIONES,
                excluir=ya_en_pantalla,
            )
            # se guarda en session_state para que sobreviva a los reruns
            # (cada interacción con un widget vuelve a correr todo el script)
            st.session_state['resultado_nuevo'] = {
                'recomendaciones': recomendaciones,
                'titulo': "🍿 Te recomendamos estas películas",
                'subtitulo': "Están ordenadas de la que más te puede gustar a la que menos.",
                'explicaciones': explicaciones_para(recomendaciones, pd.Series(semillas, dtype=float)),
            }

    if 'resultado_nuevo' in st.session_state:
        st.divider()
        mostrar_recomendaciones(st.session_state['resultado_nuevo'])

    if carrito:
        mostrar_perfil_de_generos(pd.Series(carrito), "📊 Qué géneros te gustan, según lo que puntuaste")

with tab_existente:
    # ── Usuario del dataset: el modelo híbrido completo ──────
    st.markdown(
        "Cada película recibe un puntaje que mezcla tres cosas:\n\n"
        "1. **Gustos parecidos (SVD):** qué tanto les gustó a personas que puntúan parecido a vos.\n"
        "2. **Géneros:** qué tanto se parece a lo que ya puntuaste.\n"
        "3. **Popularidad:** cuánta gente la vio. Sin esto, el sistema recomienda joyitas "
        "que casi nadie conoce.\n\n"
        "Acá podés elegir a una persona real de los datos (son anónimas, solo tienen un "
        "número) y ver qué le recomendaría el sistema."
    )

    ids_usuarios = sorted(ratings['userId'].unique().tolist())
    if 'user_id' not in st.session_state:
        st.session_state['user_id'] = ids_usuarios[0]

    def usuario_al_azar():
        st.session_state['user_id'] = random.choice(ids_usuarios)

    c_id, c_azar = st.columns([3, 1], vertical_alignment='bottom')
    with c_id:
        userId = st.selectbox(
            label=f"Persona del dataset (hay {len(ids_usuarios):,} para elegir)".replace(',', '.'),
            options=ids_usuarios, key='user_id',
            format_func=lambda u: f"Usuario {u}",
        )
    with c_azar:
        st.button("🎲 Al azar", key="btn_azar", on_click=usuario_al_azar, width='stretch')

    vistas_usuario = ratings[ratings['userId'] == userId]
    with st.expander(f"🎞️ Las {len(vistas_usuario)} películas que puntuó el usuario {userId}"):
        titulos_vistos = (
            vistas_usuario
            .merge(movies[['movieId', 'title']], on='movieId')
            .sort_values('rating', ascending=False)
            .assign(title=lambda d: d['title'].map(titulo_lindo))
        )
        st.dataframe(
            titulos_vistos[['title', 'rating']].rename(
                columns={'title': 'Película', 'rating': 'Puntaje (de 0,5 a 5)'}
            ),
            hide_index=True, width='stretch',
        )
    mostrar_perfil_de_generos(
        vistas_usuario.set_index('movieId')['rating'],
        f"📊 Qué géneros le gustan al usuario {userId}",
    )

    with st.expander("⚙️ Opciones avanzadas"):
        st.caption(
            f"Cuánto pesa cada cosa en el puntaje. Los valores de arranque ({PESOS['svd']:.1f} / "
            f"{PESOS['generos']:.1f} / {PESOS['popularidad']:.1f}) son los que mejor ordenaron las "
            "recomendaciones en datos que el modelo no vio. Si los cambiás se reparten para que sumen 100%."
        )
        pesos_elegidos = {
            'svd': st.slider("Gustos parecidos (SVD)", 0.0, 1.0, float(PESOS['svd']), 0.1, key='peso_svd',
                             help=f"Un SVD con {K_FACTORES} factores."),
            'generos': st.slider("Géneros", 0.0, 1.0, float(PESOS['generos']), 0.1, key='peso_generos'),
            'popularidad': st.slider("Popularidad", 0.0, 1.0, float(PESOS['popularidad']), 0.1,
                                     key='peso_popularidad'),
        }
        if sum(pesos_elegidos.values()) == 0:
            st.warning("Con todo en 0 no hay con qué ordenar: uso los valores de arranque.")
            pesos_elegidos = dict(PESOS)
        n_recomendaciones = st.number_input(
            "Cantidad de recomendaciones", min_value=5, max_value=20,
            value=CANTIDAD_RECOMENDACIONES, step=5, key='n_recomendaciones',
        )

    if st.button("🔍 Ver sus recomendaciones", type="primary", width='stretch', key="btn_existente"):
        historial = vistas_usuario.set_index('movieId')['rating']
        recomendaciones = recomendar_hibrido(
            modelo_svd, similitud_df, movies, historial, userId, POPULARIDAD,
            pesos=pesos_elegidos, n=n_recomendaciones,
        )
        if recomendaciones is None:
            st.error(f"El usuario {userId} no tiene películas puntuadas.")
        else:
            st.session_state['resultado_existente'] = {
                'recomendaciones': recomendaciones,
                'titulo': f"Recomendaciones para el usuario {userId}",
                'subtitulo': "Pesos: " + " · ".join(
                    f"{nombre} {round(100 * pesos_elegidos[k] / sum(pesos_elegidos.values()))}%"
                    for k, nombre in [('svd', 'gustos parecidos'), ('generos', 'géneros'),
                                      ('popularidad', 'popularidad')]),
                'explicaciones': explicaciones_para(recomendaciones, historial),
            }

    if 'resultado_existente' in st.session_state:
        mostrar_recomendaciones(st.session_state['resultado_existente'], con_puntaje=True)

st.divider()
st.caption(
    "Proyecto de portafolio · Licenciatura en Ciencias de Datos · UBA · "
    f"Datos: [{NOMBRE_DATASET}]({LINK_DATASET}) (GroupLens, University of Minnesota) · "
    "Pósters: [TMDb](https://www.themoviedb.org/). Esta app usa la API de TMDb, "
    "pero TMDb no la avala ni la certifica."
)
