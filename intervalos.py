"""
Intervalos de confianza de las métricas del README. No toca modelo.pkl.

Repite la medición de test de entrenar.py con lo ya elegido (k, pesos y
regularización salen de metricas.json) y guarda el valor de cada persona:

- bootstrap por persona de cada métrica y de su diferencia, pareada, con
  recomendar lo más visto;
- la misma medición con otras semillas del SVD y, para personas nuevas, con
  otros grupos de personas.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import entrenar as e

REPS = 2000


class Grabador(e.Medidor):
    """Un Medidor que además queda anotado, para poder leer los valores por persona."""
    creados = []

    def __init__(self, ids):
        super().__init__(ids)
        Grabador.creados.append(self)


def ic(valores):
    return [float(x) for x in np.percentile(valores, [2.5, 97.5])]


def resumir(acum, referencia, rng):
    """Media e intervalo por modelo, y diferencia pareada contra `referencia`."""
    n = len(acum[referencia]['ndcg'])
    pesos = rng.multinomial(n, np.full(n, 1 / n), size=REPS) / n
    nombres = {'p': 'Precision@10', 'r': 'Recall@10', 'ndcg': 'NDCG@10'}
    salida = {'personas': n}
    for modelo, a in acum.items():
        fila = {}
        for corto, largo in nombres.items():
            x, ref = np.array(a[corto]), np.array(acum[referencia][corto])
            fila[largo] = {'valor': float(x.mean()), 'ic95': ic(pesos @ x)}
            if modelo != referencia:
                fila[largo]['dif_vs_popularidad'] = {'valor': float((x - ref).mean()), 'ic95': ic(pesos @ (x - ref))}
        salida[modelo] = fila
    return salida


def rmse_por_persona(train, test, modelo, rng):
    """Bootstrap de personas enteras: los ratings de una misma persona no son independientes."""
    mu = train['rating'].mean()
    bu = train.groupby('userId')['rating'].mean() - mu
    bi = train.groupby('movieId')['rating'].mean() - mu
    pred = {
        'media_global': np.full(len(test), mu),
        'media_mas_sesgos': (mu + test['userId'].map(bu).fillna(0) + test['movieId'].map(bi).fillna(0)).clip(0.5, 5.0).to_numpy(),
        'svd': modelo.estimar_pares(test['userId'].to_numpy(), test['movieId'].to_numpy()),
    }
    real = test['rating'].to_numpy()
    codigos, unicos = pd.factorize(test['userId'])
    n = np.bincount(codigos)
    sse = {k: np.bincount(codigos, weights=(real - np.asarray(p)) ** 2) for k, p in pred.items()}
    m = len(unicos)
    pesos = [rng.multinomial(m, np.full(m, 1 / m)) for _ in range(REPS)]
    boot = {k: np.array([np.sqrt(w @ s / (w @ n)) for w in pesos]) for k, s in sse.items()}
    salida = {k: {'valor': float(np.sqrt(s.sum() / n.sum())), 'ic95': ic(boot[k])} for k, s in sse.items()}
    salida['svd']['dif_vs_sesgos'] = {'valor': salida['svd']['valor'] - salida['media_mas_sesgos']['valor'],
                                      'ic95': ic(boot['svd'] - boot['media_mas_sesgos'])}
    return {'personas': m, **salida}


def main():
    aqui = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--datos', default=e.CARPETA_ML32M)
    ap.add_argument('--metricas', default=e.RUTA_METRICAS)
    ap.add_argument('--out', default=os.path.join(aqui, 'modelo', 'intervalos.json'))
    ap.add_argument('--semillas', type=int, default=5)
    ap.add_argument('--max-usuarios', type=int, default=None, help='achica el recorte, solo para probar')
    args = ap.parse_args()
    t0 = time.time()
    e.Medidor = Grabador
    with open(args.metricas, encoding='utf-8') as f:
        met = json.load(f)
    filtro, k, pesos, reg = met['filtro'], met['k'], met['pesos'], met['reg_usuario_nuevo']
    s0 = filtro['semilla']
    rng = np.random.default_rng(0)

    ratings, movies_raw, links = e.cargar(args.datos, desde=int(pd.Timestamp(filtro['desde'], tz='UTC').timestamp()))
    ratings = e.filtrar(ratings, filtro['min_pelicula'], filtro['min_usuario'], args.max_usuarios or filtro['max_usuarios'], s0)
    movies = e.armar_movies(movies_raw, links, ratings['movieId'].unique())
    sim = e.SimilitudGeneros(movies['movieId'], movies[e.GENEROS].to_numpy())
    train, val, test = e.dividir(ratings, semilla=s0)
    tv = pd.concat([train, val], ignore_index=True)
    e.log(f'{len(ratings):,} ratings ({time.time() - t0:.0f} s)')

    comparar = {
        'solo generos': {'svd': 0, 'generos': 1, 'popularidad': 0},
        'solo svd': {'svd': 1, 'generos': 0, 'popularidad': 0},
        'svd 0.7 + generos 0.3': {'svd': 0.7, 'generos': 0.3, 'popularidad': 0},
        'solo popularidad': {'svd': 0, 'generos': 0, 'popularidad': 1},
        'mezcla elegida': pesos,
    }
    out = {'metodo': f'bootstrap por persona, {REPS} repeticiones, intervalo percentil del 95%'}
    otras = []
    for i in range(args.semillas):
        modelo = e.entrenar_svd(tv, k, s0 + i)
        Grabador.creados.clear()
        tabla, _ = e.evaluar_ranking(modelo, sim, tv, test, comparar, semilla=s0)
        if i == 0:
            out['test'] = {'rmse': rmse_por_persona(tv, test, modelo, rng),
                           'ranking': resumir(Grabador.creados[0].acum, 'solo popularidad', rng)}
        t = tabla.set_index('modelo')['NDCG@10']
        otras.append({'semilla': s0 + i, 'rmse_svd': e.rmse_modelo(modelo, test),
                      'NDCG@10 mezcla': float(t['mezcla elegida']), 'NDCG@10 popularidad': float(t['solo popularidad'])})
        e.log(f'  {otras[-1]} ({time.time() - t0:.0f} s)')
    out['test']['otras_semillas_del_svd'] = otras

    # Los otros grupos salen de personas que no se usaron para elegir la regularización.
    grupos = []
    usados = np.random.default_rng(s0).choice(ratings['userId'].unique(), size=min(1000, ratings['userId'].nunique() // 2), replace=False)
    for i in range(args.semillas):
        datos = ratings if i == 0 else ratings[~ratings['userId'].isin(usados)]
        Grabador.creados.clear()
        e.evaluar_usuarios_nuevos(datos, k, sim, pesos, regs=[reg], semilla=s0 + i)
        r = resumir(Grabador.creados[1].acum, 'popularidad', rng)
        if i == 0:
            out['usuarios_nuevos'] = r
        grupos.append({'semilla': s0 + i, 'personas': r['personas'], 'NDCG@10 popularidad': r['popularidad']['NDCG@10']['valor'],
                       'mezcla': r[f'mezcla reg={reg:g}']['NDCG@10']})
        e.log(f'  {grupos[-1]} ({time.time() - t0:.0f} s)')
    out['usuarios_nuevos']['otros_grupos'] = grupos

    if args.max_usuarios is None:
        for nombre, nuevo, publicado in (
            ('RMSE del SVD', out['test']['rmse']['svd']['valor'], met['test']['rmse_svd']),
            ('NDCG de la mezcla', out['test']['ranking']['mezcla elegida']['NDCG@10']['valor'],
             next(r['NDCG@10'] for r in met['test']['ranking'] if r['modelo'] == 'mezcla elegida')),
            ('NDCG en personas nuevas', out['usuarios_nuevos'][f'mezcla reg={reg:g}']['NDCG@10']['valor'],
             next(r['NDCG@10'] for r in met['usuarios_nuevos']['test'] if r['modelo'].startswith('mezcla'))),
        ):
            e.log(f"{nombre}: {nuevo:.6f}, publicado {publicado:.6f} -> {'coincide' if abs(nuevo - publicado) < 1e-4 else 'NO COINCIDE'}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    os.replace(args.out + '.tmp', args.out)
    e.log(json.dumps(out, ensure_ascii=False, indent=1))
    e.log(f'Listo en {(time.time() - t0) / 60:.1f} minutos')


if __name__ == '__main__':
    main()
