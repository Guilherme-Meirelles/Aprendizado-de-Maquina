"""Inferência de REFERÊNCIA por enumeração da distribuição conjunta (força bruta).

Implementação independente de pgmpy, usada nos testes como "cálculo independente"
(enunciado, seção 10): o resultado do pgmpy é comparado com este.
A conjunta tem 155.520 configurações, então a enumeração completa é barata.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import definicao as d


def conjunta() -> np.ndarray:
    """Tensor P(v1,...,v13) com um eixo por variável (ordem d.ORDEM_VARIAVEIS)."""
    ordem = d.ORDEM_VARIAVEIS
    eixo = {v: i for i, v in enumerate(ordem)}
    forma = [len(d.estados(v)) for v in ordem]
    J = np.ones(forma)
    for v in ordem:
        fator = np.ones(forma)
        ps = d.pais(v)
        # fator[..., ] = P(v | pais) broadcast
        tab = np.zeros([len(d.estados(p)) for p in ps] + [len(d.estados(v))])
        for cfg, linha in d.CPTS[v].items():
            idx = tuple(d.estados(p).index(e) for p, e in zip(ps, cfg))
            tab[idx] = linha
        # leva `tab` para o formato broadcast com todos os eixos
        eixos_tab = [eixo[p] for p in ps] + [eixo[v]]
        perm = np.argsort(eixos_tab)
        tab = np.transpose(tab, perm)
        shape = [1] * len(ordem)
        for e in sorted(eixos_tab):
            shape[e] = forma[e]
        fator = tab.reshape(shape)
        J = J * fator
    return J


def consulta(var: str, evidencias: Optional[Dict[str, str]] = None, J: Optional[np.ndarray] = None) -> Dict[str, float]:
    """P(var | evidencias) por soma sobre a conjunta."""
    evidencias = evidencias or {}
    J = conjunta() if J is None else J
    ordem = d.ORDEM_VARIAVEIS
    sl: List = [slice(None)] * len(ordem)
    for v, e in evidencias.items():
        sl[ordem.index(v)] = d.estados(v).index(e)
    sub = J[tuple(sl)]
    # eixos restantes (na ordem original)
    restantes = [v for v in ordem if v not in evidencias]
    ax = restantes.index(var)
    soma_outros = tuple(i for i in range(len(restantes)) if i != ax)
    marg = sub.sum(axis=soma_outros)
    marg = marg / marg.sum()
    return {e: float(p) for e, p in zip(d.estados(var), marg)}
