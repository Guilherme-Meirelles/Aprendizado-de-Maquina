"""Validadores genéricos (independentes de pgmpy) para estrutura e CPTs.

Operam sobre estruturas simples, de modo que possam ser aplicados à especificação
em Python, ao modelo.json carregado ou a versões deliberadamente corrompidas
(casos inválidos dos testes). Cada função devolve uma LISTA de problemas
(vazia = válido); `exigir` converte lista não vazia em exceção.
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Sequence, Tuple

import networkx as nx

TOLERANCIA_SOMA = 1e-6
MIN_VARIAVEIS = 10


class ErroModelo(ValueError):
    """Erro genérico de especificação ou uso do modelo."""


def exigir(problemas: Sequence[str]) -> None:
    if problemas:
        raise ErroModelo("; ".join(problemas))


def validar_estrutura(estados_por_var: Dict[str, List[str]], arestas: Sequence[Tuple[str, str]],
                      minimo_variaveis: int = MIN_VARIAVEIS) -> List[str]:
    erros: List[str] = []
    if len(estados_por_var) < minimo_variaveis:
        erros.append(f"mínimo de {minimo_variaveis} variáveis; há {len(estados_por_var)}")
    for v, est in estados_por_var.items():
        if len(est) < 2:
            erros.append(f"variável {v} precisa de ao menos 2 estados")
        if len(set(est)) != len(est):
            erros.append(f"estados duplicados em {v}")
    vistos = set()
    for p, f in arestas:
        if p not in estados_por_var or f not in estados_por_var:
            erros.append(f"aresta {p}->{f} referencia variável inexistente")
        if p == f:
            erros.append(f"auto-laço em {p}")
        if (p, f) in vistos:
            erros.append(f"aresta duplicada {p}->{f}")
        vistos.add((p, f))
    g = nx.DiGraph()
    g.add_nodes_from(estados_por_var)
    g.add_edges_from((p, f) for p, f in arestas if p in estados_por_var and f in estados_por_var)
    if not nx.is_directed_acyclic_graph(g):
        erros.append("o grafo contém ciclo (não é um DAG)")
    isolados = [n for n in g.nodes if g.degree(n) == 0]
    if isolados:
        erros.append(f"variáveis isoladas: {isolados}")
    return erros


def validar_cpts(estados_por_var: Dict[str, List[str]], pais_por_var: Dict[str, List[str]],
                 cpts: Dict[str, Dict[Tuple[str, ...], List[float]]],
                 tolerancia: float = TOLERANCIA_SOMA) -> List[str]:
    erros: List[str] = []
    for v, est in estados_por_var.items():
        if v not in cpts:
            erros.append(f"CPT ausente para {v}")
            continue
        ps = pais_por_var.get(v, [])
        esperado = set(itertools.product(*[estados_por_var[p] for p in ps]))
        obtido = set(cpts[v].keys())
        faltam = esperado - obtido
        sobram = obtido - esperado
        if faltam:
            erros.append(f"CPT de {v}: {len(faltam)} configuração(ões) de pais ausente(s)")
        if sobram:
            erros.append(f"CPT de {v}: configurações de pais inválidas {sorted(sobram)[:2]}")
        for cfg, linha in cpts[v].items():
            if len(linha) != len(est):
                erros.append(f"CPT de {v}{cfg}: esperado {len(est)} probabilidades, obtido {len(linha)}")
                continue
            if any((p is None) or p < 0.0 or p > 1.0 for p in linha):
                erros.append(f"CPT de {v}{cfg}: probabilidade fora de [0,1]")
            if abs(sum(linha) - 1.0) > tolerancia:
                erros.append(f"CPT de {v}{cfg}: soma = {sum(linha):.6f} ≠ 1")
    return erros
