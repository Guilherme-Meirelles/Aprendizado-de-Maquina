"""Construção do objeto pgmpy a partir da especificação manual (definicao.py)."""
from __future__ import annotations

from typing import Dict, Optional

from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import DiscreteBayesianNetwork

from . import definicao as d


def cpd_de_linhas(var: str, linhas: d.Linhas, pais_: Optional[list] = None) -> TabularCPD:
    """Converte {config_pais: [probs]} em TabularCPD (colunas = produto cartesiano dos pais)."""
    pais_ = d.pais(var) if pais_ is None else pais_
    cfgs = d.configuracoes_pais(var) if pais_ == d.pais(var) else None
    if cfgs is None:
        import itertools
        cfgs = list(itertools.product(*[d.estados(p) for p in pais_]))
    k = len(d.estados(var))
    # values[i][j] = P(estado i | configuração j)
    values = [[linhas[cfg][i] for cfg in cfgs] for i in range(k)]
    state_names = {var: d.estados(var)}
    for p in pais_:
        state_names[p] = d.estados(p)
    return TabularCPD(
        variable=var,
        variable_card=k,
        values=values,
        evidence=pais_ or None,
        evidence_card=[len(d.estados(p)) for p in pais_] or None,
        state_names=state_names,
    )


def construir_rede() -> DiscreteBayesianNetwork:
    """Cria e valida a rede bayesiana (DAG + CPTs)."""
    modelo = DiscreteBayesianNetwork()
    modelo.add_nodes_from(d.ORDEM_VARIAVEIS)
    modelo.add_edges_from(d.ARESTAS)
    modelo.add_cpds(*[cpd_de_linhas(v, d.CPTS[v]) for v in d.ORDEM_VARIAVEIS])
    modelo.check_model()
    return modelo
