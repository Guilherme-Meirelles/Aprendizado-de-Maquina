"""Lê o modelo.json e reconstrói a rede pgmpy SOMENTE a partir dele.

Serve para provar que o modelo.json é consistente e suficiente: o resultado das
consultas feitas com a rede carregada do JSON deve coincidir com o da rede em código.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import DiscreteBayesianNetwork


def _sem_chaves_duplicadas(pares):
    chaves = [k for k, _ in pares]
    if len(chaves) != len(set(chaves)):
        dup = sorted({k for k in chaves if chaves.count(k) > 1})
        raise ValueError(f"chaves duplicadas no JSON: {dup}")
    return dict(pares)


def ler_json(caminho: Path | str) -> Dict[str, Any]:
    with open(caminho, encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=_sem_chaves_duplicadas)


def extrair_especificacao(modelo: Dict[str, Any]) -> Tuple[Dict[str, list], list, Dict[str, list], Dict[str, dict]]:
    """Devolve (estados_por_var, arestas, pais_por_var, cpts) no formato usado por validacao.py."""
    estados = {v["id"]: [e["id"] for e in v["estados"]] for v in modelo["variaveis"]}
    arestas = [(a["pai"], a["filho"]) for a in modelo["estrutura"]["arestas"]]
    pais = {bloco["variavel"]: list(bloco["pais"]) for bloco in modelo["probabilidades"]}
    cpts: Dict[str, dict] = {}
    for bloco in modelo["probabilidades"]:
        v = bloco["variavel"]
        cpts[v] = {}
        for linha in bloco["linhas"]:
            cfg = tuple(linha["configuracao_pais"][p] for p in bloco["pais"])
            cpts[v][cfg] = [linha["probabilidades"][s] for s in estados[v]]
    return estados, arestas, pais, cpts


def construir_rede_do_json(caminho: Path | str) -> DiscreteBayesianNetwork:
    modelo = ler_json(caminho)
    estados, arestas, pais, cpts = extrair_especificacao(modelo)
    import itertools
    rede = DiscreteBayesianNetwork()
    rede.add_nodes_from(estados)
    rede.add_edges_from(arestas)
    for v, tabela in cpts.items():
        ps = pais[v]
        cfgs = list(itertools.product(*[estados[p] for p in ps]))
        values = [[tabela[c][i] for c in cfgs] for i in range(len(estados[v]))]
        sn = {v: estados[v], **{p: estados[p] for p in ps}}
        rede.add_cpds(TabularCPD(v, len(estados[v]), values, evidence=ps or None,
                                 evidence_card=[len(estados[p]) for p in ps] or None, state_names=sn))
    rede.check_model()
    return rede
