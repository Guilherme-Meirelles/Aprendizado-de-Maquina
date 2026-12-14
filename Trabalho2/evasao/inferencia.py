"""Rotinas de inferência probabilística sobre a rede (pgmpy + validação de entrada)."""
from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Mapping, Optional, Union

warnings.filterwarnings("ignore", category=FutureWarning)

from pgmpy.inference import VariableElimination  # noqa: E402
from pgmpy.models import DiscreteBayesianNetwork  # noqa: E402

from . import definicao as d  # noqa: E402
from .rede import construir_rede, cpd_de_linhas  # noqa: E402
from .validacao import ErroModelo  # noqa: E402


class VariavelDesconhecida(ErroModelo):
    pass


class EstadoInvalido(ErroModelo):
    pass


class EvidenciaInvalida(ErroModelo):
    pass


Distribuicao = Dict[str, float]


class MotorInferencia:
    """Executa consultas P(consulta | evidências) por eliminação de variáveis."""

    def __init__(self, modelo: Optional[DiscreteBayesianNetwork] = None):
        self.modelo = modelo if modelo is not None else construir_rede()
        self._ve = VariableElimination(self.modelo)

    # ------------------------------------------------------------------ #
    @staticmethod
    def validar_evidencias(evidencias: Optional[Mapping[str, str]]) -> Dict[str, str]:
        evidencias = dict(evidencias or {})
        for v, e in evidencias.items():
            if v not in d.VARIAVEIS:
                raise VariavelDesconhecida(f"variável desconhecida na evidência: {v!r}")
            if e not in d.estados(v):
                raise EstadoInvalido(f"estado {e!r} inválido para {v!r}; válidos: {d.estados(v)}")
        return evidencias

    def consultar(self, variaveis: Union[str, Iterable[str]], evidencias: Optional[Mapping[str, str]] = None
                  ) -> Dict[str, Distribuicao]:
        """Marginal posterior de cada variável consultada, dada a evidência.

        Retorna {variável: {estado: probabilidade}}, cada distribuição normalizada.
        """
        vars_ = [variaveis] if isinstance(variaveis, str) else list(variaveis)
        if not vars_:
            raise EvidenciaInvalida("nenhuma variável consultada")
        for v in vars_:
            if v not in d.VARIAVEIS:
                raise VariavelDesconhecida(f"variável desconhecida na consulta: {v!r}")
        ev = self.validar_evidencias(evidencias)
        conflito = set(vars_) & set(ev)
        if conflito:
            raise EvidenciaInvalida(f"variável(is) {sorted(conflito)} está(ão) ao mesmo tempo na consulta e na evidência")
        resultado: Dict[str, Distribuicao] = {}
        for v in vars_:
            try:
                fator = self._ve.query([v], evidence=ev, show_progress=False)
            except Exception as exc:  # evidência de probabilidade zero etc.
                raise EvidenciaInvalida(f"não foi possível inferir com a evidência {ev}: {exc}") from exc
            probs = [float(fator.get_value(**{v: s})) for s in d.estados(v)]
            total = sum(probs)
            if total <= 0:
                raise EvidenciaInvalida(f"evidência {ev} tem probabilidade zero")
            resultado[v] = {s: p / total for s, p in zip(d.estados(v), probs)}
        return resultado

    # ------------------------------------------------------------------ #
    def intervir(self, intervencoes: Mapping[str, str]) -> "MotorInferencia":
        """Modelo mutilado P(· | do(X=x)): remove as arestas que chegam em X e fixa X=x.

        ATENÇÃO: só tem leitura causal se o grafo for aceito como causal (hipótese
        do analista, não verificada pelos dados observacionais).
        """
        itv = self.validar_evidencias(intervencoes)
        arestas = [(p, f) for p, f in d.ARESTAS if f not in itv]
        modelo = DiscreteBayesianNetwork()
        modelo.add_nodes_from(d.ORDEM_VARIAVEIS)
        modelo.add_edges_from(arestas)
        cpds = []
        for v in d.ORDEM_VARIAVEIS:
            if v in itv:
                linhas = {(): [1.0 if s == itv[v] else 0.0 for s in d.estados(v)]}
                cpds.append(cpd_de_linhas(v, linhas, pais_=[]))
            else:
                cpds.append(cpd_de_linhas(v, d.CPTS[v]))
        modelo.add_cpds(*cpds)
        modelo.check_model()
        return MotorInferencia(modelo)


def utilidade_esperada(dist_situacao: Distribuicao, utilidades: Mapping[str, float]) -> float:
    """E[U] = Σ_s P(s)·U(s) sobre a situação final."""
    return sum(p * utilidades[s] for s, p in dist_situacao.items())
