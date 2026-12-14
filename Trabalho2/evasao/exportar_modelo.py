"""Gera o modelo.json (descrição da rede independente de biblioteca) a partir de definicao.py.

Uso:  python -m evasao.exportar_modelo [caminho_saida]
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import date
from importlib import metadata
from pathlib import Path
from typing import Any, Dict

from . import definicao as d
from .cenarios import CENARIOS

RAIZ = Path(__file__).resolve().parent.parent


def _versao(pacote: str) -> str:
    try:
        return metadata.version(pacote)
    except metadata.PackageNotFoundError:
        return "não instalado"


def construir_dict() -> Dict[str, Any]:
    variaveis = []
    for v in d.ORDEM_VARIAVEIS:
        info = d.VARIAVEIS[v]
        variaveis.append({
            "id": v,
            "nome": info["nome"],
            "descricao": info["descricao"],
            "grupo": info["grupo"],
            "coluna_dataset": info["coluna_dataset"],
            "estados": [{"id": eid, "rotulo": rot, "interpretacao": interp} for eid, rot, interp in info["estados"]],
        })
    probabilidades = []
    for v in d.ORDEM_VARIAVEIS:
        ps = d.pais(v)
        linhas = []
        for cfg in d.configuracoes_pais(v):
            linhas.append({
                "configuracao_pais": {p: e for p, e in zip(ps, cfg)},
                "probabilidades": {s: pr for s, pr in zip(d.estados(v), d.CPTS[v][cfg])},
            })
        probabilidades.append({
            "variavel": v,
            "pais": ps,
            "estados": d.estados(v),
            "metodo": d.METODO_CPT[v],
            "linhas": linhas,
        })
    cenarios = []
    for c in CENARIOS:
        cenarios.append({
            "id": c["id"], "titulo": c["titulo"], "modalidade": c["modalidade"], "pergunta": c["pergunta"],
            "relevancia": c["relevancia"],
            "configuracoes": [
                {"id": k["id"], "rotulo": k["rotulo"], "evidencias": k.get("evidencias", {}),
                 "intervencoes": k.get("intervencoes", {})} for k in c["configuracoes"]
            ],
            "variaveis_consultadas": c["consultas"],
            "utilidades": c.get("utilidades"),
            "resultados_esperados": c["resultados_esperados"],
        })
    return {
        "projeto": {
            "titulo": "Análise da Evasão no Ensino Superior por meio de Redes Bayesianas",
            "tema": "Probabilidade de evasão, permanência (matriculado) ou conclusão do curso, dadas características pessoais, acadêmicas e financeiras.",
            "disciplina": "Aprendizagem de Máquina e Modelagem de Conhecimento Incerto (AMMCI) — UEM 2026",
            "integrantes": [
                {"nome": "Matheus Kochepki Campaner", "ra": "126609"},
                {"nome": "Guilherme José Monteiro Meirelles", "ra": "133994"},
                {"nome": "Yara Furuzawa Scramin", "ra": "130296"},
            ],
            "dataset": {
                "nome": "Predict Students' Dropout and Academic Success (Higher Education Predictors of Student Retention)",
                "fonte_kaggle": "https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention",
                "fonte_original": "https://doi.org/10.5281/zenodo.5777339",
                "artigo_descritor": "Realinho, V.; Machado, J.; Baptista, L.; Martins, M.V. Predicting Student Dropout and Academic Success. Data 2022, 7, 146. https://doi.org/10.3390/data7110146",
                "licenca": "CC BY 4.0",
                "descricao": "4.424 estudantes de 17 cursos de graduação do Instituto Politécnico de Portalegre (Portugal), ingressantes de 2008/09 a 2018/19; 35 atributos, sem valores faltantes.",
                "uso_no_trabalho": "Contextualização e justificativa das escolhas de modelagem. As CPTs NÃO foram aprendidas por algoritmo: foram definidas manualmente com base em conhecimento de domínio e estatísticas descritivas publicadas no artigo.",
            },
            "tipo_de_analise": ["preditiva", "diagnóstico", "descritiva", "prescritiva"],
            "aviso_causalidade": "As arestas representam dependência probabilística plausível; leituras causais (inclusive do(·)) são hipóteses do modelo, não comprovadas pelos dados observacionais.",
        },
        "variaveis": variaveis,
        "estrutura": {
            "arestas": [{"pai": p, "filho": f, "justificativa": j} for p, f, j in d.ARESTAS_JUSTIFICADAS],
            "pais": {v: d.pais(v) for v in d.ORDEM_VARIAVEIS},
        },
        "probabilidades": probabilidades,
        "cenarios": cenarios,
        "metadados_execucao": {
            "gerado_em": date.today().isoformat(),
            "python": platform.python_version(),
            "bibliotecas": {
                "pgmpy": _versao("pgmpy"), "networkx": _versao("networkx"), "numpy": _versao("numpy"),
                "matplotlib": _versao("matplotlib"), "pytest": _versao("pytest"),
            },
            "casas_decimais_cpt": 4,
            "tolerancia_soma_cpt": 1e-6,
        },
    }


def exportar(caminho: Path | str | None = None) -> Path:
    caminho = Path(caminho) if caminho else RAIZ / "modelo.json"
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(construir_dict(), f, ensure_ascii=False, indent=2)
        f.write("\n")
    return caminho


if __name__ == "__main__":
    print("modelo.json escrito em", exportar(sys.argv[1] if len(sys.argv) > 1 else None))
