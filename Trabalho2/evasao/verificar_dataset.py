"""OPCIONAL — compara a rede com o CSV real do dataset (validação externa, NÃO aprendizado).

Calcula estatísticas descritivas do CSV (marginais e taxa de desfecho por grupo), discretiza as colunas
como definido no relatório e imprime lado a lado com o que a rede prevê. Serve para conferir as
distribuições a priori marcadas como "a confirmar" e para o relatório. Nada é escrito na rede.

Uso: python -m evasao.verificar_dataset caminho/para/data.csv
"""
from __future__ import annotations

import sys

import pandas as pd

from . import definicao as d
from . import referencia as r

# Cursos → área. Aceita o código oficial (33, 171, ...) ou o índice 1..17 usado no Kaggle/relatório.
AREA_POR_CODIGO = {
    33: "tecnologia", 171: "artes_comunicacao", 8014: "gestao_social_educ", 9003: "agrarias", 9070: "artes_comunicacao",
    9085: "saude", 9119: "tecnologia", 9130: "agrarias", 9147: "gestao_social_educ", 9238: "gestao_social_educ",
    9254: "gestao_social_educ", 9500: "saude", 9556: "saude", 9670: "gestao_social_educ", 9773: "artes_comunicacao",
    9853: "gestao_social_educ", 9991: "gestao_social_educ",
}
ORDEM_CODIGOS = sorted(AREA_POR_CODIGO)  # 1..17 correspondem à ordem crescente dos códigos
AREA_POR_INDICE = {i + 1: AREA_POR_CODIGO[c] for i, c in enumerate(ORDEM_CODIGOS)}
SUPERIOR = {2, 3, 4, 5, 6, 40, 41, 42, 43, 44}
SECUNDARIO = {1, 22, 39}


def _col(df, *nomes):
    limpo = {c.strip().lower(): c for c in df.columns}
    for n in nomes:
        if n.lower() in limpo:
            return df[limpo[n.lower()]]
    raise KeyError(f"coluna não encontrada: {nomes}")


def _escolaridade(q):
    return "superior" if q in SUPERIOR else ("secundario" if q in SECUNDARIO else "sem_secundario")


def discretizar(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    idade = _col(df, "Age at enrollment")
    out["idade"] = pd.cut(idade, [-1, 22, 29, 200], labels=["ate_22", "de_23_a_29", "a_partir_30"]).astype(str)
    out["genero"] = _col(df, "Gender").map({0: "feminino", 1: "masculino"})
    mae, pai = _col(df, "Mother's qualification"), _col(df, "Father's qualification")
    ordem = {"sem_secundario": 0, "secundario": 1, "superior": 2}
    out["escolaridade_pais"] = [max((_escolaridade(a), _escolaridade(b)), key=ordem.get) for a, b in zip(mae, pai)]
    out["deslocado"] = _col(df, "Displaced").map({1: "sim", 0: "nao"})
    curso = _col(df, "Course")
    mapa = AREA_POR_CODIGO if curso.max() > 17 else AREA_POR_INDICE
    out["area_curso"] = curso.map(mapa)
    out["ordem_opcao"] = _col(df, "Application order").map(lambda x: "primeira" if x <= 1 else "outra")
    out["turno"] = _col(df, "Daytime/evening attendance", "Daytime/evening attendance\t").map({1: "diurno", 0: "noturno"})
    out["bolsista"] = _col(df, "Scholarship holder").map({1: "sim", 0: "nao"})
    out["devedor"] = _col(df, "Debtor").map({1: "sim", 0: "nao"})
    out["mensalidade_em_dia"] = _col(df, "Tuition fees up to date").map({1: "sim", 0: "nao"})
    for sem, k in (("1st", "desempenho_1s"), ("2nd", "desempenho_2s")):
        apr = _col(df, f"Curricular units {sem} sem (approved)")
        mat = _col(df, f"Curricular units {sem} sem (enrolled)")
        taxa = (apr / mat.where(mat > 0)).fillna(0.0)
        out[k] = pd.cut(taxa, [-0.01, 0.4999999, 0.9999999, 10], labels=["baixo", "medio", "alto"]).astype(str)
    out["situacao_final"] = _col(df, "Target").map({"Dropout": "evasao", "Enrolled": "matriculado", "Graduate": "formado"})
    return out


def main(caminho: str) -> None:
    with open(caminho, encoding="utf-8-sig") as f:
        cab = f.readline()
    df = pd.read_csv(caminho, sep=";" if cab.count(";") > cab.count(",") else ",", encoding="utf-8-sig")
    x = discretizar(df)
    J = r.conjunta()
    print(f"{len(x)} registros\n\nMARGINAIS (CSV vs rede)")
    for v in d.ORDEM_VARIAVEIS:
        emp = x[v].value_counts(normalize=True)
        mod = r.consulta(v, {}, J)
        print(f"  {v}: " + " | ".join(f"{s}: {emp.get(s, 0):.1%} vs {mod[s]:.1%}" for s in d.estados(v)))
    print("\nP(situação final | variável) — CSV vs rede")
    for v in ["genero", "deslocado", "turno", "bolsista", "devedor", "mensalidade_em_dia", "idade", "area_curso", "desempenho_2s"]:
        for s in d.estados(v):
            sub = x[x[v] == s]["situacao_final"].value_counts(normalize=True)
            mod = r.consulta("situacao_final", {v: s}, J)
            print(f"  {v}={s:20s} evasão {sub.get('evasao', 0):.1%} vs {mod['evasao']:.1%} | formado {sub.get('formado', 0):.1%} vs {mod['formado']:.1%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
