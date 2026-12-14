"""Compara a rede com estatísticas DESCRITIVAS do dataset (CSV e artigo de Realinho et al., 2022).

É uma checagem externa (a rede não foi ajustada por algoritmo).
Uso: python -m evasao.calibracao
"""
from __future__ import annotations

from . import referencia as r

# (descrição, evidência, variável, estado, valor de referência)
# Valores de referência = estatísticas DESCRITIVAS do dataset (contagens/proporções do CSV de 4.424 registros, conferidas
# com Tabelas 2–8 e Figuras 2–3 do artigo). São usadas só para validar a rede (e orientar o ajuste manual); não há
# estimação automática de parâmetros.
PUBLICADO = [
    ("Marginal: evasão", {}, "situacao_final", "evasao", 0.321),
    ("Marginal: matriculado", {}, "situacao_final", "matriculado", 0.179),
    ("Marginal: formado", {}, "situacao_final", "formado", 0.499),
    ("Marginal: idade ≤ 22", {}, "idade", "ate_22", 0.689),
    ("Marginal: idade ≥ 30", {}, "idade", "a_partir_30", 0.161),
    ("Marginal: masculino", {}, "genero", "masculino", 0.352),
    ("Marginal: pais sem secundário", {}, "escolaridade_pais", "sem_secundario", 0.326),
    ("Marginal: pais com superior", {}, "escolaridade_pais", "superior", 0.174),
    ("Marginal: deslocado", {}, "deslocado", "sim", 0.548),
    ("Marginal: diurno", {}, "turno", "diurno", 0.891),
    ("Marginal: bolsista", {}, "bolsista", "sim", 0.248),
    ("Marginal: devedor", {}, "devedor", "sim", 0.114),
    ("Marginal: propinas em dia", {}, "mensalidade_em_dia", "sim", 0.881),
    ("Marginal: 1ª opção", {}, "ordem_opcao", "primeira", 0.684),
    ("Marginal: desempenho 1º sem. baixo", {}, "desempenho_1s", "baixo", 0.232),
    ("Marginal: desempenho 2º sem. baixo", {}, "desempenho_2s", "baixo", 0.274),
    ("Evasão | feminino", {"genero": "feminino"}, "situacao_final", "evasao", 0.251),
    ("Evasão | masculino", {"genero": "masculino"}, "situacao_final", "evasao", 0.451),
    ("Evasão | deslocado = não", {"deslocado": "nao"}, "situacao_final", "evasao", 0.376),
    ("Evasão | deslocado = sim", {"deslocado": "sim"}, "situacao_final", "evasao", 0.276),
    ("Evasão | propinas em dia = não", {"mensalidade_em_dia": "nao"}, "situacao_final", "evasao", 0.866),
    ("Evasão | propinas em dia = sim", {"mensalidade_em_dia": "sim"}, "situacao_final", "evasao", 0.247),
    ("Evasão | bolsista = não", {"bolsista": "nao"}, "situacao_final", "evasao", 0.387),
    ("Evasão | bolsista = sim", {"bolsista": "sim"}, "situacao_final", "evasao", 0.122),
    ("Evasão | noturno", {"turno": "noturno"}, "situacao_final", "evasao", 0.429),
    ("Evasão | diurno", {"turno": "diurno"}, "situacao_final", "evasao", 0.308),
    ("Evasão | devedor", {"devedor": "sim"}, "situacao_final", "evasao", 0.620),
    ("Evasão | idade ≤ 22", {"idade": "ate_22"}, "situacao_final", "evasao", 0.227),
    ("Evasão | idade 23–29", {"idade": "de_23_a_29"}, "situacao_final", "evasao", 0.515),
    ("Evasão | idade ≥ 30", {"idade": "a_partir_30"}, "situacao_final", "evasao", 0.541),
    ("Evasão | Saúde", {"area_curso": "saude"}, "situacao_final", "evasao", 0.203),
    ("Evasão | Tecnologia", {"area_curso": "tecnologia"}, "situacao_final", "evasao", 0.549),
    ("Evasão | Agrárias", {"area_curso": "agrarias"}, "situacao_final", "evasao", 0.467),
    ("Evasão | Gestão/Social/Educação", {"area_curso": "gestao_social_educ"}, "situacao_final", "evasao", 0.353),
    ("Evasão | Artes e Comunicação", {"area_curso": "artes_comunicacao"}, "situacao_final", "evasao", 0.303),
    ("Evasão | desempenho 2º sem. baixo", {"desempenho_2s": "baixo"}, "situacao_final", "evasao", 0.785),
    ("Evasão | desempenho 2º sem. alto", {"desempenho_2s": "alto"}, "situacao_final", "evasao", 0.059),
    ("Formado | propinas em dia = não", {"mensalidade_em_dia": "nao"}, "situacao_final", "formado", 0.055),
    ("Formado | bolsista = sim", {"bolsista": "sim"}, "situacao_final", "formado", 0.760),
    ("Formado | desempenho 2º sem. alto", {"desempenho_2s": "alto"}, "situacao_final", "formado", 0.863),
]
TOLERANCIA = 0.07  # diferença absoluta máxima aceita entre modelo e valor de referência


def tabela():
    J = r.conjunta()
    linhas = []
    for desc, ev, var, est, pub in PUBLICADO:
        mod = r.consulta(var, ev, J)[est]
        linhas.append((desc, pub, mod, mod - pub))
    return linhas


if __name__ == "__main__":
    print(f"{'Quantidade':45s} {'Artigo':>8s} {'Modelo':>8s} {'Dif.':>8s}")
    for desc, pub, mod, dif in tabela():
        print(f"{desc:45s} {pub:8.1%} {mod:8.1%} {dif:+8.1%}")
