"""Definição MANUAL da rede bayesiana (variáveis, estados, arestas e CPTs).

Este módulo NÃO depende de pgmpy: contém apenas a especificação da rede em
estruturas Python simples. É a fonte única de verdade usada por
  - rede.py            (constrói o objeto pgmpy),
  - exportar_modelo.py (gera o modelo.json),
  - testes/inferência de referência (força bruta independente).

Nenhuma probabilidade foi aprendida dos dados por algoritmo. As CPTs foram
definidas pela equipe a partir de (i) conhecimento de domínio, (ii) estatísticas
descritivas publicadas no artigo do dataset (Realinho et al., 2022) e
(iii) ajuste manual (tentativa e erro) até que as distribuições marginais e as
taxas por grupo ficassem próximas das publicadas. Ver docs/ para a justificativa.
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Tuple

# --------------------------------------------------------------------------- #
# 1. Variáveis e estados
# --------------------------------------------------------------------------- #
# Cada estado: (id_ascii, rótulo legível, interpretação)
VARIAVEIS: Dict[str, dict] = {
    "idade": {
        "nome": "Idade na matrícula",
        "grupo": "pessoal",
        "coluna_dataset": "Age at enrollment",
        "descricao": "Faixa etária do estudante no ingresso.",
        "estados": [
            ("ate_22", "≤ 22 anos", "Ingressante em idade típica (mediana do dataset = 20)."),
            ("de_23_a_29", "23–29 anos", "Ingresso tardio moderado."),
            ("a_partir_30", "≥ 30 anos", "Estudante adulto, frequentemente trabalhador."),
        ],
    },
    "genero": {
        "nome": "Gênero",
        "grupo": "pessoal",
        "coluna_dataset": "Gender",
        "descricao": "Gênero registrado no cadastro (binário no dataset).",
        "estados": [
            ("feminino", "Feminino", "Gender = 0."),
            ("masculino", "Masculino", "Gender = 1."),
        ],
    },
    "escolaridade_pais": {
        "nome": "Escolaridade dos pais",
        "grupo": "socioeconomico",
        "coluna_dataset": "Mother's qualification / Father's qualification",
        "descricao": "Maior nível de escolaridade entre mãe e pai (proxy de capital cultural/nível socioeconômico).",
        "estados": [
            ("sem_secundario", "Sem secundário completo", "Maior escolaridade dos pais abaixo do ensino secundário."),
            ("secundario", "Secundário completo", "Maior escolaridade dos pais = ensino secundário."),
            ("superior", "Ensino superior", "Pelo menos um dos pais com ensino superior."),
        ],
    },
    "deslocado": {
        "nome": "Estudante deslocado",
        "grupo": "pessoal",
        "coluna_dataset": "Displaced",
        "descricao": "Se o estudante mora fora da cidade de origem para estudar.",
        "estados": [
            ("sim", "Sim", "Displaced = 1."),
            ("nao", "Não", "Displaced = 0."),
        ],
    },
    "area_curso": {
        "nome": "Área do curso",
        "grupo": "academico",
        "coluna_dataset": "Course",
        "descricao": "Área de conhecimento do curso (agrupamento dos 17 cursos do dataset).",
        "estados": [
            ("saude", "Saúde", "Enfermagem, Enfermagem Veterinária, Higiene Oral."),
            ("tecnologia", "Tecnologia", "Tecnologias de Biocombustíveis, Engenharia Informática."),
            ("agrarias", "Agrárias", "Agronomia, Equinicultura."),
            ("gestao_social_educ", "Gestão, Social e Educação",
             "Gestão (diurno/noturno), Serviço Social (diurno/noturno), Turismo, Publicidade e Marketing, Educação Básica."),
            ("artes_comunicacao", "Artes e Comunicação", "Animação e Multimídia, Design de Comunicação, Jornalismo e Comunicação."),
        ],
    },
    "ordem_opcao": {
        "nome": "Ordem de opção de candidatura",
        "grupo": "academico",
        "coluna_dataset": "Application order",
        "descricao": "Se o curso foi a 1ª opção do candidato no concurso nacional de acesso (proxy de motivação/adequação).",
        "estados": [
            ("primeira", "1ª opção", "Application order = 1."),
            ("outra", "Outra opção", "Application order > 1."),
        ],
    },
    "turno": {
        "nome": "Turno de frequência",
        "grupo": "academico",
        "coluna_dataset": "Daytime/evening attendance",
        "descricao": "Regime de frequência do curso.",
        "estados": [
            ("diurno", "Diurno", "Daytime/evening attendance = 1."),
            ("noturno", "Noturno", "Daytime/evening attendance = 0 (perfil de estudante-trabalhador)."),
        ],
    },
    "bolsista": {
        "nome": "Bolsista",
        "grupo": "financeiro",
        "coluna_dataset": "Scholarship holder",
        "descricao": "Se o estudante recebe bolsa de estudo.",
        "estados": [
            ("sim", "Sim", "Scholarship holder = 1."),
            ("nao", "Não", "Scholarship holder = 0."),
        ],
    },
    "devedor": {
        "nome": "Devedor",
        "grupo": "financeiro",
        "coluna_dataset": "Debtor",
        "descricao": "Se o estudante possui dívida com a instituição.",
        "estados": [
            ("sim", "Sim", "Debtor = 1."),
            ("nao", "Não", "Debtor = 0."),
        ],
    },
    "mensalidade_em_dia": {
        "nome": "Propinas (mensalidades) em dia",
        "grupo": "financeiro",
        "coluna_dataset": "Tuition fees up to date",
        "descricao": "Se o pagamento das propinas está em dia.",
        "estados": [
            ("sim", "Sim", "Tuition fees up to date = 1."),
            ("nao", "Não", "Tuition fees up to date = 0."),
        ],
    },
    "desempenho_1s": {
        "nome": "Desempenho no 1º semestre",
        "grupo": "academico",
        "coluna_dataset": "Curricular units 1st sem (approved) / (enrolled)",
        "descricao": "Taxa de aprovação = unidades aprovadas / unidades matriculadas no 1º semestre.",
        "estados": [
            ("baixo", "Baixo", "Aprovado em menos de 50% das unidades (inclui 0 matrículas/aprovações)."),
            ("medio", "Médio", "Aprovado em 50% a menos de 100% das unidades."),
            ("alto", "Alto", "Aprovado em 100% das unidades matriculadas."),
        ],
    },
    "desempenho_2s": {
        "nome": "Desempenho no 2º semestre",
        "grupo": "academico",
        "coluna_dataset": "Curricular units 2nd sem (approved) / (enrolled)",
        "descricao": "Taxa de aprovação = unidades aprovadas / unidades matriculadas no 2º semestre.",
        "estados": [
            ("baixo", "Baixo", "Aprovado em menos de 50% das unidades."),
            ("medio", "Médio", "Aprovado em 50% a menos de 100% das unidades."),
            ("alto", "Alto", "Aprovado em 100% das unidades matriculadas."),
        ],
    },
    "situacao_final": {
        "nome": "Situação ao fim da duração normal do curso",
        "grupo": "alvo",
        "coluna_dataset": "Target",
        "descricao": "Desfecho ao fim da duração normal do curso (3 anos; 4 em Enfermagem).",
        "estados": [
            ("evasao", "Evasão", "Abandonou o curso (inclui troca de curso ou de instituição)."),
            ("matriculado", "Matriculado", "Ainda não se formou no prazo, mas continua matriculado."),
            ("formado", "Formado", "Concluiu o curso dentro da duração normal."),
        ],
    },
}

ORDEM_VARIAVEIS: List[str] = list(VARIAVEIS.keys())


def estados(var: str) -> List[str]:
    """Ids dos estados de uma variável, na ordem de definição."""
    return [e[0] for e in VARIAVEIS[var]["estados"]]


# --------------------------------------------------------------------------- #
# 2. Estrutura (DAG): pai -> filho
# --------------------------------------------------------------------------- #
# justificativa de cada aresta (o enunciado exige justificar as dependências)
ARESTAS_JUSTIFICADAS: List[Tuple[str, str, str]] = [
    ("idade", "turno", "Estudantes mais velhos tendem a trabalhar e a escolher o regime noturno."),
    ("idade", "deslocado", "Ingressantes jovens mudam de cidade para estudar; adultos tendem a viver na cidade de origem (correlação idade–deslocado visível na Fig. 4 do artigo)."),
    ("genero", "area_curso", "Há segregação de gênero por área (ex.: Enfermagem majoritariamente feminina, Informática masculina)."),
    ("genero", "desempenho_1s", "Diferença de desempenho acadêmico por gênero observada no dataset (mulheres com maior taxa de conclusão)."),
    ("escolaridade_pais", "bolsista", "Bolsas são em grande parte por necessidade socioeconômica; escolaridade dos pais é proxy de renda."),
    ("deslocado", "bolsista", "Estudantes deslocados têm custos de moradia e maior elegibilidade a apoios."),
    ("escolaridade_pais", "devedor", "Menor capital socioeconômico aumenta a chance de inadimplência."),
    ("bolsista", "devedor", "A bolsa reduz a carga financeira e, portanto, a inadimplência."),
    ("devedor", "mensalidade_em_dia", "Quem tem dívida com a instituição tem maior chance de estar com as propinas atrasadas."),
    ("bolsista", "mensalidade_em_dia", "A bolsa cobre/alivia propinas, favorecendo o pagamento em dia."),
    ("area_curso", "desempenho_1s", "Cursos diferem em dificuldade/retenção (Fig. 3a do artigo: de 8% a 72% de concluintes)."),
    ("turno", "desempenho_1s", "Estudante-trabalhador do noturno dispõe de menos tempo de estudo."),
    ("bolsista", "desempenho_1s", "A bolsa pode exigir/estimular aproveitamento e reduz necessidade de trabalhar."),
    ("ordem_opcao", "desempenho_1s", "Estar no curso de 1ª opção indica maior motivação/adequação vocacional."),
    ("desempenho_1s", "desempenho_2s", "Forte persistência do desempenho entre semestres (correlação 0,90 entre unidades aprovadas — Tabela 9 do artigo)."),
    ("mensalidade_em_dia", "desempenho_2s", "Inadimplência costuma levar a restrição de acesso/avaliações e à desistência de unidades."),
    ("desempenho_2s", "situacao_final", "Desempenho acadêmico é o preditor mais forte do desfecho (importância por permutação no artigo)."),
    ("mensalidade_em_dia", "situacao_final", "Propinas atrasadas: 87% de evasão vs 25% (Fig. 3b do artigo). Pode ser sintoma, não só causa."),
    ("bolsista", "situacao_final", "Bolsistas: 12% de evasão vs 39% (Fig. 3b), efeito além do desempenho."),
    ("idade", "situacao_final", "Ingressantes mais velhos conciliam estudo e trabalho/família e evadem mais."),
    ("area_curso", "situacao_final", "Efeito do curso além do desempenho (Fig. 3a; 'Course' é preditor relevante nos 4 algoritmos do artigo)."),
    ("genero", "situacao_final", "Diferença de desfecho por gênero (Fig. 3b: 25% de evasão entre mulheres vs 45% entre homens), só em parte explicada por curso e desempenho."),
]
ARESTAS: List[Tuple[str, str]] = [(p, f) for p, f, _ in ARESTAS_JUSTIFICADAS]


def pais(var: str) -> List[str]:
    """Pais de `var`, na ordem em que as arestas aparecem em ARESTAS_JUSTIFICADAS.

    Essa ordem define a ordem das colunas das chaves das CPTs (config dos pais)."""
    return [p for p, f in ARESTAS if f == var]


# --------------------------------------------------------------------------- #
# 3. CPTs
# --------------------------------------------------------------------------- #
Linhas = Dict[Tuple[str, ...], List[float]]  # config dos pais -> P(estados do filho)


def configuracoes_pais(var: str) -> List[Tuple[str, ...]]:
    """Todas as configurações dos pais (produto cartesiano, ordem de pais())."""
    return list(itertools.product(*[estados(p) for p in pais(var)]))


def _arredonda_linha(p: List[float], casas: int = 4) -> List[float]:
    """Arredonda para `casas` decimais e corrige o maior elemento para soma = 1."""
    r = [round(x, casas) for x in p]
    i = max(range(len(r)), key=lambda k: r[k])
    r[i] = round(r[i] + (1.0 - sum(r)), casas)
    return r


def _softmax(zs: List[float]) -> List[float]:
    m = max(zs)
    es = [math.exp(z - m) for z in zs]
    s = sum(es)
    return [e / s for e in es]


def _sigmoide(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def cpt_logit_multinomial(var: str, intercepto: List[float], efeitos: Dict[str, Dict[str, List[float]]]) -> Linhas:
    """CPT por logit multinomial ELICITADO: a última categoria é a referência (logit 0).

    `intercepto`  : logits das categorias não-referência para a configuração-base.
    `efeitos[pai][estado_pai]` : deslocamento de logit (mesma ordem) ao estado do pai.
    Estados do pai omitidos têm efeito 0 (são a categoria-base daquele pai).
    Todos os números de `efeitos` são julgamentos da equipe (ver justificativas).
    """
    linhas: Linhas = {}
    k = len(estados(var))
    for cfg in configuracoes_pais(var):
        z = list(intercepto)
        for pai_, est in zip(pais(var), cfg):
            z = [a + b for a, b in zip(z, efeitos.get(pai_, {}).get(est, [0.0] * (k - 1)))]
        linhas[cfg] = _arredonda_linha(_softmax(z + [0.0]))
    return linhas


def cpt_logit_ordinal(var: str, limiares: Tuple[float, float], efeitos: Dict[str, Dict[str, float]]) -> Linhas:
    """CPT por logit ordinal (3 estados ordenados baixo<medio<alto) ELICITADO.

    escore s = soma dos efeitos dos pais (positivo = melhor desempenho);
    P(baixo) = σ(t1 − s);  P(baixo ou médio) = σ(t2 − s).
    """
    t1, t2 = limiares
    linhas: Linhas = {}
    for cfg in configuracoes_pais(var):
        s = sum(efeitos.get(p_, {}).get(e_, 0.0) for p_, e_ in zip(pais(var), cfg))
        p_baixo = _sigmoide(t1 - s)
        p_ate_medio = _sigmoide(t2 - s)
        linhas[cfg] = _arredonda_linha([p_baixo, p_ate_medio - p_baixo, 1.0 - p_ate_medio])
    return linhas


# ---- 3.1 Raízes (distribuições a priori) ----------------------------------- #
_CPT_IDADE = {(): [0.689, 0.151, 0.160]}
_CPT_GENERO = {(): [0.648, 0.352]}                 # Tabela 2: média de Gender = 0,352 (masculino)
_CPT_ESCOLARIDADE = {(): [0.326, 0.499, 0.175]}
_CPT_ORDEM = {(): [0.68, 0.32]}

# ---- 3.2 Tabelas pequenas escritas à mão ------------------------------------ #
_CPT_TURNO = {  # P(diurno, noturno | idade); alvo marginal: 89,1% diurno (Tabela 5)
    ("ate_22",): [0.96, 0.04],
    ("de_23_a_29",): [0.86, 0.14],
    ("a_partir_30",): [0.62, 0.38],
}
_CPT_DESLOCADO = {  # P(sim, nao | idade); alvo marginal: 54,8% deslocados (Tabela 2)
    ("ate_22",): [0.62, 0.38],
    ("de_23_a_29",): [0.46, 0.54],
    ("a_partir_30",): [0.32, 0.68],
}
_CPT_AREA = {  # P(saude, tecnologia, agrarias, gestao, artes | genero)
    ("feminino",): [0.30, 0.02, 0.07, 0.43, 0.18],
    ("masculino",): [0.20, 0.08, 0.10, 0.45, 0.17],
}
_CPT_BOLSISTA = {  # P(sim, nao | escolaridade_pais, deslocado); alvo marginal ≈ 24,8% (Tabela 3)
    ("sem_secundario", "sim"): [0.34, 0.66],
    ("sem_secundario", "nao"): [0.22, 0.78],
    ("secundario", "sim"): [0.28, 0.72],
    ("secundario", "nao"): [0.18, 0.82],
    ("superior", "sim"): [0.20, 0.80],
    ("superior", "nao"): [0.12, 0.88],
}
_CPT_DEVEDOR = {  # P(sim, nao | escolaridade_pais, bolsista); alvo marginal ≈ 11,4% (Tabela 3)
    ("sem_secundario", "sim"): [0.07, 0.93],
    ("sem_secundario", "nao"): [0.17, 0.83],
    ("secundario", "sim"): [0.06, 0.94],
    ("secundario", "nao"): [0.13, 0.87],
    ("superior", "sim"): [0.04, 0.96],
    ("superior", "nao"): [0.09, 0.91],
}
_CPT_MENSALIDADE = {  # P(sim, nao | devedor, bolsista); alvo marginal ≈ 88,1% em dia (Tabela 3)
    ("sim", "sim"): [0.60, 0.40],
    ("sim", "nao"): [0.38, 0.62],
    ("nao", "sim"): [0.985, 0.015],
    ("nao", "nao"): [0.94, 0.06],
}
_CPT_DESEMPENHO_2S = {  # P(baixo, medio, alto | desempenho_1s, mensalidade_em_dia); alvo ≈ [.27,.42,.31]
    ("baixo", "sim"): [0.70, 0.25, 0.05],
    ("baixo", "nao"): [0.90, 0.09, 0.01],
    ("medio", "sim"): [0.12, 0.58, 0.30],
    ("medio", "nao"): [0.55, 0.37, 0.08],
    ("alto", "sim"): [0.03, 0.24, 0.73],
    ("alto", "nao"): [0.35, 0.40, 0.25],
}

# ---- 3.3 Tabelas grandes: logit elicitado ----------------------------------- #
_CPT_DESEMPENHO_1S_PARAMS = dict(
    limiares=(-1.30, 0.35),   # calibrados para marginal ≈ [0,22 ; 0,46 ; 0,32]
    efeitos={
        "area_curso": {"saude": 0.30, "tecnologia": -1.00, "agrarias": -0.40, "gestao_social_educ": 0.0, "artes_comunicacao": 0.20},
        "turno": {"diurno": 0.0, "noturno": -0.40},
        "bolsista": {"sim": 0.70, "nao": 0.0},
        "ordem_opcao": {"primeira": 0.0, "outra": -0.30},
        "genero": {"feminino": 0.0, "masculino": -0.40},
    },
)
_CPT_SITUACAO_PARAMS = dict(
    # logits (evasao, matriculado) vs. formado, configuração-base:
    # desempenho_2s=medio, mensalidade em dia, não bolsista, ≤22 anos, gestão/social/educação
    intercepto=[-1.75, -0.40],
    efeitos={
        "desempenho_2s": {"baixo": [2.90, 0.80], "medio": [0.0, 0.0], "alto": [-1.50, -1.70]},
        "mensalidade_em_dia": {"sim": [0.0, 0.0], "nao": [3.60, 0.90]},
        "bolsista": {"sim": [-1.70, -0.90], "nao": [0.0, 0.0]},
        "idade": {"ate_22": [0.0, 0.0], "de_23_a_29": [2.15, 0.10], "a_partir_30": [2.10, 0.20]},
        "area_curso": {
            "saude": [-0.80, -0.30], "tecnologia": [1.85, 2.00], "agrarias": [0.40, 0.0],
            "gestao_social_educ": [0.0, 0.0], "artes_comunicacao": [-0.40, -0.40],
        },
        "genero": {"feminino": [0.0, 0.0], "masculino": [1.15, 0.25]},
    },
)


def _monta_cpts() -> Dict[str, Linhas]:
    return {
        "idade": _CPT_IDADE,
        "genero": _CPT_GENERO,
        "escolaridade_pais": _CPT_ESCOLARIDADE,
        "ordem_opcao": _CPT_ORDEM,
        "deslocado": _CPT_DESLOCADO,
        "turno": _CPT_TURNO,
        "area_curso": _CPT_AREA,
        "bolsista": _CPT_BOLSISTA,
        "devedor": _CPT_DEVEDOR,
        "mensalidade_em_dia": _CPT_MENSALIDADE,
        "desempenho_1s": cpt_logit_ordinal("desempenho_1s", **_CPT_DESEMPENHO_1S_PARAMS),
        "desempenho_2s": _CPT_DESEMPENHO_2S,
        "situacao_final": cpt_logit_multinomial("situacao_final", **_CPT_SITUACAO_PARAMS),
    }


CPTS: Dict[str, Linhas] = _monta_cpts()

# Critério usado para cada CPT (vai para o modelo.json e para o relatório)
METODO_CPT: Dict[str, str] = {
    "idade": "A priori escrita à mão = proporções observadas no dataset (≤22: 68,9%; 23–29: 15,1%; ≥30: 16,1%).",
    "genero": "A priori = proporção observada: 35,2% masculino (Tabela 2 do artigo).",
    "escolaridade_pais": "A priori = proporções observadas após agrupar a maior escolaridade entre mãe e pai (sem secundário 32,6%; secundário 49,9%; superior 17,4%).",
    "ordem_opcao": "A priori = proporção observada: 68,4% na 1ª opção.",
    "deslocado": "Tabela escrita à mão; reproduz a marginal observada de 54,8% com gradiente por idade (jovens mais deslocados).",
    "turno": "Tabela escrita à mão; reproduz a marginal observada de 89,1% diurno, com mais noturno entre os mais velhos.",
    "area_curso": "Tabela escrita à mão; reproduz as proporções de áreas observadas, com segregação de gênero plausível.",
    "bolsista": "Tabela escrita à mão; reproduz a marginal observada de 24,8%, com mais bolsa para menor escolaridade dos pais e deslocados.",
    "devedor": "Tabela escrita à mão; reproduz a marginal observada de 11,4%.",
    "mensalidade_em_dia": "Tabela escrita à mão; reproduz a marginal observada de 88,1% em dia.",
    "desempenho_1s": "Logit ordinal elicitado (limiares + efeito aditivo de cada pai); 80 linhas completas materializadas.",
    "desempenho_2s": "Tabela escrita à mão (6 linhas): persistência do desempenho e penalidade por propinas atrasadas.",
    "situacao_final": "Logit multinomial elicitado (referência = formado); 360 linhas completas materializadas.",
}


def validar_especificacao() -> None:
    """Checagens internas de consistência (usadas também pelos testes)."""
    for v in ORDEM_VARIAVEIS:
        assert v in CPTS, f"CPT ausente para {v}"
        esperado = configuracoes_pais(v)
        assert set(CPTS[v].keys()) == set(esperado), f"Configurações de pais incompletas em {v}"
        for cfg, linha in CPTS[v].items():
            assert len(linha) == len(estados(v)), f"Tamanho de linha errado em {v}{cfg}"
            assert abs(sum(linha) - 1.0) < 1e-9, f"Linha não soma 1 em {v}{cfg}"
            assert all(0.0 <= p <= 1.0 for p in linha), f"Probabilidade fora de [0,1] em {v}{cfg}"
