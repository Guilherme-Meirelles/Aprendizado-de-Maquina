"""Validação das consultas: normalização, evidências, concordância com cálculo independente."""
import itertools

import pytest

from evasao import definicao as d
from evasao import referencia
from evasao.inferencia import EstadoInvalido, EvidenciaInvalida, VariavelDesconhecida

EVIDENCIAS = [
    {},
    {"idade": "a_partir_30"},
    {"mensalidade_em_dia": "nao", "desempenho_1s": "baixo"},
    {"bolsista": "sim", "area_curso": "saude", "turno": "diurno"},
    {"situacao_final": "evasao"},
    {"devedor": "sim", "genero": "masculino", "ordem_opcao": "outra", "escolaridade_pais": "superior"},
    {"desempenho_2s": "alto", "situacao_final": "formado", "deslocado": "sim"},
]


@pytest.mark.parametrize("ev", EVIDENCIAS)
def test_resultados_normalizados(motor, ev):
    vars_ = [v for v in d.ORDEM_VARIAVEIS if v not in ev]
    res = motor.consultar(vars_, ev)
    for v, dist in res.items():
        assert set(dist) == set(d.estados(v))
        assert sum(dist.values()) == pytest.approx(1.0, abs=1e-9)
        assert all(0.0 <= p <= 1.0 for p in dist.values())


@pytest.mark.parametrize("ev", EVIDENCIAS)
def test_pgmpy_igual_forca_bruta(motor, conjunta, ev):
    """Compara eliminação de variáveis (pgmpy) com a enumeração da conjunta (independente)."""
    for v in d.ORDEM_VARIAVEIS:
        if v in ev:
            continue
        a = motor.consultar(v, ev)[v]
        b = referencia.consulta(v, ev, conjunta)
        for s in d.estados(v):
            assert a[s] == pytest.approx(b[s], abs=1e-9), (v, s, ev)


def test_conjunta_soma_1(conjunta):
    assert conjunta.sum() == pytest.approx(1.0, abs=1e-12)


def test_calculo_manual_marginal_turno(motor):
    # P(noturno) = Σ_i P(i)·P(noturno|i)  (lei da probabilidade total, usando as CPTs escritas à mão)
    pi = d.CPTS["idade"][()]
    manual = pi[0] * 0.04 + pi[1] * 0.14 + pi[2] * 0.38
    assert motor.consultar("turno")["turno"]["noturno"] == pytest.approx(manual, abs=1e-9)


def test_calculo_manual_bayes_devedor(motor):
    # Evidência: bolsista=nao, escolaridade_pais=sem_secundario, mensalidade_em_dia=nao
    # P(devedor=sim | e) ∝ P(sim|sem_sec,nao)·P(m=nao|sim,nao) = 0,17·0,62 ; P(nao|..)·P(m=nao|nao,nao) = 0,83·0,06
    num = 0.17 * 0.62
    den = num + 0.83 * 0.06
    res = motor.consultar("devedor", {"bolsista": "nao", "escolaridade_pais": "sem_secundario", "mensalidade_em_dia": "nao"})
    assert res["devedor"]["sim"] == pytest.approx(num / den, abs=1e-9)


def test_calculo_manual_prior_deslocado(motor):
    pi = d.CPTS["idade"][()]
    manual = pi[0] * 0.62 + pi[1] * 0.46 + pi[2] * 0.32
    assert motor.consultar("deslocado")["deslocado"]["sim"] == pytest.approx(manual, abs=1e-9)


def test_regra_da_cadeia_um_caso_completo(conjunta):
    # P(todas as variáveis numa configuração) = produto das CPTs — confere uma entrada da conjunta
    cfg = {"idade": "ate_22", "genero": "feminino", "escolaridade_pais": "superior", "deslocado": "sim", "area_curso": "saude",
           "ordem_opcao": "primeira", "turno": "diurno", "bolsista": "sim", "devedor": "nao", "mensalidade_em_dia": "sim",
           "desempenho_1s": "alto", "desempenho_2s": "alto", "situacao_final": "formado"}
    prod = 1.0
    for v in d.ORDEM_VARIAVEIS:
        chave = tuple(cfg[p] for p in d.pais(v))
        prod *= d.CPTS[v][chave][d.estados(v).index(cfg[v])]
    idx = tuple(d.estados(v).index(cfg[v]) for v in d.ORDEM_VARIAVEIS)
    assert conjunta[idx] == pytest.approx(prod, rel=1e-12)


def test_independencia_condicional_markov(motor):
    # Dados os pais de situacao_final, ela é independente dos demais não descendentes (turno, ordem_opcao, desempenho_1s)
    pais = {"desempenho_2s": "medio", "mensalidade_em_dia": "sim", "bolsista": "nao", "idade": "ate_22",
            "area_curso": "saude", "genero": "masculino"}
    base = motor.consultar("situacao_final", pais)["situacao_final"]
    for extra in [{"turno": "noturno"}, {"ordem_opcao": "outra"}, {"desempenho_1s": "baixo"}, {"devedor": "sim"}]:
        outra = motor.consultar("situacao_final", {**pais, **extra})["situacao_final"]
        for s in base:
            assert outra[s] == pytest.approx(base[s], abs=1e-9), extra


def test_independencia_marginal_de_raizes(motor):
    # idade e escolaridade_pais são raízes sem ancestral comum: independentes sem evidência
    a = motor.consultar("escolaridade_pais")["escolaridade_pais"]
    b = motor.consultar("escolaridade_pais", {"idade": "a_partir_30"})["escolaridade_pais"]
    for s in a:
        assert a[s] == pytest.approx(b[s], abs=1e-9)


def test_colisor_induz_dependencia(motor):
    # genero → desempenho_1s ← ordem_opcao: independentes a priori, dependentes dado o colisor
    sem = motor.consultar("ordem_opcao", {"genero": "masculino"})["ordem_opcao"]["outra"]
    base = motor.consultar("ordem_opcao")["ordem_opcao"]["outra"]
    assert sem == pytest.approx(base, abs=1e-9)
    c1 = motor.consultar("ordem_opcao", {"desempenho_1s": "baixo", "genero": "masculino"})["ordem_opcao"]["outra"]
    c2 = motor.consultar("ordem_opcao", {"desempenho_1s": "baixo", "genero": "feminino"})["ordem_opcao"]["outra"]
    assert c1 != pytest.approx(c2, abs=1e-6)


def test_evidencia_altera_probabilidades_na_direcao_esperada(motor):
    p0 = motor.consultar("situacao_final")["situacao_final"]["evasao"]
    p1 = motor.consultar("situacao_final", {"mensalidade_em_dia": "nao"})["situacao_final"]["evasao"]
    p2 = motor.consultar("situacao_final", {"mensalidade_em_dia": "sim"})["situacao_final"]["evasao"]
    assert p2 < p0 < p1


def test_intervencao_do_modelo_mutilado_confere_com_forca_bruta(motor):
    # do(bolsista=sim) = trunca a fatoração: substitui P(bolsista|pais) por ponto de massa. Cálculo independente:
    import numpy as np
    J = referencia.conjunta()
    ordem = d.ORDEM_VARIAVEIS
    ib = ordem.index("bolsista")
    # P(bolsista | pais) por variável, calculada da conjunta: divide a conjunta por esse fator e fixa bolsista=sim
    forma = [1] * len(ordem)
    ps = d.pais("bolsista")
    tab = np.zeros([len(d.estados(p)) for p in ps] + [2])
    for cfg, linha in d.CPTS["bolsista"].items():
        tab[tuple(d.estados(p).index(e) for p, e in zip(ps, cfg))] = linha
    eixos = [ordem.index(p) for p in ps] + [ib]
    tab = np.transpose(tab, np.argsort(eixos))
    shape = [1] * len(ordem)
    for e in sorted(eixos):
        shape[e] = len(d.estados(ordem[e]))
    Jdo = J / tab.reshape(shape)
    sl = [slice(None)] * len(ordem)
    sl[ib] = 0  # 'sim'
    sub = Jdo[tuple(sl)]
    ax = [v for v in ordem if v != "bolsista"].index("situacao_final")
    marg = sub.sum(axis=tuple(i for i in range(sub.ndim) if i != ax))
    marg = marg / marg.sum()
    res = motor.intervir({"bolsista": "sim"}).consultar("situacao_final")["situacao_final"]
    for s, p in zip(d.estados("situacao_final"), marg):
        assert res[s] == pytest.approx(p, abs=1e-9)


# ---- casos inválidos ----
def test_invalido_estado_inexistente(motor):
    with pytest.raises(EstadoInvalido):
        motor.consultar("situacao_final", {"idade": "velho"})


def test_invalido_variavel_de_evidencia_inexistente(motor):
    with pytest.raises(VariavelDesconhecida):
        motor.consultar("situacao_final", {"altura": "alta"})


def test_invalido_variavel_consultada_inexistente(motor):
    with pytest.raises(VariavelDesconhecida):
        motor.consultar("salario")


def test_invalido_consulta_vazia(motor):
    with pytest.raises(EvidenciaInvalida):
        motor.consultar([])


def test_invalido_variavel_na_consulta_e_na_evidencia(motor):
    with pytest.raises(EvidenciaInvalida):
        motor.consultar("situacao_final", {"situacao_final": "evasao"})


def test_invalido_intervencao_com_estado_invalido(motor):
    with pytest.raises(EstadoInvalido):
        motor.intervir({"bolsista": "talvez"})


def test_evidencia_none_equivale_a_sem_evidencia(motor):
    assert motor.consultar("turno", None) == motor.consultar("turno", {})
