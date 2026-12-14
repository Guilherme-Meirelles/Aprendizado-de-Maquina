"""Validação das CPTs: limites, completude e soma 1."""
import copy
import itertools

import pytest

from evasao import definicao as d
from evasao.validacao import validar_cpts

PAIS = {v: d.pais(v) for v in d.VARIAVEIS}
EST = {v: d.estados(v) for v in d.VARIAVEIS}


def test_cpts_validas():
    assert validar_cpts(EST, PAIS, d.CPTS) == []


@pytest.mark.parametrize("v", d.ORDEM_VARIAVEIS)
def test_limites_e_soma_por_linha(v):
    for cfg, linha in d.CPTS[v].items():
        assert all(0.0 <= p <= 1.0 for p in linha), (v, cfg)
        assert sum(linha) == pytest.approx(1.0, abs=1e-9), (v, cfg)


@pytest.mark.parametrize("v", d.ORDEM_VARIAVEIS)
def test_completude_numero_de_linhas(v):
    esperado = 1
    for p in d.pais(v):
        esperado *= len(d.estados(p))
    assert len(d.CPTS[v]) == esperado


def test_tamanhos_das_cpts_grandes():
    assert len(d.CPTS["desempenho_1s"]) == 2 * 5 * 2 * 2 * 2
    assert len(d.CPTS["situacao_final"]) == 3 * 2 * 2 * 3 * 5 * 2


def test_pgmpy_cpds_somam_1(motor):
    import numpy as np
    for cpd in motor.modelo.get_cpds():
        assert np.allclose(cpd.get_values().sum(axis=0), 1.0)


def test_nenhuma_probabilidade_exatamente_zero_ou_um_nas_cpts_nao_deterministicas():
    # evita evidências de probabilidade zero em consultas razoáveis
    for v in d.ORDEM_VARIAVEIS:
        for cfg, linha in d.CPTS[v].items():
            assert min(linha) > 0.0, (v, cfg)


def test_efeitos_qualitativos_das_cpts():
    # propinas atrasadas e desempenho baixo aumentam a evasão (mantidos os demais pais)
    base = dict(zip(d.pais("situacao_final"), ("medio", "sim", "nao", "ate_22", "gestao_social_educ", "feminino")))
    def p_evasao(**mud):
        cfg = {**base, **mud}
        return d.CPTS["situacao_final"][tuple(cfg[p] for p in d.pais("situacao_final"))][0]
    assert p_evasao(mensalidade_em_dia="nao") > p_evasao()
    assert p_evasao(desempenho_2s="baixo") > p_evasao() > p_evasao(desempenho_2s="alto")
    assert p_evasao(bolsista="sim") < p_evasao()
    assert p_evasao(idade="a_partir_30") > p_evasao()


# ---- casos inválidos ----
def _corrompe(fn):
    cpts = copy.deepcopy(d.CPTS)
    fn(cpts)
    return validar_cpts(EST, PAIS, cpts)


def test_invalido_soma_diferente_de_1():
    def f(c): c["turno"][("ate_22",)] = [0.7, 0.4]
    assert any("soma" in e for e in _corrompe(f))


def test_invalido_probabilidade_negativa_ou_maior_que_1():
    def f(c): c["bolsista"][("superior", "nao")] = [1.2, -0.2]
    assert any("fora de [0,1]" in e for e in _corrompe(f))


def test_invalido_configuracao_de_pais_ausente():
    def f(c): del c["situacao_final"][next(iter(c["situacao_final"]))]
    assert any("ausente" in e for e in _corrompe(f))


def test_invalido_numero_de_estados_na_linha():
    def f(c): c["idade"][()] = [0.5, 0.5]
    assert any("esperado 3" in e for e in _corrompe(f))


def test_invalido_cpt_ausente():
    def f(c): del c["devedor"]
    assert any("CPT ausente" in e for e in _corrompe(f))
