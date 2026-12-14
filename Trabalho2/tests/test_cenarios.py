"""Validação dos cenários: executa cada um (pgmpy) e confere as condições esperadas.

As condições também são conferidas contra a inferência de referência por força bruta,
para não considerar correto algo só porque a própria implementação o produziu."""
import pytest

from evasao import definicao as d
from evasao import referencia
from evasao.cenarios import CENARIOS, avaliar_esperados, executar_cenario


def test_pelo_menos_quatro_cenarios_distintos():
    assert len(CENARIOS) >= 4
    assert len({c["id"] for c in CENARIOS}) == len(CENARIOS)
    assert len({c["titulo"] for c in CENARIOS}) == len(CENARIOS)


def test_campos_obrigatorios_dos_cenarios():
    for c in CENARIOS:
        for campo in ("pergunta", "configuracoes", "consultas", "interpretacao", "relevancia", "resultados_esperados"):
            assert c.get(campo), (c["id"], campo)


def test_cenarios_cobrem_modalidades():
    mods = {c["modalidade"] for c in CENARIOS}
    assert {"preditiva", "diagnóstico", "prescritiva", "descritiva"} <= mods


@pytest.mark.parametrize("cen", CENARIOS, ids=[c["id"] for c in CENARIOS])
def test_condicoes_esperadas_pgmpy(motor, cen):
    res = executar_cenario(cen, motor)
    falhas = [a for a in avaliar_esperados(cen, res) if not a["ok"]]
    assert not falhas, falhas


@pytest.mark.parametrize("cen", [c for c in CENARIOS if not any(k.get("intervencoes") for k in c["configuracoes"])],
                         ids=lambda c: c["id"])
def test_resultados_dos_cenarios_batem_com_forca_bruta(motor, conjunta, cen):
    res = executar_cenario(cen, motor)
    for item in res.values():
        for var, dist in item["resultados"].items():
            ref = referencia.consulta(var, item["evidencias"], conjunta)
            for s in d.estados(var):
                assert dist[s] == pytest.approx(ref[s], abs=1e-9)


def test_cenario_prescritivo_utilidade_e_ordem_das_acoes(motor):
    c4 = next(c for c in CENARIOS if c["id"] == "C4")
    res = executar_cenario(c4, motor)
    eu = {k: v["utilidade_esperada"] for k, v in res.items()}
    # utilidade = P(formado)·1 + P(matriculado)·0,5: recalculada à mão a partir das probabilidades
    for k, v in res.items():
        dist = v["resultados"]["situacao_final"]
        assert eu[k] == pytest.approx(dist["formado"] + 0.5 * dist["matriculado"], abs=1e-12)
    assert max(eu, key=eu.get) == "ambas"
    assert eu["nada"] == min(eu.values())


def test_cenario_5_blindagem_exata(motor):
    c5 = next(c for c in CENARIOS if c["id"] == "C5")
    res = executar_cenario(c5, motor)
    a = res["blindado_baixo"]["resultados"]["situacao_final"]
    b = res["blindado_alto"]["resultados"]["situacao_final"]
    for s in a:
        assert a[s] == pytest.approx(b[s], abs=1e-12)


def test_evidencias_dos_cenarios_sao_validas():
    for c in CENARIOS:
        for k in c["configuracoes"]:
            for src in (k.get("evidencias", {}), k.get("intervencoes", {})):
                for v, e in src.items():
                    assert e in d.estados(v)
