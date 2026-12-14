"""Consistência entre modelo.json e a rede implementada; formato válido, sem chaves duplicadas."""
import json

import pytest

from evasao import definicao as d
from evasao.carregar_modelo import construir_rede_do_json, extrair_especificacao, ler_json
from evasao.exportar_modelo import construir_dict
from evasao.inferencia import MotorInferencia
from evasao.validacao import validar_cpts, validar_estrutura


def test_json_valido_e_sem_chaves_duplicadas(caminho_json):
    ler_json(caminho_json)  # levanta ValueError se houver chave duplicada


def test_deteccao_de_chave_duplicada(tmp_path):
    p = tmp_path / "ruim.json"
    p.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError):
        ler_json(p)


def test_campos_obrigatorios(caminho_json):
    m = ler_json(caminho_json)
    assert {"projeto", "variaveis", "estrutura", "probabilidades", "cenarios", "metadados_execucao"} <= set(m)
    assert {"tema", "dataset"} <= set(m["projeto"])
    assert {"nome", "fonte_kaggle", "fonte_original"} <= set(m["projeto"]["dataset"])
    for v in m["variaveis"]:
        assert {"id", "nome", "descricao", "estados"} <= set(v)
    assert m["metadados_execucao"]["bibliotecas"]["pgmpy"]


def test_json_arquivo_igual_ao_gerado_do_codigo(caminho_json):
    do_arquivo = ler_json(caminho_json)
    do_codigo = json.loads(json.dumps(construir_dict(), ensure_ascii=False))
    for chave in ("projeto", "variaveis", "estrutura", "probabilidades", "cenarios"):
        assert do_arquivo[chave] == do_codigo[chave], f"modelo.json desatualizado em '{chave}' (rode: python -m evasao.exportar_modelo)"


def test_json_estrutura_e_cpts_validas(caminho_json):
    estados, arestas, pais, cpts = extrair_especificacao(ler_json(caminho_json))
    assert validar_estrutura(estados, arestas) == []
    assert validar_cpts(estados, pais, cpts) == []


def test_pais_do_json_coincidem_com_arestas(caminho_json):
    m = ler_json(caminho_json)
    for v, ps in m["estrutura"]["pais"].items():
        assert ps == [a["pai"] for a in m["estrutura"]["arestas"] if a["filho"] == v]


def test_rede_do_json_responde_igual_a_rede_do_codigo(caminho_json, motor):
    do_json = MotorInferencia(construir_rede_do_json(caminho_json))
    for ev in [{}, {"mensalidade_em_dia": "nao", "idade": "a_partir_30"}, {"situacao_final": "evasao"}]:
        for v in d.ORDEM_VARIAVEIS:
            if v in ev:
                continue
            a, b = motor.consultar(v, ev)[v], do_json.consultar(v, ev)[v]
            for s in a:
                assert a[s] == pytest.approx(b[s], abs=1e-12)


def test_json_invalido_cpt_incompleta_e_detectada(caminho_json):
    m = ler_json(caminho_json)
    bloco = next(b for b in m["probabilidades"] if b["variavel"] == "bolsista")
    bloco["linhas"].pop()
    estados, arestas, pais, cpts = extrair_especificacao(m)
    assert any("ausente" in e for e in validar_cpts(estados, pais, cpts))


def test_cenarios_do_json_referenciam_estados_validos(caminho_json):
    m = ler_json(caminho_json)
    est = {v["id"]: [e["id"] for e in v["estados"]] for v in m["variaveis"]}
    for c in m["cenarios"]:
        for conf in c["configuracoes"]:
            for src in (conf["evidencias"], conf["intervencoes"]):
                for v, e in src.items():
                    assert e in est[v]
