"""Validação estrutural: variáveis, estados, dependências e ausência de ciclos."""
import networkx as nx
import pytest

from evasao import definicao as d
from evasao.rede import construir_rede
from evasao.validacao import validar_estrutura

ESPERADAS = {
    "idade": 3, "genero": 2, "escolaridade_pais": 3, "deslocado": 2, "area_curso": 5, "ordem_opcao": 2, "turno": 2,
    "bolsista": 2, "devedor": 2, "mensalidade_em_dia": 2, "desempenho_1s": 3, "desempenho_2s": 3, "situacao_final": 3,
}


def test_variaveis_e_estados_existem():
    assert set(d.VARIAVEIS) == set(ESPERADAS)
    for v, n in ESPERADAS.items():
        assert len(d.estados(v)) == n, v


def test_minimo_10_variaveis():
    assert len(d.VARIAVEIS) >= 10


def test_estados_de_situacao_final():
    assert d.estados("situacao_final") == ["evasao", "matriculado", "formado"]


def test_dependencias_especificadas_presentes():
    arestas = set(d.ARESTAS)
    for par in [("desempenho_2s", "situacao_final"), ("mensalidade_em_dia", "situacao_final"), ("bolsista", "situacao_final"),
                ("devedor", "mensalidade_em_dia"), ("desempenho_1s", "desempenho_2s"), ("idade", "turno")]:
        assert par in arestas


def test_pais_de_cada_variavel():
    assert d.pais("situacao_final") == ["desempenho_2s", "mensalidade_em_dia", "bolsista", "idade", "area_curso", "genero"]
    assert d.pais("mensalidade_em_dia") == ["devedor", "bolsista"]
    assert d.pais("idade") == []


def test_dag_sem_ciclos_networkx():
    g = nx.DiGraph(d.ARESTAS)
    assert nx.is_directed_acyclic_graph(g)


def test_pgmpy_representa_mesmo_grafo(motor):
    rede = construir_rede()
    assert set(rede.edges()) == set(d.ARESTAS)
    assert set(rede.nodes()) == set(d.VARIAVEIS)
    assert rede.check_model()


def test_situacao_final_e_sumidouro_e_unico():
    g = nx.DiGraph(d.ARESTAS)
    assert [n for n in g.nodes if g.out_degree(n) == 0] == ["situacao_final"]


def test_especificacao_valida_pelo_validador_generico():
    est = {v: d.estados(v) for v in d.VARIAVEIS}
    assert validar_estrutura(est, d.ARESTAS) == []


def test_todas_as_arestas_tem_justificativa():
    assert all(len(j) > 20 for _, _, j in d.ARESTAS_JUSTIFICADAS)
    assert len(d.ARESTAS_JUSTIFICADAS) == len(set(d.ARESTAS))


# ---- casos inválidos ----
def test_invalido_ciclo_detectado():
    est = {v: d.estados(v) for v in d.VARIAVEIS}
    erros = validar_estrutura(est, d.ARESTAS + [("situacao_final", "idade")])
    assert any("ciclo" in e for e in erros)


def test_invalido_aresta_para_variavel_inexistente():
    est = {v: d.estados(v) for v in d.VARIAVEIS}
    erros = validar_estrutura(est, d.ARESTAS + [("idade", "inexistente")])
    assert any("inexistente" in e for e in erros)


def test_invalido_menos_de_10_variaveis():
    est = {"a": ["x", "y"], "b": ["x", "y"]}
    assert any("mínimo" in e for e in validar_estrutura(est, [("a", "b")]))


def test_invalido_variavel_com_estado_unico():
    est = {v: d.estados(v) for v in d.VARIAVEIS}
    est["turno"] = ["diurno"]
    assert any("2 estados" in e for e in validar_estrutura(est, d.ARESTAS))
