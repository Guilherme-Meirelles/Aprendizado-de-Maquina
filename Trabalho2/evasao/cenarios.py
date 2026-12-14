"""Cenários de utilização da rede (perguntas, evidências, consultas e condições de teste).

Os RESULTADOS não ficam gravados aqui: são calculados por `executar_cenario`
a cada execução (consultas efetivas à rede). `resultados_esperados` são
condições verificáveis — intervalos e relações de ordem — conferidas pelos testes
contra o pgmpy E contra a inferência de referência por força bruta.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .inferencia import MotorInferencia, utilidade_esperada

UTILIDADES = {"evasao": 0.0, "matriculado": 0.5, "formado": 1.0}

CENARIOS: List[Dict[str, Any]] = [
    {
        "id": "C1",
        "titulo": "Risco no ingresso: dois perfis de matrícula",
        "modalidade": "preditiva",
        "pergunta": "Apenas com o que se sabe na matrícula (perfil pessoal, curso e bolsa), como a probabilidade dos três desfechos "
                    "muda entre um perfil de menor risco e um de maior risco, em relação à população geral?",
        "relevancia": "Permite à tutoria identificar, antes de qualquer nota, quem merece acompanhamento mais próximo desde o início.",
        "configuracoes": [
            {"id": "base", "rotulo": "População geral (sem evidência)", "evidencias": {}},
            {"id": "menor", "rotulo": "Menor risco: ≤22 anos, feminino, Saúde, diurno, bolsista, 1ª opção",
             "evidencias": {"idade": "ate_22", "genero": "feminino", "area_curso": "saude", "turno": "diurno",
                            "bolsista": "sim", "ordem_opcao": "primeira"}},
            {"id": "maior", "rotulo": "Maior risco: ≥30 anos, masculino, Tecnologia, noturno, sem bolsa, outra opção",
             "evidencias": {"idade": "a_partir_30", "genero": "masculino", "area_curso": "tecnologia", "turno": "noturno",
                            "bolsista": "nao", "ordem_opcao": "outra"}},
        ],
        "consultas": ["situacao_final"],
        "resultados_esperados": [
            {"tipo": "comparacao", "esq": ["menor", "situacao_final", "evasao"], "op": "<", "dir": ["base", "situacao_final", "evasao"]},
            {"tipo": "comparacao", "esq": ["base", "situacao_final", "evasao"], "op": "<", "dir": ["maior", "situacao_final", "evasao"]},
            {"tipo": "comparacao", "esq": ["maior", "situacao_final", "formado"], "op": "<", "dir": ["menor", "situacao_final", "formado"]},
            {"tipo": "intervalo", "config": "base", "variavel": "situacao_final", "estado": "evasao", "min": 0.28, "max": 0.37},
            {"tipo": "intervalo", "config": "menor", "variavel": "situacao_final", "estado": "evasao", "min": 0.02, "max": 0.15},
            {"tipo": "intervalo", "config": "maior", "variavel": "situacao_final", "estado": "evasao", "min": 0.65, "max": 0.95},
        ],
        "interpretacao": "A informação disponível na matrícula já separa bem os perfis: a probabilidade de evasão fica bem abaixo da média "
                         "no perfil de menor risco e muito acima no de maior risco. Isso é associação estatística entre características e desfecho, "
                         "não prova de que cada característica cause a evasão.",
    },
    {
        "id": "C2",
        "titulo": "Atualização da crença ao longo do 1º ano",
        "modalidade": "preditiva",
        "pergunta": "Para um estudante de ≤22 anos, diurno, de Gestão/Social/Educação e sem bolsa, como a probabilidade de evasão evolui "
                    "conforme chegam novas evidências: desempenho baixo no 1º semestre, propinas atrasadas e desempenho baixo no 2º semestre?",
        "relevancia": "Mostra o valor de monitorar sinais acadêmicos e financeiros ao longo do tempo e quando o risco se torna crítico.",
        "configuracoes": [
            {"id": "e0", "rotulo": "Só o perfil de ingresso", "evidencias": {"idade": "ate_22", "turno": "diurno", "area_curso": "gestao_social_educ", "bolsista": "nao"}},
            {"id": "e1", "rotulo": "+ desempenho 1º sem. baixo", "evidencias": {"idade": "ate_22", "turno": "diurno", "area_curso": "gestao_social_educ", "bolsista": "nao", "desempenho_1s": "baixo"}},
            {"id": "e2", "rotulo": "+ propinas atrasadas", "evidencias": {"idade": "ate_22", "turno": "diurno", "area_curso": "gestao_social_educ", "bolsista": "nao", "desempenho_1s": "baixo", "mensalidade_em_dia": "nao"}},
            {"id": "e3", "rotulo": "+ desempenho 2º sem. baixo", "evidencias": {"idade": "ate_22", "turno": "diurno", "area_curso": "gestao_social_educ", "bolsista": "nao", "desempenho_1s": "baixo", "mensalidade_em_dia": "nao", "desempenho_2s": "baixo"}},
        ],
        "consultas": ["situacao_final"],
        "resultados_esperados": [
            {"tipo": "comparacao", "esq": ["e0", "situacao_final", "evasao"], "op": "<", "dir": ["e1", "situacao_final", "evasao"]},
            {"tipo": "comparacao", "esq": ["e1", "situacao_final", "evasao"], "op": "<", "dir": ["e2", "situacao_final", "evasao"]},
            {"tipo": "comparacao", "esq": ["e2", "situacao_final", "evasao"], "op": "<", "dir": ["e3", "situacao_final", "evasao"]},
            {"tipo": "intervalo", "config": "e3", "variavel": "situacao_final", "estado": "evasao", "min": 0.90, "max": 1.0},
            {"tipo": "intervalo", "config": "e0", "variavel": "situacao_final", "estado": "evasao", "min": 0.20, "max": 0.40},
        ],
        "interpretacao": "Cada evidência adversa empurra a probabilidade de evasão para cima, e a combinação de desempenho baixo com propinas atrasadas "
                         "leva o modelo a uma probabilidade próxima de certeza. O ganho informativo do 2º semestre é pequeno quando o 1º semestre e as propinas "
                         "já são conhecidos, porque essas variáveis já explicam boa parte do desempenho seguinte.",
    },
    {
        "id": "C3",
        "titulo": "Diagnóstico: o que caracteriza quem evade?",
        "modalidade": "diagnóstico",
        "pergunta": "Sabendo que um estudante evadiu (ou que se formou), como mudam as probabilidades de suas condições financeiras e acadêmicas "
                    "em relação à população geral?",
        "relevancia": "Ajuda a identificar quais condições são mais fortemente associadas à evasão e, portanto, quais sinais priorizar nas ações de acompanhamento.",
        "configuracoes": [
            {"id": "base", "rotulo": "População geral", "evidencias": {}},
            {"id": "evadiu", "rotulo": "Evidência: evasão", "evidencias": {"situacao_final": "evasao"}},
            {"id": "formou", "rotulo": "Evidência: formado", "evidencias": {"situacao_final": "formado"}},
        ],
        "consultas": ["mensalidade_em_dia", "bolsista", "desempenho_2s", "idade", "turno", "area_curso"],
        "resultados_esperados": [
            {"tipo": "comparacao", "esq": ["base", "mensalidade_em_dia", "nao"], "op": "<", "dir": ["evadiu", "mensalidade_em_dia", "nao"]},
            {"tipo": "comparacao", "esq": ["evadiu", "bolsista", "sim"], "op": "<", "dir": ["base", "bolsista", "sim"]},
            {"tipo": "comparacao", "esq": ["base", "desempenho_2s", "baixo"], "op": "<", "dir": ["evadiu", "desempenho_2s", "baixo"]},
            {"tipo": "comparacao", "esq": ["evadiu", "mensalidade_em_dia", "nao"], "op": ">", "dir": ["formou", "mensalidade_em_dia", "nao"]},
            {"tipo": "intervalo", "config": "evadiu", "variavel": "mensalidade_em_dia", "estado": "nao", "min": 0.25, "max": 0.40},
            {"tipo": "intervalo", "config": "evadiu", "variavel": "desempenho_2s", "estado": "baixo", "min": 0.50, "max": 0.70},
        ],
        "interpretacao": "Entre os que evadem, propinas atrasadas, desempenho baixo no 2º semestre e ausência de bolsa aparecem bem mais do que na população geral. "
                         "É um raciocínio de diagnóstico (do efeito para as condições associadas): descreve o perfil provável de quem evadiu, "
                         "sem dizer que remover essas condições evitaria a evasão.",
    },
    {
        "id": "C4",
        "titulo": "Prescritivo: comparar ações de apoio (com intervenção do(·))",
        "modalidade": "prescritiva",
        "pergunta": "Para um ingressante noturno, ≥30 anos e de Gestão/Social/Educação, "
                    "qual ação reduz mais a probabilidade de evasão e maximiza a utilidade esperada: nada, conceder bolsa, "
                    "regularizar as propinas (plano de pagamento) ou ambas?",
        "relevancia": "Compara alternativas de decisão com critério explícito (utilidade esperada: formado = 1, matriculado = 0,5, evasão = 0), "
                      "e contrasta P(·|do(X)) com P(·|X) para evidenciar a diferença entre intervir e apenas observar.",
        "utilidades": UTILIDADES,
        "configuracoes": [
            {"id": "nada", "rotulo": "Sem intervenção (perfil observado)",
             "evidencias": {"idade": "a_partir_30", "turno": "noturno", "area_curso": "gestao_social_educ"}},
            {"id": "bolsa", "rotulo": "do(bolsista = sim)", "intervencoes": {"bolsista": "sim"},
             "evidencias": {"idade": "a_partir_30", "turno": "noturno", "area_curso": "gestao_social_educ"}},
            {"id": "plano", "rotulo": "do(propinas em dia = sim)", "intervencoes": {"mensalidade_em_dia": "sim"},
             "evidencias": {"idade": "a_partir_30", "turno": "noturno", "area_curso": "gestao_social_educ"}},
            {"id": "ambas", "rotulo": "do(bolsista = sim) e do(propinas em dia = sim)", "intervencoes": {"bolsista": "sim", "mensalidade_em_dia": "sim"},
             "evidencias": {"idade": "a_partir_30", "turno": "noturno", "area_curso": "gestao_social_educ"}},
            {"id": "obs_bolsa", "rotulo": "Apenas observar bolsista = sim (condicionamento, sem intervir)",
             "evidencias": {"idade": "a_partir_30", "turno": "noturno", "area_curso": "gestao_social_educ", "bolsista": "sim"}},
        ],
        "consultas": ["situacao_final"],
        "resultados_esperados": [
            {"tipo": "comparacao", "esq": ["bolsa", "situacao_final", "evasao"], "op": "<", "dir": ["nada", "situacao_final", "evasao"]},
            {"tipo": "comparacao", "esq": ["plano", "situacao_final", "evasao"], "op": "<", "dir": ["nada", "situacao_final", "evasao"]},
            {"tipo": "comparacao", "esq": ["ambas", "situacao_final", "evasao"], "op": "<", "dir": ["bolsa", "situacao_final", "evasao"]},
            {"tipo": "comparacao", "esq": ["ambas", "situacao_final", "evasao"], "op": "<", "dir": ["plano", "situacao_final", "evasao"]},
            {"tipo": "intervalo", "config": "nada", "variavel": "situacao_final", "estado": "evasao", "min": 0.40, "max": 0.65},
            {"tipo": "intervalo", "config": "ambas", "variavel": "situacao_final", "estado": "evasao", "min": 0.15, "max": 0.35},
        ],
        "interpretacao": "No modelo, as duas ações reduzem a evasão e a combinação reduz mais; a ação de maior utilidade esperada é a recomendada sob o critério definido. "
                         "Nesta estrutura, P(·|do(bolsista=sim)) e P(·|bolsista=sim) ficam muito próximas, porque os caminhos de confusão (escolaridade dos pais, deslocamento) "
                         "são fracos; isso é uma propriedade do modelo, e um fator não modelado (renda, motivação) poderia fazer o efeito real diferir. "
                         "Como o dataset é observacional, a redução real pode ser menor (p.ex., propinas atrasadas podem ser sintoma de uma decisão de abandonar já tomada) "
                         "e o custo das ações não foi modelado.",
    },
    {
        "id": "C5",
        "titulo": "Descritivo: o 1º semestre ainda importa quando o 2º já é conhecido?",
        "modalidade": "descritiva",
        "pergunta": "O desempenho no 1º semestre altera a probabilidade de evasão? E continua alterando depois que se conhecem o desempenho "
                    "no 2º semestre, as propinas e as demais condições que são pais diretos da situação final?",
        "relevancia": "Ilustra independência condicional (separação-d): uma variável pode ser fortemente associada ao desfecho e, ainda assim, "
                      "tornar-se irrelevante quando se conhece o que 'está entre' ela e o desfecho. Evita atribuir ao 1º semestre um efeito direto.",
        "configuracoes": [
            {"id": "d1_baixo", "rotulo": "1º sem. baixo (sem outras evidências)", "evidencias": {"desempenho_1s": "baixo"}},
            {"id": "d1_alto", "rotulo": "1º sem. alto (sem outras evidências)", "evidencias": {"desempenho_1s": "alto"}},
            {"id": "blindado_baixo", "rotulo": "1º sem. baixo + todos os pais da situação final fixados",
             "evidencias": {"desempenho_1s": "baixo", "desempenho_2s": "medio", "mensalidade_em_dia": "sim", "bolsista": "nao",
                            "idade": "ate_22", "area_curso": "gestao_social_educ", "genero": "feminino"}},
            {"id": "blindado_alto", "rotulo": "1º sem. alto + todos os pais da situação final fixados",
             "evidencias": {"desempenho_1s": "alto", "desempenho_2s": "medio", "mensalidade_em_dia": "sim", "bolsista": "nao",
                            "idade": "ate_22", "area_curso": "gestao_social_educ", "genero": "feminino"}},
        ],
        "consultas": ["situacao_final"],
        "resultados_esperados": [
            {"tipo": "comparacao", "esq": ["d1_alto", "situacao_final", "evasao"], "op": "<", "dir": ["d1_baixo", "situacao_final", "evasao"]},
            {"tipo": "igualdade", "esq": ["blindado_baixo", "situacao_final", "evasao"], "dir": ["blindado_alto", "situacao_final", "evasao"], "tol": 1e-9},
            {"tipo": "igualdade", "esq": ["blindado_baixo", "situacao_final", "formado"], "dir": ["blindado_alto", "situacao_final", "formado"], "tol": 1e-9},
            {"tipo": "intervalo", "config": "d1_baixo", "variavel": "situacao_final", "estado": "evasao", "min": 0.55, "max": 0.75},
        ],
        "interpretacao": "Isoladamente, o 1º semestre é muito informativo (a evasão é bem mais provável com desempenho baixo). Porém, quando todos os pais diretos "
                         "da situação final estão fixados, o 1º semestre não altera mais nada: as duas probabilidades coincidem. Na estrutura do modelo, "
                         "o 1º semestre atua apenas por meio do 2º. Essa é uma propriedade da estrutura assumida (independência condicional), "
                         "que se aplica ao modelo e não precisa valer exatamente na realidade.",
    },
]


# --------------------------------------------------------------------------- #
def executar_cenario(cen: Dict[str, Any], motor: Optional[MotorInferencia] = None) -> Dict[str, Dict[str, Any]]:
    """Executa as consultas de um cenário e devolve {config_id: {...resultados...}}."""
    motor = motor or MotorInferencia()
    saida: Dict[str, Dict[str, Any]] = {}
    for conf in cen["configuracoes"]:
        m = motor.intervir(conf["intervencoes"]) if conf.get("intervencoes") else motor
        res = m.consultar(cen["consultas"], conf.get("evidencias"))
        item = {"rotulo": conf["rotulo"], "evidencias": conf.get("evidencias", {}),
                "intervencoes": conf.get("intervencoes", {}), "resultados": res}
        if cen.get("utilidades") and "situacao_final" in res:
            item["utilidade_esperada"] = utilidade_esperada(res["situacao_final"], cen["utilidades"])
        saida[conf["id"]] = item
    return saida


def avaliar_esperados(cen: Dict[str, Any], resultados: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Confere cada condição de `resultados_esperados`. Devolve lista de {descricao, ok, valores}."""
    def val(ref):
        cfg, var, est = ref
        return resultados[cfg]["resultados"][var][est]
    avaliacoes = []
    for cond in cen["resultados_esperados"]:
        if cond["tipo"] == "intervalo":
            v = val((cond["config"], cond["variavel"], cond["estado"]))
            ok = cond["min"] <= v <= cond["max"]
            desc = f'{cond["config"]}: P({cond["variavel"]}={cond["estado"]}) ∈ [{cond["min"]}, {cond["max"]}]'
            avaliacoes.append({"descricao": desc, "ok": ok, "valor": v})
        elif cond["tipo"] == "igualdade":
            a, b = val(cond["esq"]), val(cond["dir"])
            ok = abs(a - b) <= cond["tol"]
            desc = f'P{tuple(cond["esq"])} = P{tuple(cond["dir"])} (tol {cond["tol"]})'
            avaliacoes.append({"descricao": desc, "ok": ok, "valor": (a, b)})
        else:
            a, b = val(cond["esq"]), val(cond["dir"])
            ok = a < b if cond["op"] == "<" else a > b
            desc = f'P{tuple(cond["esq"])} {cond["op"]} P{tuple(cond["dir"])}'
            avaliacoes.append({"descricao": desc, "ok": ok, "valor": (a, b)})
    return avaliacoes
