# Análise da Evasão no Ensino Superior por meio de Redes Bayesianas

Trabalho prático de AMMCI (UEM 2026) — Matheus Kochepki Campaner (RA 126609), Guilherme José Monteiro Meirelles (RA 133994), Yara Furuzawa Scramin (RA 130296).

Rede bayesiana **construída manualmente** (13 variáveis discretas, 22 arestas, DAG) sobre o dataset *Predict Students' Dropout and Academic Success* (Realinho et al., 2022). Pergunta principal: **qual é a probabilidade de um estudante evadir, permanecer matriculado ou se formar, dadas suas características pessoais, acadêmicas e financeiras?**

Nenhuma estrutura ou probabilidade foi aprendida por algoritmo. As CPTs foram definidas pela equipe (conhecimento de domínio + estatísticas descritivas publicadas no artigo). Detalhes em `Especificacao_Trabalho.docx`.

## Instalação (Python ≥ 3.10)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Executar

| O que | Comando |
|---|---|
| **Testes automatizados** (145 testes) | `python -m pytest -v` |
| Todos os cenários (consultas reais à rede) | `python -m evasao.executar_cenarios` |
| Consulta com evidências do usuário | `python -m evasao.consultar -c situacao_final -e idade=a_partir_30 -e mensalidade_em_dia=nao` |
| Intervenção do(·) | `python -m evasao.consultar -c situacao_final -i bolsista=sim -e idade=a_partir_30` |
| Listar variáveis e estados válidos | `python -m evasao.consultar --listar` |
| Comparar a rede com 40 estatísticas descritivas do dataset | `python -m evasao.calibracao` |
| Regenerar `modelo.json` | `python -m evasao.exportar_modelo` |
| Regenerar figura da rede (`figuras/rede.png`) | `python -m evasao.visualizar` (usa Graphviz `dot` se existir; senão, matplotlib) |
| Comparar a rede com o CSV (marginais e taxas por grupo) | `python -m evasao.verificar_dataset dados/dataset.csv` |

Rode os comandos a partir da pasta raiz (onde está este README). Nenhuma edição manual de código é necessária.

## Organização

```
evasao/definicao.py          variáveis, estados, arestas (com justificativa) e CPTs  ← única fonte de verdade
evasao/rede.py               constrói a DiscreteBayesianNetwork (pgmpy)
evasao/inferencia.py         MotorInferencia: consultas, validação de evidências, intervenção do(·), utilidade esperada
evasao/validacao.py          validadores genéricos de estrutura (DAG) e CPTs (limites, completude, soma)
evasao/cenarios.py           5 cenários (pergunta, evidências, consultas, condições esperadas, interpretação)
evasao/executar_cenarios.py  executa e imprime os cenários
evasao/exportar_modelo.py    gera modelo.json;  evasao/carregar_modelo.py reconstrói a rede só a partir do JSON
evasao/referencia.py         inferência por força bruta (independente do pgmpy) usada nos testes
evasao/calibracao.py         compara a rede com estatísticas publicadas
evasao/visualizar.py         desenho do DAG
evasao/consultar.py          interface de linha de comando
tests/                       pytest: estrutura, probabilidades, consultas, cenários, modelo.json, calibração
Especificacao_Trabalho.docx    relatório (inclui a seção de uso de IA)
Slides_Evasao_BN.pptx          slides da apresentação (15 min)
modelo.json                  descrição da rede independente de biblioteca  (leia COMO_LER_modelo.md)
```

## Bibliotecas e contribuição

- **pgmpy 1.1.2** — `DiscreteBayesianNetwork`, `TabularCPD` (representação da rede e das CPTs, `check_model`) e `VariableElimination` (inferência exata).
- **networkx** — verificação de acíclico (DAG), análise estrutural e ordenação topológica para o desenho.
- **numpy** — inferência de referência por enumeração da conjunta (testes).
- **matplotlib** (+ Graphviz opcional) — figura do DAG.
- **pandas** — somente no script opcional `verificar_dataset.py`.
- **pytest** — testes automatizados.

## Dataset

Kaggle: <https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention>.
Origem: <https://doi.org/10.5281/zenodo.5777339> (CC BY 4.0). Artigo: Realinho et al., *Data* 2022, 7(146), <https://doi.org/10.3390/data7110146>.
O CSV (`dados/dataset.csv`, CC BY 4.0, 4.424 registros) vem incluído apenas para a conferência descritiva por `verificar_dataset.py`; ele **não** é necessário para executar a rede nem os testes, e **nenhum parâmetro foi aprendido dele**: as CPTs foram definidas à mão (raízes = proporções observadas; condicionais escolhidas e ajustadas manualmente).

## Limitações (resumo)

Associação ≠ causalidade; dados de uma única instituição portuguesa (não generalizáveis ao Brasil); CPTs elicitadas manualmente e conferidas por estatísticas agregadas (maior diferença 5,5 p.p.); leituras do(·) assumem o grafo como causal.
