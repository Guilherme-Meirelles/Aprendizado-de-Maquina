# Como interpretar o `modelo.json`

JSON UTF-8 válido, sem chaves duplicadas, independente de biblioteca. Chaves de primeiro nível:

| Chave | Conteúdo |
|---|---|
| `projeto` | título, tema, integrantes, `dataset` (nome, `fonte_kaggle`, `fonte_original`, `artigo_descritor`, `licenca`), tipos de análise e aviso de causalidade |
| `variaveis` | lista de `{id, nome, descricao, grupo, coluna_dataset, estados:[{id, rotulo, interpretacao}]}`. O `id` é único e é o identificador usado em todo o arquivo |
| `estrutura.arestas` | lista de `{pai, filho, justificativa}` (arestas direcionadas pai → filho) |
| `estrutura.pais` | para cada variável, a lista **ordenada** de seus pais (vazia = raiz) |
| `probabilidades` | uma CPT por variável: `{variavel, pais, estados, metodo, linhas}` |
| `cenarios` | `{id, titulo, modalidade, pergunta, relevancia, configuracoes, variaveis_consultadas, utilidades, resultados_esperados}` |
| `metadados_execucao` | data, versão do Python e das bibliotecas, casas decimais e tolerância de soma |

## CPTs

Cada elemento de `linhas` é **uma configuração dos pais**:

```json
{"configuracao_pais": {"devedor": "sim", "bolsista": "nao"},
 "probabilidades": {"sim": 0.38, "nao": 0.62}}
```

Leia: P(mensalidade_em_dia = sim | devedor = sim, bolsista = nao) = 0,38. As probabilidades de cada linha estão em [0,1] e somam 1. Para variáveis raiz, `pais` é `[]` e `configuracao_pais` é `{}` (distribuição a priori). O número de linhas de cada CPT é o produto das cardinalidades dos pais (ex.: `situacao_final` tem 3·2·2·3·5·2 = 360 linhas).

## Cenários

- `configuracoes[].evidencias`: variável → estado observado; `intervencoes`: variável → estado forçado, com semântica do(·) (grafo mutilado).
- `resultados_esperados` (condições verificáveis, não valores colados): `intervalo` (P entre `min` e `max`), `comparacao` (`esq` `<`/`>` `dir`, com `[configuracao, variavel, estado]`) e `igualdade` (diferença ≤ `tol`).
- Os resultados numéricos **não** estão no JSON: são calculados a cada execução (`python -m evasao.executar_cenarios`).

## Consistência

`tests/test_modelo_json.py` confere que o arquivo coincide com a rede do código, que é válido e que uma rede reconstruída **apenas** do JSON (`evasao/carregar_modelo.py`) responde igual à rede em código. Para regenerar: `python -m evasao.exportar_modelo`.
