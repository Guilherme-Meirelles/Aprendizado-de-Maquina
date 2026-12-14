"""A rede reproduz, em ordem de grandeza, as estatísticas descritivas publicadas (checagem externa)."""
import pytest

from evasao.calibracao import PUBLICADO, TOLERANCIA, tabela


@pytest.mark.parametrize("linha", tabela(), ids=[p[0] for p in PUBLICADO])
def test_proximo_do_publicado(linha):
    desc, pub, mod, dif = linha
    assert abs(dif) <= TOLERANCIA, f"{desc}: artigo {pub:.1%} vs modelo {mod:.1%}"
