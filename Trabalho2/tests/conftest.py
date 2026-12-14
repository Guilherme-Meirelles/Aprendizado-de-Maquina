import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evasao import referencia  # noqa: E402
from evasao.inferencia import MotorInferencia  # noqa: E402


@pytest.fixture(scope="session")
def motor():
    return MotorInferencia()


@pytest.fixture(scope="session")
def conjunta():
    return referencia.conjunta()


@pytest.fixture(scope="session")
def caminho_json():
    return Path(__file__).resolve().parent.parent / "modelo.json"
