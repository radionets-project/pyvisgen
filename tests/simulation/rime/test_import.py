import runpy
import sys
from types import ModuleType

import pytest

import pyvisgen.simulation.rime.effects as mod
from pyvisgen.simulation.rime import MATRIX_REGISTRY

pytestmark = pytest.mark.filterwarnings("ignore:.*found in sys.modules:RuntimeWarning")


@pytest.fixture(autouse=True)
def _restore_matrix_registry():
    """Helper fixture to restore MATRIX_REGISTRY which is otherwise
    re-registered by runpy, when it re-runs effects.py. Run automatically
    via autouse.
    """
    saved = dict(MATRIX_REGISTRY)
    yield
    MATRIX_REGISTRY.clear()
    MATRIX_REGISTRY.update(saved)


class TestCupyFinufftImport:
    def run_module(self):
        return runpy.run_module(mod.__name__)

    def test_finufft_available(self, monkeypatch):
        class FakeCupyFinufft:
            pass

        fake = ModuleType("radioft.finufft")
        fake.CupyFinufft = FakeCupyFinufft  # ty:ignore[unresolved-attribute]
        monkeypatch.setitem(sys.modules, "radioft.finufft", fake)

        run = self.run_module()

        assert run["_FINUFFT_AVAIL"] is True
        assert run["_FINUFFT_ERROR"] == ""
        assert run["CupyFinufft"] is FakeCupyFinufft

    def test_finufft_missing(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "radioft.finufft", None)

        run = self.run_module()

        assert run["_FINUFFT_AVAIL"] is False
        assert "radioft.finufft" in run["_FINUFFT_ERROR"]
        assert "CupyFinufft" not in run
