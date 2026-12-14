import sys
from importlib.metadata import EntryPoint, EntryPoints
from logging import WARNING
from types import SimpleNamespace

import pytest
import torch
from numpy.testing import assert_raises

from pyvisgen._plugin_manager import Manager, PluginManager


@pytest.fixture(scope="module")
def manager() -> Manager:
    return Manager()


@pytest.fixture(scope="module")
def plugin_manager() -> PluginManager:
    return PluginManager()


class TestManager:
    @pytest.fixture
    def group(self) -> str:
        return "pyvisgen.gridding"

    def test_get_avail_plugins_group_invalid(self, manager: Manager) -> None:
        group = "pyvisgen.this_group_does_not_exist"

        with pytest.raises(ValueError) as excinfo:
            manager._get_avail_plugins(group)

        assert f"Entry point group '{group}' not found!" in str(excinfo.value)

    def test_get_avail_plugins_entry_point_load(
        self, mocker, caplog, group: str, manager: Manager
    ) -> None:
        mock_ep_select = mocker.patch(
            "pyvisgen._plugin_manager.entry_points",
            return_value=EntryPoints(
                [EntryPoint(name="this_ep_does_not_exist", value="none", group=group)]
            ),
        )

        with caplog.at_level(WARNING):
            manager._get_avail_plugins(group)

        assert "Failed to load plugin" in caplog.text
        assert mock_ep_select.called

    def test_get_plugins_no_plugins(self, mocker, group: str, manager: Manager) -> None:
        mock_get_avail_plugins = mocker.patch.object(
            manager, "_get_avail_plugins", return_value={}
        )

        with pytest.raises(ValueError) as excinfo:
            manager._get_plugin("", group)

        mock_get_avail_plugins.assert_called_with(group=group)
        assert f"No plugins available in entry point group '{group}'!" in str(
            excinfo.value
        )


class TestPluginManager:
    def test_get_gridder(self, plugin_manager: PluginManager) -> None:
        gridder = plugin_manager.get_gridder("pyvisgrid.gridder")
        assert gridder.__name__ == "Gridder"  # type: ignore

    def test_get_gridder_raises(self, plugin_manager: PluginManager) -> None:
        assert_raises(
            ValueError, plugin_manager.get_gridder, "this_gridder_plugin_does_not_exist"
        )

    def test_get_ft(self, mocker, plugin_manager: PluginManager) -> None:
        mock_ft_plugin = mocker.MagicMock()
        mock_ft_plugin.__name__ = "CupyFinufft"
        mock_get_avail_plugins = mocker.patch(
            "pyvisgen._plugin_manager.Manager._get_avail_plugins",
            return_value={"radioft": mock_ft_plugin},
        )

        ft = plugin_manager.get_ft("radioft")

        mock_get_avail_plugins.assert_called_with(group="pyvisgen.ft")

        assert ft.__name__ == mock_ft_plugin.__name__  # type: ignore

    def test_get_ft_raises(self, plugin_manager: PluginManager) -> None:
        assert_raises(
            ValueError, plugin_manager.get_ft, "this_ft_plugin_does_not_exist"
        )


PLUGIN_MODULE = """
import torch

from pyvisgen.simulation.rime import JonesMatrix


class TestMatrix(JonesMatrix):
    structure = "scalar"
    antenna_based = False
    direction_dependent = False

    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale

    @classmethod
    def from_observation(cls, obs, **kwargs):
        return cls(scale=obs.scale, **kwargs)

    def forward(self, ctx):
        return torch.full(
            (1, 1), self.scale, dtype=torch.complex128, device=ctx.device
        )


NotAMatrix = int
"""


class TestMatrixPlugins:
    @pytest.fixture(autouse=True)
    def matrix_plugin(self, tmp_path, monkeypatch):

        pkg = tmp_path / "pyvisgen_test_plugin"
        pkg.mkdir()
        (pkg / "__init__.py").write_text(PLUGIN_MODULE)

        dist = tmp_path / "pyvisgen_test_plugin-0.1.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: pyvisgen-test-plugin\nVersion: 0.1\n"
        )
        (dist / "entry_points.txt").write_text(
            "[pyvisgen.matrices]\n"
            "ionosphere = pyvisgen_test_plugin:TestMatrix\n"
            "not_a_matrix = pyvisgen_test_plugin:NotAMatrix\n"
            "missing = pyvisgen_test_plugin:DoesNotExist\n"
            "beam = pyvisgen_test_plugin:TestMatrix\n"
        )

        monkeypatch.syspath_prepend(str(tmp_path))
        yield
        sys.modules.pop("pyvisgen_test_plugin", None)

    def test_no_plugins(self, mocker) -> None:
        mocker.patch(
            "pyvisgen._plugin_manager.entry_points", return_value=EntryPoints([])
        )

        assert PluginManager.get_matrix_names() == []
        with pytest.raises(
            ValueError, match="Matrix plugin 'does_not_exist' not found"
        ):
            PluginManager.get_matrix("does_not_exist")

    def test_get_matrix_names(self) -> None:
        assert set(PluginManager.get_matrix_names()) <= {
            "ionosphere",
            "beam",
            "missing",
            "not_a_matrix",
        }

    def test_get_matrix(self) -> None:
        from pyvisgen.simulation.rime import JonesMatrix

        plugin = PluginManager.get_matrix("ionosphere")

        assert issubclass(plugin, JonesMatrix)
        assert plugin.__name__ == "TestMatrix"

    def test_get_matrix_not_a_matrix(self) -> None:
        with pytest.raises(TypeError, match="not a subclass"):
            PluginManager.get_matrix("not_a_matrix")

    def test_get_matrix_load_error(self) -> None:
        with pytest.raises(ImportError, match="provided by pyvisgen-test-plugin"):
            PluginManager.get_matrix("missing")

    def test_build_matrix(self) -> None:
        from pyvisgen.simulation.rime import build_matrix, parse_effects

        obs = SimpleNamespace(scale=3.0)

        assert build_matrix("ionosphere", obs).scale == 3.0
        chain = parse_effects("ionosphere * fourier", obs)
        assert [type(t).__name__ for t in chain] == ["TestMatrix", "Fourier"]

    def test_builtin_shadows_plugin(self) -> None:
        from pyvisgen.simulation.rime import Beam, build_matrix

        obs = SimpleNamespace(
            array=SimpleNamespace(diam=torch.ones(3)), dec=torch.tensor(10.0)
        )

        with pytest.warns(UserWarning, match="colliding"):
            assert isinstance(build_matrix("beam", obs), Beam)

    def test_unknown_lists_plugins(self) -> None:
        from pyvisgen.simulation.rime import build_matrix

        with pytest.raises(ValueError, match="installed plugins: .*'ionosphere'"):
            build_matrix("troposphere", None)
