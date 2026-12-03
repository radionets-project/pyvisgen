from __future__ import annotations

from importlib.metadata import entry_points
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable

from pyvisgen import __version__
from pyvisgen.utils.logging import setup_logger

LOGGER = setup_logger(__name__)

MATRIX_GROUP = "pyvisgen.matrices"
FT_GROUP = "pyvisgen.ft"
GRIDDING_GROUP = "pyvisgen.gridding"


class Manager:
    "Abstract base class for the pyvisgen plugin manager."

    def _get_avail_plugins(self, group: str) -> dict[str, Callable]:
        """Classmethod that discovers all available plugins
        in a given entry point group.

        Returns
        -------
        dict
            Dictionary containing all available plugins
            in the given entry point group.
        """
        self.plugins = {}

        eps = entry_points()
        if group not in eps.groups:
            raise ValueError(f"Entry point group '{group}' not found!")

        if hasattr(eps, "select"):
            gridding_plugins = eps.select(group=group)

        for entry_point in gridding_plugins:
            try:
                plugin_class = entry_point.load()
                self.plugins[entry_point.name] = plugin_class
            except ImportError as e:
                LOGGER.warning(
                    f"Failed to load plugin {entry_point.name} in {group}: {e}"
                )

        return self.plugins

    def _get_plugin(self, name, group):
        plugins: dict[str, Callable] = self._get_avail_plugins(group=group)
        if not list(plugins.keys()):
            raise ValueError(
                f"No plugins available in entry point group '{group}'! "
                "Make sure you have installed a package providing plugins compatible "
                f"with pyvisgen {__version__}, e.g. pyvisgrid.gridder from pyvisgrid "
                "(uv pip install pyvisgrid)!"
            )
        if name == "default":
            return plugins["pyvisgrid.gridder"]

        if name not in plugins:
            raise ValueError(
                f"Plugin '{name}' not found. Available: {list(plugins.keys())}"
            )

        return plugins[name]


class PluginManager(Manager):
    """Plugin manager class for pyvisgen."""

    @classmethod
    def get_gridder(cls, name: str = "pyvisgrid.gridder") -> Callable:
        """Get a specific gridding plugin by name.

        Parameters
        ----------
        name : str, optional
            Name of the gridder plugin. The plugin has to be part of
            the 'pyvisgen.gridding' entry point group. Raises a ValueError
            if no plugin is found in that group. Default: ``'pyvisgrid.gridder'``

        Return
        ------
        instance or callable
            Gridder plugin for the given name.

        Raises
        ------
        ValueError
            If no plugins are found in the 'pyvisgen.gridding' entry point group.
        ValueError
            If plugin 'name' was not found.

        Notes
        -----
        The ``'pyvisgrid.gridder`` plugin can be installed with pyvisgrid:

        .. code-block: shell-session

           $ uv pip install pyvisgrid

        """
        instance = cls()
        gridding_plugin = instance._get_plugin(name, group=GRIDDING_GROUP)

        return gridding_plugin

    @classmethod
    def get_ft(cls, name: str) -> Callable:
        """Get a specific gridding plugin by name.

        Parameters
        ----------
        name : str, optional
            Name of the Fourier transform plugin. The plugin has to be part of
            the 'pyvisgen.ft' entry point group. Raises a ValueError
            if no plugin is found in that group.

        Return
        ------
        instance or callable
            Fourier transform plugin for the given name.

        Raises
        ------
        ValueError
            If no plugins are found in the 'pyvisgen.ft' entry point group.
        ValueError
            If plugin 'name' was not found.
        """
        instance = cls()
        ft_plugin = instance._get_plugin(name, group=FT_GROUP)

        return ft_plugin

    @classmethod
    def get_matrix_names(cls) -> list[str]:
        """Names of all RIME matrix plugins in the ``'pyvisgen.matrices'``
        entry point group. The plugins are not loaded.

        Returns
        -------
        list[str]
            Sorted names of the matrix plugins. Empty if no package
            provides matrix plugins.
        """
        return sorted(entry_points().select(group=MATRIX_GROUP).names)

    @classmethod
    def get_matrix(cls, name: str) -> type:
        """Get a RIME matrix plugin by name.

        Only the requested entry point is loaded.

        Parameters
        ----------
        name : str
            Name of the matrix plugin. The plugin has to be part of the
            ``'pyvisgen.matrices'`` entry point group and must be a
            subclass of :class:`~pyvisgen.simulation.rime.JonesMatrix`.

        Return
        ------
        type
            :class:`~pyvisgen.simulation.rime.JonesMatrix` subclass.

        Raises
        ------
        ValueError
            If no plugin named ``name`` is installed.
        ImportError
            If the plugin cannot be loaded.
        TypeError
            If the plugin is not a :class:`~pyvisgen.simulation.rime.JonesMatrix`
            subclass.

        Notes
        -----
        Packages provide matrix plugins in their ``pyproject.toml``:

        .. code-block:: toml

            [project.entry-points."pyvisgen.matrices"]
            ionosphere = "my_package.effects:Ionosphere"
        """
        from pyvisgen.simulation.rime import JonesMatrix

        matches = entry_points().select(group=MATRIX_GROUP, name=name)
        if not matches:
            raise ValueError(
                f"Matrix plugin '{name}' not found. Available: {cls.get_matrix_names()}"
            )

        entry_point = next(iter(matches))
        try:
            plugin = entry_point.load()
        except (ImportError, AttributeError) as e:
            dist = getattr(entry_point.dist, "name", "unknown package")
            raise ImportError(
                f"Failed to load matrix plugin '{name}' ({entry_point.value}) "
                f"provided by {dist}: {e}"
            ) from e

        if not (isinstance(plugin, type) and issubclass(plugin, JonesMatrix)):
            raise TypeError(
                f"Matrix plugin '{name}' ({entry_point.value}) is not a "
                "subclass of pyvisgen.simulation.rime.JonesMatrix."
            )

        return plugin
