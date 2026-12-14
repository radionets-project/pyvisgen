Pyvisgen v0.10.0 (2026-12-14)
=============================


API Changes
-----------

- Removed the unused ``ra`` argument from :func:`~pyvisgen.simulation.angular_distance` and :func:`~pyvisgen.simulation.calc_beam`, as well as the ``RIMEScan.ra`` attribute. The beam is centred on the phase centre and the RA offset in ``rd`` is already given relative to it. [`#174 <https://github.com/radionets-project/pyvisgen/pull/174>`__]

- The ``normalize`` option in :func:`~pyvisgen.simulation.vis_loop` was removed. The ``sampling`` section of the configuration is now ``False``, which gives visibilities in the standard convention with ``V_11 = V_22 = I``. [`#179 <https://github.com/radionets-project/pyvisgen/pull/179>`__]

- Store the polarization mode in ``obs/polarization`` of UVH5 files written by
  :class:`~pyvisgen.io.datawriters.UVH5Writer` and read it back in
  :class:`~pyvisgen.io.datareaders.UVH5Reader`. [`#184 <https://github.com/radionets-project/pyvisgen/pull/184>`__]


Bug Fixes
---------

- fix primary beam calculation which was factor of 2 too narrow [`#173 <https://github.com/radionets-project/pyvisgen/pull/173>`__]

- Fixed the image grid: :attr:`~pyvisgen.simulation.Observation.lm` is now a uniform, square grid in the direction cosines (SIN projection) and :attr:`~pyvisgen.simulation.Observation.rd` is derived from it by inverting the projection, so pixels are square at any declination. :func:`~pyvisgen.simulation.angular_distance` now uses the great-circle separation to match the new ``rd`` convention. A warning is now logged if the field of view is too large for the SIN projection, i.e. if the corner pixels of ``lm`` have :math:`l^2 + m^2 > 1`, which is the case above :math:`\sqrt{2}` rad (about 81 degrees). [`#174 <https://github.com/radionets-project/pyvisgen/pull/174>`__]

- Fixed an extra uv point that was created in the gap between two consecutive scans in :meth:`~pyvisgen.simulation.Baselines.get_valid_subset`. Also fixed :meth:`~pyvisgen.simulation.observation.Scan.get_num_timesteps` so that the whole duration of a scan is covered: the last time step is now the end of the scan, also for durations that are not divisible by the integration time or are affected by rounding errors. [`#177 <https://github.com/radionets-project/pyvisgen/pull/177>`__]

- Fixed ``SimulateDataSet.calc_time_steps`` so that the time steps used for testing the random sampling parameters match the scans of the simulated observation. Previously, the start of each scan did not include the scan duration. The scans are now calculated by the new function ``create_scans``, which is also used by :class:`~pyvisgen.simulation.Observation`. [`#178 <https://github.com/radionets-project/pyvisgen/pull/178>`__]

- Fixed the normalization of the visibilities, the noise and the weights, which did not follow the standard convention of UVFITS files and measurement sets. The visibilities now hold ``V_11 = V_22 = I`` for an unpolarised source by default, the noise of one parallel hand follows the radiometer equation, and the weights are the inverse variance of the visibilities in the file. Before, the UVFITS file had half of the flux, and the noise was too high by a factor of :math:`\sqrt{2}` in Stokes I. [`#179 <https://github.com/radionets-project/pyvisgen/pull/179>`__]

- Fixed a bug where :class:`~pyvisgen.simulation.Observation` would receive the same set of parameters for every image in a bundle in :class:`~pyvisgen.dataset.SimulateDataSet`. [`#182 <https://github.com/radionets-project/pyvisgen/pull/182>`__]


New Features
------------

- Added :class:`~pyvisgen.layouts.ArrayDisplay` class that allows visualizing any :class:`~pyvisgen.layouts.Stations` object. [`#159 <https://github.com/radionets-project/pyvisgen/pull/159>`__]

- Added UVH5 file reader :class:`~pyvisgen.io.datareaders.UVH5Reader` that allows reading UVH5 data quickly as pyvisgen/pyvisgrid-compatible dataclass objects [`#183 <https://github.com/radionets-project/pyvisgen/pull/183>`__]


Maintenance
-----------

- Fixed the violations reported by the default rule set of ruff 0.16, which made the ``ruff-check`` pre-commit hook fail. This includes using ``instance = cls()`` instead of reassigning ``cls`` in the classmethods of :class:`~pyvisgen.dataset.SimulateDataSet` and :class:`~pyvisgen.io.DataConverter`, as well as replacing ``dict()`` calls and unnecessary list comprehensions with literals and generators. No behaviour changes are intended. [`#175 <https://github.com/radionets-project/pyvisgen/pull/175>`__]


Refactoring and Optimization
----------------------------

Pyvisgen v0.9.0 (2026-08-19)
============================


API Changes
-----------


Bug Fixes
---------

- add four missing antennas for MeerKat layout [`#150 <https://github.com/radionets-project/pyvisgen/pull/150>`__]

- Fixed an indexing bug where images in bundles would be repeatedly overwritten if bundle size is greater than 1. The uvh5 writer now correctly creates one file per image. [`#152 <https://github.com/radionets-project/pyvisgen/pull/152>`__]

- Fixed a critical bug where the rd-grid in :class:`~pyvisgen.simulation.Observation` would result in squeezed source images. The RA-axis of the rd-grid is now scaled by the cosine of the declination. [`#166 <https://github.com/radionets-project/pyvisgen/pull/166>`__]


New Features
------------

- allow sinlge values for simulation config (bypass random value drawing) [`#150 <https://github.com/radionets-project/pyvisgen/pull/150>`__]

- The UVH5 writer now also writes timestamps to the file under the ``times`` key. [`#153 <https://github.com/radionets-project/pyvisgen/pull/153>`__]

- Added a new group ``obs`` containing ``ra``/``dec`` and ``layout`` to UVH5 files. [`#154 <https://github.com/radionets-project/pyvisgen/pull/154>`__]

- Added layout for the LOw-Frequency ARray (LOFAR) Two-metre Sky Survey (LoTSS) [`#158 <https://github.com/radionets-project/pyvisgen/pull/158>`__]


Maintenance
-----------


Refactoring and Optimization
----------------------------

- add channel bandwidths to UVH5Writer [`#150 <https://github.com/radionets-project/pyvisgen/pull/150>`__]

Pyvisgen 0.8.0 (2026-04-26)
===========================


API Changes
-----------

- Renamed the ``noisy`` configuration key to ``noise_level`` to reflect that the value can represent either an SEFD (Jy) or T_sys/η (K) depending on the chosen mode.

- Moved ``noise_level``, ``noise_mode``, and ``telescope`` from :class:`~pyvisgen.io.config.SamplingConfig` into a dedicated :class:`~pyvisgen.io.config.NoiseConfig` class, accessible as a new ``[noise]`` section in the TOML configuration. Added a ``band`` key to :class:`~pyvisgen.io.config.NoiseConfig` for selecting a frequency band from the telescope noise config. [`#147 <https://github.com/radionets-project/pyvisgen/pull/147>`__]


Bug Fixes
---------

- Fixed the output file name and included objects of :class:`~pyvisgen.io.PTWriter` [`#132 <https://github.com/radionets-project/pyvisgen/pull/132>`__]

- Fixed reshaping of X1 and X2 in apply_finufft to first permute the axes, ensuring the data is in the correct order for further processing [`#143 <https://github.com/radionets-project/pyvisgen/pull/143>`__]

- Fixed a bug where setting the gridder to default would trigger the fallback instead of using ``pyvisgrid.gridder`` directly [`#146 <https://github.com/radionets-project/pyvisgen/pull/146>`__]


New Features
------------

- Added data format converter (:class:`pyvisgen.io.DataConverter`) that enables fast conversion between HDF5, WebDatset, and PyTorch files

- Added CLI tool (``$ pyvisgen convert``) for the new data format converter [`#132 <https://github.com/radionets-project/pyvisgen/pull/132>`__]

- Breaking Change: Refactored now removed :func:`pyvisgen.simulation.scan.rime` function as a new class-based API :class:`~pyvisgen.simulation.scan.RIMEScan`
  With this structure, the `CupyFinufft` wrapper can now be initialized correctly with the actual observation parameters instead of hard coded parameters. [`#145 <https://github.com/radionets-project/pyvisgen/pull/145>`__]

- Added station id pairs to ValidBaselineSubset that allow making stations unavailable for observations [`#146 <https://github.com/radionets-project/pyvisgen/pull/146>`__]

- Added elevation-dependent noise simulation via ``noise_mode='tsys'``, where the system temperature T_sys/η and a telescope-specific lookup table determine the per-baseline SEFD as a function of elevation.

- Added per-telescope noise parameters as external TOML files under ``resources/noise_configs/``. Each file supports multiple frequency bands via ``[bands.<name>]`` sections. The active band is selected with a new ``band`` parameter; if omitted, the first defined band is used. ``available_telescopes()`` lists all installed configs. An informative ``UserWarning`` is emitted before the ``ValueError`` when an unknown telescope is requested.

- Added natural visibility weights (1/σ²) to the :class:`~pyvisgen.simulation.Visibilities` dataclass and propagated them into the FITS writer output.

- Added :class:`~pyvisgen.io.datawriters.UVH5Writer` for writing visibilities in the UVH5 format, including UVW coordinates, LMN direction cosines, all four polarisation products, natural weights, frequency bands, station-pair indices, and the sky image.

- Added ``st_id_pairs`` (shape ``n_baselines x 2``) to :class:`~pyvisgen.simulation.Visibilities` and propagated it through the simulation pipeline into the UVH5 output.

- Added ``fits_out_path`` to :class:`~pyvisgen.io.config.BundleConfig` as an optional secondary FITS output directory alongside ``writer = "UVH5Writer"``. [`#147 <https://github.com/radionets-project/pyvisgen/pull/147>`__]


Maintenance
-----------

- Fixed ``astropy>7`` compatibility issues

- Bumped up astropy dependency version to `7.2.0`

- Replaced ``np.chararray`` with ``np.array`` and unicode dtypes to get rid of deprecation warnings [`#134 <https://github.com/radionets-project/pyvisgen/pull/134>`__]

- Updated the entire test framework with unit tests that are more efficient than the old tests. The tests now consist of more unit tests and do not run the entire simulation pipeline every time.

- Removed `tomli` from dependencies and test requirements in `pyproject.toml`, added `pytest-mock` as a new test dependency

- Updated type hints across the codebase

- Added `dataset_type` as an argument/attribute to `FITSWriter` for consistency with other writer classes

- Removed unused submodule `pyvisgen.fits.data`

- Updated `__getitem__` method of `ValidBaselineSubset` dataclass to return `ValidBaselinesSubset` object, similar to `Baselines` dataclass

- `pyvisgen.simulation.array.Array` now has updated property names `relative_pos` and `antenna_pairs`. Removed `calc_relative_pos` method that would just get the `relative_pos` property. [`#136 <https://github.com/radionets-project/pyvisgen/pull/136>`__]

- Set finufft as default in config [`#146 <https://github.com/radionets-project/pyvisgen/pull/146>`__]


Refactoring and Optimization
----------------------------

Pyvisgen 0.7.1 (2025-12-11)
===========================


API Changes
-----------


Bug Fixes
---------


New Features
------------


Maintenance
-----------

- Removed ``toma`` dependency in favor of own implementation for batch size reduction (:func:`~pyvisgen.utils.batch_size.adaptive_batch_size`) [`#129 <https://github.com/radionets-project/pyvisgen/pull/129>`__]

- Renamed ``codecarbon`` submodule to ``carbon_tracking`` [`#130 <https://github.com/radionets-project/pyvisgen/pull/130>`__]


Refactoring and Optimization
----------------------------

Pyvisgen 0.7.0 (2025-12-10)
===========================


API Changes
-----------


Bug Fixes
---------

- Changed indexing of `UV` and `RD` grid calculations using `torch.meshgrid` to `xy` instead of `ij`. This avoids confusion between x and y systems and row and column systems and fixes the long-standing issue of inverted and rotated visbilities. [`#103 <https://github.com/radionets-project/pyvisgen/pull/103>`__]

- Fixed a bug which raised an AttributeError when using a :func:`~torch.tensor` in an :class:`~astropy.coordinates.SkyCoord` object [`#110 <https://github.com/radionets-project/pyvisgen/pull/110>`__]


New Features
------------

- Enhanced dropping of ``station_name`` column in ``src/pyvisgen/layouts/layout.py``
- Reworked scan calculation using ``Scan`` dataclass, which stores start time, end time, integration time and seperation for each scan. This allows the usage of arrays as ``scan_seperation``, ``scan_duration`` and ``integration_time``. That way it is now possible to replicate the (u,v) space calculation of a real measurement.
- Enhanced docstrings for Observation class by adding units to the physical quantities. [`#94 <https://github.com/radionets-project/pyvisgen/pull/94>`__]

- Added ``cufinufft`` backend for faster visibility calculations [`#101 <https://github.com/radionets-project/pyvisgen/pull/101>`__]

- Removed gridding methods and replace it with [``pyvisgrid``](https://github.com/radionets-project/pyvisgrid)
- Added ``pyvisgrid`` as dependency
- Moved the dataset creation, utility methods and scripts to the new :mod:`pyvisgen.dataset` module.
- Fixed typo ``sensitivty_cut`` for dataset config [`#105 <https://github.com/radionets-project/pyvisgen/pull/105>`__]

- Added plugin support to pyvisgen, allowing external gridder plugins to be used inside the simulation loop [`#108 <https://github.com/radionets-project/pyvisgen/pull/108>`__]

- Added new config system based on pydantic
- Added contextmanager-based file writing to :mod:`pyvisgen.dataset.dataset` [`#117 <https://github.com/radionets-project/pyvisgen/pull/117>`__]

- Added PTWriter class for saving data in PyTorch (.pt) format [`#118 <https://github.com/radionets-project/pyvisgen/pull/118>`__]

- Added optional CodeCarbon tracker to pyvisgen [`#119 <https://github.com/radionets-project/pyvisgen/pull/119>`__]

- Added a WebDataset writer to the available data writers of pyvisgen [`#122 <https://github.com/radionets-project/pyvisgen/pull/122>`__]

- Added new main CLI tool merging the old ``pyvisgen-simulate`` and ``pyvisgen-quickstart`` commands
  into one tool that can be accessed through the new ``pyvisgen`` command (see ``$ pyvisgen --help``). [`#123 <https://github.com/radionets-project/pyvisgen/pull/123>`__]

- Added Fourier transform option to configuration system, that allows changing the Fourier transform for the simulation [`#127 <https://github.com/radionets-project/pyvisgen/pull/127>`__]


Maintenance
-----------

- Changed default symmetry overlap to 5 px in :func:`pyvisgen.dataset.utils.save_fft_pair` [`#106 <https://github.com/radionets-project/pyvisgen/pull/106>`__, `#107 <https://github.com/radionets-project/pyvisgen/pull/107>`__]

- Removed :func:`pyvisgen.dataset.utils.save_fft_pair` and :func:`pyvisgen.dataset.utils.test_shapes` as they are now part of the DataWriter abstract base class
- Removed Python 3.10 support [`#117 <https://github.com/radionets-project/pyvisgen/pull/117>`__]


Refactoring and Optimization
----------------------------

Pyvisgen 0.5.0 (2025-08-19)
===========================


API Changes
-----------


Bug Fixes
---------


New Features
------------


Maintenance
-----------

- Replaced all uses of ``tqdm`` with a multi-progress bar system using
  ``rich.progress``
- Added rich traceback for improved error reporting
- Changed the config option ``file_prefix`` to ``dataset_type``
  throughout the codebase and in the default config for clarity and better readability
- Updated the device key value in the default config from ``"cpu"`` to ``"cuda"``,
  CUDA is considered default from now on
- Added ``rich-click`` as new dependency and replaced ``click`` with ``rich_click`` for
  improved CLI appearance
- Refactored :func:`~pyvisgen.utils.load_bundles` to directly filter HDF5 files by
  ``dataset_type`` (using ``pathlib.Path.glob``)
- Removed obsolete :func:`pyvisgen.utils.get_bundles` function [`#102 <https://github.com/radionets-project/pyvisgen/pull/102>`__]


Refactoring and Optimization
----------------------------

Pyvisgen v0.4.0 (2025-08-05)
============================


API Changes
-----------


Bug Fixes
---------


New Features
------------

- Added a new `setup_logger` function in {mod}`pyvisgen.utils`
- Added logging throughout the codebase
- Replaced bare prints with `LOGGER.info` or `LOGGER.warning` for better status messages
- Added exception logging before raising an exception, providing better tracebacks and error context [`#98 <https://github.com/radionets-project/pyvisgen/pull/98>`__]


Maintenance
-----------

- Updated most of the docs to use myst parser
- Updated user guide
- Updated developer guide
- Added contribution guide
- Added coding style guide
- Added "Cite Us" page [`#96 <https://github.com/radionets-project/pyvisgen/pull/96>`__]


Refactoring and Optimization
----------------------------

Pyvisgen v0.4.0 (2025-08-05)
============================


API Changes
-----------


Bug Fixes
---------


New Features
------------


Maintenance
-----------


Refactoring and Optimization
----------------------------

Pyvisgen v0.3.0 (2025-07-02)
============================


API Changes
-----------


Bug Fixes
---------

- Fix shape of ``num_ifs``

  - Delete additional bin in masking
  - Fix ra dec bug [`#25 <https://github.com/radionets-project/pyvisgen/pull/25>`__]

- Fix baseline num calculation

  - Fix wavelength scaling
  - Fix lm grid calculation
  - Fix gridding so that it fits the numpy fft gridding [`#28 <https://github.com/radionets-project/pyvisgen/pull/28>`__]

- Fix a numerical issue in the lm grid calculation, caused by adding a big number to small values in the lm grid

  - Use torch.float64 for rd grid and lm grid calculation [`#32 <https://github.com/radionets-project/pyvisgen/pull/32>`__]

- Fix gridding in :class:`pyvisgen.simulation.observation.Observation` methods :func:`~pyvisgen.simulation.observation.Observation.create_rd_grid` and :func:`~pyvisgen.simulation.observation.Observation.create_lm_grid`
  methods resulting in rotated images

  - Fix :class:`pyvisgen.simulation.observation.ValidBaselineSubset` dataclass field order
  - Fix tests failing because of api change [`#39 <https://github.com/radionets-project/pyvisgen/pull/39>`__]

- Fix image rotation caused by bug in rd/lm grid computation in :class:`pyvisgen.simulation.observation.Observation`

  - Fix field order in :class:`pyvisgen.simulation.observation.ValidBaselineSubset` data class
  - Flip input image at the beginning of :func:`pyvisgen.simulation.visibility.vis_loop` to ensure correct indexing, e.g. for plotting [`#40 <https://github.com/radionets-project/pyvisgen/pull/40>`__]

- Fixed random number drawing in tests by changing the location of the seed override [`#44 <https://github.com/radionets-project/pyvisgen/pull/44>`__]

- Update the order of simulated bandwidths in the fits writer to the standard found from converted MeerKat observations

  - Tried to fix polarisation infos antenna hdu [`#49 <https://github.com/radionets-project/pyvisgen/pull/49>`__]

- Fix bug in feed rotation/parallactic angle computation in RIME [`#57 <https://github.com/radionets-project/pyvisgen/pull/57>`__]

- Fix observation dec not on same device as r [`#62 <https://github.com/radionets-project/pyvisgen/pull/62>`__]

- ``examples/ideal_interferometer.ipynb``: Added a new code cell to create an ``lm_grid`` with used fov parameters.

  - Fixed missing images for the ``lm_grid`` in the docs. [`#63 <https://github.com/radionets-project/pyvisgen/pull/63>`__]

- Add quick fix of the annoying import warning when using :func:`tqdm.autonotbook`: Use :func:`tqdm.auto` instead. This does not create any warnings, as written in the :mod:`tqdm` documentation (https://tqdm.github.io/docs/shortcuts/#tqdmauto). [`#65 <https://github.com/radionets-project/pyvisgen/pull/65>`__]


New Features
------------

- Implement GPU support for visibility calculations

  - New grid mode:

    - When more than one visibility falls into the same pixel, only the first is calculated
    - Define grid before calculation

  - New dense mode:

    - Calculate visibilities for a dense uv grid
    - Simulate ideal interferometer response

  - Add sensitivity cut in image space:

    - Avoid calculation of pixel values below detection threshold
    - Significantly speed-up simulations

  - Add torch compile to RIME functions [`#28 <https://github.com/radionets-project/pyvisgen/pull/28>`__]

- Changes to :func:`~pyvisgen.simulation.visibility.vis_loop` function in ``visibility.py``:

  - Add a an optional tqdm progress bar to get a visual confirmation the calculation is still running
  - Add optional ``batch_size`` parameter to control memory consumption [`#33 <https://github.com/radionets-project/pyvisgen/pull/33>`__]

- Add class :class:`~pyvisgen.simulation.visibility.Polarization` to :mod:`pyvisgen.simulation.visibility` that is called in :func:`~pyvisgen.simulation.visibility.vis_loop`

  - Add linear, circular, and no polarisation options
  - Update :class:`pyvisgen.simulation.visibility.Visibilities` dataclass to also store polarisation degree tensors
  - Add keyword arguments for polarisation simulation to `pyvisgen.simulation.observation.Observation` class
  - Add parallactic angle computation [`#39 <https://github.com/radionets-project/pyvisgen/pull/39>`__]

- :func:`pyvisgen.layouts.get_array_layout` now also accepts custom layouts stored in a :class:`pandas.DataFrame` [`#46 <https://github.com/radionets-project/pyvisgen/pull/46>`__]

- Add docs [`#47 <https://github.com/radionets-project/pyvisgen/pull/47>`__]

- Add optional auto scaling for batchsize in vis_loop [`#48 <https://github.com/radionets-project/pyvisgen/pull/48>`__]

- Add new gridder that can handle vis data returned by the :func:`~pyvisgen.simulation.visibility.vis_loop` [`#53 <https://github.com/radionets-project/pyvisgen/pull/53>`__]

- Add ideal interferometer simulation guide to documentation (in `User Guide`)

  - Add example notebook ``ideal_interferometer.ipynb`` containing full code for the user guide entry
  - Change primary and primary highlight colors for light theme in `_static/pyvisgen.css` to darker greens to be more visible
  - Change maintainers in ``pyproject.toml`` [`#58 <https://github.com/radionets-project/pyvisgen/pull/58>`__]

- - Add DSA-2000 layouts [`#61 <https://github.com/radionets-project/pyvisgen/pull/61>`__]

- - Add new quickstart CLI tool that creates a copy of the default configuration at the specified path [`#73 <https://github.com/radionets-project/pyvisgen/pull/73>`__]


Maintenance
-----------

- Update readme [`#26 <https://github.com/radionets-project/pyvisgen/pull/26>`__]

- Add docstrings
  - Delete unused files [`#27 <https://github.com/radionets-project/pyvisgen/pull/27>`__]

- Delete unused code and relicts

  - Change from numpy arrays to torch tensors
  - Change some of the keywords to more common phrases inside the toml config
  - Update default data_set.toml
  - Delete old config examples
  - Avoid torch einsum for better readability of the code
  - Update ``ci.yml`` and ``workflow.yml`` for node20 [`#28 <https://github.com/radionets-project/pyvisgen/pull/28>`__]

- Add missing changelog [`#29 <https://github.com/radionets-project/pyvisgen/pull/29>`__]

- Use observation class to pass sampling options to the fits writer

  - Include writer in tests [`#31 <https://github.com/radionets-project/pyvisgen/pull/31>`__]

- Use c from scipy in scan.py [`#32 <https://github.com/radionets-project/pyvisgen/pull/32>`__]

- Switch from setup.py to pyproject.toml [`#35 <https://github.com/radionets-project/pyvisgen/pull/35>`__]

- Fix package name and url in pyproject.toml

  - Remove obsolete setup.py
  - Fix setuptools find packages path in pyproject.toml
  - Fix formatting of ``pyproject.toml`` [`#36 <https://github.com/radionets-project/pyvisgen/pull/36>`__]

- Create new dev environment file that contains pytorch-gpu and pytorch-cuda [`#37 <https://github.com/radionets-project/pyvisgen/pull/37>`__]

- Change :class:`pyvisgen.simulation.visibility.Visibilities` dataclass component names from stokes components (I , Q, U, and V)
  to visibilities constructed from the stokes components (`V_11`, `V_22`, `V_12`, `V_21`)

  - Change indices for stokes components according to AIPS Memo 114

    - Indices will be set automatically depending on simulated polarisation

  - Update comment strings in FITS files
  - Update docstrings accordingly in :func:`pyvisgen.simulation.visibility.vis_loop` and :class:`pyvisgen.simulation.observation.Observation` [`#39 <https://github.com/radionets-project/pyvisgen/pull/39>`__]

- Switch README to reStructuredText

  - Add Codecov badge [`#45 <https://github.com/radionets-project/pyvisgen/pull/45>`__]

- Drop integration time in fits writer (also missing fits files which are converted from ms files)

  - Update saving of visibility dates to modern standards
  - Use infos from observation class [`#49 <https://github.com/radionets-project/pyvisgen/pull/49>`__]

- Increase verbosity of tests in CI [`#50 <https://github.com/radionets-project/pyvisgen/pull/50>`__]

- Complete rewrite of dataset creation routine :class:`pyvisgen.simulation.data_set.SimulateDataSet`

  - Accessible using a classmethod to load a config file
  - Add optional multithreading support
  - Draw and fully test parameters before simulation loop. Previously this was done in the loop and tests were only performed for two time steps
  - Support for polarization
  - Add new default config file for new dataset creation routine
  - Update CLI tool for dataset creation routine
  - Allow passing HDF5 key in :func:`pyvisgen.utils.data.open_bundles`
  - Restructure :mod:`pyvisgen.gridding` module by adding a :mod:`~pyvisgen.gridding.utils` submodule that contains all utility functions that previously were in the ``gridder`` submodule

    - Also fix parts of the utility functions

  - Update and fix tests [`#53 <https://github.com/radionets-project/pyvisgen/pull/53>`__]

- Add/update docstrings throughout the codebase [`#54 <https://github.com/radionets-project/pyvisgen/pull/54>`__]

- Remove :func:`torch.flip` call in ``visibility.py``

  - Change dense UV grid creation to use :func:`numpy.float128` and convert to :func:`torch.float64` afterwards to fix numerical instabilities
  - Change integration in ``scan.py`` to return ``int_f`` instead of ``int_t``, removed time integration
  - Exclude dense calculations from code coverage due to lack of GPU computations in GitHub actions [`#56 <https://github.com/radionets-project/pyvisgen/pull/56>`__]

- Fix docs index and readme text [`#60 <https://github.com/radionets-project/pyvisgen/pull/60>`__]

- Add linting CI job

  - Fix attribute error in :mod:`pyvisgen.simulation` [`#67 <https://github.com/radionets-project/pyvisgen/pull/67>`__]


Refactoring and Optimization
----------------------------

- Refactor data classes (Visibilities, Baselines)

  - Add observation class, which holds all relevant information
  - Drop scan-wise splitting in visibilities calculations, but split all valid baselines equally
  - Refactor RIME components (currently only uncorrupted available)
  - Refactor baseline calculations by replacing loops with pytorch built-in methods [`#28 <https://github.com/radionets-project/pyvisgen/pull/28>`__]

- Improve hour angle calculation via array-wise operations [`#30 <https://github.com/radionets-project/pyvisgen/pull/30>`__]

- Use ``obs.layout`` instead of passing the layout name separately in :func:`pyvisgen.fits.writer.create_vis_hdu` [`#38 <https://github.com/radionets-project/pyvisgen/pull/38>`__]

- Added optional ``normalize`` parameter to :func:`pyvisgen.visibility.vis_loop` to decide whether to apply a normalization multiplier of ``0.5`` (default: ``True``) [`#43 <https://github.com/radionets-project/pyvisgen/pull/43>`__]

- Remove reading of layout files relative to :mod:`pyvisgen.layouts.layout`

  - Move layout files to external resources directory that is shipped with
    the distribution
  - Ship default config with distribution [`#73 <https://github.com/radionets-project/pyvisgen/pull/73>`__]

Pyvisgen v0.2.0 (2024-06-12)
============================


API Changes
-----------


Bug Fixes
---------

- Fix baseline num calculation
- Fix wavelength scaling
- Fix lm grid calculation
- Fix gridding so that it fits the numpy fft gridding [`#28 <https://github.com/radionets-project/pyvisgen/pull/28>`__]


New Features
------------

- Implement GPU support for visibility calculations

- New grid mode:

  - When more than one visibility falls into the same pixel, only the first is calculated
  - Define grid before calculation

- New dense mode:

  - Calculate visibilities for a dense uv grid
  - Simulate ideal interferometer response

- Add sensitivity cut in image space:

  - Avoid calculation of pixel values below detection threshold
  - Significantly speed-up simulations

- Add torch compile to RIME functions [`#28 <https://github.com/radionets-project/pyvisgen/pull/28>`__]


Maintenance
-----------

- Delete unused code and relicts
- Change from numpy arrays to torch tensors
- Change some of the keywords to more common phrases inside the toml config
- Update default data_set.toml
- Delete old config examples
- Avoid torch einsum for better readability of the code [`#28 <https://github.com/radionets-project/pyvisgen/pull/28>`__]


Refactoring and Optimization
----------------------------

- Refactor data classes (Visibilities, Baselines)
- Add observation class, which holds all relevant information
- Drop scan-wise splitting in visibilities calculations, but split all valid baselines equally
- Refactor RIME components (currently only uncorrupted available) [`#28 <https://github.com/radionets-project/pyvisgen/pull/28>`__]
- Refactor baseline calculations by replacing loops with pytorch built-in methods


Pyvisgen v0.1.4 (2023-11-09)
============================


API Changes
-----------


Bug Fixes
---------

- Fix shape of ``num_ifs``

  - Delete additional bin in masking
  - Fix ra dec bug [`#25 <https://github.com/radionets-project/pyvisgen/pull/25>`__]


New Features
------------

- Update ci:

  - Change conda to mamba
  - Install towncrier [`#24 <https://github.com/radionets-project/pyvisgen/pull/24>`__]


Maintenance
-----------

- Update readme [`#26 <https://github.com/radionets-project/pyvisgen/pull/26>`__]
- Add docstrings

  - Delete unused files [`#27 <https://github.com/radionets-project/pyvisgen/pull/27>`__]


Refactoring and Optimization
----------------------------
