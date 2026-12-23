import importlib
import sys
import textwrap
import uuid
from math import pi

import pytest
import torch

from pyvisgen.simulation import ValidBaselineSubset
from pyvisgen.simulation.rime import RIMEContext

NUM_ANT = 4


def rand(*shape, scale=1.0, device):
    gen = torch.Generator().manual_seed(42)
    return (torch.rand(*shape, generator=gen, dtype=torch.float64) * scale).to(device)


@pytest.fixture
def ctx(device) -> RIMEContext:
    pairs = torch.combinations(torch.arange(NUM_ANT))
    pairs = torch.cat([pairs, pairs])  # two time steps
    num_bl = pairs.shape[0]  # B = NUM_ANT * (NUM_ANT - 1) = 12

    empty = torch.empty(0)
    bas = ValidBaselineSubset(
        u_start=empty,
        u_stop=empty,
        u_valid=rand(num_bl, scale=2000.0, device=device) - 1000.0,
        v_start=empty,
        v_stop=empty,
        v_valid=rand(num_bl, scale=2000.0, device=device) - 1000.0,
        w_start=empty,
        w_stop=empty,
        w_valid=rand(num_bl, scale=200.0, device=device) - 100.0,
        baseline_nums=torch.arange(num_bl, device=device),
        date=torch.zeros(num_bl, device=device),
        q1_start=empty,
        q1_stop=empty,
        q1_valid=rand(num_bl, scale=2 * pi, device=device) - pi,
        q2_start=empty,
        q2_stop=empty,
        q2_valid=rand(num_bl, scale=2 * pi, device=device) - pi,
        el1_start=empty,
        el1_stop=empty,
        el1_valid=torch.full((num_bl,), 50.0, device=device),
        el2_start=empty,
        el2_stop=empty,
        el2_valid=torch.full((num_bl,), 50.0, device=device),
        st_id_pairs=pairs.to(device),
    )

    num_pix = 32
    lm = rand(num_pix, 2, scale=2e-3, device=device) - 1e-3
    dec0 = torch.deg2rad(torch.tensor(30.0, dtype=torch.float64))
    rd = torch.stack([lm[:, 0], dec0.to(device) + lm[:, 1]], dim=-1)

    return RIMEContext.from_spw(bas, lm, rd, 1.4e9, 1.5e9)


@pytest.fixture
def fourier_fixture(ctx, device):
    u = ctx.bas.u_valid.to(device)
    v = ctx.bas.v_valid.to(device)
    w = ctx.bas.w_valid.to(device)
    lm = ctx.lm.to(device)
    freqs = ctx.freqs.to(device)

    return u, v, w, lm, freqs


@pytest.fixture
def install_plugin(tmp_path, monkeypatch):
    """Factory fixture: install_plugin("name", ...) -> plugin class."""
    module_name = f"fake_matrix_plugin_{uuid.uuid4().hex}"

    def install(*names: str) -> type:
        (tmp_path / f"{module_name}.py").write_text(
            textwrap.dedent(
                """
                from pyvisgen.simulation.rime import Fourier

                class DummyMatrix(Fourier):
                    pass
                """
            )
        )

        dist_info = tmp_path / f"{module_name}-0.1.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {module_name}\nVersion: 0.1\n"
        )
        (dist_info / "entry_points.txt").write_text(
            "[pyvisgen.matrices]\n"
            + "".join(f"{n} = {module_name}:DummyMatrix\n" for n in names)
        )

        monkeypatch.setattr(sys, "dont_write_bytecode", True)
        monkeypatch.syspath_prepend(str(tmp_path))
        importlib.invalidate_caches()
        return importlib.import_module(module_name).DummyMatrix

    yield install

    sys.modules.pop(module_name, None)
