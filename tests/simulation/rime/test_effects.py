from math import pi

import pytest
import torch
from fontTools.misc.py23 import SimpleNamespace

from pyvisgen.simulation.rime import (
    RIME,
    Beam,
    FeedRotation,
    Fourier,
    FourierNUFFT,
    Gain,
)

try:
    import cufinufft  # noqa: F401

    _FINUFFT_AVAIL = True
    _FINUFFT_ERROR = ""

except ImportError as e:
    _FINUFFT_AVAIL = False
    _FINUFFT_ERROR = str(e)

try:
    from cupy import cuda  # noqa: F401

    _CUPY_AVAIL = True
    _CUPY_ERROR = ""
    _CUPY_CUDA_AVAIL = True
    _CUPY_CUDA_ERROR = ""
except ImportError as e:
    _CUPY_AVAIL = False
    _CUPY_ERROR = str(e)
except AttributeError as e:
    _CUPY_CUDA_AVAIL = False
    _CUPY_CUDA_ERROR = str(e)


def rand(*shape, scale=1.0, device):
    gen = torch.Generator().manual_seed(42)
    return (torch.rand(*shape, generator=gen, dtype=torch.float64) * scale).to(device)


class TestFourier:
    def test_init(self):
        f = Fourier()

        assert f.structure == "scalar"
        assert not f.antenna_based
        assert f.direction_dependent
        assert f.is_fourier
        assert not f.fused_integration

    def test_forward(self, ctx, mocker):
        # We already have tested the kernel in tests/simulation/rime/test_kernels.py,
        # so no need to do it again here
        mock_fourier_kernel = mocker.patch(
            "pyvisgen.simulation.rime.effects.fourier_kernel",
        )

        f = Fourier()
        f(ctx)
        mock_fourier_kernel.assert_called_once()

        mock_fourier_kernel.reset_mock()
        f.__call__(ctx)
        mock_fourier_kernel.assert_called_once()

    def test_extra_repr(self):
        f = Fourier()
        expected = (
            "is_fourier=True, fused_integration=False, "
            "structure=scalar, antenna_based=False, "
            "direction_dependent=True, "
            "baseline_dependent=True"
        )

        assert f.extra_repr() == expected


class TestFourierNUFFT:
    def test_init(self):
        f = FourierNUFFT(128, 0.24)

        assert f.structure == "scalar"
        assert not f.antenna_based
        assert f.direction_dependent
        assert f.is_fourier
        assert f.fused_integration

        assert issubclass(FourierNUFFT, Fourier)

    @pytest.mark.skipif(not _FINUFFT_AVAIL, reason=_FINUFFT_ERROR)
    @pytest.mark.skipif(not _CUPY_AVAIL, reason=_CUPY_ERROR)
    @pytest.mark.skipif(not _CUPY_CUDA_AVAIL, reason=_CUPY_CUDA_ERROR)
    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires torch with CUDA"
    )
    def test_nufft_matches_dft(self, device, ctx) -> None:
        img_size = 32
        fov = 0.24

        gen = torch.Generator().manual_seed(5)
        B = torch.rand(ctx.lm.shape[0], 2, 2, generator=gen, dtype=torch.float64)
        B = B.to(torch.complex128).to(device)

        dft = RIME(lm=Fourier())(B, ctx)
        nufft = RIME(lm=FourierNUFFT(img_size=img_size, fov=fov))(B, ctx)

        assert torch.allclose(nufft, dft, rtol=1e-6, atol=1e-6 * dft.abs().max())

    def test_nufft_from_observation(self, obs):
        f = FourierNUFFT.from_observation(obs)

        assert isinstance(f, FourierNUFFT)

    def test_forward_raises(self, ctx):
        f = FourierNUFFT(128, 0.24)

        with pytest.raises(
            RuntimeError, match="FourierNUFFT combines the Fourier transform"
        ):
            f(ctx)

    def test_extra_repr(self):
        f = FourierNUFFT(128, 0.24, eps=1e-3)

        expected = (
            "img_size=128, fov=0.24, eps=0.001, "
            "is_fourier=True, fused_integration=True, "
            "structure=scalar, antenna_based=False, "
            "direction_dependent=True, "
            "baseline_dependent=True"
        )

        assert f.extra_repr() == expected

    def test_integrate_raises(self, mocker, monkeypatch, ctx):
        import pyvisgen.simulation.rime.effects as mod

        f = FourierNUFFT(128, 0.24)

        monkeypatch.setattr(mod, "_FINUFFT_AVAIL", False)

        with pytest.raises(RuntimeError):
            f.integrate(None, ctx)  # ty:ignore[invalid-argument-type]

        monkeypatch.setattr(mod, "_FINUFFT_AVAIL", True)
        mocker.patch(
            "pyvisgen.simulation.rime.effects.torch.cuda.is_available",
            return_value=False,
        )
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            f.integrate(None, ctx)  # ty:ignore[invalid-argument-type]

    def test_integrate_finufft_none(self, mocker, monkeypatch, ctx, device):
        import pyvisgen.simulation.rime.effects as mod

        f = FourierNUFFT(32, 0.24)

        monkeypatch.setattr(mod, "_FINUFFT_AVAIL", True)
        mocker.patch(
            "pyvisgen.simulation.rime.effects.torch.cuda.is_available",
            return_value=True,
        )

        def mock_nufft(img, l, m, n, u, v, w):  # noqa: E741
            return rand((u.shape), device=device)

        mock_cupyfinufft = mocker.patch(
            "pyvisgen.simulation.rime.effects.CupyFinufft", create=True
        )
        mock_cupyfinufft.return_value.nufft.side_effect = mock_nufft

        image = rand((1, ctx.lm.shape[0], 2, 2), device=device)

        assert f._finufft is None
        vis = f.integrate(image, ctx)

        mock_cupyfinufft.assert_called_once()
        assert vis.shape == (ctx.num_freqs, *ctx.bas.u_valid.shape, 2, 2)

        # The second call has to reuse the cached instance of CupyFinufft
        f.integrate(image, ctx)

        mock_cupyfinufft.assert_called_once_with(
            image_size=32, fov_arcsec=0.24, eps=1e-8
        )
        assert f._finufft is mock_cupyfinufft.return_value


class TestBeam:
    def is_buffer_persistent(self, module, buffer_name) -> bool:
        return buffer_name not in module._non_persistent_buffers_set

    @pytest.mark.parametrize(
        "diameters",
        [
            torch.tensor([5.0, 5.0, 5.0, 5.0]),
            torch.tensor([20.0]),
            torch.tensor([15.0, 15.0, 15.0, 15.0]),
            torch.tensor([5.0, 10.0, 15.0, 20.0]),
        ],
    )
    @pytest.mark.parametrize(
        "dec",
        [60.0, torch.tensor(80.0), torch.tensor([60.0]), torch.tensor([60.0, 80.0])],
    )
    def test_init(self, diameters, dec):
        b = Beam(diameters, dec)

        assert b.structure == "scalar"
        assert b.antenna_based
        assert b.direction_dependent

        assert torch.equal(b.diameters, diameters)  # ty:ignore[invalid-argument-type]
        assert torch.equal(b.dec, torch.as_tensor(dec))  # ty:ignore[invalid-argument-type]
        assert not self.is_buffer_persistent(b, "diameters")
        assert not self.is_buffer_persistent(b, "dec")

    def test_from_observation(self, obs):
        b = Beam.from_observation(obs)

        assert isinstance(b, Beam)
        assert torch.equal(b.dec, obs.dec)  # ty:ignore[invalid-argument-type]
        assert torch.equal(b.diameters, obs.array.diam)  # ty:ignore[invalid-argument-type]

    def test_forward(self, ctx):
        b = Beam([5.0, 5.0, 5.0, 5.0], 60.0)  # ty:ignore[invalid-argument-type]

        Ep, Eq = b(ctx)
        assert Ep.shape == Eq.shape

    def test_forward_different_diameters(self, ctx):
        b = Beam([5.0, 15.0, 10.0, 100.0], 60.0)  # ty:ignore[invalid-argument-type]

        Ep, Eq = b(ctx)
        assert Ep.shape == Eq.shape

        p, q = ctx.antenna_indices
        assert len(Ep[0]) == len(p)
        assert len(Eq[0]) == len(q)

    def test_extra_repr(self):
        b = Beam([5.0, 5.0, 5.0, 5.0], 60.0)  # ty:ignore[invalid-argument-type]

        expected = (
            "same_diameter=True, "
            "structure=scalar, antenna_based=True, "
            "direction_dependent=True, "
            "baseline_dependent=False"
        )

        assert b.extra_repr() == expected

        b = Beam([5.0, 10.0, 15.0, 20.0], 60.0)  # ty:ignore[invalid-argument-type]

        expected = (
            "same_diameter=False, "
            "structure=scalar, antenna_based=True, "
            "direction_dependent=True, "
            "baseline_dependent=True"
        )

        assert b.extra_repr() == expected


class TestFeedRotation:
    @pytest.mark.parametrize("feed", ["linear", "circular"])
    def test_init(self, feed):
        r = FeedRotation(feed)

        assert r.antenna_based
        assert not r.direction_dependent
        assert r.feed == feed
        assert r.structure == "diagonal" if feed == "circular" else "full"

    def test_init_raises(self):
        with pytest.raises(ValueError, match="FeedRotation expects feed"):
            FeedRotation("triangular")

    @pytest.mark.parametrize("feed", ["linear", "circular"])
    def test_from_observation(self, feed, obs):
        obs.polarization = feed
        r = FeedRotation.from_observation(obs)

        assert isinstance(r, FeedRotation)
        assert r.feed == obs.polarization

    @pytest.mark.parametrize("feed", ["linear", "circular"])
    def test_forward(self, feed):
        r = FeedRotation(feed)

        ctx = SimpleNamespace(
            bas=SimpleNamespace(
                q1_valid=torch.tensor([0, pi]), q2_valid=torch.tensor([0, 0.5 * pi])
            )
        )

        Rp, Rq = r(ctx)

        def linear(chi):
            s = torch.sin(chi)
            c = torch.cos(chi)

            return torch.stack(
                (torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)),
                dim=-2,
            )[None]

        def circular(chi):
            phase = torch.polar(torch.ones_like(chi), chi)
            return torch.stack((phase.conj(), phase), dim=-1)[None]

        assert torch.equal(
            Rp,
            linear(ctx.bas.q1_valid)
            if feed == "linear"
            else circular(ctx.bas.q1_valid),
        )
        assert torch.equal(
            Rq,
            linear(ctx.bas.q2_valid)
            if feed == "linear"
            else circular(ctx.bas.q2_valid),
        )

    @pytest.mark.parametrize("feed", ["linear", "circular"])
    def test_extra_repr(self, feed):
        r = FeedRotation(feed)

        structure = "diagonal" if feed == "circular" else "full"

        expected = (
            f"feed={feed}, "
            f"structure={structure}, antenna_based=True, "
            "direction_dependent=False, "
            "baseline_dependent=True"
        )

        assert r.extra_repr() == expected


class TestGain:
    @pytest.mark.parametrize("structure", ["scalar", "diagonal", "full"])
    def test_init(self, structure):
        g = Gain(12, structure, 4)

        trailing = {
            "scalar": (),
            "diagonal": (2,),
            "full": (2, 2),
        }

        assert g.real.shape == (4, 12, *trailing[structure])
        assert g.imag.shape == (4, 12, *trailing[structure])

        assert g.structure == structure
        assert g.antenna_based
        assert not g.direction_dependent
        assert g.baseline_dependent

    def test_from_observation(self, obs):
        g = Gain.from_observation(obs)

        assert isinstance(g, Gain)

    @pytest.mark.parametrize("structure", ["scalar", "diagonal", "full"])
    def test_forward(self, structure, ctx):
        g = Gain(12, structure, 4)

        Gp, Gq = g(ctx)

        p, q = ctx.antenna_indices
        assert len(Gp[0]) == len(p)
        assert len(Gq[0]) == len(q)
