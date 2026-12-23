from math import pi

import pytest
import torch
from scipy.constants import c

from pyvisgen.simulation.rime import (
    angular_distance,
    beam_pattern,
    fourier_kernel,
    jinc,
)


def _dft(u, v, w, lm, freq):
    """Reference DFT kernel exp(-2 pi i f (ul + vm + w(n - 1)) / c).
    Basically the old implementation we know worked."""
    l = lm[..., 0]  # noqa: E741
    m = lm[..., 1]
    n = torch.sqrt(1 - l**2 - m**2)

    ul = u[..., None] * l
    vm = v[..., None] * m
    wn = w[..., None] * (n - 1)

    return torch.exp(-2 * pi * 1j * (ul + vm + wn) / c * freq)


class TestKernels:
    def test_fourier_reference(self, fourier_fixture):
        u, v, w, lm, freqs = fourier_fixture

        fk = fourier_kernel(u, v, w, lm, freqs)

        # Loop over freqs, because old implementation only supported
        # one frequency at a time
        ref = []
        for freq in freqs:
            ref.append(_dft(u, v, w, lm, freq))

        ref = torch.stack(ref)

        torch.testing.assert_close(fk, ref, rtol=0, atol=1e-9)

    def test_fourier_shape_and_dtype(self, fourier_fixture):
        u, v, w, lm, freqs = fourier_fixture
        fk = fourier_kernel(u, v, w, lm, freqs)

        assert fk.shape == (freqs.size()[0], 12, 32)  # (F, B, P)
        assert fk.dtype == torch.complex128
        assert fk.device.type == torch.device(u.device).type

    def test_fourier_phase_centre_one(self, fourier_fixture):
        u, v, w, _, freqs = fourier_fixture

        lm = torch.zeros(1, 2, dtype=u.dtype, device=u.device)
        fk = fourier_kernel(u, v, w, lm, freqs)
        torch.testing.assert_close(fk, torch.ones_like(fk))

    def test_jinc(self, device) -> None:
        x = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64, device=device)
        result = jinc(x)

        assert result[0] == 1.0
        assert torch.allclose(
            result[1:], 2 * torch.special.bessel_j1(x[1:]) / x[1:], rtol=1e-12
        )
        expected = torch.tensor([0.8801, 0.5767, 0.2260], dtype=torch.float64)
        assert torch.allclose(result[1:].cpu(), expected, rtol=1e-3)

    def test_angular_distance(self, device):
        """Test the angular_distance function."""
        rd = torch.tensor([[1e-3, 1e-3]], dtype=torch.float64, device=device)
        dec = torch.tensor([0.0])

        result = angular_distance(rd, dec)

        expected_shape = (1,)
        assert result.shape == expected_shape

        # At dec = 0 the cos(dec) factor is 1 and for small offsets the
        # great-circle distance reduces to the Euclidean one. For our values
        # (0.001, 0.001) the angular distance is approximately 0.0014
        expected_value = torch.arcsin(
            torch.sqrt(
                torch.tensor(0.001, device=device) ** 2
                + torch.tensor(0.001, device=device) ** 2
            )
        )
        assert torch.allclose(result, expected_value, rtol=1e-5)

    @pytest.mark.parametrize("dec_deg", [-34.96, 0.0, 60.0])
    def test_angular_distance_matches_lm(self, device, dec_deg) -> None:
        """The angular distance must agree with the exact angle from the
        direction cosines, sin(theta) = sqrt(l^2 + m^2), also away from the
        equator, where the RA offset has to be scaled with cos(dec).
        """
        n_pix = 64
        res = torch.deg2rad(torch.tensor(2.0 / n_pix, dtype=torch.float64))
        ax = (torch.arange(n_pix, dtype=torch.float64) - n_pix / 2) * res
        M, L = torch.meshgrid(ax, ax, indexing="ij")
        L, M = L.to(device), M.to(device)

        # invert the SIN projection like Observation.create_rd_grid
        dec0 = torch.deg2rad(torch.tensor(dec_deg, dtype=torch.float64, device=device))
        n = torch.sqrt(1 - L**2 - M**2)
        dec = torch.arcsin(M * torch.cos(dec0) + n * torch.sin(dec0))
        ra = torch.arctan2(L, n * torch.cos(dec0) - M * torch.sin(dec0))
        rd = torch.stack([ra, dec], dim=-1)

        result = angular_distance(
            rd, torch.tensor(dec_deg, dtype=torch.float64, device=device)
        )
        expected = torch.arcsin(torch.sqrt(L**2 + M**2))

        assert result.shape == (n_pix, n_pix)
        assert torch.allclose(result, expected, rtol=0, atol=1e-12)

    def test_angular_distance_ra_offset_scales_with_cos_dec(self, device):
        """A pure RA offset covers a smaller angle on the sky the further
        the declination is from the equator: theta ~ dRA * cos(dec).
        """
        dec_deg = 60.0
        dra = 1e-3

        rd = torch.tensor(
            [[dra, torch.deg2rad(torch.tensor(dec_deg)).item()]],
            dtype=torch.float64,
            device=device,
        )
        dec = torch.tensor(dec_deg, dtype=torch.float64, device=device)

        result = angular_distance(rd, dec)
        expected = dra * torch.cos(torch.deg2rad(dec))

        assert torch.allclose(result, expected.reshape(1), rtol=1e-6)

    @pytest.mark.parametrize(
        "theta,diameters,freqs",
        [
            (
                torch.tensor([0.0]),
                torch.tensor([5.0, 5.0, 5.0, 5.0]),
                torch.tensor([15.9e9, 16.2e9, 16.4e9]),
            ),
            (
                torch.tensor([5.0]),
                torch.tensor([5.0, 5.0, 5.0, 5.0]),
                torch.tensor([15.9e9, 16.2e9, 16.4e9]),
            ),
            (
                torch.tensor([0.0]),
                torch.tensor([15.0, 15.0, 15.0, 15.0]),
                torch.tensor([15.9e9, 16.2e9, 16.4e9]),
            ),
            (
                torch.tensor([20.0]),
                torch.tensor([5.0, 10.0, 15.0, 20.0]),
                torch.tensor([5.9e9, 15.2e9, 25.4e9]),
            ),
        ],
    )
    def test_beam_pattern(self, theta, diameters, freqs, mocker, device):
        theta = theta.to(device)
        diameters = diameters.to(device)
        freqs = freqs.to(device)
        scale = pi / c * freqs[:, None, None]

        mock_jinc = mocker.patch(
            "pyvisgen.simulation.rime.kernels.jinc",
        )

        beam_pattern(theta, diameters, freqs)

        mock_jinc.assert_called_once()
        (arg,), kwargs = mock_jinc.call_args
        assert not kwargs
        torch.testing.assert_close(
            arg, scale * diameters.to(theta)[None, :, None] * theta[None, None, :]
        )
