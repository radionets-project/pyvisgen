import pytest
import torch
from torch.testing import assert_close

from pyvisgen.simulation.rime import (
    MATRIX_REGISTRY,
    RIME,
    Chain,
    FeedRotation,
    Fourier,
    Gain,
    LambdaMatrix,
    apply_matrix,
    parse_effects,
)

NUM_ANT = 4

Beam = MATRIX_REGISTRY["beam"]
FourierNUFFT = MATRIX_REGISTRY["finufft"]


def crand(*shape, device):
    gen = torch.Generator().manual_seed(42)
    return torch.randn(*shape, generator=gen, dtype=torch.complex128).to(device)


def term(**kwargs):
    """Mock term that does nothing"""
    return LambdaMatrix(lambda ctx: None, **kwargs)  # ty:ignore[invalid-argument-type]


@pytest.fixture
def sky(ctx, device):
    return crand(ctx.num_pixels, 2, 2, device=device)


class TestApplyMatrix:
    def test_scalar_antenna_based(self, sky, device):
        size = (sky.shape[0],)
        jp = torch.full(size, 2.0 + 0j, dtype=torch.complex128, device=device)
        jq = torch.full(size, 3j, dtype=torch.complex128, device=device)

        out = apply_matrix(sky, term(structure="scalar"), (jp, jq))

        assert_close(out, sky * (2 * -3j))

    def test_scalar_baseline_based(self, sky, device):
        value = crand(sky.shape[0], device=device)

        out = apply_matrix(sky, term(structure="scalar", antenna_based=False), value)

        assert_close(out, sky * value[:, None, None])

    def test_full_baseline_based_is_elementwise(self, sky, device):
        value = crand(sky.shape, device=device)

        out = apply_matrix(sky, term(structure="full", antenna_based=False), value)

        assert_close(out, sky * value)

    def test_diagonal_baseline_based_raises(self, sky, device):
        with pytest.raises(ValueError, match="baseline-based terms must be"):
            apply_matrix(
                sky,
                term(structure="diagonal", antenna_based=False),
                crand(sky.shape[0], sky.shape[1], device=device),
            )

    def test_diagonal_antenna_based(self, sky, device):
        jp = crand(sky.shape[0], sky.shape[1], device=device)
        jq = crand(sky.shape[0], sky.shape[1], device=device)

        out = apply_matrix(sky, term(structure="diagonal"), (jp, jq))
        expected = torch.diag_embed(jp) @ sky @ torch.diag_embed(jq).mH

        assert_close(out, expected)

    def test_full_antenna_based(self, sky, device):
        jp = crand(sky.shape, device=device)
        jq = crand(sky.shape, device=device)

        out = apply_matrix(sky, term(structure="full"), (jp, jq))

        assert_close(out, jp @ sky @ jq.mH)

    def test_full_antenna_based_casts_real_values(self, sky, device):
        I = torch.eye(2, dtype=torch.float64, device=device).expand(sky.shape)  # noqa: E741

        out = apply_matrix(sky, term(structure="full"), (I, I))

        assert out.dtype == torch.complex128
        assert_close(out, sky)


class TestParseEffects:
    def test_none(self, obs):
        chain = parse_effects(None, obs)

        # spec=None will have Chain.coerce return cls() and thus
        # create a Chain object with an empty ModuleList
        assert isinstance(chain, Chain)
        assert len(chain) == 0

    def test_jones_matrix(self, obs):
        f = Fourier()

        assert list(parse_effects(f, obs)) == [f]

    def test_chain_parses_as_chain(self, obs):
        chain = Chain(Fourier())

        assert parse_effects(chain, obs) is chain

    @pytest.mark.parametrize("spec", ["1", "", "*"])
    def test_neutral_strings(self, spec, obs):
        # Neutral element strings like "1"", "", or "*" should always
        # return an empty Chain object (len=0)
        assert len(parse_effects(spec, obs)) == 0

    @pytest.mark.parametrize("feed", ["linear", "circular"])
    def test_string(self, feed, obs):
        obs.polarization = feed
        chain = parse_effects("feed_rotation * beam * fourier", obs)

        assert [type(t) for t in chain] == [FeedRotation, Beam, Fourier]
        assert chain[0].feed == feed

    def test_string_strips_whitespace(self, obs):
        chain = parse_effects(" beam      ", obs)  # intentional whitespace :)
        assert isinstance(chain[0], Beam)

    def test_mixed_instances(self, obs):
        f = Fourier()
        chain = parse_effects(["beam", f], obs)

        assert isinstance(chain[0], Beam)
        assert chain[1] is f

    def test_unknown_name_raises(self, obs):
        with pytest.raises(ValueError, match="Unknown RIME matrix"):
            parse_effects("test_not_a_matrix", obs)


class TestRIMEInit:
    def test_defaults(self):
        rime = RIME()

        assert len(rime.lm) == 0  # ty:ignore[invalid-argument-type]
        assert len(rime.uv) == 0  # ty:ignore[invalid-argument-type]
        assert rime.fourier is None
        assert rime._fused is None
        assert rime.extra_repr() == "V = 1 [ Σ_lm 1 B ]"

    def test_fused_attr(self):
        nufft = FourierNUFFT(img_size=32, fov=0.1)
        rime = RIME(lm=nufft)

        assert rime.fourier is nufft
        assert rime._fused is nufft

    def test_direction_dependent_uv_raises(self):
        with pytest.raises(ValueError, match="direction-dependent"):
            RIME(uv=Fourier())

    def test_multiple_fourier_terms_raise(self):
        with pytest.raises(ValueError, match="at most one Fourier term"):
            RIME(lm=Fourier() * Fourier())

    def test_fused_with_baseline_dependence_raises(self):
        other = term(direction_dependent=True, baseline_dependent=True)

        with pytest.raises(ValueError, match="baseline-independent"):
            RIME(lm=other * FourierNUFFT(img_size=32, fov=0.1))

    def test_fused_with_baseline_independence(self):
        other = term(direction_dependent=True, baseline_dependent=False)
        RIME(lm=other * FourierNUFFT(img_size=32, fov=0.1))  # This must not raise


class TestRIMEFromObservation:
    def test_invalid_ft_raises(self, obs):
        with pytest.raises(ValueError, match="Unsupported ft"):
            RIME.from_observation(obs, ft="test_fft", mode="full")  # ty:ignore[invalid-argument-type]

    @pytest.mark.parametrize(
        "ft, expected",
        [
            ("default", [Beam, Fourier]),
            ("reversed", [Fourier, Beam]),
            ("finufft", [Beam, FourierNUFFT]),
        ],
    )
    def test_default_lm(self, obs, ft, expected):
        rime = RIME.from_observation(obs, ft=ft, mode="full")

        assert [type(t) for t in rime.lm] == expected  # ty:ignore[not-iterable]

    def test_finufft_eps(self, obs):
        rime = RIME.from_observation(obs, ft="finufft", mode="full", eps=1e-4)

        assert rime.fourier.eps == 1e-4  # ty:ignore[unresolved-attribute]

    @pytest.mark.parametrize("feed", ["linear", "circular"])
    def test_default_uv_feed_rotation(self, feed, obs):
        obs.polarization = feed
        rime = RIME.from_observation(obs, ft="default", mode="full")

        assert len(rime.uv) == 1  # ty:ignore[invalid-argument-type]
        assert isinstance(rime.uv[0], FeedRotation)  # ty:ignore[not-subscriptable]
        assert rime.uv[0].feed == feed  # ty:ignore[not-subscriptable]

    def test_default_uv_empty_in_dense_mode(self, obs):
        rime = RIME.from_observation(obs, ft="default", mode="dense")

        assert len(rime.uv) == 0  # ty:ignore[invalid-argument-type]

    @pytest.mark.parametrize("feed", ["linear", "circular"])
    def test_multiple_effects(self, feed, obs):
        obs.polarization = feed
        rime = RIME.from_observation(
            obs,
            ft="default",
            mode="dense",
            lm_effects="fourier",
            uv_effects="gain * feed_rotation",
        )

        assert [type(t) for t in rime.lm] == [Fourier]  # ty:ignore[not-iterable]
        assert [type(t) for t in rime.uv] == [Gain, FeedRotation]  # ty:ignore[not-iterable]


class TestRIMEForward:
    def test_integrate_invalid_sky_shape_raises(self, ctx):
        with pytest.raises(ValueError, match=r"shape \(P, 2, 2\)"):
            RIME().integrate(torch.ones(4, 2), ctx)

    def test_rime_computes_sum(self, ctx, sky):
        vis = RIME()(sky, ctx)

        assert vis.shape == (ctx.num_baselines, 2, 2)
        assert vis.dtype == torch.complex128
        assert_close(vis, sky.sum(0).expand_as(vis))

    def test_fourier_only(self, ctx, sky):
        vis = RIME(lm=Fourier())(sky, ctx)

        K = Fourier()(ctx)  # (F, B, P)
        expected = (K[..., None, None] * sky).sum(dim=-3).mean(dim=0)

        assert vis.shape == (ctx.num_baselines, 2, 2)
        assert_close(vis, expected)

    def test_gain_scales_vis(self, ctx, sky):
        init = torch.full((1, NUM_ANT), 2.0, dtype=torch.complex128)
        gain = Gain(NUM_ANT, structure="scalar", init=init)

        vis = RIME(lm=Fourier(), uv=gain)(sky, ctx)
        ref = RIME(lm=Fourier())(sky, ctx)

        assert_close(vis, 4 * ref)

    @pytest.mark.parametrize("structure", ["scalar", "diagonal", "full"])
    def test_direction_independent_terms_lm_uv(self, ctx, sky, structure, device):
        trailing = {"scalar": (), "diagonal": (2,), "full": (2, 2)}[structure]
        init = crand(1, NUM_ANT, *trailing, device=device)
        gain = Gain(NUM_ANT, structure=structure, init=init)

        vis_lm = RIME(lm=gain)(sky, ctx)
        vis_uv = RIME(uv=gain)(sky, ctx)

        assert_close(vis_lm, vis_uv)

    def test_invalid_term_raises(self, ctx, sky):
        bad = LambdaMatrix(
            lambda ctx: torch.ones(2, device=ctx.device),
            antenna_based=False,
        )

        with pytest.raises(ValueError, match="dimensions"):
            RIME(uv=bad)(sky, ctx)

    def test_fused_integration(self, ctx, sky):
        class FakeFused(Fourier):
            fused_integration = True

            def integrate(self, image, ctx):
                self.image = image
                return image.sum(dim=-3)[:, None]  # (F | 1, 1, 2, 2)

        fused = FakeFused()
        beam = LambdaMatrix(
            lambda ctx: torch.full((1, 1, ctx.num_pixels), 2.0, device=ctx.device),
            antenna_based=False,
            direction_dependent=True,
            baseline_dependent=False,
        )

        vis = RIME(lm=beam * fused)(sky, ctx)

        assert fused.image.shape == (1, ctx.num_pixels, 2, 2)
        assert_close(fused.image[0], 2 * sky)
        assert_close(vis, (2 * sky.sum(0)).expand_as(vis))

    @pytest.mark.parametrize("structure", ["scalar", "full"])
    def test_apply_matrix_direction_independent_antenna_independent(
        self, ctx, sky, structure
    ):
        trailing = {"scalar": (), "full": (2, 2)}[structure]
        M = crand(1, ctx.num_baselines, *trailing, device=ctx.device)
        term_ = LambdaMatrix(
            lambda ctx: M,
            structure=structure,
            antenna_based=False,
            direction_dependent=False,
        )

        vis_lm = RIME(lm=term_)(sky, ctx)
        vis_uv = RIME(uv=term_)(sky, ctx)

        M_b = M[0] if structure == "full" else M[0, :, None, None]
        expected = sky.sum(0) * M_b  # (B, 2, 2)

        assert vis_lm.shape == (ctx.num_baselines, 2, 2)
        assert_close(vis_lm, expected)
        assert_close(vis_lm, vis_uv)
