import copy
import functools
import re

import pytest
import torch

from pyvisgen._plugin_manager import PluginManager
from pyvisgen.simulation.rime import (
    MATRIX_REGISTRY,
    RIME,
    Beam,
    Chain,
    FeedRotation,
    Fourier,
    FourierNUFFT,
    Gain,
    JonesMatrix,
    LambdaMatrix,
    RIMEContext,
    build_matrix,
    register_matrix,
)


class TestChain:
    def test__mul__flattens(self) -> None:
        a, b, c = Fourier(), FeedRotation("linear"), Gain(2)
        chain = a * b * c

        assert isinstance(chain, Chain)
        assert len(chain) == 3
        assert list(chain) == [a, b, c]
        assert chain.inner_to_outer() == [c, b, a]
        assert len(Chain(chain, a * b)) == 5
        assert chain[0] is a

    def test_str(self) -> None:
        assert str(Gain(2) * Fourier()) == "Gain * Fourier"
        assert str(Chain()) == "1"

    @pytest.mark.parametrize("other", [2, None, torch.ones(1)])
    def test_unsupported_raises(self, other) -> None:
        a = Fourier()

        with pytest.raises(TypeError, match="unsupported operand"):
            a * other
        with pytest.raises(TypeError, match="unsupported operand"):
            other * a
        with pytest.raises(TypeError, match="unsupported operand"):
            Chain(a) * other

    def test_coerce(self) -> None:
        a = Fourier()

        assert len(Chain.coerce(None)) == 0
        assert list(Chain.coerce(a)) == [a]
        assert list(Chain.coerce([a])) == [a]

        chain = Chain(a)
        assert Chain.coerce(chain) is chain

    def test__init__invalid_term_raises(self) -> None:
        with pytest.raises(TypeError, match="JonesMatrix instances"):
            Chain(Fourier(), "beam")  # ty:ignore[invalid-argument-type]

    def test_parameters_are_registered(self) -> None:
        rime = RIME(lm=Fourier(), uv=Gain(3) * Gain(3, structure="full"))

        assert len(list(rime.parameters())) == 4


class TestRIMEContext:
    def test_from_spw(self, ctx) -> None:
        assert ctx.freqs.dtype == torch.float64
        assert ctx.freqs.device == ctx.lm.device
        assert ctx.freqs.tolist() == [1.4e9, 1.5e9]
        assert ctx.num_freqs == 2
        assert ctx.num_pixels == ctx.lm.shape[0]

    def test_from_spw_tensor_edges(self, ctx) -> None:
        new_ctx = RIMEContext.from_spw(
            ctx.bas, ctx.lm, ctx.rd, torch.tensor(1.4e9), torch.tensor(1.5e9)
        )

        assert torch.equal(new_ctx.freqs, ctx.freqs)

    def test_device(self, ctx):
        context = copy.deepcopy(ctx)
        context.bas = context.bas[:10]

        new_ctx = RIMEContext.from_spw(
            context.bas,
            context.lm,
            context.rd,
            torch.tensor(1.4e9),
            torch.tensor(1.5e9),
        )

        assert new_ctx.device == context.device

    def test_num_baselines(self, ctx):
        context = copy.deepcopy(ctx)
        context.bas = context.bas[:10]

        new_ctx = RIMEContext.from_spw(
            context.bas,
            context.lm,
            context.rd,
            torch.tensor(1.4e9),
            torch.tensor(1.5e9),
        )

        assert new_ctx.num_baselines == context.bas.u_valid.shape[0]

    def test_antenna_indices(self, ctx) -> None:
        p, q = ctx.antenna_indices
        pairs = ctx.bas.st_id_pairs

        assert p.shape == q.shape == (ctx.num_baselines,)
        assert p.dtype == q.dtype == torch.long
        assert p.device == q.device == ctx.device
        assert torch.equal(p, pairs[:, 0].to(ctx.device).long())
        assert torch.equal(q, pairs[:, 1].to(ctx.device).long())

    @pytest.mark.parametrize(
        "st_id_pairs",
        [
            torch.empty(0),  # no station pairs, e.g., dense mode
            torch.tensor([[0, 1], [0, 2]]),  # number of pairs != number of baselines
        ],
        ids=["no_pairs", "length_mismatch"],
    )
    def test_antenna_indices_fallback(self, ctx, st_id_pairs) -> None:
        context = copy.deepcopy(ctx)
        context.bas = context.bas[:5]
        context.bas.u_valid = torch.zeros(5)
        context.bas.st_id_pairs = st_id_pairs

        new_ctx = RIMEContext(bas=context.bas, lm=ctx.lm, rd=ctx.rd, freqs=ctx.freqs)

        p, q = new_ctx.antenna_indices

        assert p.shape == q.shape == (5,)
        assert p.dtype == q.dtype == torch.long
        assert p.device == q.device == ctx.device
        assert torch.all(p == 0)
        assert torch.all(q == 0)


class TestJonesMatrix:
    def _make_matrix(
        self, structure="scalar", antenna_based=True, direction_dependent=False
    ) -> JonesMatrix:
        j = JonesMatrix()
        j.structure = structure
        j.antenna_based = antenna_based
        j.direction_dependent = direction_dependent
        return j

    def _valid_shape(self, structure, direction_dependent, F=3, B=4, P=5):
        TRAILING_SHAPES = {"scalar": (), "diagonal": (2,), "full": (2, 2)}

        lead = (F, B, P) if direction_dependent else (F, B)
        return lead + TRAILING_SHAPES[structure]

    def _valid_value(self, j: JonesMatrix, **shape_kwargs):
        shape = self._valid_shape(j.structure, j.direction_dependent, **shape_kwargs)
        if j.antenna_based:
            return (torch.ones(shape), torch.ones(shape))
        return torch.ones(shape)

    def test_from_observation(self):
        j = JonesMatrix.from_observation(None)
        rep = j.extra_repr()
        expected_repr = (
            "structure=scalar, antenna_based=True, "
            "direction_dependent=False, "
            "baseline_dependent=True"
        )

        assert isinstance(j, JonesMatrix)
        assert rep == expected_repr

    @pytest.mark.parametrize("structure", ["scalar", "diagonal", "full"])
    @pytest.mark.parametrize("antenna_based", [True, False])
    @pytest.mark.parametrize("direction_dependent", [True, False])
    def test_check_value_valid(self, structure, antenna_based, direction_dependent):
        j = self._make_matrix(structure, antenna_based, direction_dependent)

        # this should not raise
        j.check_value(self._valid_value(j), domain="lm")

    @pytest.mark.parametrize("direction_dependent", [True, False])
    def test_check_value_broadcast_dims(self, direction_dependent):
        j = self._make_matrix("full", True, direction_dependent)
        value = self._valid_value(j, F=1, B=1, P=1)

        j.check_value(value, domain="lm")

    def test_check_value_complex(self):
        j = self._make_matrix("full", True, False)
        shape = self._valid_shape("full", False)
        I = torch.eye(2, dtype=torch.complex64).expand(shape)  # noqa: E741

        j.check_value((I, I.conj()), domain="uv")

    @pytest.mark.parametrize(
        "value",
        [
            torch.ones(3, 4),
            (torch.ones(3, 4),),  # tuple of tensor (1,)
            (torch.ones(3, 4),) * 3,  # longer tuple (3)
            [torch.ones(3, 4), torch.ones(3, 4)],
        ],
        ids=["tensor", "tuple-1", "tuple-3", "list"],
    )
    def test_check_value_antenna_based_wrong_type(self, value):
        j = self._make_matrix(antenna_based=True)

        with pytest.raises(
            TypeError,
            match=re.escape(
                "JonesMatrix is antenna-based and must return a tuple (J_p, J_q)."
            ),
        ):
            j.check_value(value, domain="uv")

    @pytest.mark.parametrize(
        "value",
        [
            (torch.ones(3, 4), torch.ones(3, 4)),
            [torch.ones(3, 4)],
            3.0,
        ],
        ids=["tuple", "list", "float"],
    )
    def test_check_value_baseline_based_wrong_type(self, value):
        j = self._make_matrix(antenna_based=False)

        with pytest.raises(
            TypeError,
            match="JonesMatrix is baseline-based and must return a single tensor.",
        ):
            j.check_value(value, domain="uv")

    @pytest.mark.parametrize("structure", ["scalar", "diagonal", "full"])
    @pytest.mark.parametrize("antenna_based", [True, False])
    @pytest.mark.parametrize("direction_dependent", [True, False])
    @pytest.mark.parametrize("delta", [-1, 1])
    def test_check_value_wrong_ndim(
        self, structure, antenna_based, direction_dependent, delta
    ):
        j = self._make_matrix(structure, antenna_based, direction_dependent)
        shape = self._valid_shape(structure, direction_dependent)
        bad_shape = shape[:-1] if delta < 0 else shape + (1,)
        bad = torch.ones(bad_shape)
        value = (bad, bad) if antenna_based else bad

        with pytest.raises(ValueError, match="dimensions, expected"):
            j.check_value(value, domain="lm")

    @pytest.mark.parametrize("which", [0, 1])
    def test_check_value_checks_both_antenna_terms(self, which):
        j = self._make_matrix("diagonal", True, False)
        good = torch.ones(self._valid_shape("diagonal", False))
        bad = torch.ones(3, 4)
        value = (bad, good) if which == 0 else (good, bad)

        with pytest.raises(ValueError, match="2 dimensions, expected 3"):
            j.check_value(value, domain="uv")

    @pytest.mark.parametrize(
        ("structure", "direction_dependent", "domain", "expected"),
        [
            (
                "scalar",
                False,
                "uv",
                (
                    "returned a tensor with 1 dimensions, expected 2 (F, B) "
                    "for a scalar, direction-independent term in the uv chain."
                ),
            ),
            (
                "diagonal",
                True,
                "lm",
                (
                    "returned a tensor with 1 dimensions, expected 4 (F, B, P, 2) "
                    "for a diagonal, direction-dependent term in the lm chain."
                ),
            ),
            (
                "full",
                True,
                "lm",
                (
                    "returned a tensor with 1 dimensions, expected 5 (F, B, P, 2, 2) "
                    "for a full, direction-dependent term in the lm chain."
                ),
            ),
        ],
    )
    def test_check_value_error_message(
        self, structure, direction_dependent, domain, expected
    ):
        j = self._make_matrix(structure, False, direction_dependent)

        with pytest.raises(ValueError) as exc_info:
            j.check_value(torch.ones(7), domain=domain)

        msg = str(exc_info.value)
        assert msg.startswith("JonesMatrix " + expected)
        assert "pyvisgen.simulation.rime.JonesMatrix" in msg


def _identity_pair(ctx):
    """Custom function for LambdaMatrix tests"""
    J = torch.ones(3, 4, 2, 2)
    return J, J


class TestLambdaMatrix:
    def test__init__(self):
        m = LambdaMatrix(_identity_pair)

        assert isinstance(m, JonesMatrix)
        assert m.fn is _identity_pair
        assert m.structure == "scalar"
        assert m.antenna_based is True
        assert m.direction_dependent is False
        assert m.baseline_dependent is True
        assert m.name == "_identity_pair"

    def test_attributes_do_not_leak_to_class(self):
        LambdaMatrix(
            _identity_pair,
            structure="full",
            antenna_based=False,
            direction_dependent=True,
            baseline_dependent=False,
        )

        # Class attributes should not leak and change the defaults,
        # i.e., when calling LambdaMatrix with non-default values,
        # the defaults should not be changed for a new instantiation
        for cls in (LambdaMatrix, JonesMatrix):
            assert cls.structure == "scalar"
            assert cls.antenna_based is True
            assert cls.direction_dependent is False
            assert cls.baseline_dependent is True

    @pytest.mark.parametrize(
        ("fn", "expected"),
        [
            (_identity_pair, "_identity_pair"),
            (lambda ctx: ctx, "<lambda>"),
            (functools.partial(_identity_pair), "lambda"),  # has no __name__ attr
            (torch.nn.Identity(), "lambda"),  # has no __name__ attr
        ],
        ids=["function", "lambda", "partial", "module"],
    )
    def test_name_from_fn(self, fn, expected):
        assert LambdaMatrix(fn).name == expected

    def test_forward(self):
        ctx = object()
        expected = torch.ones(3, 4)
        context_calls = []

        def fn(c):
            context_calls.append(c)
            return expected

        m = LambdaMatrix(fn, antenna_based=False)

        assert m.forward(ctx) is expected  # ty:ignore[invalid-argument-type]
        assert m(ctx) is expected
        assert context_calls == [ctx, ctx]

    def test_extra_repr(self):
        m = LambdaMatrix(
            _identity_pair,
            structure="diagonal",
            antenna_based=False,
            direction_dependent=True,
            baseline_dependent=False,
            name="beam",
        )

        expected = (
            "name=beam, structure=diagonal, antenna_based=False, "
            "direction_dependent=True, baseline_dependent=False"
        )

        assert m.extra_repr() == expected

    def test_forward_exceptions(self):
        def fn(ctx):
            raise RuntimeError("This raises")

        with pytest.raises(RuntimeError, match="This raises"):
            LambdaMatrix(fn)(None)


class PluginMatrix(JonesMatrix):
    def __init__(self, obs, **kwargs):
        self.obs = obs
        self.kwargs = kwargs

    @classmethod
    def from_observation(cls, obs, **kwargs):
        return cls(obs, **kwargs)


class TestRegistry:
    def test_builtin_names(self):
        assert {"fourier", "finufft", "beam", "feed_rotation", "gain"} <= set(
            MATRIX_REGISTRY
        )

    def test_build_matrix(self, obs):
        assert isinstance(build_matrix("finufft", obs), FourierNUFFT)

        obs.polarization = "circular"
        rot_matrix = build_matrix("feed_rotation", obs)
        assert isinstance(rot_matrix, FeedRotation)
        assert rot_matrix.feed == "circular"

        # test with spaces around name
        assert isinstance(build_matrix(" beam ", obs), Beam)

    def test_build_matrix_import_path(self, obs):
        assert isinstance(
            build_matrix("pyvisgen.simulation.rime:Fourier", obs), Fourier
        )

        with pytest.raises(TypeError, match="not a JonesMatrix"):
            build_matrix("pyvisgen.simulation.rime:RIMEContext", obs)

    def test_build_unknown(self, obs):
        with pytest.raises(ValueError, match="Unknown RIME matrix"):
            build_matrix("my_custom_fourier_for_test_purposes", obs)

    def test_build_matrix_plugin(self, obs, install_plugin):
        dummy_cls = install_plugin("dummy_fourier")

        assert "dummy_fourier" in PluginManager.get_matrix_names()
        assert isinstance(build_matrix("dummy_fourier", obs), dummy_cls)
        assert isinstance(build_matrix(" dummy_fourier ", obs), dummy_cls)

    def test_build_plugin_name_collision(self, obs, install_plugin):
        dummy_cls = install_plugin("beam")

        with pytest.warns(UserWarning, match="colliding with the registered"):
            matrix = build_matrix("beam", obs)

        # The registry/built-ins should have prority over plugins,
        # but plugins must still be reachable via it's import path
        assert type(matrix) is Beam
        assert isinstance(
            build_matrix(f"{dummy_cls.__module__}:{dummy_cls.__qualname__}", obs),
            dummy_cls,
        )

    def test_unknown_lists_plugins(self, obs, install_plugin):
        install_plugin("dummy_fourier")

        with pytest.raises(ValueError, match=r"installed plugins: .*dummy_fourier"):
            build_matrix("my_custom_fourier_for_test_purposes", obs)

    def test_register_custom(self, obs):
        @register_matrix("test_effect")
        class TestMatrix(JonesMatrix):
            pass

        try:
            assert isinstance(build_matrix("test_effect", obs), TestMatrix)
            assert TestMatrix.registry_name == "test_effect"
        finally:
            # Clean up after registration
            MATRIX_REGISTRY.pop("test_effect")

    def test_register_short_name(self, obs):
        @register_matrix("test_effect", short="TestM")
        class TestMatrix(JonesMatrix):
            pass

        try:
            assert isinstance(build_matrix("TestM", obs), TestMatrix)
            assert TestMatrix.registry_name == "test_effect"
        finally:
            # Clean up after registration
            MATRIX_REGISTRY.pop("test_effect")

    def test_register_non_matrix(self):
        with pytest.raises(TypeError, match="JonesMatrix subclasses"):
            register_matrix("nope")(int)  # ty:ignore[invalid-argument-type]
