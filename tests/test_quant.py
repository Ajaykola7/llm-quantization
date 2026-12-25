import pathlib
import tempfile
import unittest

import numpy as np
import torch

import quantize
from quant import apply, methods
from quant.methods import Scheme
from quant.model import GPT, Config, load, save

SMALL = Config(vocab=300, width=64, layers=2, heads=4, context=16, hidden=128)


def correlated(n=3000, d=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g) @ torch.randn(d, d, generator=g) * 0.2
    x[:, :4] *= 15                                                            # a few outlier channels, as in real models
    return x


def output_error(w, q, x):
    return torch.mean((x.double() @ (q.double() - w.double()).T) ** 2).item()


class Rounding(unittest.TestCase):
    def test_grids(self):
        w = torch.randn(16, 256)
        for scheme in (Scheme(8, symmetric=True), Scheme(4), Scheme(4, 64), Scheme(3, 128), Scheme(8, symmetric=True, per_tensor=True)):
            scale, zero = methods.grid(w, scheme)
            q = methods.codes(w, scale, zero, scheme)
            low, high = (-(scheme.levels // 2 - 1), scheme.levels // 2 - 1) if scheme.symmetric else (0, scheme.levels - 1)
            self.assertTrue(q.min() >= low and q.max() <= high)
            groups = 1 if scheme.per_tensor or not scheme.group else 256 // scheme.group
            self.assertEqual(scale.shape, (16, groups if not scheme.per_tensor else 1))
            error = (methods.dequantize(q, scale, zero, scheme) - w.double()).abs()
            spread = methods._spread(scale.expand(16, -1), 256, None if scheme.per_tensor else scheme.group)
            self.assertTrue(torch.all(error <= spread / 2 + 1e-12))

    def test_codes_fit_in_their_bits(self):
        """Both ends round up here (-7.5 gives zero point 8, and 7.5 rounds to 8): the top code must still be 15."""
        w = torch.tensor([[-7.5, 0.0, 7.5]])
        scale, zero = methods.grid(w, Scheme(4))
        self.assertEqual((scale.item(), zero.item()), (1.0, 8.0))
        self.assertEqual(methods.codes(w, scale, zero, Scheme(4)).tolist(), [[0.0, 8.0, 15.0]])

    def test_values_on_the_grid_survive(self):
        scheme = Scheme(4, 8)
        w = torch.randn(4, 32)
        once = methods.round_to_nearest(w, scheme)
        torch.testing.assert_close(methods.round_to_nearest(once, scheme), once)

    def test_more_bits_and_smaller_groups_are_closer(self):
        w = torch.randn(64, 512)
        errors = [torch.mean((methods.round_to_nearest(w, s) - w) ** 2).item() for s in (Scheme(3), Scheme(4), Scheme(4, 128), Scheme(4, 32), Scheme(8))]
        self.assertEqual(errors, sorted(errors, reverse=True))

    def test_size_accounting(self):
        self.assertAlmostEqual(Scheme(4, 128).bits_per_weight((10, 256)), 4 + (16 + 4) / 128)
        self.assertAlmostEqual(Scheme(8, symmetric=True).bits_per_weight((10, 256)), 8 + 16 / 256)

    def test_packing(self):
        for bits in (2, 3, 4, 5, 8):
            q = torch.randint(0, 2 ** bits, (37, 11))
            packed = methods.pack(q, bits)
            self.assertEqual(len(packed), -(-q.numel() * bits // 8))
            torch.testing.assert_close(methods.unpack(packed, bits, q.numel()).reshape(37, 11), q)


class Methods(unittest.TestCase):
    def test_gptq_is_rounding_when_inputs_are_uncorrelated(self):
        w, scheme = torch.randn(32, 256), Scheme(4, 64)
        found = methods.gptq(w, torch.eye(256, dtype=torch.float64), scheme, damp=0.0)
        torch.testing.assert_close(found, methods.round_to_nearest(w, scheme))

    def test_gptq_lowers_the_output_error(self):
        x, w = correlated(), torch.randn(64, 256) * 0.05
        for scheme in (Scheme(4, 128), Scheme(3, 128), Scheme(8, symmetric=True)):
            h = x.double().T @ x.double() / len(x)
            for act_order in (False, True):
                q = methods.gptq(w, h, scheme, act_order=act_order)
                self.assertLess(output_error(w, q, x), 0.5 * output_error(w, methods.round_to_nearest(w, scheme), x))
                scale, zero = methods.grid(w, scheme)                                       # still on the original grid
                torch.testing.assert_close(methods.dequantize(methods.codes(q, scale, zero, scheme), scale, zero, scheme).float(), q)

    def test_awq_is_never_worse_than_rounding_on_its_own_data(self):
        x, w = correlated(), torch.randn(64, 256) * 0.05
        q, alpha = methods.awq(w, x, Scheme(3, 128))
        self.assertLessEqual(output_error(w, q, x), output_error(w, methods.round_to_nearest(w, Scheme(3, 128)), x) + 1e-12)
        self.assertGreater(alpha, 0)
        self.assertLess(output_error(w, q, x), 0.7 * output_error(w, methods.round_to_nearest(w, Scheme(3, 128)), x))   # measured: 0.45

    def test_smoothing_leaves_the_product_alone(self):
        x, w = correlated(), torch.randn(64, 256)
        s = methods.smoothing(x.abs().amax(0), w, 0.5)
        torch.testing.assert_close((x / s) @ (w * s).T, x @ w.T, rtol=1e-4, atol=1e-3)
        self.assertLess((x / s).abs().amax(0).std() / (x / s).abs().amax(0).mean(), x.abs().amax(0).std() / x.abs().amax(0).mean())

    def test_smoothing_meets_in_the_middle(self):
        peak, w = torch.tensor([4.0, 1.0, 9.0]), torch.tensor([[1.0, 0.25, 0.1], [-0.5, 0.1, -1.0]])
        s = methods.smoothing(peak, w, 0.5)
        torch.testing.assert_close(s, torch.tensor([2.0, 2.0, 3.0]))
        torch.testing.assert_close(peak / s, (w * s).abs().amax(0))                     # inputs and weights end up the same size
        torch.testing.assert_close(methods.smoothing(peak, w, 1.0), peak)              # alpha 1: all of it taken from the inputs

    def test_activation_rounding(self):
        x = torch.tensor([[0.5, -1.0, 0.25], [100.0, 1.0, -50.0]])
        torch.testing.assert_close(methods.fake_activations(x, 8), x, atol=0.4, rtol=0.01)
        self.assertEqual(methods.fake_activations(x, 8, scale=1.0)[0].tolist(), [0.0, -1.0, 0.0])


class Model(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = GPT(SMALL).eval()
        self.tokens = torch.randint(0, 300, (24, 17))

    def test_layers_store_exactly_what_the_method_chose(self):
        tokens = self.tokens[:, :-1]
        x = apply.collect(self.model, tokens, apply._named(self.model, 0))["blocks.0.ffn.down"].double()
        w = self.model.blocks[0].ffn.down.weight.data
        for method, scheme, expected in (("rtn", Scheme(4, 32), methods.round_to_nearest(w, Scheme(4, 32))),
                                         ("gptq", Scheme(3, 64), methods.gptq(w, x.T @ x / len(x), Scheme(3, 64)))):
            quantized, _ = apply.quantize(self.model, method, scheme, tokens)
            torch.testing.assert_close(quantized.blocks[0].ffn.down.weight(), expected, atol=1e-6, rtol=1e-6)

    def test_quantized_layers_match_their_rounded_weights(self):
        for method, scheme, options in (("rtn", Scheme(4, 32), {}), ("gptq", Scheme(3, 64), {}), ("awq", Scheme(4, 32), {}),
                                        ("smooth", Scheme(8, symmetric=True), {"activation_bits": 8}), ("rtn", Scheme(8, symmetric=True), {"activation_bits": 8, "activation": "dynamic"})):
            quantized, _ = apply.quantize(self.model, method, scheme, self.tokens[:, :-1], **options)
            layer = quantized.blocks[1].ffn.down
            self.assertIsInstance(layer, apply.QuantLinear)
            x = torch.randn(5, 128)
            seen = x / layer.input_scale if layer.input_scale is not None else x
            if layer.activation_bits:
                seen = methods.fake_activations(seen, layer.activation_bits, layer.activation_scale)
            torch.testing.assert_close(layer(x), seen @ layer.weight().T)

    def test_eight_bits_barely_change_the_model(self):
        quantized, _ = apply.quantize(self.model, "rtn", Scheme(8, symmetric=True), self.tokens[:, :-1])
        found = apply.score(quantized, self.model, self.tokens, "cpu")
        self.assertLess(found["kl"], 1e-3)
        self.assertGreater(found["agreement"], 0.97)
        same = apply.score(self.model, self.model, self.tokens, "cpu")
        self.assertAlmostEqual(same["kl"], 0.0, places=6)
        self.assertEqual(same["agreement"], 1.0)

    def test_scores_by_hand(self):
        class Fixed(torch.nn.Module):                                                  # the same two probabilities everywhere
            def __init__(self, probabilities):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor(probabilities).log())

            def forward(self, x):
                return (self.logits.expand(*x.shape, -1),)
        tokens = torch.zeros(4, 9, dtype=torch.long)
        found = apply.score(Fixed([0.5, 0.5]), Fixed([0.9, 0.1]), tokens, "cpu")
        self.assertAlmostEqual(found["loss"], np.log(2), places=5)
        self.assertAlmostEqual(found["kl"], 0.9 * np.log(0.9 / 0.5) + 0.1 * np.log(0.1 / 0.5), places=5)       # from the reference's side
        self.assertEqual(found["agreement"], 1.0)
        self.assertEqual(apply.score(Fixed([0.2, 0.8]), Fixed([0.9, 0.1]), tokens, "cpu")["agreement"], 0.0)

    def test_calibration_sees_what_each_layer_sees(self):
        inputs = apply.collect(self.model, self.tokens[:, :-1], apply._named(self.model, 0))
        x = self.model.embed(self.tokens[:, :-1])
        expected = self.model.blocks[0].norm1(x).reshape(-1, 64)
        torch.testing.assert_close(inputs["blocks.0.attention.qkv"], expected)
        self.assertEqual(inputs["blocks.0.ffn.down"].shape, (24 * 16, 128))

    def test_stored_size(self):
        small, _ = apply.quantize(self.model, "rtn", Scheme(4, 32), self.tokens[:, :-1])
        large, _ = apply.quantize(self.model, "rtn", Scheme(8, symmetric=True), self.tokens[:, :-1])
        linear = sum(p.numel() for n, p in self.model.named_parameters() if p.dim() == 2 and n != "embed.weight")
        self.assertAlmostEqual((apply.stored_bytes(large) - apply.stored_bytes(small)) / linear, 0.5, delta=0.1)
        self.assertAlmostEqual(quantize.weight_bits(self.model, Scheme(8, symmetric=True)), 8.0, delta=0.6)

    def test_saving(self):
        with tempfile.TemporaryDirectory() as folder:
            save(self.model, pathlib.Path(folder) / "m.pt")
            again = load(pathlib.Path(folder) / "m.pt")[0]
        torch.testing.assert_close(again(self.tokens[:, :-1])[0], self.model(self.tokens[:, :-1])[0])

    def test_windows(self):
        tokens = np.arange(1000, dtype=np.uint16)
        w = quantize.windows(tokens, 3, 16)
        self.assertEqual(w.shape, (3, 17))
        self.assertEqual(w[1, 0].item(), 16)


if __name__ == "__main__":
    unittest.main()
