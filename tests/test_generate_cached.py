"""The KV-cache sampler must reproduce the original sampler exactly."""
import time
import unittest

import torch

from transformer.compositional import CompositionalConfig, CompositionalTransformer


class CachedGenerationTests(unittest.TestCase):
    def model(self, layer_conditioning, block_size=24):
        torch.manual_seed(3)
        cfg = CompositionalConfig(32, block_size, (4, 3, 3, 4, 3), 2, 2, 16, layer_conditioning=layer_conditioning)
        model = CompositionalTransformer(cfg).double().eval()
        if layer_conditioning:   # non-zero, so the conditioning path is actually exercised
            for projection in model.condition_projections: torch.nn.init.normal_(projection.weight, std=.05)
        return model

    def test_same_tokens_as_full_recompute(self):
        conditions = torch.tensor([[0, 1, 2, 3, 0], [3, 2, 1, 0, 2], [1, 0, 0, 2, 1]])
        for layer_conditioning in (False, True):
            for temperature, top_k in ((1., 50), (.7, 5), (1.2, None)):
                with self.subTest(layer_conditioning=layer_conditioning, temperature=temperature, top_k=top_k):
                    model = self.model(layer_conditioning)
                    torch.manual_seed(11); slow = model.generate(conditions, temperature, top_k)
                    torch.manual_seed(11); fast = model.generate_cached(conditions, temperature, top_k)
                    self.assertTrue(torch.equal(slow, fast))

    def test_cached_is_faster_on_long_sequences(self):
        model = self.model(False, block_size=256).float()
        conditions = torch.zeros(1, 5, dtype=torch.long)
        began = time.perf_counter(); model.generate(conditions); slow = time.perf_counter() - began
        began = time.perf_counter(); model.generate_cached(conditions); fast = time.perf_counter() - began
        self.assertLess(fast, slow)


if __name__ == '__main__':
    unittest.main()
