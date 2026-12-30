import unittest

import torch

from trans1.config import ModelConfig
from trans1.model import NanoLM
from trans1.restricted_lua import check_lua, preflight


class ShortTests(unittest.TestCase):
    @torch.no_grad()
    def test_incremental(self):
        torch.manual_seed(2)
        net = NanoLM(
            ModelConfig(
                n_layer=8,
                n_head=4,
                n_kv_head=2,
                d_model=32,
                n_loops=2,
                mixer="hybrid_conv_3_1",
                vocab_size=64,
            )
        ).eval()
        for p in net.parameters():
            if p.ndim >= 2:
                p.normal_(std=0.08)
        ids = torch.randint(64, (3, 14))
        cache = {}
        for t in range(3, 15):
            prefix = ids[:, :t]
            output = net(prefix[:, -1:] if cache else prefix, decode_cache=cache)[0]
            torch.testing.assert_close(output, net(prefix)[0], atol=1e-5, rtol=1e-5)

    def test_restricted(self):
        preflight()
        for src in [
            "os.exit(0)",
            'return {x=io.open("foo")}',
            "assert=function() end; return {}",
        ]:
            self.assertFalse(check_lua(src, "assert(M.x)")[1])
