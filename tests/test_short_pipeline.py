import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import rlvr_dapo as trainer
from trans1.config import ModelConfig
from trans1.model import NanoLM
from trans1.rlvr_verifier import VerifyConfig, verify_solution


class TrainerTests(unittest.TestCase):
    def test_verifier(self):
        cfg = VerifyConfig(restricted_lua=True)
        for source, expected in [
            ("return {n=4}", True),
            ("return {n=3}", False),
            ("broken", False),
        ]:
            result = verify_solution(
                "lua", f"```lua\n{source}\n```", "assert(M.n==4)", cfg
            )
            self.assertEqual(result.passed, expected)

    def test_no_update_for_mixed_compilation_without_pass(self):
        cfg = ModelConfig(
            mixer="hybrid_conv_3_1",
            d_model=16,
            n_head=2,
            n_kv_head=2,
            n_layer=4,
            vocab_size=32,
            seq_len=64,
        )
        model = NanoLM(cfg)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            torch.save(
                {"mcfg": vars(cfg), "model": model.state_dict()}, root / "init.pt"
            )
            (root / "tasks").write_text(
                json.dumps(
                    {"prompt": "test", "language": "lua", "test_code": "assert(M.x)"}
                )
            )
            args = [
                "trainer",
                "--init-from",
                str(root / "init.pt"),
                "--out-dir",
                td,
                "--tasks",
                str(root / "tasks"),
                "--steps",
                "2",
                "--prompts-per-step",
                "1",
                "--max-new-tokens",
                "2",
                "--group-size",
                "2",
                "--restricted-lua",
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(trainer, "load_tokenizer") as tok,
                patch.object(trainer, "sample_rollouts") as sample,
                patch.object(torch.optim.AdamW, "step") as step,
            ):
                sample.return_value = (
                    torch.ones(2, 4, dtype=torch.long),
                    None,
                    [2, 2],
                    [True, False],
                )
                tok.return_value.decode.side_effect = [
                    "no fence",
                    "```lua\nreturn {}\n```",
                ] * 6
                trainer.main()
                step.assert_not_called()
            self.assertEqual(
                json.loads((root / "rlvr_metrics.jsonl").read_text())["stopped"],
                "no_mixed_groups",
            )
            self.assertFalse((root / "latest_rlvr.pt").exists())
