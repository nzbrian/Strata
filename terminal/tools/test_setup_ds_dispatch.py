"""Tests for who setup.py sends to the DeepSeek-V4.1-Flash path (fork: ds_wanted, names_requested - no GPU, no
network, nothing installed): the family says it; the IST-DAS size names say it and no other family table claims them;
every other retired DeepSeek name stays refused.

    python -m unittest tools.test_setup_ds_dispatch
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402

DS_SIZES = setup.DEEPSEEK_FAMILIES["deepseek41"]["models"]


def ask(family=None, model=None):
    """The two fields setup.main() reads at the DeepSeek branch."""
    return SimpleNamespace(family=family, model=model)


class DsDispatch(unittest.TestCase):
    def test_the_family_names_it(self):
        self.assertTrue(setup.ds_wanted(ask("deepseek41")))
        self.assertTrue(setup.ds_wanted(ask("deepseek41", "IST-DAS-2.00bpw")))

    def test_a_size_name_without_a_family_goes_to_deepseek(self):
        for size in DS_SIZES:
            self.assertTrue(setup.ds_wanted(ask(None, size)), f"--model {size} is DeepSeek-V4.1-Flash")

    def test_other_families_keep_their_sizes(self):
        for family in ("qwen", "inkling-2-mini", "hy4-flash", "qwen36", "minimax-m3", "qwen4-35b-a3b"):
            self.assertFalse(setup.ds_wanted(ask(family)), f"--family {family} is not DeepSeek")
        self.assertFalse(setup.ds_wanted(ask(None, "UD-Q4_K_XL")))
        self.assertFalse(setup.ds_wanted(ask(None, None)))

    def test_the_retired_guard_steps_aside_for_the_fork_names(self):
        self.assertTrue(setup.fork_ds.names_requested("deepseek41", None))
        self.assertTrue(setup.fork_ds.names_requested(None, "IST-DAS-2.00bpw"))
        self.assertFalse(setup.fork_ds.names_requested("deepseek", None))       # the old family name stays refused
        self.assertFalse(setup.fork_ds.names_requested(None, "deepseek-v4.1-flash"))
        self.assertFalse(setup.fork_ds.names_requested(None, None))

    def test_the_fork_owns_its_deepseek_configs(self):
        cfgs = [
            {"arch": "deepseek41", "exe": "/x/build-dsv41/strata-dsv41"},
            {"exe": "/x/strata-dsv41.exe"},
            {"model_name": "deepseek-v4.1-flash", "exe": "/x/strata-dsv41"},
        ]
        for cfg in cfgs:
            self.assertTrue(setup.fork_ds.owns_config(cfg), cfg)
        self.assertFalse(setup.fork_ds.owns_config({"arch": "qwen4exp", "exe": "/x/strata"}))
        self.assertFalse(setup.fork_ds.owns_config(None))

    def test_other_retired_deepseek_names_are_still_refused(self):
        from strata_control import retired
        self.assertTrue(retired.is_name("deepseek"))
        self.assertTrue(retired.is_name("ista-das-coder"))   # retired.py's spelling of the coder set
        self.assertFalse(setup.fork_ds.names_requested("deepseek", None))


if __name__ == "__main__":
    unittest.main(verbosity=2)