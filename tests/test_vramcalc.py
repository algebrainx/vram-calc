import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import vramcalc as v  # noqa: E402

GIB = 1024 ** 3


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = v.main(list(argv))
        except SystemExit as exc:  # argparse errors
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class TestFormulas(unittest.TestCase):
    def test_kv_cache_llama31_8b_f16_8k_is_one_gib(self):
        m = v.preset_model("Llama-3.1-8B")
        self.assertAlmostEqual(v.kv_cache_gib(m, 8192, 1, 2.0), 1.0, places=9)

    def test_kv_cache_scales_with_batch_and_quant(self):
        m = v.preset_model("Llama-3.1-8B")
        self.assertAlmostEqual(v.kv_cache_gib(m, 8192, 4, 2.0), 4.0, places=9)
        self.assertAlmostEqual(v.kv_cache_gib(m, 8192, 1, 1.0625), 1.0625 / 2, places=9)

    def test_kv_cache_hand_computed_qwen(self):
        m = v.preset_model("Qwen2.5-7B")  # 2*28*4*128*4096*2 bytes
        expected = 2 * 28 * 4 * 128 * 4096 * 2 / GIB
        self.assertAlmostEqual(v.kv_cache_gib(m, 4096, 1, 2.0), expected)

    def test_weights_8b_q4_k_m(self):
        m = v.preset_model("Llama-3.1-8B")
        w = v.weights_gib(m, v.QUANTS["q4_k_m"])
        self.assertTrue(4.4 < w < 4.7, w)

    def test_weights_f16_8b(self):
        m = v.preset_model("Llama-3.1-8B")
        self.assertAlmostEqual(v.weights_gib(m, 16), 8.03e9 * 2 / GIB)

    def test_unknown_quant(self):
        with self.assertRaises(v.VramCalcError):
            v.get_quant("q9_x")

    def test_quant_alias_case(self):
        self.assertEqual(v.get_quant("Q4_K_M")[0], "q4_k_m")


class TestModelResolution(unittest.TestCase):
    def test_fuzzy_preset(self):
        self.assertEqual(v.resolve_model("llama3.1-8b").name, "Llama-3.1-8B")
        self.assertEqual(v.resolve_model("LLAMA-3.1-70B").name, "Llama-3.1-70B")
        self.assertEqual(v.resolve_model("qwen2.5-7b").name, "Qwen2.5-7B")

    def test_unknown_model(self):
        with self.assertRaises(v.VramCalcError):
            v.resolve_model("zzzz-nonexistent-qqqq")

    def test_param_count_is_rough(self):
        m = v.resolve_model("13b")
        self.assertTrue(m.rough)
        self.assertEqual(m.params_b, 13.0)
        self.assertEqual(v.resolve_model("70B").layers, 80)
        self.assertEqual(v.resolve_model("7B").layers, 32)

    def test_config_json(self):
        cfg = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32,
               "num_key_value_heads": 8, "intermediate_size": 14336, "vocab_size": 128256}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "config.json")
            with open(p, "w") as fh:
                json.dump(cfg, fh)
            m = v.resolve_model(p)
        self.assertEqual((m.layers, m.kv_heads, m.head_dim), (32, 8, 128))
        self.assertFalse(m.rough)
        # Llama-3.1-8B architecture: ~8.03B parameters
        self.assertAlmostEqual(m.params_b, 8.03, delta=0.05)

    def test_config_json_missing_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "config.json")
            with open(p, "w") as fh:
                json.dump({"hidden_size": 10}, fh)
            with self.assertRaises(v.VramCalcError):
                v.resolve_model(p)

    def test_gpu_lookup(self):
        self.assertEqual(v.resolve_gpu("RTX 4090"), ("RTX 4090", 24))
        self.assertEqual(v.resolve_gpu("4090")[1], 24)
        self.assertEqual(v.resolve_gpu("rtx 3060")[0], "RTX 3060")
        self.assertAlmostEqual(v.resolve_gpu("Apple M-series 32GB")[1], 22.4)


class TestEstimate(unittest.TestCase):
    def setUp(self):
        self.m = v.preset_model("Llama-3.1-8B")

    def test_fits(self):
        r = v.estimate(self.m, "q4_k_m", 8192, 1, "f16", vram=24)
        self.assertEqual(r["verdict"], "fits")
        self.assertEqual(r["ngl"], 32)
        self.assertGreater(r["max_ctx"], 8192)

    def test_offload(self):
        r = v.estimate(self.m, "q4_k_m", 8192, 1, "f16", vram=4, ram=32)
        self.assertEqual(r["verdict"], "offload")
        self.assertTrue(0 < r["ngl"] < 32)

    def test_no_fit(self):
        r = v.estimate(v.resolve_model("70B"), "f16", 8192, 1, "f16", vram=8, ram=16)
        self.assertEqual(r["verdict"], "no")

    def test_unknown_without_target(self):
        self.assertEqual(v.estimate(self.m)["verdict"], "unknown")

    def test_ngl_monotonic_in_vram(self):
        prev = -1
        for vram in [1, 2, 3, 4, 5, 6, 8, 10, 12]:
            r = v.estimate(self.m, "q8_0", 8192, 1, "f16", vram=vram, ram=64)
            ngl = r["ngl"]
            self.assertGreaterEqual(ngl, prev)
            prev = ngl

    def test_ngl_monotonic_in_ctx(self):
        prev = 10 ** 6
        for ctx in [512, 2048, 8192, 32768, 131072]:
            ngl = v.estimate(self.m, "q4_k_m", ctx, 1, "f16", vram=6, ram=128)["ngl"]
            self.assertLessEqual(ngl, prev)
            prev = ngl

    def test_max_context_is_consistent(self):
        mc = v.max_context(self.m, 4.85, 1, 2.0, 24)
        self.assertEqual(v.estimate(self.m, "q4_k_m", mc, 1, "f16", vram=24)["verdict"], "fits")
        self.assertNotEqual(
            v.estimate(self.m, "q4_k_m", mc + 2000, 1, "f16", vram=24)["verdict"], "fits")

    def test_max_context_zero_when_weights_too_big(self):
        self.assertEqual(v.max_context(self.m, 16, 1, 2.0, 8), 0)

    def test_kv_quant_reduces_total(self):
        a = v.estimate(self.m, ctx=32768, kv_quant="f16")["total_gib"]
        b = v.estimate(self.m, ctx=32768, kv_quant="q4_0")["total_gib"]
        self.assertLess(b, a)


class TestTrain(unittest.TestCase):
    def setUp(self):
        self.m = v.preset_model("Llama-3.1-8B")

    def test_lora_params_formula(self):
        # per layer: q 4096+4096, k/v 2*(4096+1024), o 4096+4096, mlp 3*(4096+14336)
        per_layer = 8192 + 2 * 5120 + 8192 + 3 * 18432
        self.assertEqual(v.lora_params(self.m, 16), 16 * per_layer * 32)

    def test_full_adamw_close_to_16_bytes_per_param(self):
        r = v.train_estimate(self.m, "full", batch=1, seq=128, grad_ckpt=True)
        states = r["weights_gib"] + r["grads_gib"] + r["optimizer_gib"]
        self.assertAlmostEqual(states, 8.03e9 * 12 / GIB, delta=0.1)

    def test_grad_ckpt_reduces_activations(self):
        a = v.train_estimate(self.m, "lora", grad_ckpt=False)["activations_gib"]
        b = v.train_estimate(self.m, "lora", grad_ckpt=True)["activations_gib"]
        self.assertLess(b, a)

    def test_method_ordering(self):
        full = v.train_estimate(self.m, "full")["total_gib"]
        lora = v.train_estimate(self.m, "lora")["total_gib"]
        qlora = v.train_estimate(self.m, "qlora")["total_gib"]
        self.assertGreater(full, lora)
        self.assertGreater(lora, qlora)

    def test_optimizer_ordering(self):
        a = v.train_estimate(self.m, "full", optimizer="adamw")["optimizer_gib"]
        b = v.train_estimate(self.m, "full", optimizer="adamw8bit")["optimizer_gib"]
        self.assertGreater(a, b)

    def test_verdict(self):
        self.assertEqual(v.train_estimate(self.m, "full", vram=24)["verdict"], "no")
        self.assertEqual(v.train_estimate(self.m, "qlora", batch=1, seq=1024,
                                          grad_ckpt=True, vram=24)["verdict"], "fits")


class TestDetect(unittest.TestCase):
    def test_parse_nvidia_smi(self):
        out = v.parse_nvidia_smi("NVIDIA GeForce RTX 4090, 24564\nNVIDIA T4, 15360\n")
        self.assertEqual(out[0][0], "NVIDIA GeForce RTX 4090")
        self.assertAlmostEqual(out[0][1], 24564 / 1024.0)
        self.assertEqual(len(out), 2)

    def test_parse_garbage(self):
        self.assertEqual(v.parse_nvidia_smi("nonsense\nfoo, bar"), [])


class TestFitMatrix(unittest.TestCase):
    def test_fit_json_structure_and_best(self):
        code, out, _ = run_cli("fit", "--vram", "24", "--ram", "64", "--json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(len(data["rows"]), len(v.PRESETS))
        row = [r for r in data["rows"] if r["model"] == "Llama-3.1-8B"][0]
        self.assertEqual(row["best_full_fit"], "f16" if
                         row["quants"]["f16"]["verdict"] == "fits" else row["best_full_fit"])
        self.assertEqual(row["quants"][row["best_full_fit"]]["verdict"], "fits")
        # all better quants than best must not fit
        order = v.FIT_QUANTS
        for q in order[:order.index(row["best_full_fit"])]:
            self.assertNotEqual(row["quants"][q]["verdict"], "fits")
        big = [r for r in data["rows"] if r["model"] == "Llama-3.1-70B"][0]
        self.assertIsNone(big["best_full_fit"])

    def test_fit_more_vram_never_worse(self):
        def best_idx(vram):
            _, out, _ = run_cli("fit", "--vram", str(vram), "--json")
            res = {}
            for r in json.loads(out)["rows"]:
                b = r["best_full_fit"]
                res[r["model"]] = v.FIT_QUANTS.index(b) if b else 99
            return res
        small, large = best_idx(12), best_idx(48)
        for k in small:
            self.assertLessEqual(large[k], small[k])

    def test_fit_text(self):
        code, out, _ = run_cli("fit", "--vram", "16")
        self.assertEqual(code, 0)
        self.assertIn("Llama-3.1-8B", out)
        self.assertIn("ESTIMATES", out)


class TestCli(unittest.TestCase):
    def test_estimate_text_ok(self):
        code, out, _ = run_cli("estimate", "llama3.1-8b", "--gpu", "RTX 4090")
        self.assertEqual(code, 0)
        self.assertIn("FITS", out)
        self.assertIn("-ngl 32", out)

    def test_estimate_json(self):
        code, out, _ = run_cli("estimate", "llama3.1-8b", "--vram", "24", "--json")
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(d["verdict"], "fits")
        self.assertAlmostEqual(d["kv_cache_gib"], 1.0, places=3)

    def test_estimate_no_fit_exit_1(self):
        code, out, _ = run_cli("estimate", "70B", "--quant", "f16", "--vram", "8", "--ram", "16")
        self.assertEqual(code, 1)
        self.assertIn("DOES NOT FIT", out)

    def test_bad_model_exit_2(self):
        code, _, err = run_cli("estimate", "no-such-model-xyz")
        self.assertEqual(code, 2)
        self.assertIn("error", err)

    def test_bad_gpu_exit_2(self):
        self.assertEqual(run_cli("estimate", "7B", "--gpu", "Voodoo 5")[0], 2)

    def test_no_command_exit_2(self):
        self.assertEqual(run_cli()[0], 2)

    def test_argparse_error_exit_2(self):
        self.assertEqual(run_cli("estimate")[0], 2)

    def test_train_json(self):
        code, out, _ = run_cli("train", "llama3.1-8b", "--method", "qlora", "--grad-ckpt",
                               "--batch", "1", "--seq", "1024", "--vram", "24", "--json")
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(d["verdict"], "fits")
        self.assertGreater(d["trainable_params"], 1e6)

    def test_train_text_full_no_fit(self):
        code, out, _ = run_cli("train", "7B", "--method", "full", "--vram", "24")
        self.assertEqual(code, 1)
        self.assertIn("DOES NOT FIT", out)

    def test_gpus_and_models(self):
        for cmd in ("gpus", "models"):
            code, out, _ = run_cli(cmd)
            self.assertEqual(code, 0)
            code, out, _ = run_cli(cmd, "--json")
            self.assertEqual(code, 0)
            self.assertIsInstance(json.loads(out), list)
        _, out, _ = run_cli("gpus", "--json")
        names = [g["name"] for g in json.loads(out)]
        self.assertIn("RTX 5090", names)
        self.assertIn("Apple M-series 128GB", names)

    def test_presets_exact_numbers(self):
        self.assertEqual(v.PRESETS["Llama-3.1-70B"][:4], (70.6, 80, 8, 128))
        self.assertEqual(v.PRESETS["Gemma-2-9B"][:4], (9.24, 42, 8, 256))

    def test_context_table(self):
        code, out, _ = run_cli("context", "Llama-3.1-8B", "--json")
        self.assertEqual(code, 0)
        rows = json.loads(out)["rows"]
        self.assertEqual([r["ctx"] for r in rows][:3], [2048, 4096, 8192])
        by = dict((r["ctx"], r) for r in rows)
        self.assertAlmostEqual(by[8192]["kv_cache_gib"], 1.0, places=2)
        self.assertAlmostEqual(by[16384]["kv_cache_gib"], 2 * by[8192]["kv_cache_gib"], places=2)
        totals = [r["total_gib"] for r in rows]
        self.assertEqual(totals, sorted(totals))
        code, out, _ = run_cli("context", "Llama-3.1-8B", "--kv-quant", "q8_0")
        self.assertEqual(code, 0)
        self.assertIn("131072", out)
        self.assertEqual(run_cli("context", "nonsense-model-xyz")[0], 2)


if __name__ == "__main__":
    unittest.main()
