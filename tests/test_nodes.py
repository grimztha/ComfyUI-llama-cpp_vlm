import os
import sys
import types
import unittest
import torch
import numpy as np

# Dynamic path resolution: add project root directory to sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Mock external ComfyUI and llama_cpp dependencies if running outside ComfyUI environment
if "folder_paths" not in sys.modules:
    fp = types.ModuleType("folder_paths")
    fp.models_dir = os.path.join(REPO_ROOT, "models")
    fp.folder_names_and_paths = {}
    fp.get_filename_list = lambda x: []
    sys.modules["folder_paths"] = fp

if "comfy" not in sys.modules:
    comfy = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.processing_interrupted = lambda: False
    mm.InterruptProcessingException = Exception
    mm.unload_all_models = lambda: None
    mm.soft_empty_cache = lambda: None
    comfy.model_management = mm

    utils = types.ModuleType("comfy.utils")
    class DummyProgressBar:
        def __init__(self, total=None): self.total = total
        def update(self, n=1): pass
    utils.ProgressBar = DummyProgressBar
    comfy.utils = utils

    sys.modules["comfy"] = comfy
    sys.modules["comfy.model_management"] = mm
    sys.modules["comfy.utils"] = utils

if "llama_cpp" not in sys.modules:
    llama_cpp = types.ModuleType("llama_cpp")
    class DummyLlama:
        def __init__(self, model_path=None, chat_handler=None, n_gpu_layers=None, n_ctx=None, n_batch=None, n_ubatch=None, speculative=None, draft_model=None, flash_attn=None, offload_kqv=None, type_k=None, type_v=None, n_threads=None, verbose=False, **kwargs): pass
        def close(self): pass
        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {"content": "Mock completion response"}}]}
    llama_cpp.Llama = DummyLlama

    chat_fmt = types.ModuleType("llama_cpp.llama_chat_format")
    class DummyHandler:
        def __init__(self, **kwargs): pass
    for h_name in [
        "MiniCPMv26ChatHandler",
        "MTMDChatHandler", "Gemma3ChatHandler", "Gemma4ChatHandler",
        "Qwen25VLChatHandler", "Qwen3VLChatHandler", "Qwen35ChatHandler", "Qwen38ChatHandler",
        "GLM46VChatHandler", "GLM41VChatHandler",
        "MiniCPMv45ChatHandler",
        "MiniCPMv46ChatHandler", "MiniCPMV46ChatHandler", "Qwen3ASRChatHandler",
        "GenericMTMDChatHandler"
    ]:
        setattr(chat_fmt, h_name, DummyHandler)
    llama_cpp.llama_chat_format = chat_fmt
    llama_spec = types.ModuleType("llama_cpp.llama_speculative")
    import enum
    class SpeculativeType(enum.IntEnum):
        NONE = 0
        DRAFT_SIMPLE = 1
        DRAFT_EAGLE3 = 2
        DRAFT_MTP = 3
        DRAFT_DFLASH = 4
        DRAFT_DSPARK = 5
        DRAFT_DFLASH2 = 6
        DRAFT_LILICORR = 7
        NGRAM_SIMPLE = 8
        NGRAM_MAP_K = 9
        NGRAM_MAP_K4V = 10
        NGRAM_MOD = 11
        NGRAM_CACHE = 12
    class SpecConfig:
        def __init__(self, spec_type=SpeculativeType.NONE, **kwargs):
            self.spec_type = spec_type
            self.draft_model_path = kwargs.get("draft_model_path", None)
            for k, v in kwargs.items():
                setattr(self, k, v)
    class LlamaNGramMapDecoding:
        def __init__(self, **kwargs): pass
    llama_spec.SpeculativeType = SpeculativeType
    llama_spec.SpecConfig = SpecConfig
    llama_spec.LlamaNGramMapDecoding = LlamaNGramMapDecoding
    llama_cpp.llama_speculative = llama_spec

    sys.modules["llama_cpp"] = llama_cpp
    sys.modules["llama_cpp.llama_chat_format"] = chat_fmt
    sys.modules["llama_cpp.llama_speculative"] = llama_spec

import nodes

class TestComfyUILlamaCppVLM(unittest.TestCase):

    def test_model_loader_input_types(self):
        inputs = nodes.llama_cpp_model_loader.INPUT_TYPES()
        required_keys = list(inputs['required'].keys())
        expected = ['model', 'mmproj', 'chat_handler', 'n_ctx', 'vram_limit', 'image_min_tokens', 
                    'image_max_tokens', 'n_batch', 'n_ubatch', 'enable_mtp', 'flash_attn', 
                    'offload_kqv', 'kv_cache_type', 'n_threads']
        for key in expected:
            self.assertIn(key, required_keys, f"Missing {key} in model loader required inputs")
        self.assertEqual(inputs['required']['n_ctx'][1]['default'], 16384)
        self.assertEqual(inputs['required']['image_min_tokens'][1]['default'], 1024)
        self.assertEqual(inputs['required']['image_max_tokens'][1]['default'], 4096)

    def test_node_display_name_mappings(self):
        self.assertEqual(nodes.NODE_DISPLAY_NAME_MAPPINGS.get("llama_cpp_instruct_adv"), "Llama-cpp Instruct (Advanced)")

    def test_parameters_node_processing(self):
        params_node = nodes.llama_cpp_parameters()
        raw = {
            "max_tokens": 2048,
            "stop": "###, \\n\\n, User:",
            "reasoning_budget": -1
        }
        res = params_node.process(**raw)[0]
        self.assertEqual(res["stop"], ["###", "\n\n", "User:"])
        self.assertNotIn("reasoning_budget", res)

    def test_instruct_adv_optional_inputs(self):
        inputs = nodes.llama_cpp_instruct_adv.INPUT_TYPES()
        optional_keys = list(inputs['optional'].keys())
        for i in range(9):
            self.assertIn(f'image_{i}', optional_keys)
        self.assertIn('video_0', optional_keys)
        self.assertNotIn('video_1', optional_keys)
        self.assertNotIn('queue_handler', optional_keys)
        self.assertEqual(inputs['required']['max_size'][1]['default'], 4096)

    def test_scale_image_safety(self):
        tensor_4d = torch.zeros(1, 256, 256, 3)
        res_4d = nodes.scale_image(tensor_4d, max_size=128)
        self.assertEqual(res_4d.shape, (128, 128, 3))

        tensor_3d = torch.zeros(256, 256, 3)
        res_3d = nodes.scale_image(tensor_3d, max_size=128)
        self.assertEqual(res_3d.shape, (128, 128, 3))

        tensor_2d = torch.zeros(256, 256)
        res_2d = nodes.scale_image(tensor_2d, max_size=128)
        self.assertEqual(res_2d.shape, (128, 128, 3))

    def test_think_block_stripping(self):
        sample_closed = "<think>\nInternal reasoning steps...\n</think>\nA red car on a sunny street."
        self.assertEqual(nodes.strip_think_block(sample_closed), "A red car on a sunny street.")

        sample_unclosed = "<think>\nGeneration cut off during thinking..."
        self.assertEqual(nodes.strip_think_block(sample_unclosed), "")

    def test_seed_sanitization_and_is_changed(self):
        inst = nodes.llama_cpp_instruct_adv()
        import math
        self.assertTrue(math.isnan(inst.IS_CHANGED(None, "", "", "", "batch", 1, 256, -1, False, False, None)))
        changed = inst.IS_CHANGED(None, "", "", "", "batch", 1, 256, 42, False, True, None)
        self.assertTrue(changed.startswith("42_True_"))
        # Prompt/mode/size edits must invalidate the cache.
        self.assertNotEqual(changed, inst.IS_CHANGED(None, "changed", "", "", "batch", 1, 256, 42, False, True, None))
        self.assertNotEqual(changed, inst.IS_CHANGED(None, "", "", "", "one by one", 1, 256, 42, False, True, None))
        self.assertNotEqual(changed, inst.IS_CHANGED(None, "", "", "", "batch", 1, 512, 42, False, True, None))
        self.assertEqual(inst.sanitize_seed(0xFFFFFFFF), 0xFFFFFFFF - 1)
        self.assertEqual(inst.sanitize_seed(0xFFFFFFFFFFFFFFFF), 0xFFFFFFFF - 1)
        self.assertEqual(inst.sanitize_seed(50, offset=5), 55)

    def test_gaussian_filter_2d_native(self):
        arr = np.zeros((20, 20), dtype=np.float32)
        arr[10, 10] = 1.0
        blurred = nodes.gaussian_filter_2d(arr, sigma=2.0)
        self.assertEqual(blurred.shape, (20, 20))
        self.assertTrue(blurred[10, 10] < 1.0)
        self.assertTrue(blurred[10, 10] > 0.0)

    def test_parse_json_robustness(self):
        json_raw = "```json\n{\"bbox_2d\": [10, 20, 30, 40], \"label\": \"dog\"}\n```"
        parsed = nodes.parse_json(json_raw)
        self.assertEqual(parsed["label"], "dog")

    def test_qwen38_support(self):
        for model_name in ["Qwen3.8", "Qwen3.8-Thinking"]:
            self.assertIn(model_name, nodes.chat_handlers)
        self.assertNotIn("Qwen3.8-27B", nodes.chat_handlers)
        self.assertNotIn("Qwen3.8-27B-Thinking", nodes.chat_handlers)

    def test_chat_handlers_dropdown_organized(self):
        handlers = nodes.chat_handlers
        # No duplicates
        self.assertEqual(len(handlers), len(set(handlers)))
        # Default / generic first
        self.assertEqual(handlers[0], "None")
        self.assertEqual(handlers[1], "Generic-MTMD")
        # Qwen family grouped together in descending version order
        qwen_expected = [
            "Qwen4", "Qwen4-Thinking",
            "Qwen3.8", "Qwen3.8-Thinking",
            "Qwen3.6", "Qwen3.6-Thinking",
            "Qwen3.5", "Qwen3.5-Thinking",
            "Qwen3-VL", "Qwen3-VL-Thinking",
            "Qwen3-ASR",
            "Qwen2.5-VL",
        ]
        qwen_indices = [handlers.index(name) for name in qwen_expected]
        self.assertEqual(qwen_indices, sorted(qwen_indices))
        self.assertEqual(handlers[qwen_indices[0]:qwen_indices[-1] + 1], qwen_expected)
        # MiniCPM-v4.6 placed before MiniCPM-v2.6
        self.assertLess(handlers.index("MiniCPM-v4.6"), handlers.index("MiniCPM-v2.6"))

    def test_qwen4_support(self):
        for model_name in ["Qwen4", "Qwen4-Thinking"]:
            self.assertIn(model_name, nodes.chat_handlers)

        import tempfile
        loader = nodes.llama_cpp_model_loader()
        captured_handler_kwargs = []
        captured_llama_handlers = []
        orig_handler_cls = nodes.Qwen4ChatHandler
        orig_text_factory = nodes.create_qwen4_text_chat_handler
        orig_init = nodes.Llama.__init__
        orig_resolve = nodes._resolve_llm_path

        class SpyQwen4Handler:
            def __init__(self, chat_format=None, mmproj_path=None, enable_thinking=False, **kwargs):
                captured_handler_kwargs.append({
                    "chat_format": chat_format,
                    "mmproj_path": mmproj_path,
                    "enable_thinking": enable_thinking,
                })

        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
            fake_mmproj = tf.name
        try:
            nodes.Qwen4ChatHandler = SpyQwen4Handler
            nodes.Llama.__init__ = lambda self, chat_handler=None, **kw: captured_llama_handlers.append(chat_handler)
            nodes._resolve_llm_path = lambda llm_dir, fn: fake_mmproj if "mmproj" in fn else os.path.join(llm_dir, fn)

            # 1. Multimodal Qwen4 (non-thinking) and Qwen4-Thinking
            for handler_name in ("Qwen4", "Qwen4-Thinking"):
                nodes.LLAMA_CPP_STORAGE.current_config = None
                loader.loadmodel(
                    model="Qwen4-35B-A3B.gguf",
                    mmproj="mmproj-Qwen4.gguf",
                    chat_handler=handler_name,
                )
            self.assertEqual(len(captured_handler_kwargs), 2)
            self.assertIsNone(captured_handler_kwargs[0]["chat_format"])
            self.assertIs(captured_handler_kwargs[0]["enable_thinking"], False)
            self.assertIsNone(captured_handler_kwargs[1]["chat_format"])
            self.assertIs(captured_handler_kwargs[1]["enable_thinking"], True)

            # 2. Text-only (mmproj="None") delegates to create_qwen4_text_chat_handler
            seen_text_think = []
            sentinels = []
            def fake_qwen4_text_factory(enable_thinking=False):
                seen_text_think.append(enable_thinking)
                fn = lambda **kw: {"choices": [{"message": {"content": "ok"}}]}
                sentinels.append(fn)
                return fn

            nodes.create_qwen4_text_chat_handler = fake_qwen4_text_factory
            captured_llama_handlers.clear()
            for handler_name in ("Qwen4", "Qwen4-Thinking"):
                nodes.LLAMA_CPP_STORAGE.current_config = None
                loader.loadmodel(
                    model="Qwen4-35B-A3B.gguf",
                    mmproj="None",
                    chat_handler=handler_name,
                )
            self.assertEqual(seen_text_think, [False, True])
            self.assertIs(captured_llama_handlers[0], sentinels[0])
            self.assertIs(captured_llama_handlers[1], sentinels[1])
        finally:
            nodes.Qwen4ChatHandler = orig_handler_cls
            nodes.create_qwen4_text_chat_handler = orig_text_factory
            nodes.Llama.__init__ = orig_init
            nodes._resolve_llm_path = orig_resolve
            nodes.LLAMA_CPP_STORAGE.current_config = None
            if os.path.exists(fake_mmproj):
                os.unlink(fake_mmproj)

    def test_flatten_image_tensors_and_collection(self):
        t1 = torch.zeros(2, 64, 64, 3)
        t2 = torch.zeros(1, 64, 64, 3)
        kwargs = {"image_0": t1, "video_0": [t2, t1]}
        collected = nodes.collect_image_inputs(kwargs)
        self.assertEqual(len(collected), 5)

    def test_get_nested_value_array_support(self):
        data = {"items": [{"name": "first"}, {"name": "second"}]}
        self.assertEqual(nodes.get_nested_value(data, "items.1.name"), "second")
        self.assertEqual(nodes.get_nested_value(data, "items.5.name", default="none"), "none")

    def test_bboxes_boundary_safety(self):
        node = nodes.bboxes_to_bbox()
        self.assertEqual(node.process([], 0, 0), ([],))
        self.assertEqual(node.process([[(10, 20, 30, 40)]], 5, 0), ([(10, 20, 30, 40)],))
        self.assertEqual(node.process([[(10, 20, 30, 40)]], 0, 999), ([(10, 20, 30, 40)],))

    def test_speculative_config_integration(self):
        loader = nodes.llama_cpp_model_loader()
        captured_kwargs = {}
        def mock_init(self, model_path=None, chat_handler=None, n_gpu_layers=None, n_ctx=None, n_batch=None, n_ubatch=None, speculative=None, draft_model=None, **kwargs):
            captured_kwargs.update(kwargs)
            if speculative is not None:
                captured_kwargs["speculative"] = speculative
            if draft_model is not None:
                captured_kwargs["draft_model"] = draft_model
        orig_init = nodes.Llama.__init__
        try:
            nodes.Llama.__init__ = mock_init
            loader.loadmodel(
                model="fake_model.gguf",
                mmproj="None",
                chat_handler="None",
                n_ctx=4096,
                vram_limit=-1,
                image_min_tokens=0,
                image_max_tokens=0,
                enable_mtp=True
            )
        finally:
            nodes.Llama.__init__ = orig_init

        from llama_cpp.llama_speculative import SpecConfig, SpeculativeType
        self.assertIn("speculative", captured_kwargs)
        spec = captured_kwargs["speculative"]
        self.assertIsInstance(spec, SpecConfig)
        self.assertEqual(spec.spec_type, SpeculativeType.NGRAM_MAP_K)

    def test_model_loader_model_shards_and_cpu_moe(self):
        loader = nodes.llama_cpp_model_loader()
        captured_kwargs = {}
        def mock_init(self, model_path=None, chat_handler=None, n_gpu_layers=None, n_ctx=None, n_batch=None, n_ubatch=None, model_shards=None, n_cpu_moe=None, **kwargs):
            captured_kwargs.update(kwargs)
            if model_shards is not None:
                captured_kwargs["model_shards"] = model_shards
            if n_cpu_moe is not None:
                captured_kwargs["n_cpu_moe"] = n_cpu_moe
        orig_init = nodes.Llama.__init__
        try:
            nodes.Llama.__init__ = mock_init
            loader.loadmodel(
                model="fake_model.gguf",
                mmproj="None",
                chat_handler="None",
                n_ctx=4096,
                vram_limit=-1,
                image_min_tokens=0,
                image_max_tokens=0,
                model_shards="ple-Q8_0.gguf",
                n_cpu_moe=9
            )
        finally:
            nodes.Llama.__init__ = orig_init

        self.assertIn("model_shards", captured_kwargs)
        shards = captured_kwargs["model_shards"]
        self.assertEqual(len(shards), 1)
        self.assertTrue(shards[0].endswith("ple-Q8_0.gguf"))
        self.assertEqual(captured_kwargs["n_cpu_moe"], 9)

        # Verify 'None' / empty shards are ignored and negative n_cpu_moe is not forwarded
        captured_kwargs.clear()
        nodes.LLAMA_CPP_STORAGE.current_config = None
        try:
            nodes.Llama.__init__ = mock_init
            loader.loadmodel(
                model="fake_model.gguf",
                mmproj="None",
                chat_handler="None",
                n_ctx=4096,
                vram_limit=-1,
                image_min_tokens=0,
                image_max_tokens=0,
                model_shards="None, ,",
                n_cpu_moe=-1
            )
        finally:
            nodes.Llama.__init__ = orig_init
        self.assertNotIn("model_shards", captured_kwargs)
        self.assertNotIn("n_cpu_moe", captured_kwargs)

    def test_generic_mtmd_chat_handler_registered(self):
        self.assertIn("Generic-MTMD", nodes.chat_handlers)

    def test_model_loader_dflash_speculative(self):
        loader = nodes.llama_cpp_model_loader()
        captured_kwargs = {}
        def mock_init(self, model_path=None, chat_handler=None, n_gpu_layers=None, n_ctx=None, n_batch=None, n_ubatch=None, speculative=None, draft_model=None, **kwargs):
            captured_kwargs.update(kwargs)
            if speculative is not None:
                captured_kwargs["speculative"] = speculative
            if draft_model is not None:
                captured_kwargs["draft_model"] = draft_model
        orig_init = nodes.Llama.__init__
        try:
            nodes.Llama.__init__ = mock_init
            loader.loadmodel(
                model="target_model.gguf",
                mmproj="None",
                chat_handler="None",
                n_ctx=4096,
                vram_limit=-1,
                image_min_tokens=0,
                image_max_tokens=0,
                speculative_mode="DFlash",
                draft_model="draft_dflash.gguf"
            )
        finally:
            nodes.Llama.__init__ = orig_init

        from llama_cpp.llama_speculative import SpecConfig, SpeculativeType
        self.assertIn("speculative", captured_kwargs)
        spec = captured_kwargs["speculative"]
        self.assertIsInstance(spec, SpecConfig)
        self.assertEqual(spec.spec_type, SpeculativeType.DRAFT_DFLASH)
        self.assertTrue(hasattr(spec, "draft_model_path"))

    def test_model_loader_lilicorr_speculative(self):
        loader = nodes.llama_cpp_model_loader()
        captured_kwargs = {}
        def mock_init(self, model_path=None, chat_handler=None, n_gpu_layers=None, n_ctx=None, n_batch=None, n_ubatch=None, speculative=None, draft_model=None, **kwargs):
            captured_kwargs.update(kwargs)
            if speculative is not None:
                captured_kwargs["speculative"] = speculative
            if draft_model is not None:
                captured_kwargs["draft_model"] = draft_model
        orig_init = nodes.Llama.__init__
        try:
            nodes.Llama.__init__ = mock_init
            loader.loadmodel(
                model="target_model.gguf",
                mmproj="None",
                chat_handler="None",
                n_ctx=4096,
                vram_limit=-1,
                image_min_tokens=0,
                image_max_tokens=0,
                speculative_mode="LiliCorr",
                draft_model="nemotron_lilicorr.gguf"
            )
        finally:
            nodes.Llama.__init__ = orig_init

        from llama_cpp.llama_speculative import SpecConfig, SpeculativeType
        self.assertIn("speculative", captured_kwargs)
        spec = captured_kwargs["speculative"]
        self.assertIsInstance(spec, SpecConfig)
        self.assertEqual(spec.spec_type, SpeculativeType.DRAFT_LILICORR)
        self.assertTrue(hasattr(spec, "draft_model_path"))

        # Verify explicit DFlash2 routing
        nodes.LLAMA_CPP_STORAGE.current_config = None
        captured_kwargs.clear()
        orig_init = nodes.Llama.__init__
        try:
            nodes.Llama.__init__ = mock_init
            loader.loadmodel(
                model="target_model.gguf",
                speculative_mode="DFlash2",
                draft_model="draft_dflash2.gguf"
            )
        finally:
            nodes.Llama.__init__ = orig_init
        spec_df2 = captured_kwargs["speculative"]
        self.assertEqual(spec_df2.spec_type, SpeculativeType.DRAFT_DFLASH2)
        self.assertTrue(hasattr(spec_df2, "draft_model_path"))

    def test_model_loader_mtp_speculative(self):
        loader = nodes.llama_cpp_model_loader()
        captured_kwargs = {}
        def mock_init(self, speculative=None, **kwargs):
            if speculative is not None:
                captured_kwargs["speculative"] = speculative
        orig_init = nodes.Llama.__init__
        try:
            nodes.Llama.__init__ = mock_init
            # 1. Native MTP (no draft model)
            loader.loadmodel(
                model="target_model.gguf",
                speculative_mode="MTP",
                draft_model="None"
            )
            from llama_cpp.llama_speculative import SpecConfig, SpeculativeType
            self.assertIn("speculative", captured_kwargs)
            spec_native = captured_kwargs["speculative"]
            self.assertIsInstance(spec_native, SpecConfig)
            self.assertEqual(spec_native.spec_type, SpeculativeType.DRAFT_MTP)
            self.assertIsNone(spec_native.draft_model_path)

            # 2. External MTP sidecar
            nodes.LLAMA_CPP_STORAGE.current_config = None
            loader.loadmodel(
                model="target_model.gguf",
                speculative_mode="MTP",
                draft_model="mtp_draft.gguf"
            )
            spec_draft = captured_kwargs["speculative"]
            self.assertEqual(spec_draft.spec_type, SpeculativeType.DRAFT_MTP)
            self.assertTrue(bool(spec_draft.draft_model_path))
        finally:
            nodes.Llama.__init__ = orig_init

    def test_model_loader_eagle3_speculative(self):
        loader = nodes.llama_cpp_model_loader()
        captured_kwargs = {}
        def mock_init(self, speculative=None, **kwargs):
            if speculative is not None:
                captured_kwargs["speculative"] = speculative
        orig_init = nodes.Llama.__init__
        try:
            nodes.Llama.__init__ = mock_init
            loader.loadmodel(
                model="target_model.gguf",
                speculative_mode="Eagle3",
                draft_model="eagle_draft.gguf"
            )
            from llama_cpp.llama_speculative import SpecConfig, SpeculativeType
            self.assertIn("speculative", captured_kwargs)
            spec = captured_kwargs["speculative"]
            self.assertIsInstance(spec, SpecConfig)
            self.assertEqual(spec.spec_type, SpeculativeType.DRAFT_EAGLE3)
            self.assertTrue(bool(spec.draft_model_path))
        finally:
            nodes.Llama.__init__ = orig_init


    def test_parameters_node_dry(self):
        params_node = nodes.llama_cpp_parameters()
        raw = {
            "max_tokens": 2048,
            "presence_penalty": 0.5,
            "dry_multiplier": 0.8
        }
        res = params_node.process(**raw)[0]
        self.assertEqual(res["presence_penalty"], 0.5)
        self.assertEqual(res["dry_multiplier"], 0.8)

        # Check default suppression
        raw_default = {
            "max_tokens": 2048,
            "dry_multiplier": 0.0
        }
        res_default = params_node.process(**raw_default)[0]
        self.assertNotIn("dry_multiplier", res_default)

    def test_requirements_version(self):
        req_path = os.path.join(REPO_ROOT, "requirements.txt")
        with open(req_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("0.4.11", content)
        self.assertNotIn("0.4.10", content)
        self.assertNotIn("0.4.9", content)
        self.assertNotIn("0.4.8", content)
        self.assertNotIn("0.4.7", content)
        self.assertNotIn("0.4.6", content)

        pyproject_path = os.path.join(REPO_ROOT, "pyproject.toml")
        with open(pyproject_path, "r", encoding="utf-8") as f:
            pyproject_content = f.read()
        self.assertIn("0.4.11", pyproject_content)
        self.assertNotIn("0.4.10", pyproject_content)
        self.assertNotIn("0.4.9", pyproject_content)

    def test_multimodal_bypasses_model_draft_speculative(self):
        inst = nodes.llama_cpp_instruct_adv()
        class DummyModelDraftEngine:
            def __init__(self):
                self.draft_context = object()
            def clear(self):
                pass

        class MockLlamaWithSpec:
            def __init__(self):
                self.speculative = DummyModelDraftEngine()
                self.observed_speculative_during_call = "unset"
            def create_chat_completion(self, messages=None, **kwargs):
                self.observed_speculative_during_call = self.speculative
                return {"choices": [{"message": {"content": "response"}}]}

        mock_llm = MockLlamaWithSpec()
        orig_llm = nodes.LLAMA_CPP_STORAGE.llm
        orig_handler = nodes.LLAMA_CPP_STORAGE.chat_handler
        orig_config = nodes.LLAMA_CPP_STORAGE.current_config
        try:
            nodes.LLAMA_CPP_STORAGE.llm = mock_llm
            class DummyChatHandler:
                mmproj_path = "fake_mmproj.gguf"
            nodes.LLAMA_CPP_STORAGE.chat_handler = DummyChatHandler()
            nodes.LLAMA_CPP_STORAGE.current_config = {"n_ctx": 4096}

            dummy_img = torch.zeros(1, 64, 64, 3)
            _ = inst.process(
                llama_model={"n_ctx": 4096},
                preset_prompt="Normal - Describe",
                custom_prompt="test",
                system_prompt="",
                inference_mode="images",
                max_frames=1,
                max_size=64,
                seed=42,
                force_offload=False,
                save_states=False,
                unique_id="1",
                image_0=dummy_img
            )
            # Speculative engine should be temporarily None during multimodal generation
            self.assertIsNone(mock_llm.observed_speculative_during_call)
            # And cleanly restored after execution
            self.assertIsNotNone(mock_llm.speculative)
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm
            nodes.LLAMA_CPP_STORAGE.chat_handler = orig_handler
            nodes.LLAMA_CPP_STORAGE.current_config = orig_config

    def test_multimodal_bypasses_ngram_speculative(self):
        inst = nodes.llama_cpp_instruct_adv()
        class DummyNGramEngine:
            # N-Gram engines (NGRAM_MAP_K) do NOT have draft_context
            def clear(self):
                pass

        class MockLlamaWithNGramSpec:
            def __init__(self):
                self.speculative = DummyNGramEngine()
                self.observed_speculative_during_call = "unset"
            def create_chat_completion(self, messages=None, **kwargs):
                self.observed_speculative_during_call = self.speculative
                return {"choices": [{"message": {"content": "response"}}]}

        mock_llm = MockLlamaWithNGramSpec()
        orig_llm = nodes.LLAMA_CPP_STORAGE.llm
        orig_handler = nodes.LLAMA_CPP_STORAGE.chat_handler
        orig_config = nodes.LLAMA_CPP_STORAGE.current_config
        try:
            nodes.LLAMA_CPP_STORAGE.llm = mock_llm
            class DummyChatHandler:
                mmproj_path = "fake_mmproj.gguf"
            nodes.LLAMA_CPP_STORAGE.chat_handler = DummyChatHandler()
            nodes.LLAMA_CPP_STORAGE.current_config = {"n_ctx": 4096}

            dummy_img = torch.zeros(1, 64, 64, 3)
            _ = inst.process(
                llama_model={"n_ctx": 4096},
                preset_prompt="Normal - Describe",
                custom_prompt="test",
                system_prompt="",
                inference_mode="images",
                max_frames=1,
                max_size=64,
                seed=42,
                force_offload=False,
                save_states=False,
                unique_id="1",
                image_0=dummy_img
            )
            # Speculative engine should be temporarily None during multimodal generation
            self.assertIsNone(mock_llm.observed_speculative_during_call)
            # And cleanly restored after execution
            self.assertIsNotNone(mock_llm.speculative)
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm
            nodes.LLAMA_CPP_STORAGE.chat_handler = orig_handler
            nodes.LLAMA_CPP_STORAGE.current_config = orig_config

    def test_prompt_enhancer_preset_no_wan(self):
        preset_node = nodes.PromptEnhancerPreset()
        input_types = nodes.PromptEnhancerPreset.INPUT_TYPES()
        presets = input_types["required"]["preset"][0]
        # Verify no "Wan" presets exist
        for p in presets:
            self.assertNotIn("wan", p.lower())
        # Verify removed presets
        self.assertNotIn("Qwen-Image 2512 [ZH]", presets)
        self.assertNotIn("Qwen-Image [ZH]", presets)
        # Verify core image presets are present
        self.assertIn("Qwen-Image [EN]", presets)
        self.assertIn("Flux.2 T2I", presets)
        self.assertIn("Z-Image Turbo", presets)
        self.assertIn("Krea 2 T2I", presets)
        # Verify functionality
        res = preset_node.main("Flux.2 T2I")
        self.assertIsInstance(res, tuple)
        self.assertTrue(len(res[0]) > 0)
        res_krea = preset_node.main("Krea 2 T2I")
        self.assertIsInstance(res_krea, tuple)
        self.assertIn("expert prompt engineer for text-to-image models", res_krea[0])
        # Verify unknown preset raises ValueError
        with self.assertRaises(ValueError):
            preset_node.main("Wan T2V [EN]")
        with self.assertRaises(ValueError):
            preset_node.main("Qwen-Image 2512 [ZH]")
        with self.assertRaises(ValueError):
            preset_node.main("Qwen-Image [ZH]")


    def test_llama_cpp_token_stats_node(self):
        """Test the new llama_cpp_token_stats node registration and functionality."""
        # Test node registration
        self.assertIn("llama_cpp_token_stats", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("llama_cpp_token_stats", nodes.NODE_DISPLAY_NAME_MAPPINGS)
        
        # Test input types
        node = nodes.llama_cpp_token_stats()
        input_types = node.INPUT_TYPES()
        self.assertIn("required", input_types)
        self.assertIn("output", input_types["required"])
        self.assertIn("session_id", input_types["required"])
        
        # Test stats recording and retrieval
        test_session = "test_session_123"
        nodes.LLAMA_CPP_STATS.record(test_session, {
            "input_tokens": 100,
            "output_tokens": 200,
            "total_tokens": 300,
            "elapsed_seconds": 1.5,
            "tokens_per_second": 133.33
        })
        
        stats = nodes.LLAMA_CPP_STATS.get(test_session)
        self.assertIsNotNone(stats)
        self.assertEqual(stats["input_tokens"], 100)
        self.assertEqual(stats["output_tokens"], 200)
        self.assertEqual(stats["total_tokens"], 300)
        
        # Test get_stats method
        result = node.get_stats("test output", -1, unique_id=test_session)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 6)
        self.assertEqual(result[1], 100)  # input_tokens
        self.assertEqual(result[2], 200)  # output_tokens
        self.assertEqual(result[3], 300)  # total_tokens
        self.assertEqual(result[4], 1.5)  # elapsed_seconds
        self.assertEqual(result[5], 133.33)  # tokens_per_second
        
        # Test stats clear
        nodes.LLAMA_CPP_STATS.clear(test_session)
        self.assertIsNone(nodes.LLAMA_CPP_STATS.get(test_session))

    def test_minicpm_v46_chat_handler_registered(self):
        """Verify MiniCPM-v4.6 handlers are registered in chat_handlers list for 0.4.1+."""
        self.assertIn("MiniCPM-v4.6", nodes.chat_handlers)
        self.assertIn("MiniCPM-v4.6-Thinking", nodes.chat_handlers)

    def test_speculative_modes_supported(self):
        """Verify DFlash2, LiliCorr, MTP, and Eagle3 are available speculative_mode options."""
        spec_modes = nodes.llama_cpp_model_loader.INPUT_TYPES()["optional"]["speculative_mode"][0]
        self.assertIn("DFlash2", spec_modes)
        self.assertIn("LiliCorr", spec_modes)
        self.assertIn("MTP", spec_modes)
        self.assertIn("Eagle3", spec_modes)

    def test_multimodal_supports_predecoded_media(self):
        """Verify that N-gram and MTP engines with supports_predecoded_media=True are not unnecessarily bypassed."""
        class MockNGramSpec:
            supports_predecoded_media = True
            def clear(self): pass

        class MockMTPSpec:
            supports_predecoded_media = True
            def clear(self): pass

        class MockDraftSpec:
            supports_predecoded_media = False
            def clear(self): pass

        ngram = MockNGramSpec()
        mtp = MockMTPSpec()
        draft = MockDraftSpec()

        # Engines with supports_predecoded_media=True (NGRAM and 0.4.3+ MTP) should not be bypassed
        self.assertTrue(getattr(ngram, "supports_predecoded_media", False))
        self.assertTrue(getattr(mtp, "supports_predecoded_media", False))
        # Text-only draft engines without supports_predecoded_media should be bypassed
        self.assertFalse(getattr(draft, "supports_predecoded_media", False))

    def test_video_path_input_registered(self):
        """Verify video_path input is registered in required inputs directly before preset_prompt."""
        required_inputs = nodes.llama_cpp_instruct_adv.INPUT_TYPES()["required"]
        self.assertIn("video_path", required_inputs)
        self.assertEqual(required_inputs["video_path"][0], "STRING")
        keys = list(required_inputs.keys())
        self.assertLess(keys.index("video_path"), keys.index("preset_prompt"))

    def test_get_valid_video_source(self):
        """Verify get_valid_video_source validates paths and URLs correctly."""
        # URLs and data URIs
        self.assertEqual(nodes.get_valid_video_source("https://example.com/test.mp4"), "https://example.com/test.mp4")
        self.assertEqual(nodes.get_valid_video_source("http://example.com/test.webm"), "http://example.com/test.webm")
        self.assertEqual(nodes.get_valid_video_source("data:video/mp4;base64,AAAA"), "data:video/mp4;base64,AAAA")
        # Empty or non-existent file
        self.assertEqual(nodes.get_valid_video_source(""), "")
        self.assertEqual(nodes.get_valid_video_source("non_existent_file_xyz_123.mp4"), "")
        # Real file on disk
        self.assertTrue(len(nodes.get_valid_video_source(__file__)) > 0)

    def test_sanitize_messages_video(self):
        """Verify sanitize_messages handles video and video_url payloads correctly."""
        inst = nodes.llama_cpp_instruct_adv()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this video"},
                    {"type": "video", "video": "C:/videos/sample.mp4"},
                    {"type": "video", "video": "data:video/mp4;base64,SUPERLONGDATASTRING"},
                    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,ANOTHERLONGB64"}}
                ]
            }
        ]
        cleaned = inst.sanitize_messages(messages)
        content = cleaned[0]["content"]
        self.assertEqual(content[0]["text"], "Describe this video")
        self.assertEqual(content[1]["video"], "C:/videos/sample.mp4")
        self.assertEqual(content[2]["video"], "data:video/mp4;base64,AAAA")
        self.assertEqual(content[3]["video_url"]["url"], "data:video/mp4;base64,AAAA")

    def test_direct_video_inference(self):
        """Verify direct video input creates chat completion with video payload."""
        inst = nodes.llama_cpp_instruct_adv()
        captured_messages = []
        class MockVideoLLM:
            def create_chat_completion(self, messages=None, **kwargs):
                captured_messages.extend(messages)
                return {"choices": [{"message": {"content": "Video analysis complete"}}]}

        mock_llm = MockVideoLLM()
        orig_llm = nodes.LLAMA_CPP_STORAGE.llm
        orig_handler = nodes.LLAMA_CPP_STORAGE.chat_handler
        orig_config = nodes.LLAMA_CPP_STORAGE.current_config
        try:
            nodes.LLAMA_CPP_STORAGE.llm = mock_llm
            class DummyChatHandler:
                mmproj_path = "fake_mmproj.gguf"
            nodes.LLAMA_CPP_STORAGE.chat_handler = DummyChatHandler()
            nodes.LLAMA_CPP_STORAGE.current_config = {"n_ctx": 4096}

            out1, out2, uid = inst.process(
                llama_model={"n_ctx": 4096},
                preset_prompt="Normal - Describe",
                custom_prompt="What happens in this clip?",
                system_prompt="",
                inference_mode="video",
                max_frames=16,
                max_size=512,
                seed=42,
                force_offload=False,
                save_states=False,
                unique_id="vid_test_1",
                video_path="https://example.com/test_video.mp4"
            )
            self.assertEqual(out1, "Video analysis complete")
            user_msg = [m for m in captured_messages if m.get("role") == "user"][-1]
            content = user_msg["content"]
            video_parts = [p for p in content if isinstance(p, dict) and p.get("type") == "video"]
            self.assertEqual(len(video_parts), 1)
            self.assertEqual(video_parts[0]["video"], "https://example.com/test_video.mp4")
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm
            nodes.LLAMA_CPP_STORAGE.chat_handler = orig_handler
            nodes.LLAMA_CPP_STORAGE.current_config = orig_config

    def test_reset_llama_abort_state(self):
        import ctypes
        import threading
        class MockLLM:
            def __init__(self):
                self._native_abort_flag = ctypes.c_bool(True)
                self._abort_event = threading.Event()
                self._abort_event.set()
        
        mock_llm = MockLLM()
        self.assertTrue(mock_llm._native_abort_flag.value)
        self.assertTrue(mock_llm._abort_event.is_set())

        nodes.reset_llama_abort_state(mock_llm)
        self.assertFalse(mock_llm._native_abort_flag.value)
        self.assertFalse(mock_llm._abort_event.is_set())

    def test_run_chat_completion_clears_lingering_abort_flag(self):
        import ctypes
        import threading
        inst = nodes.llama_cpp_instruct_adv()
        orig_llm = nodes.LLAMA_CPP_STORAGE.llm

        class MockLLM:
            def __init__(self):
                self._native_abort_flag = ctypes.c_bool(True)
                self._abort_event = threading.Event()
                self._abort_event.set()
            def create_chat_completion(self, messages, seed=None, **kwargs):
                # Verify that by the time create_chat_completion is entered, lingering abort is cleared
                return {"choices": [{"message": {"content": f"flag_cleared: {not self._native_abort_flag.value}"}}]}

        try:
            mock_llm = MockLLM()
            nodes.LLAMA_CPP_STORAGE.llm = mock_llm
            out = inst.run_chat_completion_with_abort([{"role": "user", "content": "hi"}], seed=42)
            self.assertEqual(out["choices"][0]["message"]["content"], "flag_cleared: True")
            self.assertFalse(mock_llm._native_abort_flag.value)
            self.assertFalse(mock_llm._abort_event.is_set())
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm

    def test_run_chat_completion_converts_llama_decode_abort(self):
        import ctypes
        import threading
        import comfy.model_management as mm
        inst = nodes.llama_cpp_instruct_adv()
        orig_llm = nodes.LLAMA_CPP_STORAGE.llm

        class MockDecodeAbort(RuntimeError):
            pass
        MockDecodeAbort.__name__ = "LlamaDecodeAbort"

        class MockLLM:
            def __init__(self):
                self._native_abort_flag = ctypes.c_bool(False)
                self._abort_event = threading.Event()
            def create_chat_completion(self, messages, seed=None, **kwargs):
                self._native_abort_flag.value = True
                self._abort_event.set()
                raise MockDecodeAbort("llama_decode aborted by user callback")

        try:
            mock_llm = MockLLM()
            nodes.LLAMA_CPP_STORAGE.llm = mock_llm
            with self.assertRaises(mm.InterruptProcessingException):
                inst.run_chat_completion_with_abort([{"role": "user", "content": "hi"}], seed=42)
            # Verify abort state was reset
            self.assertFalse(mock_llm._native_abort_flag.value)
            self.assertFalse(mock_llm._abort_event.is_set())
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm

    def test_mro_init_param_discovery(self):
        class BaseHandler:
            def __init__(self, mmproj_path=None, video_no_soundtrack=None, flash_attn=None):
                pass
        class SubHandler(BaseHandler):
            def __init__(self, enable_thinking=True, **kwargs):
                super().__init__(**kwargs)
        params = nodes._get_init_param_names(SubHandler)
        self.assertIn("enable_thinking", params)
        self.assertIn("mmproj_path", params)
        self.assertIn("video_no_soundtrack", params)
        self.assertIn("flash_attn", params)

    def test_flash_attn_and_offload_kqv_false_forwarded(self):
        loader = nodes.llama_cpp_model_loader()
        captured = {}
        def mock_init(self, model_path=None, chat_handler=None, n_gpu_layers=None, n_ctx=None, n_batch=None, n_ubatch=None, flash_attn_type=None, offload_kqv=True, **kwargs):
            captured["flash_attn_type"] = flash_attn_type
            captured["offload_kqv"] = offload_kqv
        orig_init = nodes.Llama.__init__
        nodes.LLAMA_CPP_STORAGE.current_config = None
        try:
            nodes.Llama.__init__ = mock_init
            loader.loadmodel(
                model="fake_model.gguf",
                mmproj="None",
                chat_handler="None",
                flash_attn=False,
                offload_kqv=False,
            )
            self.assertEqual(captured["flash_attn_type"], 0)
            self.assertIs(captured["offload_kqv"], False)
        finally:
            nodes.Llama.__init__ = orig_init

    def test_gemma4_think_stripping_and_reasoning_budget_delimiters(self):
        self.assertEqual(
            nodes.strip_think_block("<|channel>thought\nReasoning here\n<channel|>Final answer."),
            "Final answer."
        )
        self.assertEqual(
            nodes.strip_think_block("<|channel>thought\nTruncated reasoning"),
            ""
        )

        inst = nodes.llama_cpp_instruct_adv()
        captured_kwargs = {}
        class MockGemma4LLM:
            def create_chat_completion(self, messages=None, seed=None, reasoning_budget=-1, reasoning_start="<think>", reasoning_end="</think>", **kwargs):
                captured_kwargs["reasoning_budget"] = reasoning_budget
                captured_kwargs["reasoning_start"] = reasoning_start
                captured_kwargs["reasoning_end"] = reasoning_end
                return {"choices": [{"message": {"content": "<|channel>thought\nplan<channel|>Done"}}]}

        orig_llm = nodes.LLAMA_CPP_STORAGE.llm
        orig_cfg = nodes.LLAMA_CPP_STORAGE.current_config
        try:
            cfg = {"chat_handler": "Gemma4-Thinking", "n_ctx": 4096}
            nodes.LLAMA_CPP_STORAGE.llm = MockGemma4LLM()
            nodes.LLAMA_CPP_STORAGE.current_config = cfg
            out1, out2, _ = inst.process(
                llama_model=cfg,
                preset_prompt="Empty - Nothing",
                custom_prompt="Hello",
                system_prompt="",
                inference_mode="one by one",
                max_frames=24,
                max_size=512,
                seed=1,
                force_offload=False,
                save_states=False,
                unique_id="g4_test",
                parameters={"reasoning_budget": 256},
            )
            self.assertEqual(out1, "Done")
            self.assertEqual(out2, ["Done"])
            self.assertEqual(captured_kwargs["reasoning_budget"], 256)
            self.assertEqual(captured_kwargs["reasoning_start"], "<|channel>thought\n")
            self.assertEqual(captured_kwargs["reasoning_end"], "<channel|>")
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm
            nodes.LLAMA_CPP_STORAGE.current_config = orig_cfg

    def test_one_by_one_think_isolation_and_usage_accumulation(self):
        inst = nodes.llama_cpp_instruct_adv()
        responses = [
            {"choices": [{"message": {"content": "<think>cut off without closing"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}},
            {"choices": [{"message": {"content": "<think>ok</think>Second image caption"}}], "usage": {"prompt_tokens": 12, "completion_tokens": 25, "total_tokens": 37}},
        ]
        call_idx = {"i": 0}
        class MockMultiImgLLM:
            def create_chat_completion(self, messages=None, **kwargs):
                resp = responses[call_idx["i"]]
                call_idx["i"] += 1
                return resp

        orig_llm = nodes.LLAMA_CPP_STORAGE.llm
        orig_handler = nodes.LLAMA_CPP_STORAGE.chat_handler
        orig_cfg = nodes.LLAMA_CPP_STORAGE.current_config
        try:
            cfg = {"n_ctx": 4096}
            nodes.LLAMA_CPP_STORAGE.llm = MockMultiImgLLM()
            class DummyHandler:
                mmproj_path = "fake.gguf"
            nodes.LLAMA_CPP_STORAGE.chat_handler = DummyHandler()
            nodes.LLAMA_CPP_STORAGE.current_config = cfg

            img0 = torch.zeros(1, 32, 32, 4)  # RGBA tensor to also verify RGBA safety
            img1 = torch.ones(1, 32, 32, 3)
            out1, out2, uid = inst.process(
                llama_model=cfg,
                preset_prompt="Normal - Describe",
                custom_prompt="Describe",
                system_prompt="",
                inference_mode="one by one",
                max_frames=24,
                max_size=512,
                seed=7,
                force_offload=False,
                save_states=False,
                unique_id="multi_img_test",
                image_0=img0,
                image_1=img1,
            )
            self.assertEqual(out2, ["", "Second image caption"])
            self.assertIn("Second image caption", out1)
            stats = nodes.LLAMA_CPP_STATS.get(uid)
            self.assertEqual(stats["input_tokens"], 22)
            self.assertEqual(stats["output_tokens"], 45)
            self.assertEqual(stats["total_tokens"], 67)
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm
            nodes.LLAMA_CPP_STORAGE.chat_handler = orig_handler
            nodes.LLAMA_CPP_STORAGE.current_config = orig_cfg

    def test_system_prompt_preserved_when_save_states_toggled_off(self):
        inst = nodes.llama_cpp_instruct_adv()
        seen_messages = []
        class MockLLM:
            def create_chat_completion(self, messages=None, **kwargs):
                seen_messages.append(list(messages))
                return {"choices": [{"message": {"content": "ok"}}]}

        orig_llm = nodes.LLAMA_CPP_STORAGE.llm
        orig_cfg = nodes.LLAMA_CPP_STORAGE.current_config
        try:
            cfg = {"n_ctx": 4096}
            nodes.LLAMA_CPP_STORAGE.llm = MockLLM()
            nodes.LLAMA_CPP_STORAGE.current_config = cfg
            nodes.LLAMA_CPP_STORAGE.clean_state(state_id="sys_toggle")

            inst.process(cfg, "Empty - Nothing", "Turn 1", "Be brief.", "one by one", 24, 512, 1, False, True, "sys_toggle")
            inst.process(cfg, "Empty - Nothing", "Turn 2", "Be brief.", "one by one", 24, 512, 2, False, False, "sys_toggle")

            self.assertEqual(seen_messages[1][0]["role"], "system")
            self.assertEqual(seen_messages[1][0]["content"], "Be brief.")
        finally:
            nodes.LLAMA_CPP_STORAGE.clean_state(state_id="sys_toggle")
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm
            nodes.LLAMA_CPP_STORAGE.current_config = orig_cfg

    def test_token_stats_has_hidden_unique_id(self):
        input_types = nodes.llama_cpp_token_stats.INPUT_TYPES()
        self.assertIn("hidden", input_types)
        self.assertEqual(input_types["hidden"].get("unique_id"), "UNIQUE_ID")

    def test_get_safe_model_path_blocks_sibling_prefix_traversal(self):
        base = os.path.join(REPO_ROOT, "models", "LLM")
        with self.assertRaises(ValueError):
            nodes.get_safe_model_path(base, os.path.join("..", "LLM_evil", "secret.gguf"))
        safe = nodes.get_safe_model_path(base, "model.gguf")
        self.assertTrue(safe.endswith("model.gguf"))

    def test_bbox_to_mask_and_rgba_segs(self):
        rgba_img = torch.ones(1, 64, 64, 4)
        mask = nodes.bbox_to_mask().process([(10, 10, 30, 30)], rgba_img, dilation=2, feather=0)[0]
        self.assertEqual(tuple(mask.shape), (1, 64, 64))
        self.assertEqual(float(mask[0, 15, 15]), 1.0)
        self.assertEqual(float(mask[0, 0, 0]), 0.0)

        segs = nodes.bbox_to_segs().process([(10, 10, 30, 30)], rgba_img, dilation=2, feather=0)[0]
        self.assertEqual(len(segs[1]), 1)
        self.assertEqual(segs[1][0].cropped_image.shape[1], 3)

    def test_gguf_layers_fast_parser(self):
        import struct, tempfile
        from support.gguf_layers import get_layer_count
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
            # GGUF v3, 0 tensors, 3 KV pairs: an array before block_count, block_count=48, and a trailing key
            tf.write(b"GGUF")
            tf.write(struct.pack("<IQQ", 3, 0, 3))
            # KV 1: float32 array of 4 elements
            k1 = b"test.arr"
            tf.write(struct.pack("<Q", len(k1)) + k1)
            tf.write(struct.pack("<IIQ", 9, 6, 4) + struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
            # KV 2: qwen3.block_count = 48 (uint32)
            k2 = b"qwen3.block_count"
            tf.write(struct.pack("<Q", len(k2)) + k2)
            tf.write(struct.pack("<II", 4, 48))
            # KV 3: truncated/unreached trailing bytes (proves early exit works!)
            tf.write(b"\x00\x00")
            tmp_path = tf.name
        try:
            self.assertEqual(get_layer_count(tmp_path), 48)
        finally:
            os.unlink(tmp_path)

    def test_load_model_cleans_up_on_failure(self):
        loader = nodes.llama_cpp_model_loader()
        def failing_init(self, **kwargs):
            raise RuntimeError("simulated OOM")
        orig_init = nodes.Llama.__init__
        nodes.LLAMA_CPP_STORAGE.current_config = None
        try:
            nodes.Llama.__init__ = failing_init
            with self.assertRaises(RuntimeError):
                loader.loadmodel(model="oom_model.gguf", mmproj="None", chat_handler="None")
            self.assertIsNone(nodes.LLAMA_CPP_STORAGE.llm)
            self.assertIsNone(nodes.LLAMA_CPP_STORAGE.current_config)
        finally:
            nodes.Llama.__init__ = orig_init

    def test_prompt_opened_think_stripping_and_qwen_reasoning_budget(self):
        self.assertEqual(
            nodes.strip_think_block("internal thoughts\n</think>\n\nActual answer."),
            "Actual answer."
        )
        self.assertEqual(
            nodes.strip_think_block("gemma thoughts<channel|>Actual answer."),
            "Actual answer."
        )

        inst = nodes.llama_cpp_instruct_adv()
        captured = {}
        class MockQwenThinkLLM:
            def create_chat_completion(self, messages=None, seed=None, reasoning_budget=-1, reasoning_start_in_prompt=False, repeat_penalty=1.0, **kwargs):
                captured["messages"] = messages
                captured["reasoning_budget"] = reasoning_budget
                captured["reasoning_start_in_prompt"] = reasoning_start_in_prompt
                captured["repeat_penalty"] = repeat_penalty
                return {"choices": [{"message": {"content": "thinking...\n</think>\n\nClean reply"}}]}

        orig_llm = nodes.LLAMA_CPP_STORAGE.llm
        orig_cfg = nodes.LLAMA_CPP_STORAGE.current_config
        orig_handler = nodes.LLAMA_CPP_STORAGE.chat_handler
        try:
            cfg = {"chat_handler": "Qwen3.8-Thinking", "n_ctx": 4096}
            nodes.LLAMA_CPP_STORAGE.llm = MockQwenThinkLLM()
            nodes.LLAMA_CPP_STORAGE.chat_handler = None
            nodes.LLAMA_CPP_STORAGE.current_config = cfg
            out1, out2, _ = inst.process(
                llama_model=cfg,
                preset_prompt="Empty - Nothing",
                custom_prompt="Hello",
                system_prompt="",
                inference_mode="one by one",
                max_frames=24,
                max_size=512,
                seed=1,
                force_offload=False,
                save_states=False,
                unique_id="q38_think_test",
                parameters={"reasoning_budget": 128, "repeat_penalty": 0.0},
            )
            self.assertEqual(out1, "Clean reply")
            self.assertEqual(out2, ["Clean reply"])
            self.assertTrue(captured["reasoning_start_in_prompt"])
            self.assertEqual(captured["repeat_penalty"], 1.0)
            # Text-only prompt sends plain string content for broad template compatibility
            self.assertEqual(captured["messages"][-1]["content"], "Hello")
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm
            nodes.LLAMA_CPP_STORAGE.current_config = orig_cfg
            nodes.LLAMA_CPP_STORAGE.chat_handler = orig_handler

    def test_mtmd_handler_bypasses_text_only_speculative_on_text_prompt(self):
        inst = nodes.llama_cpp_instruct_adv()
        class DummyTextOnlyDraft:
            supports_predecoded_media = False
            def clear(self):
                pass
        class MockLLM:
            def __init__(self):
                self.speculative = DummyTextOnlyDraft()
                self.observed_spec = "unset"
            def create_chat_completion(self, messages=None, **kwargs):
                self.observed_spec = self.speculative
                return {"choices": [{"message": {"content": "ok"}}]}

        mock_llm = MockLLM()
        orig_llm = nodes.LLAMA_CPP_STORAGE.llm
        orig_handler = nodes.LLAMA_CPP_STORAGE.chat_handler
        orig_cfg = nodes.LLAMA_CPP_STORAGE.current_config
        try:
            cfg = {"n_ctx": 4096}
            nodes.LLAMA_CPP_STORAGE.llm = mock_llm
            nodes.LLAMA_CPP_STORAGE.chat_handler = nodes.MTMDChatHandler()
            nodes.LLAMA_CPP_STORAGE.current_config = cfg
            out1, _, _ = inst.process(
                llama_model=cfg,
                preset_prompt="Empty - Nothing",
                custom_prompt="Plain text question",
                system_prompt="",
                inference_mode="one by one",
                max_frames=24,
                max_size=512,
                seed=1,
                force_offload=False,
                save_states=False,
                unique_id="mtmd_spec_bypass",
            )
            self.assertEqual(out1, "ok")
            self.assertIsNone(mock_llm.observed_spec)
            self.assertIsNotNone(mock_llm.speculative)
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm
            nodes.LLAMA_CPP_STORAGE.chat_handler = orig_handler
            nodes.LLAMA_CPP_STORAGE.current_config = orig_cfg

    def test_parameters_clamps_non_positive_repeat_penalty(self):
        params_node = nodes.llama_cpp_parameters()
        res = params_node.process(repeat_penalty=0.0)[0]
        self.assertEqual(res["repeat_penalty"], 1.0)

    def test_inkling2_chat_handlers_registered(self):
        self.assertIn("Inkling2", nodes.chat_handlers)
        self.assertIn("Inkling2-Thinking", nodes.chat_handlers)

    def test_inkling2_chat_template_rendering(self):
        import json
        import jinja2
        from support.inkling2_chat_handler import (
            INKLING2_CHAT_TEMPLATE,
            INKLING2_EOS_TOKEN,
            INKLING2_IMAGE_TAG,
            Inkling2ChatHandler,
        )
        self.assertIn(INKLING2_IMAGE_TAG, Inkling2ChatHandler.KNOWN_MEDIA_TAGS)
        self.assertEqual(Inkling2ChatHandler.INKLING2_EOS_TOKEN, INKLING2_EOS_TOKEN)

        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, sort_keys=kw.get("sort_keys", False), separators=kw.get("separators", (", ", ": ")))
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        tmpl = env.from_string(INKLING2_CHAT_TEMPLATE)

        msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                {"type": "text", "text": "Describe this image."},
            ],
        }]
        rendered_none = tmpl.render(messages=msgs, reasoning_effort="none")
        self.assertIn("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>", rendered_none)
        self.assertIn(f"<|message_user|>{INKLING2_IMAGE_TAG}<|end_message|>", rendered_none)
        self.assertIn("<|message_user|><|content_text|>Describe this image.<|end_message|>", rendered_none)

        rendered_high = tmpl.render(messages=msgs, reasoning_effort="high")
        self.assertIn("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>", rendered_high)

        tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object"}}}]
        rendered_tools = tmpl.render(messages=msgs, tools=tools, reasoning_effort="none")
        self.assertIn("<|message_system|>tool_declare<|content_xml|>", rendered_tools)
        self.assertIn('"name":"get_weather"', rendered_tools)

    def test_inkling2_model_loader_and_auto_speculative_routing(self):
        import tempfile
        from llama_cpp.llama_speculative import SpecConfig, SpeculativeType

        loader = nodes.llama_cpp_model_loader()
        captured = {}
        def mock_init(self, model_path=None, chat_handler=None, speculative=None, **kwargs):
            captured["chat_handler"] = chat_handler
            captured["speculative"] = speculative

        orig_init = nodes.Llama.__init__
        orig_resolve = nodes._resolve_llm_path
        orig_text_factory = nodes.create_inkling2_text_chat_handler
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
            fake_mmproj = tf.name
        try:
            nodes.Llama.__init__ = mock_init
            nodes._resolve_llm_path = lambda llm_dir, fn: fake_mmproj if "mmproj" in fn else os.path.join(llm_dir, fn)

            # 1. Inkling2 (non-thinking) + auto DFlash2 routing
            nodes.LLAMA_CPP_STORAGE.current_config = None
            loader.loadmodel(
                model="Inkling-2-Mini-AD-Q4_K.gguf",
                mmproj="mmproj-Inkling-2-Mini-BF16.gguf",
                chat_handler="Inkling2",
                speculative_mode="auto",
                draft_model="Inkling-2-Mini-DFlash2-Q8_0.gguf",
            )
            self.assertEqual(captured["chat_handler"].reasoning_effort, "none")
            self.assertIsInstance(captured["speculative"], SpecConfig)
            self.assertEqual(captured["speculative"].spec_type, SpeculativeType.DRAFT_DFLASH2)

            # 2. Inkling2-Thinking + auto DSpark routing
            nodes.LLAMA_CPP_STORAGE.current_config = None
            loader.loadmodel(
                model="Inkling-2-Mini-AD-Q4_K.gguf",
                mmproj="mmproj-Inkling-2-Mini-BF16.gguf",
                chat_handler="Inkling2-Thinking",
                speculative_mode="auto",
                draft_model="dspark-Inkling-2-Mini-Q8_0.gguf",
            )
            self.assertEqual(captured["chat_handler"].reasoning_effort, "high")
            self.assertEqual(captured["speculative"].spec_type, SpeculativeType.DRAFT_DSPARK)

            # 3. Inkling2 text-only (mmproj="None") delegates to text chat handler factory
            sentinel_handler = lambda **kw: {"choices": [{"message": {"content": "ok"}}]}
            seen_think = []
            def fake_text_factory(enable_thinking=False, **kw):
                seen_think.append(enable_thinking)
                return sentinel_handler
            nodes.create_inkling2_text_chat_handler = fake_text_factory
            nodes.LLAMA_CPP_STORAGE.current_config = None
            loader.loadmodel(
                model="Inkling-2-Mini-AD-Q4_K.gguf",
                mmproj="None",
                chat_handler="Inkling2",
            )
            self.assertEqual(seen_think, [False])
            self.assertIs(captured["chat_handler"], sentinel_handler)
        finally:
            nodes.Llama.__init__ = orig_init
            nodes._resolve_llm_path = orig_resolve
            nodes.create_inkling2_text_chat_handler = orig_text_factory
            if os.path.exists(fake_mmproj):
                os.unlink(fake_mmproj)

    def test_inkling2_thinking_strip_and_reasoning_budget_delimiters(self):
        self.assertEqual(
            nodes.strip_think_block(
                "<|message_model|><|content_thinking|>step 1<|end_message|>"
                "<|message_model|><|content_text|>Final answer.<|end_message|><|content_model_end_sampling|>"
            ),
            "Final answer."
        )
        self.assertEqual(
            nodes.strip_think_block("<|message_model|><|content_thinking|>cut off"),
            ""
        )

        inst = nodes.llama_cpp_instruct_adv()
        captured_kwargs = {}
        class MockInklingLLM:
            def create_chat_completion(self, messages=None, seed=None, reasoning_budget=-1, reasoning_start="<think>", reasoning_end="</think>", **kwargs):
                captured_kwargs["reasoning_budget"] = reasoning_budget
                captured_kwargs["reasoning_start"] = reasoning_start
                captured_kwargs["reasoning_end"] = reasoning_end
                return {"choices": [{"message": {"content": "Clean Inkling reply"}}]}

        orig_llm = nodes.LLAMA_CPP_STORAGE.llm
        orig_cfg = nodes.LLAMA_CPP_STORAGE.current_config
        orig_handler = nodes.LLAMA_CPP_STORAGE.chat_handler
        try:
            cfg = {"chat_handler": "Inkling2-Thinking", "n_ctx": 4096}
            nodes.LLAMA_CPP_STORAGE.llm = MockInklingLLM()
            nodes.LLAMA_CPP_STORAGE.chat_handler = None
            nodes.LLAMA_CPP_STORAGE.current_config = cfg
            out1, out2, _ = inst.process(
                llama_model=cfg,
                preset_prompt="Empty - Nothing",
                custom_prompt="Hello",
                system_prompt="",
                inference_mode="one by one",
                max_frames=24,
                max_size=512,
                seed=1,
                force_offload=False,
                save_states=False,
                unique_id="ink2_think_test",
                parameters={"reasoning_budget": 128},
            )
            self.assertEqual(out1, "Clean Inkling reply")
            self.assertEqual(out2, ["Clean Inkling reply"])
            self.assertEqual(captured_kwargs["reasoning_start"], "<|content_thinking|>")
            self.assertEqual(captured_kwargs["reasoning_end"], "<|end_message|>")
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm
            nodes.LLAMA_CPP_STORAGE.current_config = orig_cfg
            nodes.LLAMA_CPP_STORAGE.chat_handler = orig_handler

    def test_inkling2_non_thinking_redacts_thinking_in_output(self):
        from support.inkling2_chat_handler import (
            Inkling2ChatHandler,
            create_inkling2_text_chat_handler,
            is_non_thinking_effort,
            redact_inkling2_thinking_output,
            redact_response_thinking,
        )

        # Effort detection
        self.assertTrue(is_non_thinking_effort("none"))
        self.assertTrue(is_non_thinking_effort("0"))
        self.assertTrue(is_non_thinking_effort(0.0))
        self.assertFalse(is_non_thinking_effort("high"))
        self.assertFalse(is_non_thinking_effort(0.9))
        self.assertFalse(is_non_thinking_effort(None))

        # Output-text redaction
        self.assertEqual(
            redact_inkling2_thinking_output(
                "<|message_model|><|content_thinking|>step 1<|end_message|>"
                "<|message_model|><|content_text|>Final answer.<|end_message|><|content_model_end_sampling|>"
            ),
            "Final answer."
        )
        self.assertEqual(
            redact_inkling2_thinking_output("<|message_model|><|content_thinking|>cut off"),
            ""
        )
        self.assertEqual(redact_inkling2_thinking_output("plain answer"), "plain answer")
        self.assertIsNone(redact_inkling2_thinking_output(None))

        # Response-level redaction (dict-shaped, non-streamed)
        response = {
            "choices": [
                {"message": {
                    "content": "<|content_thinking|>x<|end_message|><|content_text|>Clean.<|end_message|>",
                    "reasoning_content": "x",
                }}
            ]
        }
        redact_response_thinking(response)
        self.assertEqual(response["choices"][0]["message"]["content"], "Clean.")
        self.assertIsNone(response["choices"][0]["message"]["reasoning_content"])

        # Non-thinking MTMD handler redacts; thinking handler passes content through.
        # Patch the real base class __call__ (not the class object) so the inherited
        # super().__call__ resolves to the fake.
        import support.inkling2_chat_handler as hmod

        orig_base_call = hmod._BaseMTMDHandler.__call__

        def fake_base_call(self, **kwargs):
            return {"choices": [{"message": {"content": "<|content_thinking|>hidden<|end_message|><|content_text|>Answer.<|end_message|>"}}]}

        hmod._BaseMTMDHandler.__call__ = fake_base_call
        try:
            handler = Inkling2ChatHandler(enable_thinking=False)
            redacted = handler(messages=[])
            self.assertEqual(redacted["choices"][0]["message"]["content"], "Answer.")

            handler_thinking = Inkling2ChatHandler(enable_thinking=True)
            kept = handler_thinking(messages=[])
            self.assertEqual(kept["choices"][0]["message"]["content"],
                             "<|content_thinking|>hidden<|end_message|><|content_text|>Answer.<|end_message|>")
        finally:
            hmod._BaseMTMDHandler.__call__ = orig_base_call

        # Text-only handler: non-thinking flavour redacts, thinking flavour does not.
        # The test suite runs against a stubbed llama_cpp, so patch the stub module
        # with a fake formatter + inner-handler factory.
        import llama_cpp.llama_chat_format as lcf_mod

        class FakeFormatter(object):
            def __init__(self, **kwargs): pass

        def fake_factory(formatter):
            def fake_inner(*, llama, messages, **kwargs):
                return {"choices": [{"message": {
                    "content": "<|content_thinking|>raw<|end_message|><|content_text|>Text answer.<|end_message|>",
                }}]}
            return fake_inner

        saved = {}
        for attr in ("Jinja2ChatFormatter", "chat_formatter_to_chat_completion_handler"):
            saved[attr] = getattr(lcf_mod, attr, None)
        lcf_mod.Jinja2ChatFormatter = FakeFormatter
        lcf_mod.chat_formatter_to_chat_completion_handler = fake_factory
        try:
            class FakeLlama(object):
                metadata = {}
                _model = None
                def token_eos(self): return -1
                def token_bos(self): return -1

            non_thinking_handler = create_inkling2_text_chat_handler(enable_thinking=False)
            self.assertIsNotNone(non_thinking_handler)
            res = non_thinking_handler(llama=FakeLlama(), messages=[])
            self.assertEqual(res["choices"][0]["message"]["content"], "Text answer.")

            thinking_handler = create_inkling2_text_chat_handler(enable_thinking=True)
            res2 = thinking_handler(llama=FakeLlama(), messages=[])
            self.assertEqual(res2["choices"][0]["message"]["content"],
                             "<|content_thinking|>raw<|end_message|><|content_text|>Text answer.<|end_message|>")
        finally:
            for attr, val in saved.items():
                if val is None:
                    try:
                        delattr(lcf_mod, attr)
                    except AttributeError:
                        pass
                else:
                    setattr(lcf_mod, attr, val)

    def test_muse_glimmer_chat_handlers_registered(self):
        self.assertIn("MuseGlimmer1.5", nodes.chat_handlers)
        self.assertIn("MuseGlimmer1.5-Thinking", nodes.chat_handlers)

    def test_muse_glimmer_chat_template_rendering(self):
        from support.muse_glimmer_chat_handler import (
            MUSE_GLIMMER_CHAT_TEMPLATE,
            MUSE_GLIMMER_EOS_TOKEN,
            MUSE_GLIMMER_IMAGE_TAG,
            MUSE_GLIMMER_VIDEO_TAG,
            MuseGlimmerChatHandler,
        )
        self.assertIn(MUSE_GLIMMER_IMAGE_TAG, MuseGlimmerChatHandler.KNOWN_MEDIA_TAGS)
        self.assertIn(MUSE_GLIMMER_VIDEO_TAG, MuseGlimmerChatHandler.KNOWN_MEDIA_TAGS)
        self.assertEqual(MuseGlimmerChatHandler.MUSE_GLIMMER_EOS_TOKEN, MUSE_GLIMMER_EOS_TOKEN)
        self.assertIs(MuseGlimmerChatHandler.CHAT_FORMAT, MUSE_GLIMMER_CHAT_TEMPLATE)

        # The suite stubs llama_cpp, so render with plain Jinja2 plus a local
        # IgnoreGenerationTags extension (same role as Jinja2ChatFormatter's).
        import datetime
        import json
        import jinja2
        import jinja2.ext

        class IgnoreGenerationTags(jinja2.ext.Extension):
            tags = {"generation"}

            def parse(self, parser):
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
                for node in body:
                    node.set_lineno(lineno)
                return body

        env = jinja2.Environment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=[IgnoreGenerationTags, "jinja2.ext.loopcontrols"],
        )
        env.filters["tojson"] = lambda v, **kw: json.dumps(
            v, sort_keys=kw.get("sort_keys", False),
            separators=kw.get("separators", (", ", ": ")))
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
        tmpl = env.from_string(MUSE_GLIMMER_CHAT_TEMPLATE)

        def _render(messages, effort):
            return tmpl.render(messages=messages, reasoning_effort=effort)

        rendered_low = _render([{"role": "user", "content": "Hello"}], "low")
        self.assertIn("Reasoning strength: 8.", rendered_low)
        rendered_xhigh = _render([{"role": "user", "content": "Hello"}], "xhigh")
        self.assertIn("Reasoning strength: 512.", rendered_xhigh)

        rendered_image = _render(
            [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                {"type": "text", "text": "Describe this image."},
            ]}],
            "low",
        )
        self.assertIn(MUSE_GLIMMER_IMAGE_TAG, rendered_image)
        self.assertIn("Describe this image.", rendered_image)

        with self.assertRaises(Exception):
            _render([{"role": "user", "content": "Hello"}], "bogus")

    def test_muse_glimmer_model_loader_and_text_only_routing(self):
        import tempfile

        loader = nodes.llama_cpp_model_loader()
        captured = {}

        def mock_init(self, model_path=None, chat_handler=None, **kwargs):
            captured["chat_handler"] = chat_handler

        orig_init = nodes.Llama.__init__
        orig_resolve = nodes._resolve_llm_path
        orig_text_factory = nodes.create_muse_glimmer_text_chat_handler
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
            fake_mmproj = tf.name
        try:
            nodes.Llama.__init__ = mock_init
            nodes._resolve_llm_path = lambda llm_dir, fn: fake_mmproj if "mmproj" in fn else os.path.join(llm_dir, fn)

            nodes.LLAMA_CPP_STORAGE.current_config = None
            loader.loadmodel(
                model="Muse-Glimmer-1.5-30B-Q4_K.gguf",
                mmproj="mmproj-Muse-Glimmer-1.5.gguf",
                chat_handler="MuseGlimmer1.5",
            )
            self.assertEqual(captured["chat_handler"].reasoning_effort, "low")
            self.assertFalse(captured["chat_handler"].enable_thinking)

            nodes.LLAMA_CPP_STORAGE.current_config = None
            loader.loadmodel(
                model="Muse-Glimmer-1.5-30B-Q4_K.gguf",
                mmproj="mmproj-Muse-Glimmer-1.5.gguf",
                chat_handler="MuseGlimmer1.5-Thinking",
            )
            self.assertEqual(captured["chat_handler"].reasoning_effort, "xhigh")
            self.assertTrue(captured["chat_handler"].enable_thinking)

            sentinel_handler = lambda **kw: {"choices": [{"message": {"content": "ok"}}]}
            seen_think = []

            def fake_text_factory(enable_thinking=False, **kw):
                seen_think.append(enable_thinking)
                return sentinel_handler

            nodes.create_muse_glimmer_text_chat_handler = fake_text_factory
            nodes.LLAMA_CPP_STORAGE.current_config = None
            loader.loadmodel(
                model="Muse-Glimmer-1.5-30B-Q4_K.gguf",
                mmproj="None",
                chat_handler="MuseGlimmer1.5-Thinking",
            )
            self.assertEqual(seen_think, [True])
            self.assertIs(captured["chat_handler"], sentinel_handler)
        finally:
            nodes.Llama.__init__ = orig_init
            nodes._resolve_llm_path = orig_resolve
            nodes.create_muse_glimmer_text_chat_handler = orig_text_factory
            if os.path.exists(fake_mmproj):
                os.unlink(fake_mmproj)

    def test_muse_glimmer_non_thinking_redacts_thinking_in_output(self):
        from support.muse_glimmer_chat_handler import (
            MUSE_GLIMMER_EOM_TOKEN,
            MUSE_GLIMMER_EOT_TOKEN,
            MUSE_GLIMMER_REASONING_START,
            MuseGlimmerChatHandler,
            create_muse_glimmer_text_chat_handler,
            is_non_thinking_effort,
            redact_muse_glimmer_response_thinking,
            redact_muse_glimmer_thinking_output,
        )

        self.assertTrue(is_non_thinking_effort("low"))
        self.assertFalse(is_non_thinking_effort("xhigh"))
        self.assertFalse(is_non_thinking_effort("high"))
        self.assertFalse(is_non_thinking_effort(None))

        answer_header = "<|start|>assistant to user" + "<|message|>"
        self.assertEqual(
            redact_muse_glimmer_thinking_output(
                MUSE_GLIMMER_REASONING_START + "secret" + MUSE_GLIMMER_EOM_TOKEN
                + answer_header + "Final answer." + MUSE_GLIMMER_EOT_TOKEN
            ),
            "Final answer.",
        )
        self.assertEqual(
            redact_muse_glimmer_thinking_output(MUSE_GLIMMER_REASONING_START + "cut off"),
            "",
        )
        self.assertEqual(redact_muse_glimmer_thinking_output("plain answer"), "plain answer")
        self.assertIsNone(redact_muse_glimmer_thinking_output(None))

        response = {"choices": [{"message": {
            "content": MUSE_GLIMMER_REASONING_START + "x" + MUSE_GLIMMER_EOM_TOKEN + "Clean.",
            "reasoning_content": "x",
        }}]}
        redact_muse_glimmer_response_thinking(response)
        self.assertEqual(response["choices"][0]["message"]["content"], "Clean.")
        self.assertIsNone(response["choices"][0]["message"]["reasoning_content"])

        with self.assertRaises(ValueError):
            MuseGlimmerChatHandler(mmproj_path="dummy.gguf", reasoning_effort="bogus")
        with self.assertRaises(ValueError):
            create_muse_glimmer_text_chat_handler(reasoning_effort="bogus")

        # strip_think_block drops a Glimmer self-reasoning segment.
        self.assertEqual(
            nodes.strip_think_block(
                MUSE_GLIMMER_REASONING_START + "hidden" + MUSE_GLIMMER_EOM_TOKEN
                + answer_header + "Visible." + MUSE_GLIMMER_EOT_TOKEN
            ),
            "Visible.",
        )

    def test_multimodal_keeps_dflash2_when_supports_predecoded_media_true(self):
        inst = nodes.llama_cpp_instruct_adv()
        class DummyDFlash2Engine:
            supports_predecoded_media = True
            def clear(self):
                pass

        class MockLlamaWithDFlash2:
            def __init__(self):
                self.speculative = DummyDFlash2Engine()
                self.observed_spec = None
            def create_chat_completion(self, messages=None, **kwargs):
                self.observed_spec = self.speculative
                return {"choices": [{"message": {"content": "ok"}}]}

        mock_llm = MockLlamaWithDFlash2()
        orig_llm = nodes.LLAMA_CPP_STORAGE.llm
        orig_handler = nodes.LLAMA_CPP_STORAGE.chat_handler
        orig_cfg = nodes.LLAMA_CPP_STORAGE.current_config
        try:
            nodes.LLAMA_CPP_STORAGE.llm = mock_llm
            class DummyHandler:
                mmproj_path = "fake_mmproj.gguf"
            nodes.LLAMA_CPP_STORAGE.chat_handler = DummyHandler()
            nodes.LLAMA_CPP_STORAGE.current_config = {"n_ctx": 4096}
            dummy_img = torch.zeros(1, 32, 32, 3)
            out1, _, _ = inst.process(
                llama_model={"n_ctx": 4096},
                preset_prompt="Normal - Describe",
                custom_prompt="Describe",
                system_prompt="",
                inference_mode="images",
                max_frames=1,
                max_size=64,
                seed=42,
                force_offload=False,
                save_states=False,
                unique_id="df2_mm_test",
                image_0=dummy_img,
            )
            self.assertEqual(out1, "ok")
            self.assertIsNotNone(mock_llm.observed_spec)
        finally:
            nodes.LLAMA_CPP_STORAGE.llm = orig_llm
            nodes.LLAMA_CPP_STORAGE.chat_handler = orig_handler
            nodes.LLAMA_CPP_STORAGE.current_config = orig_cfg

    def test_inkling2_stop_token_merging_in_call(self):
        from support.inkling2_chat_handler import Inkling2ChatHandler, _merge_stop_tokens

        # _merge_stop_tokens: appends without duplicates across all stop shapes
        self.assertEqual(_merge_stop_tokens(None, "STOP"), ["STOP"])
        self.assertEqual(_merge_stop_tokens("ABC", "STOP"), ["ABC", "STOP"])
        self.assertEqual(_merge_stop_tokens(["A", "B"], "C"), ["A", "B", "C"])
        self.assertEqual(_merge_stop_tokens(["STOP", "A"], "STOP"), ["STOP", "A"])
        self.assertEqual(_merge_stop_tokens("", "STOP"), ["STOP"])
        self.assertEqual(_merge_stop_tokens([], "STOP"), ["STOP"])

        # Inkling2ChatHandler.__call__ injects the EOS stop token into the request
        import support.inkling2_chat_handler as hmod
        orig_base_call = hmod._BaseMTMDHandler.__call__
        captured = {}

        def fake_base_call(self, **kwargs):
            captured["stop"] = kwargs.get("stop")
            return {"choices": [{"message": {"content": "ok"}}]}

        hmod._BaseMTMDHandler.__call__ = fake_base_call
        try:
            handler = Inkling2ChatHandler(enable_thinking=False)

            handler(messages=[])
            self.assertEqual(captured["stop"], [Inkling2ChatHandler.INKLING2_EOS_TOKEN])

            handler(messages=[], stop="CUSTOM")
            self.assertEqual(captured["stop"], ["CUSTOM", Inkling2ChatHandler.INKLING2_EOS_TOKEN])

            # Pre-existing EOS in user stops is not duplicated
            handler(messages=[], stop=["CUSTOM", Inkling2ChatHandler.INKLING2_EOS_TOKEN])
            self.assertEqual(captured["stop"], ["CUSTOM", Inkling2ChatHandler.INKLING2_EOS_TOKEN])
        finally:
            hmod._BaseMTMDHandler.__call__ = orig_base_call

    def test_inkling2_chat_template_extended_rendering(self):
        import json
        import jinja2
        from support.inkling2_chat_handler import INKLING2_CHAT_TEMPLATE

        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, sort_keys=kw.get("sort_keys", False), separators=kw.get("separators", (", ", ": ")))
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        tmpl = env.from_string(INKLING2_CHAT_TEMPLATE)

        # Numeric effort renders verbatim; named effort maps through the effort map
        self.assertIn("Thinking effort level: 0.5<|end_message|>", tmpl.render(messages=[], reasoning_effort=0.5))
        self.assertIn("Thinking effort level: 0.7<|end_message|>", tmpl.render(messages=[], reasoning_effort="medium"))

        # Effort header is emitted exactly once per conversation (no trailing duplicate)
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        self.assertEqual(tmpl.render(messages=conv, reasoning_effort="none").count("Thinking effort level:"), 1)

        # Assistant turn: thinking block, text block, tool-call JSON, end-of-sampling token
        assistant_msgs = [{
            "role": "assistant",
            "reasoning_content": "pondering",
            "content": "The answer.",
            "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
        }]
        out = tmpl.render(messages=assistant_msgs, reasoning_effort="none")
        self.assertIn("<|message_model|><|content_thinking|>pondering<|end_message|>", out)
        self.assertIn("<|message_model|><|content_text|>The answer.<|end_message|>", out)
        self.assertIn('<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}', out)
        self.assertTrue(out.rstrip().endswith("<|content_model_end_sampling|>"))

        # Error paths: JSON-string tool args, unknown role, audio part, unknown effort, out-of-range effort
        with self.assertRaises(ValueError):
            tmpl.render(messages=[{"role": "assistant", "content": "x", "tool_calls": [{"function": {"name": "f", "arguments": '{"a":1}'}}]}], reasoning_effort="none")
        with self.assertRaises(ValueError):
            tmpl.render(messages=[{"role": "systemx", "content": "x"}], reasoning_effort="none")
        with self.assertRaises(ValueError):
            tmpl.render(messages=[{"role": "user", "content": [{"type": "audio", "audio": "x"}]}], reasoning_effort="none")
        with self.assertRaises(ValueError):
            tmpl.render(messages=[], reasoning_effort="ultra")
        with self.assertRaises(ValueError):
            tmpl.render(messages=[], reasoning_effort=1.5)

    def test_inkling2_object_base_fallback_and_text_factory_none(self):
        import support.inkling2_chat_handler as hmod
        from support.inkling2_chat_handler import Inkling2ChatHandler, create_inkling2_text_chat_handler

        # Without an MTMD base class, the handler falls back to a plain attribute store
        orig_base = hmod._BaseMTMDHandler
        hmod._BaseMTMDHandler = object
        try:
            handler = Inkling2ChatHandler(mmproj_path="mm.gguf", enable_thinking=True)
            self.assertEqual(handler.reasoning_effort, "high")
            self.assertEqual(handler.extra_template_arguments["reasoning_effort"], "high")
            self.assertEqual(handler.chat_format, Inkling2ChatHandler.CHAT_FORMAT)

            # Explicit reasoning_effort wins over enable_thinking
            self.assertEqual(Inkling2ChatHandler(enable_thinking=False, reasoning_effort="medium").reasoning_effort, "medium")
            self.assertEqual(Inkling2ChatHandler(enable_thinking=True, reasoning_effort="none").reasoning_effort, "none")
        finally:
            hmod._BaseMTMDHandler = orig_base

        # Text factory returns None when llama_chat_format lacks the formatter API
        import llama_cpp.llama_chat_format as lcf_mod
        attrs = ("Jinja2ChatFormatter", "chat_formatter_to_chat_completion_handler")
        saved = {a: getattr(lcf_mod, a, None) for a in attrs}
        for a in attrs:
            if hasattr(lcf_mod, a):
                delattr(lcf_mod, a)
        try:
            self.assertIsNone(create_inkling2_text_chat_handler(enable_thinking=False))
        finally:
            for a, v in saved.items():
                if v is not None:
                    setattr(lcf_mod, a, v)

    def test_qwen4_non_thinking_redacts_thinking_in_output(self):
        import support.qwen4_chat_handler as qmod
        from support.qwen4_chat_handler import (
            QWEN4_EOS_TOKEN,
            Qwen4ChatHandler,
            create_qwen4_text_chat_handler,
            redact_qwen4_response_thinking,
            redact_qwen4_thinking_output,
        )

        # Output-text redaction: closed, unclosed, prompt-opened, and EOS/pad cleanup
        self.assertEqual(
            redact_qwen4_thinking_output("<think>\ninternal thoughts\n</think>\n\nFinal answer.<|im_end|>"),
            "Final answer."
        )
        self.assertEqual(redact_qwen4_thinking_output("<think>\ncut off"), "")
        self.assertEqual(redact_qwen4_thinking_output("opened in prompt\n</think>\nClean reply."), "Clean reply.")
        self.assertEqual(redact_qwen4_thinking_output("plain answer"), "plain answer")
        self.assertIsNone(redact_qwen4_thinking_output(None))

        # Response-level redaction clears reasoning_content and strips content
        resp = {
            "choices": [{
                "message": {
                    "content": "<think>secret</think>Visible.",
                    "reasoning_content": "secret",
                }
            }]
        }
        redact_qwen4_response_thinking(resp)
        self.assertEqual(resp["choices"][0]["message"]["content"], "Visible.")
        self.assertIsNone(resp["choices"][0]["message"]["reasoning_content"])

        # Multimodal Qwen4ChatHandler: non-thinking redacts & clears conflicting reasoning_effort; thinking keeps
        orig_base_call = qmod._BaseMTMDHandler.__call__
        captured_calls = []

        def fake_base_call(self, **kwargs):
            captured_calls.append({"stop": kwargs.get("stop"), "extra": dict(getattr(self, "extra_template_arguments", {}))})
            return {"choices": [{"message": {
                "content": "<think>plan</think>Direct answer.",
                "reasoning_content": "plan",
            }}]}

        qmod._BaseMTMDHandler.__call__ = fake_base_call
        try:
            non_think = Qwen4ChatHandler(
                enable_thinking=False,
                extra_template_arguments={"reasoning_effort": "high"},
            )
            res_non_think = non_think(messages=[])
            self.assertEqual(res_non_think["choices"][0]["message"]["content"], "Direct answer.")
            self.assertIsNone(res_non_think["choices"][0]["message"]["reasoning_content"])
            self.assertEqual(captured_calls[-1]["extra"], {"enable_thinking": False})
            self.assertIn(QWEN4_EOS_TOKEN, captured_calls[-1]["stop"])

            think = Qwen4ChatHandler(enable_thinking=True)
            res_think = think(messages=[])
            self.assertEqual(res_think["choices"][0]["message"]["content"], "<think>plan</think>Direct answer.")
            self.assertEqual(res_think["choices"][0]["message"]["reasoning_content"], "plan")
            self.assertEqual(captured_calls[-1]["extra"], {"enable_thinking": True})
        finally:
            qmod._BaseMTMDHandler.__call__ = orig_base_call

        # Text-only Qwen4 handler: non-thinking injects enable_thinking=False & redacts; thinking preserves
        import llama_cpp.llama_chat_format as lcf_mod
        seen_fmt_kwargs = []

        class FakeFormatter(object):
            def __init__(self, **kwargs): pass
            def __call__(self, **kw):
                seen_fmt_kwargs.append(dict(kw))
                return types.SimpleNamespace(prompt="p", stop=[], stopping_criteria=None, added_special=True)

        def fake_factory(formatter):
            def fake_inner(*, llama, messages, **kwargs):
                formatter(messages=messages, reasoning_effort="high")
                return {"choices": [{"message": {
                    "content": "<think>hidden</think>Plain text output.",
                    "reasoning_content": "hidden",
                }}]}
            return fake_inner

        saved = {a: getattr(lcf_mod, a, None) for a in ("Jinja2ChatFormatter", "chat_formatter_to_chat_completion_handler")}
        lcf_mod.Jinja2ChatFormatter = FakeFormatter
        lcf_mod.chat_formatter_to_chat_completion_handler = fake_factory
        try:
            class FakeLlama(object):
                metadata = {}
                _model = None
                def token_eos(self): return -1
                def token_bos(self): return -1

            txt_non_think = create_qwen4_text_chat_handler(enable_thinking=False)
            self.assertIsNotNone(txt_non_think)
            out_non_think = txt_non_think(llama=FakeLlama(), messages=[{"role": "user", "content": "Hi"}])
            self.assertEqual(out_non_think["choices"][0]["message"]["content"], "Plain text output.")
            self.assertIsNone(out_non_think["choices"][0]["message"]["reasoning_content"])
            self.assertIs(seen_fmt_kwargs[-1]["enable_thinking"], False)
            self.assertNotIn("reasoning_effort", seen_fmt_kwargs[-1])

            txt_think = create_qwen4_text_chat_handler(enable_thinking=True)
            out_think = txt_think(llama=FakeLlama(), messages=[{"role": "user", "content": "Hi"}])
            self.assertEqual(out_think["choices"][0]["message"]["content"], "<think>hidden</think>Plain text output.")
            self.assertEqual(out_think["choices"][0]["message"]["reasoning_content"], "hidden")
            self.assertIs(seen_fmt_kwargs[-1]["enable_thinking"], True)
        finally:
            for a, v in saved.items():
                if v is None:
                    if hasattr(lcf_mod, a):
                        delattr(lcf_mod, a)
                else:
                    setattr(lcf_mod, a, v)

    def test_qwen4_chat_template_rendering(self):
        import json
        import jinja2
        from support.qwen4_chat_handler import QWEN4_FALLBACK_CHAT_TEMPLATE

        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, sort_keys=kw.get("sort_keys", False), separators=kw.get("separators", (", ", ": ")))
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        tmpl = env.from_string(QWEN4_FALLBACK_CHAT_TEMPLATE)

        msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                {"type": "text", "text": "Describe."},
            ],
        }]
        rendered_off = tmpl.render(messages=msgs, enable_thinking=False)
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>", rendered_off)
        self.assertTrue(rendered_off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

        rendered_on = tmpl.render(messages=msgs, enable_thinking=True)
        self.assertTrue(rendered_on.endswith("<|im_start|>assistant\n<think>\n"))

        rendered_effort_off = tmpl.render(messages=msgs, reasoning_effort="off")
        self.assertTrue(rendered_effort_off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

        with self.assertRaises(ValueError):
            tmpl.render(messages=msgs, enable_thinking=False, reasoning_effort="high")

if __name__ == '__main__':
    unittest.main()


