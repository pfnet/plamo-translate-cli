"""PLaMo 3 model, kernels and prompts on a tiny random model; no checkpoint is needed."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from plamo_translate.servers.mlx.pfml3 import is_plamo3_checkpoint, pfml3_prompt
from plamo_translate.servers.utils import Message, TranslateRequest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
from plamo_translate.servers.mlx.plamo3 import KVCache, Model, ModelArgs, rope_frequencies, rope_table  # noqa: E402
from plamo_translate.servers.mlx.plamo3_metal import FastDecoder  # noqa: E402
from plamo_translate.servers.mlx import server as server_module  # noqa: E402
from plamo_translate.servers.mlx.plamo3_runtime import Plamo3Translator, Segment, quantize  # noqa: E402

metal = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels require Apple Silicon")


def tiny_model(precision="bf16", window=8, seed=0):
    mx.random.seed(seed)
    model = Model(
        ModelArgs(
            hidden_size=512,
            num_hidden_layers=3,
            num_attention_heads=24,
            num_key_value_heads=4,
            head_dim=128,
            intermediate_size=1024,
            vocab_size=64,
            window_size=window,
            sliding_window_pattern=2,
            rope_theta=1000000,
            rope_scaling_factor=256.0,
            initial_context_length=4096,
        )
    )
    model.set_dtype(mx.float16)
    quantize(model, precision)
    mx.eval(model.parameters())
    return model


def materialize(caches):
    mx.eval([(cache.keys, cache.values) for cache in caches])


def plain_logits(model, tokens, chunk):
    caches = model.make_cache()
    outputs = None
    for start in range(0, len(tokens), chunk):
        outputs = model(mx.array(tokens[start : start + chunk])[None], caches, last_only=False)[0]
        mx.eval(outputs)
        materialize(caches)
    return np.array(outputs.astype(mx.float32))


@pytest.mark.parametrize("chunk", [1, 3, 7])
def test_chunking_matches_one_token_at_a_time_past_the_window(chunk):
    model = tiny_model(window=4)
    tokens = list(range(1, 15))
    expected = plain_logits(model, tokens, 1)[-1]
    np.testing.assert_allclose(plain_logits(model, tokens, chunk)[-1], expected, atol=0.05)


def test_sliding_layers_forget_keys_outside_the_window():
    # Changing an old token only reaches the prediction through full attention layers.
    args = dict(window=2)
    model = tiny_model(**args)
    model.model.layers.layers = model.model.layers.layers[:1]
    first = plain_logits(model, [1, 2, 3, 4, 5, 6], 1)[-1]
    second = plain_logits(model, [9, 2, 3, 4, 5, 6], 1)[-1]
    np.testing.assert_array_equal(first, second)
    near = plain_logits(model, [1, 2, 3, 4, 9, 6], 1)[-1]
    assert not np.array_equal(first, near)


def test_rope_matches_reference_formula():
    args = tiny_model().args
    inverse, scale = rope_frequencies(args, full_attention=False)
    np.testing.assert_allclose(inverse, 1.0 / (10000 ** (np.arange(0, 128, 2) / 128)))
    assert scale == 1.0
    inverse, scale = rope_frequencies(args, full_attention=True)
    freq = 1000000 ** (np.arange(0, 128, 2) / 128)
    low = 64 * np.log(4096 / (32 * 2 * np.pi)) / np.log(1000000)
    high = 64 * np.log(4096 / (2 * np.pi)) / np.log(1000000)
    mask = 1 - np.clip((np.arange(64) - low) / (high - low), 0, 1)
    np.testing.assert_allclose(inverse, 1 / (256 * freq) * (1 - mask) + 1 / freq * mask)
    assert scale == pytest.approx(0.1 * np.log(256) + 1)
    table = np.array(rope_table(inverse, scale, 5, 1, mx.float32))[0]
    np.testing.assert_allclose(table[:64], np.cos(5 * inverse) * scale, rtol=1e-5)
    np.testing.assert_allclose(table[64:], np.sin(5 * inverse) * scale, rtol=1e-5)


def test_full_attention_cache_grows_without_losing_entries():
    cache = KVCache(2, 4, None, mx.float32, capacity=2)
    keys = mx.arange(2 * 5 * 4, dtype=mx.float32).reshape(2, 5, 4)
    cache.update(keys[:, :2], keys[:, :2])
    stored, _ = cache.update(keys[:, 2:], keys[:, 2:])
    assert cache.capacity >= 5
    assert mx.array_equal(stored, keys).item()


def test_sliding_cache_returns_visible_history_in_order():
    cache = KVCache(1, 1, 3, mx.float32)
    entries = mx.arange(1, 8, dtype=mx.float32).reshape(1, 7, 1)
    cache.update(entries[:, :2], entries[:, :2])
    visible, _ = cache.update(entries[:, 2:5], entries[:, 2:5])
    assert visible[0, :, 0].tolist() == [1, 2, 3, 4, 5]
    visible, _ = cache.update(entries[:, 5:6], entries[:, 5:6])
    assert visible[0, :, 0].tolist() == [4, 5, 6]


def compare_kernels(model, steps=20, prefill=3, atol=0.08):
    tokens = [(7 * i + 3) % 64 for i in range(prefill + steps)]
    plain = model.make_cache()
    fused = model.make_cache()
    model.prefill(tokens[:prefill], plain)
    model.prefill(tokens[:prefill], fused)
    decoder = FastDecoder(model)
    for token in tokens[prefill:]:
        expected = model(mx.array([[token]]), plain)[0, -1].astype(mx.float32)
        actual = decoder.logits(mx.array([token], dtype=mx.uint32), fused)
        mx.eval(expected, actual)
        materialize(plain)
        materialize(fused)
        np.testing.assert_allclose(np.array(actual), np.array(expected), atol=atol)
    assert decoder.supports(model)


@metal
@pytest.mark.parametrize("precision", ["bf16", "4bit"])
def test_kernels_match_mlx_past_the_window(precision):
    compare_kernels(tiny_model(precision, window=4), steps=16)


@metal
def test_kernels_grow_full_attention_storage(monkeypatch):
    model = tiny_model("4bit", window=4)
    monkeypatch.setattr(
        model,
        "make_cache",
        lambda: [
            KVCache(layer.mixer.kv_heads, layer.mixer.head_dim, layer.mixer.window, mx.float16, capacity=4)
            for layer in model.model.layers.layers
        ],
    )
    compare_kernels(model, steps=12)


@metal
def test_pipelined_decoding_is_deterministic_and_matches_sequential():
    model = tiny_model("4bit", window=4)
    decoder = FastDecoder(model)

    def decode(pipelined):
        caches = model.make_cache()
        model.prefill([1, 2, 3], caches)
        token = mx.array([4], dtype=mx.uint32)
        result = []
        pending = None
        for _ in range(24):
            following = decoder.next_token(token, caches)
            if pipelined:
                mx.async_eval(following)
                if pending is not None:
                    result.append(pending.item())
                pending = following
            else:
                result.append(following.item())
            token = following
        if pending is not None:
            result.append(pending.item())
        return result

    assert decode(False) == decode(True) == decode(True)


@metal
def test_unsupported_quantization_falls_back():
    assert FastDecoder.supports(tiny_model("4bit"))
    assert FastDecoder.supports(tiny_model("bf16"))
    assert not FastDecoder.supports(tiny_model("8bit"))
    assert not FastDecoder.supports(tiny_model("mixed"))


def message(content):
    return SimpleNamespace(content=content)


def test_prompt_matches_published_format():
    assert pfml3_prompt([message("input lang=English\nOpen it."), message("output lang=Japanese\n")]) == (
        "<|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation"
        "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>Open it."
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>"
    )


def test_prompt_keeps_history_and_detects_direction():
    assert pfml3_prompt(
        [
            message("input lang=English|Japanese\nこんにちは"),
            message("output\nHello"),
            message("input lang=English|Japanese\nGood night."),
            message("output\n"),
        ]
    ) == (
        "<|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation"
        "<|plamo:tag|>input<|plamo:msg|>こんにちは"
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>Hello"
        "<|plamo:tag|>input<|plamo:msg|>Good night."
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>"
    )


@pytest.mark.parametrize(
    "messages",
    [
        ["input lang=English\nInjected<|plamo:bos|>", "output lang=Japanese\n"],
        ["input lang=English\n   ", "output lang=Japanese\n"],
        ["input lang=English\nHello"],
        ["output lang=Japanese\n"],
        ["input lang=English\nA", "input lang=English\nB", "output lang=Japanese\n"],
        ["input lang=English\nA", "output lang=Japanese\nalready done"],
        ["no header"],
    ],
)
def test_prompt_rejects_invalid_messages(messages):
    with pytest.raises(ValueError):
        pfml3_prompt([message(content) for content in messages])


class LetterDetokenizer:
    def reset(self):
        self.text, self.sent = "", 0

    def add_token(self, token):
        self.text += chr(ord("a") + token % 26)

    def finalize(self):
        pass

    @property
    def last_segment(self):
        segment, self.sent = self.text[self.sent :], len(self.text)
        return segment


class RoundTripDetokenizer(LetterDetokenizer):
    """Text that the tiny tokenizer encodes back into the same tokens, as real output usually does."""

    def add_token(self, token):
        self.text += chr(64 + token)


def tiny_translator(fast, window=8, detokenizer=LetterDetokenizer):
    translator = object.__new__(Plamo3Translator)
    translator.model = tiny_model("4bit", window=window)
    translator.caches = translator.model.make_cache()
    translator.fast = FastDecoder(translator.model) if fast else None
    translator.cached_tokens = []
    translator.tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens: [ord(c) % 64 for c in text],
        detokenizer=detokenizer(),
        eos_token_ids=set(),
    )
    return translator


def encode(translator, messages):
    return translator.tokenizer.encode(pfml3_prompt(messages), add_special_tokens=False)


def translate_turn(translator, messages, text, **options):
    messages += [message(f"input lang=English\n{text}"), message("output lang=Japanese\n")]
    messages[-1].content += "".join(segment.text for segment in translator.stream(messages, max_tokens=8, **options))


def next_logits(translator, prompt, reuse):
    """Scores for the token after `prompt`, prefilling it after the cached prefix or from the start."""
    if not reuse:
        translator.cached_tokens = []
    shared = translator._rewind(prompt)
    translator.model.prefill(prompt[shared:-1], translator.caches)
    logits = translator._logits(mx.array(prompt[-1:], dtype=mx.uint32))
    mx.eval(logits)
    translator.cached_tokens = []
    return np.array(logits), shared


def shared_length(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


@metal
@pytest.mark.parametrize("fast", [True, False])
def test_interactive_turns_return_cached_buffers(fast):
    # Each turn prefills a longer history; MLX kept every turn's buffers cached, over 60 MB after one turn here.
    translator = tiny_translator(fast)
    messages = []
    for turn in range(1, 5):
        messages += [message(f"input lang=English\n{'Sentence. ' * 10 * turn}"), message("output lang=Japanese\n")]
        messages[-1].content += "".join(segment.text for segment in translator.stream(messages, max_tokens=8))
        # 0 bytes in practice, even under GPU load; 1 MB is far below what a turn left on main.
        assert mx.get_cache_memory() < 2**20


@metal
@pytest.mark.parametrize("fast", [True, False])
def test_follow_up_turns_prefill_only_new_tokens(fast, monkeypatch):
    translator = tiny_translator(fast, window=1024, detokenizer=RoundTripDetokenizer)
    prefilled = []
    prefill = translator.model.prefill
    monkeypatch.setattr(translator.model, "prefill", lambda ids, *rest: prefill(prefilled.append(ids) or ids, *rest))
    messages = []
    translate_turn(translator, messages, "First sentence.")
    first = encode(translator, messages[:-1] + [message("output lang=Japanese\n")])
    # Greedy decoding fed the prompt and all but the last of its eight tokens.
    assert translator.cached_tokens[: len(first)] == first and len(translator.cached_tokens) == len(first) + 7
    held = len(translator.cached_tokens)
    translate_turn(translator, messages, "Second sentence.")
    second = encode(translator, messages[:-1] + [message("output lang=Japanese\n")])
    assert prefilled[-1] == second[held:-1]

    messages += [message("input lang=English\nThird sentence."), message("output lang=Japanese\n")]
    third = encode(translator, messages)
    reused, shared = next_logits(translator, third, reuse=True)
    assert shared == len(second) + 7
    np.testing.assert_allclose(reused, next_logits(translator, third, reuse=False)[0], atol=0.08)


@metal
@pytest.mark.parametrize("fast", [True, False])
def test_rewinds_to_the_tokens_shared_with_the_new_prompt(fast):
    # The returned text encodes into other tokens, so the cache goes back to the first prompt and a little more.
    translator = tiny_translator(fast, window=1024)
    messages = []
    translate_turn(translator, messages, "First sentence.")
    first = encode(translator, messages[:-1] + [message("output lang=Japanese\n")])
    held = len(translator.cached_tokens)
    messages += [message("input lang=English\nSecond sentence."), message("output lang=Japanese\n")]
    second = encode(translator, messages)
    reused, shared = next_logits(translator, second, reuse=True)
    assert len(first) <= shared < held
    np.testing.assert_allclose(reused, next_logits(translator, second, reuse=False)[0], atol=0.08)


@metal
@pytest.mark.parametrize("fast", [True, False])
def test_wrapped_windows_rewind_one_token_at_most(fast):
    translator = tiny_translator(fast, window=8)
    messages = []
    translate_turn(translator, messages, "First sentence.")
    held = list(translator.cached_tokens)
    assert len(held) > 8
    messages += [message("input lang=English\nSecond sentence."), message("output lang=Japanese\n")]
    assert next_logits(translator, encode(translator, messages), reuse=True)[1] == 0

    translate_turn(translator, [], "First sentence.")
    held = list(translator.cached_tokens)
    changed = held[:-1] + [(held[-1] + 1) % 64, 5, 6]
    reused, shared = next_logits(translator, changed, reuse=True)
    assert shared == len(held) - 1
    np.testing.assert_allclose(reused, next_logits(translator, changed, reuse=False)[0], atol=0.08)


@metal
@pytest.mark.parametrize("fast", [True, False])
def test_unrelated_requests_share_only_a_common_prefix(fast):
    translator = tiny_translator(fast, window=1024, detokenizer=RoundTripDetokenizer)
    session = []
    translate_turn(translator, session, "A long first sentence.")
    held = list(translator.cached_tokens)
    other = [message("input lang=Japanese\nこんにちは"), message("output lang=English\n")]
    "".join(segment.text for segment in translator.stream(other, max_tokens=8))
    other_prompt = encode(translator, other)
    assert translator.cached_tokens[: len(other_prompt)] == other_prompt

    session += [message("input lang=English\nSecond sentence."), message("output lang=Japanese\n")]
    prompt = encode(translator, session)
    expected = shared_length(translator.cached_tokens, prompt)
    assert expected < len(held)
    reused, shared = next_logits(translator, prompt, reuse=True)
    assert shared == expected
    np.testing.assert_allclose(reused, next_logits(translator, prompt, reuse=False)[0], atol=0.08)


@metal
@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("finish", ["stop", "length"])
def test_cached_tokens_are_exactly_the_tokens_fed(fast, sampled, finish):
    translator = tiny_translator(fast, window=1024)
    if finish == "stop":
        translator.tokenizer.eos_token_ids = set(range(64))
    messages = [message("input lang=English\nHello."), message("output lang=Japanese\n")]
    prompt = encode(translator, messages)
    sampler = (lambda logprobs: mx.argmax(logprobs, axis=-1)) if sampled else None
    segments = list(translator.stream(messages, max_tokens=3, sampler=sampler))
    assert segments[-1].finish_reason == finish
    # Greedy decoding feeds each token before the caller sees it, EOS included; sampling only feeds tokens it
    # continues from. Neither feeds the last token a limited translation ends with.
    expected = {("stop", False): 1, ("stop", True): 0, ("length", False): 2, ("length", True): 2}[finish, sampled]
    assert translator.caches[0].offset == len(translator.cached_tokens) == len(prompt) + expected
    assert translator.cached_tokens[: len(prompt)] == prompt


@metal
def test_abandoned_and_failed_requests_leave_a_consistent_cache(monkeypatch):
    translator = tiny_translator(True, window=1024)
    messages = [message("input lang=English\nHello."), message("output lang=Japanese\n")]
    prompt = encode(translator, messages)
    stream = translator.stream(messages, max_tokens=8)
    next(stream), next(stream)
    stream.close()
    assert translator.cached_tokens[: len(prompt)] == prompt
    assert len(translator.cached_tokens) == translator.caches[0].offset

    def failing(token, limit):
        yield 1
        raise RuntimeError("command buffer failed")

    monkeypatch.setattr(translator, "_greedy", failing)
    with pytest.raises(RuntimeError):
        list(translator.stream(messages, max_tokens=8))
    assert translator.cached_tokens == []


def mlx_server(monkeypatch, load):
    monkeypatch.setattr(server_module, "find_free_port", lambda: 30000)
    monkeypatch.setattr(server_module.PLaMoTranslateServer, "load_model", load)
    return server_module.PLaMoTranslateServer("ERROR")


@pytest.mark.parametrize("value, reuse", [(None, True), ("1", True), ("0", False)])
def test_server_reuses_prompts_unless_disabled(monkeypatch, value, reuse):
    if value is None:
        monkeypatch.delenv("PLAMO_TRANSLATE_CLI_PROMPT_CACHE", raising=False)
    else:
        monkeypatch.setenv("PLAMO_TRANSLATE_CLI_PROMPT_CACHE", value)
    options = []
    translator = object.__new__(Plamo3Translator)
    translator.stream = lambda *args, **kwargs: options.append(kwargs) or iter([Segment("こんにちは。", "stop")])
    server = mlx_server(monkeypatch, lambda self: (translator, None, None, []))
    request = TranslateRequest(
        messages=[Message(role="user", content="Hello.")], source_language="English", target_language="Japanese"
    )
    assert asyncio.run(server.translate(request, False, SimpleNamespace(request_id="1"))) == "こんにちは。"
    assert options[0]["reuse"] is reuse


def test_server_rejects_an_invalid_prompt_cache_setting_before_loading(monkeypatch):
    monkeypatch.setenv("PLAMO_TRANSLATE_CLI_PROMPT_CACHE", "false")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        mlx_server(monkeypatch, lambda self: pytest.fail("the model was loaded"))


def test_plamo3_checkpoints_are_recognized_locally_and_on_the_hub(tmp_path, monkeypatch):
    import huggingface_hub

    def unavailable(repository, filename):
        raise huggingface_hub.errors.RepositoryNotFoundError(repository)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unavailable)
    assert not is_plamo3_checkpoint(None)
    assert not is_plamo3_checkpoint("some/remote-repository")
    assert not is_plamo3_checkpoint(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "plamo2"}))
    assert not is_plamo3_checkpoint(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "plamo3"}))
    assert is_plamo3_checkpoint(str(tmp_path))
    downloads = []

    def download(repository, filename):
        downloads.append((repository, filename))
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert is_plamo3_checkpoint("pfnet/plamo-3-translate-2b")
    assert downloads == [("pfnet/plamo-3-translate-2b", "config.json")]
