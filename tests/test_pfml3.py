"""PFML3 prompt tests that run without MLX."""

from types import SimpleNamespace

import pytest

from plamo_translate.servers.mlx.pfml3 import AUTO_DIRECTION, pfml3_prompt


def _message(content: str) -> SimpleNamespace:
    return SimpleNamespace(content=content)


@pytest.mark.parametrize(
    ("text", "expected_target"),
    [
        ("Have a nice day", "ja"),
        ("\u3053\u3093\u306b\u3061\u306f", "en"),
    ],
)
def test_prompt_auto_direction_output_matches_omitted_target(
    text: str, expected_target: str
) -> None:
    explicit_auto = pfml3_prompt(
        [
            _message(f"input lang={AUTO_DIRECTION}\n{text}"),
            _message(f"output lang={AUTO_DIRECTION}\n"),
        ]
    )
    omitted = pfml3_prompt(
        [
            _message(f"input lang={AUTO_DIRECTION}\n{text}"),
            _message("output\n"),
        ]
    )
    assert explicit_auto == omitted
    assert (
        f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{expected_target}<|plamo:msg|>"
        in explicit_auto
    )


def test_prompt_explicit_output_language_is_preserved() -> None:
    prompt = pfml3_prompt(
        [
            _message(f"input lang={AUTO_DIRECTION}\nHave a nice day"),
            _message("output lang=French\n"),
        ]
    )
    assert "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>fr<|plamo:msg|>" in prompt


def test_prompt_explicit_input_with_auto_direction_output() -> None:
    prompt = pfml3_prompt(
        [
            _message("input lang=Japanese\n\u3053\u3093\u306b\u3061\u306f"),
            _message(f"output lang={AUTO_DIRECTION}\n"),
        ]
    )
    assert "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>" in prompt
