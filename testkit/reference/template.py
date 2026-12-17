"""Renders the test conversations with Jinja2, the original implementation of
the template language, set up as Hugging Face Transformers does."""

import json
import pathlib

from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = pathlib.Path(__file__).parent
PROMPTS = HERE.parent.parent / "xtask" / "prompts" / "conversations"
OUT = HERE.parent / "expected" / "conversations"


def raise_exception(message):
    raise ValueError(message)


env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals["raise_exception"] = raise_exception
template = env.from_string((HERE / "chat_template.jinja").read_text(encoding="utf8"))
OUT.mkdir(parents=True, exist_ok=True)
for path in sorted(PROMPTS.glob("*.json")):
    messages = json.loads(path.read_text(encoding="utf8"))
    for thinking in (False, True):
        text = template.render(messages=messages, add_generation_prompt=True, enable_thinking=thinking)
        name = f"{path.stem}.{'thinking' if thinking else 'plain'}.txt"
        (OUT / name).write_bytes(text.encode("utf8"))
        print(name, len(text))
