# Sources of the known answers

- `operations.py` calculates every operation from its formula, with NumPy.
- `template.py` renders the conversations in `xtask/prompts/` with Jinja2.
- `chat_template.jinja` is the chat template inside the pinned Qwen3.5 model files (Apache-2.0, Copyright Alibaba Cloud), unchanged.

The results are in `testkit/expected/` and are only rebuilt on purpose:

```powershell
pip install numpy jinja2
python testkit/reference/operations.py
python testkit/reference/template.py
```
