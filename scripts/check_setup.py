import os
import sys

from anthropic import Anthropic

from researchmate.config import load_config


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is missing. Copy .env.example to .env and fill it in.")
        return 1
    client = Anthropic()
    models = load_config()["models"]
    for role, model in models.items():
        resp = client.messages.create(
            model=model,
            max_tokens=30,
            messages=[{"role": "user", "content": "Reply with the single word: ready"}],
        )
        text = resp.content[0].text.strip()
        u = resp.usage
        print(f"[{role}] {model}: {text!r}  (in={u.input_tokens}, out={u.output_tokens})")
    print("Setup OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
