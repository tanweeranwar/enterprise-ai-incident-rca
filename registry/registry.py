from pathlib import Path
from typing import Any
import yaml
from jinja2 import Environment, StrictUndefined

class PromptRegistry:
    """Loads versioned YAML prompt artifacts and renders their templates."""
    def __init__(self, prompts_dir: str | Path = "registry/prompts"):
        self.prompts_dir = Path(prompts_dir)
        self.jinja = Environment(undefined=StrictUndefined, autoescape=False)

    def list(self) -> list[dict[str, Any]]:
        entries = []
        for path in sorted(self.prompts_dir.glob("*.yaml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            entries.append({"id": data["id"], "version": data["version"], "path": str(path)})
        return entries

    def get(self, prompt_id: str, version: str | None = None) -> dict[str, Any]:
        matches = []
        for path in self.prompts_dir.glob("*.yaml"):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if data.get("id") == prompt_id and (version is None or data.get("version") == version):
                matches.append(data)
        if not matches:
            raise KeyError(f"Prompt not found: {prompt_id}@{version or 'default'}")
        if version is None and len(matches) > 1:
            # Prefer explicitly marked default_version, otherwise highest lexical semver.
            defaults = [x for x in matches if x.get("default_version")]
            return defaults[0] if defaults else sorted(matches, key=lambda x: tuple(map(int, x["version"].split("."))))[-1]
        return matches[0]

    def render(self, prompt_id: str, variables: dict[str, Any], version: str | None = None) -> str:
        entry = self.get(prompt_id, version)
        template = self.jinja.from_string(entry["template"])
        return template.render(**variables)

if __name__ == "__main__":
    registry = PromptRegistry()
    for item in registry.list():
        print(f'{item["id"]}@{item["version"]}')
