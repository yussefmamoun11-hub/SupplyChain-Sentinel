import json
from pathlib import Path

root = Path.cwd()
contract_path = root / "docs/frontend-api-contract.json"
markdown_path = root / "docs/frontend-api-contract.md"

assert contract_path.is_file(), "JSON contract missing"
assert markdown_path.is_file(), "Markdown contract missing"

contract = json.loads(contract_path.read_text(encoding="utf-8"))

features = contract["model"]["features_in_exact_required_order"]
paths = contract["openapi"]["paths"]

assert len(features) == 261, f"Expected 261 features, got {len(features)}"
assert len(set(features)) == 261, "Duplicate feature names found"
assert len(paths) == 25, f"Expected 25 paths, got {len(paths)}"

print("\n========== API ENDPOINTS ==========")
for path, methods in sorted(paths.items()):
    for method in sorted(methods):
        if method.lower() in {"get", "post", "put", "patch", "delete"}:
            print(f"{method.upper():6} {path}")

print("\n========== FEATURE SCHEMA ==========")
print("Feature count:", len(features))
print("Unique features:", len(set(features)))
print("First 5:", features[:5])
print("Last 5:", features[-5:])

print("\n========== CONTRACT FILES ==========")
print("JSON size:", contract_path.stat().st_size, "bytes")
print("Markdown size:", markdown_path.stat().st_size, "bytes")
print("\nALL CONTRACT CHECKS PASSED.")
