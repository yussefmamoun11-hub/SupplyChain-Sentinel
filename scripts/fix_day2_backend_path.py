from pathlib import Path

path = Path("backend/app/main.py")
source = path.read_text(encoding="utf-8")

old = 'ROOT = Path(__file__).resolve().parents[3]'
new = 'ROOT = Path(__file__).resolve().parents[2]'

if source.count(old) != 1:
    raise RuntimeError("Expected project-root line not found exactly once.")

path.write_text(source.replace(old, new), encoding="utf-8")
print("Backend project root corrected.")
