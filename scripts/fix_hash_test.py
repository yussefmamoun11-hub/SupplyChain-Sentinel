from pathlib import Path

path = Path("tests/test_day1_integrity.py")
source = path.read_text(encoding="utf-8")

old = 'assert sha256(path) == expected_hash, f"Raw file changed: {filename}"'
new = 'assert sha256(path).upper() == expected_hash.upper(), f"Raw file changed: {filename}"'

if source.count(old) != 1:
    raise RuntimeError("Expected hash assertion not found exactly once.")

path.write_text(source.replace(old, new), encoding="utf-8")
print("Hash comparison fixed (case-insensitive).")
