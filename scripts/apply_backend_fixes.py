from pathlib import Path

path = Path("backend/app/main.py")
source = path.read_text(encoding="utf-8")

old_batch = '''        if X.isna().any().any():
            raise ValueError("Missing feature values are not accepted.")
'''
new_batch = '''        if X.isna().any().any():
            raise ValueError("Missing feature values are not accepted.")
        if X.isin([float("inf"), float("-inf")]).any().any():
            raise ValueError("Feature values must be finite.")
'''

old_url = '''        "test_curves_url": "/api/v1/metrics"
'''
new_url = '''        "test_curves_url": "/api/v1/metrics/curves"
'''

if source.count(old_batch) != 1:
    raise SystemExit("STOP: Batch validation block did not match exactly once.")
if source.count(old_url) != 1:
    raise SystemExit("STOP: Visualization URL did not match exactly once.")

source = source.replace(old_batch, new_batch, 1)
source = source.replace(old_url, new_url, 1)

path.write_text(source, encoding="utf-8")
print("SUCCESS: Both targeted fixes were applied.")
