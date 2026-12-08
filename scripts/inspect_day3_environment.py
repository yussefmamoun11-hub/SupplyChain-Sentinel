from pathlib import Path
import ast

path = Path("backend/app/main.py")
source = path.read_text(encoding="utf-8")
tree = ast.parse(source)

for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call):
                func = decorator.func
                if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                    if func.value.id in ("app", "router"):
                        method = func.attr.upper()
                        route = decorator.args[0] if decorator.args else None
                        if isinstance(route, ast.Constant):
                            print(f"{method:8} {route.value:40} -> {node.name}")
