"""Verify a candidate without reading or printing any reference content."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

NORMALIZATION = {"pipeline.py":{"function":"normalize","source_sha256":"7ff1c8a5f4c6a4143a18ed7b9e8ab35e80423383faf43d983f448f7d423427ab","ast_sha256":"6743e03c4d9e0422f1dc70314a5472f808bda2cef67c33262a944920a1f659ed"},"prepare.py":{"function":"norm","source_sha256":"a9c1d15be8cb0c48fd1fc9e7ed0c6918773f0dbc444ed477be7f44fd8144e285","ast_sha256":"312ebc39063db270bf8a221691abec8797f60f3b81a466939663c2bad85427df"}}

ALLOWED_ROOT = {"README.md", "THIRD-PARTY.md", "requirements.txt", "metrics-summary.json", "config.py", "prepare.py", "audio.py", "pipeline.py", "run.py", "classify.py", "calibrate.py", "training_resources.py", "measure.py", "summarize.py", "make_report.py", "model_card.md", "Model_BPMN.md", "Model_retrain_BPMN.md", "DEVELOPMENT.md", "pyproject.toml", ".pre-commit-config.yaml", ".gitignore"}
ALLOWED_TOOLS = {"pii_filter.py", "fetch_inputs.py", "check_package.py", "audit_audio.py", "control.py", "recount_predictions.py", "test_contract.py", "test_resume.py", "report_speech_quality.py"}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inventory(root):
    files = {}
    for path in root.rglob("*"):
        if {".git", "__pycache__"} & set(path.relative_to(root).parts):
            continue
        if path.is_symlink():
            raise ValueError("Symlink forbidden: "+path.relative_to(root).as_posix())
        if path.is_file():
            name = path.relative_to(root).as_posix()
            valid = name in ALLOWED_ROOT or name == "PUBLISH-MANIFEST.txt" or name == "tests/test_package.py" or (path.parent == root/"tools" and path.name in ALLOWED_TOOLS)
            if not valid:
                raise ValueError("File outside allowlist: "+name)
            files[name] = path
    return files

def write_manifest(root):
    files = inventory(root)
    (root/"PUBLISH-MANIFEST.txt").write_text("".join(digest(path)+"  "+name+"\n" for name, path in sorted(files.items()) if name != "PUBLISH-MANIFEST.txt"))

def check(root, references=()):
    root = Path(root).resolve()
    files = inventory(root)
    manifest = root/"PUBLISH-MANIFEST.txt"
    entries = {}
    for line in manifest.read_text().splitlines():
        sha, name = line.split("  ", 1)
        if name in entries or name == "PUBLISH-MANIFEST.txt" or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid manifest entry")
        entries[name] = sha
    if set(files) != set(entries)|{"PUBLISH-MANIFEST.txt"}:
        raise ValueError("Manifest inventory differs from candidate")
    for name, sha in entries.items():
        if digest(files[name]) != sha:
            raise ValueError("Manifest SHA mismatch: "+name)
    absolute = re.compile("/"+r"(?:Users|home|opt|usr|private|var|tmp|Volumes)/|~"+"/|(?<![A-Za-z0-9])[A-Z]:"+r"[\\/]|"+"Dan"+"VM|Ku"+"buntu", re.I)
    patterns = {
        "key": re.compile("sk"+r"-[A-Za-z0-9_-]{20,}|gh"+"p_"+r"[A-Za-z0-9]{20,}|AK"+"IA"+r"[A-Z0-9]{16}"),
        "email": re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
        "phone": re.compile(r"(?<![A-Za-z0-9.])(?:\+[0-9]{10,15}|[78][0-9]{10})(?![A-Za-z0-9.])"),
        "password": re.compile(r"(?i)(?:password|api_key|access_token)\s*[:=]\s*['\"][^'\"]{8,}['\"]")
    }
    bodies = {name: path.read_text() for name, path in files.items()}
    for name, body in bodies.items():
        if absolute.search(body):
            raise ValueError("Absolute path or host label: "+name)
        for kind, pattern in patterns.items():
            if pattern.search(body):
                raise ValueError("Secret/contact pattern "+kind+": "+name)
    literals = {}
    normalization_slots = []
    for name, body in bodies.items():
        values = {line.strip() for line in body.splitlines()}
        if name.endswith(".py"):
            tree = ast.parse(body)
            excluded_nodes = set()
            if name in NORMALIZATION:
                expected = NORMALIZATION[name]
                functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == expected["function"]]
                if len(functions) != 1:
                    raise ValueError("Normalization function missing: "+name)
                function = functions[0]
                source_sha = hashlib.sha256(ast.get_source_segment(body, function).encode()).hexdigest()
                ast_sha = hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest()
                if source_sha != expected["source_sha256"] or ast_sha != expected["ast_sha256"]:
                    raise ValueError("Normalization implementation changed: "+name)
                for node in ast.walk(function):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "replace" and len(node.args) == 2 and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args) and tuple(a.value for a in node.args) == (chr(0x451), chr(0x435)):
                        for argument in node.args:
                            excluded_nodes.add(id(argument))
                            normalization_slots.append({"file": name, "line": argument.lineno, "column": argument.col_offset, "value": argument.value, "reason": "explicit lead exception: unchanged normalization replace; source bytes and AST match accepted experiment", "source_sha256": source_sha, "ast_sha256": ast_sha})
            values.update(node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in excluded_nodes)
        elif name.endswith(".json"):
            def strings(value):
                if isinstance(value, str):
                    yield value
                elif isinstance(value, dict):
                    for key, item in value.items():
                        yield key
                        yield from strings(item)
                elif isinstance(value, list):
                    for item in value:
                        yield from strings(item)
            values.update(strings(json.loads(body)))
        literals[name] = values
    ref_count = short_count = 0
    short_unique = set()
    for reference in references:
        with Path(reference).open() as source:
            for line in source:
                row = json.loads(line)
                values = [row[key] for key in ("text", "transcript") if isinstance(row.get(key), str) and row[key].strip()]
                for value in values:
                    ref_count += 1
                    if len(value) < 8:
                        short_count += 1
                        short_unique.add(value)
                    for name, body in bodies.items():
                        found = value in body if len(value) >= 8 else value in literals[name]
                        if found:
                            raise ValueError("Reference text found in "+name+"; value SHA "+hashlib.sha256(value.encode()).hexdigest())
    return {"pass": True, "files": len(files), "manifest_entries": len(entries), "bytes": sum(path.stat().st_size for path in files.values()), "manifest_sha256": digest(manifest), "reference_values_checked": ref_count, "short_reference_occurrences": short_count, "short_reference_unique": len(short_unique), "normalization_exceptions": [item for item in normalization_slots if item["value"] in short_unique], "reference_method": "length >=8: strict substring; length <8: whole line or decoded string literal; explicit lead clarification", "absolute_paths": 0, "secret_contact_patterns": 0, "reference_text_matches": 0}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--reference", type=Path, action="append", default=[])
    args = parser.parse_args()
    try:
        if args.write_manifest:
            write_manifest(args.root.resolve())
        print(json.dumps(check(args.root, args.reference), indent=2))
    except (ValueError, OSError) as error:
        parser.exit(1, "Pre-publish check failed: "+str(error)+"\n")
