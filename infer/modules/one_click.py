import re
from pathlib import Path


SAFE_MODEL_NAME_RE = re.compile(r"^[\w\u4e00-\u9fff.-]+$")
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".wma"}


def sanitize_model_name(name):
    name = str(name or "").strip()
    if not name:
        raise ValueError("请输入模型名称。")
    if name.startswith(".") or "/" in name or "\\" in name:
        raise ValueError("模型名称不能以点开头，也不能包含路径分隔符。")
    if not SAFE_MODEL_NAME_RE.match(name):
        raise ValueError("模型名称只能包含中文、英文、数字、下划线、中划线和点。")
    return name


def find_latest_model_weight(model_name, root):
    if not root:
        return None
    root = Path(root)
    if not root.exists():
        return None
    matches = [p for p in root.glob("*.pth") if model_name in p.stem]
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime)


def find_index_for_model(model_name, roots):
    candidates = []
    for root in roots:
        if not root:
            continue
        root_path = Path(root)
        if not root_path.exists():
            continue
        candidates.extend(
            p
            for p in root_path.rglob("*.index")
            if model_name in p.name and "trained" not in p.name
        )
    if not candidates:
        return ""
    return str(max(candidates, key=lambda p: p.stat().st_mtime))


def pick_first_audio_file(root):
    root = Path(root)
    if not root.exists():
        return None
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    return files[0] if files else None
