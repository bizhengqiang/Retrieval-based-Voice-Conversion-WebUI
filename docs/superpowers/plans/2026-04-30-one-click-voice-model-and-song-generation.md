# 一键声音模型训练与歌曲生成 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有 Gradio WebUI 中新增 `一键生成` 页签，让普通用户可以一键训练声音模型，并一键上传歌曲生成混音成品。

**Architecture:** 在 `infer-web.py` 内增加一层轻量编排，复用现有 `train1key()`、`uvr()`、`VC.get_vc()` 和 `VC.vc_single()`。新增辅助函数负责模型命名校验、上传音频准备、模型/索引查找、UVR 结果选择和最终混音，尽量不改动核心训练与推理管线。

**Tech Stack:** Python、Gradio 3.34、ffmpeg-python、SciPy wavfile、现有 RVC/UVR/Faiss 训练和推理模块。

---

## 文件结构

- Create: `infer/modules/one_click.py`
  - 放置不依赖 Torch/Gradio 的轻量 helper：模型名称校验、模型权重查找、索引查找、音频文件选择。
- Modify: `infer-web.py`
  - 新增一键训练/生成辅助函数。
  - 新增 `一键生成` Gradio 页签。
  - 复用现有全局 `config`、`vc`、`uvr5_names`、`names`、`index_paths`。
- Create: `tests/test_one_click_helpers.py`
  - 覆盖纯函数：模型名称校验、产物查找、UVR 输出选择。
- Existing spec: `docs/superpowers/specs/2026-04-30-one-click-voice-model-and-song-generation-design.md`

## Task 1: Helper Tests

**Files:**
- Create: `tests/test_one_click_helpers.py`
- Create: `infer/modules/one_click.py`

- [ ] **Step 1: Write failing tests for pure helper behavior**

```python
from pathlib import Path

import pytest

from infer.modules.one_click import (
    find_index_for_model,
    find_latest_model_weight,
    pick_first_audio_file,
    sanitize_model_name,
)


def test_sanitize_model_name_accepts_common_names():
    assert sanitize_model_name("my_voice-01") == "my_voice-01"
    assert sanitize_model_name(" 用户声音 ") == "用户声音"


def test_sanitize_model_name_rejects_unsafe_names():
    for value in ["", "../escape", "a/b", "a\\b", ".hidden", "name?bad"]:
        with pytest.raises(ValueError):
            sanitize_model_name(value)


def test_find_latest_model_weight_prefers_matching_newest(tmp_path):
    root = tmp_path / "weights"
    root.mkdir()
    old = root / "alice_old.pth"
    new = root / "alice_new.pth"
    other = root / "bob.pth"
    old.write_text("old")
    new.write_text("new")
    other.write_text("other")
    old.touch()
    new.touch()
    assert find_latest_model_weight("alice", root) == new


def test_pick_first_audio_file_ignores_non_audio(tmp_path):
    root = tmp_path / "vocal"
    root.mkdir()
    (root / "note.txt").write_text("ignore")
    wav = root / "song_vocals.wav"
    wav.write_text("audio")
    assert pick_first_audio_file(root) == wav
```

- [ ] **Step 2: Run tests and verify they fail before implementation**

Run: `python -m pytest tests/test_one_click_helpers.py -v`

Expected: FAIL because `infer.modules.one_click` is not defined yet.

## Task 2: Pure Helpers

**Files:**
- Create: `infer/modules/one_click.py`
- Test: `tests/test_one_click_helpers.py`

- [ ] **Step 1: Add helper imports and constants near existing globals**

```python
import re
import time
from pathlib import Path
from scipy.io import wavfile
```

```python
ONE_CLICK_DATASET_ROOT = Path("logs/one_click_datasets")
ONE_CLICK_OUTPUT_ROOT = Path(tmp) / "one_click"
SAFE_MODEL_NAME_RE = re.compile(r"^[\w\u4e00-\u9fff.-]+$")
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".wma"}
```

- [ ] **Step 2: Implement pure helpers**

```python
def sanitize_model_name(name):
    name = str(name or "").strip()
    if not name:
        raise ValueError("请输入模型名称。")
    if name.startswith(".") or "/" in name or "\\" in name:
        raise ValueError("模型名称不能以点开头，也不能包含路径分隔符。")
    if not SAFE_MODEL_NAME_RE.match(name):
        raise ValueError("模型名称只能包含中文、英文、数字、下划线、中划线和点。")
    return name


def find_latest_model_weight(model_name, root=None):
    root = Path(root or weight_root)
    if not root.exists():
        return None
    matches = [p for p in root.glob("*.pth") if model_name in p.stem]
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime)


def find_index_for_model(model_name, roots=None):
    roots = roots or [index_root, outside_index_root]
    candidates = []
    for root in roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        candidates.extend(
            p for p in root_path.rglob("*.index")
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
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    return files[0] if files else None
```

- [ ] **Step 3: Run helper tests**

Run: `python -m pytest tests/test_one_click_helpers.py -v`

Expected: PASS for helper tests.

## Task 3: Training And Mixing Helpers

**Files:**
- Modify: `infer-web.py`

- [ ] **Step 1: Add audio preparation and mixing helpers**

```python
def prepare_one_click_training_audio(uploaded_audio, model_name):
    if uploaded_audio is None:
        raise ValueError("请上传一段自己的声音音频。")
    dataset_dir = ONE_CLICK_DATASET_ROOT / model_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    source_path = Path(uploaded_audio)
    output_path = dataset_dir / "voice.wav"
    cmd = (
        'ffmpeg -y -i "%s" -vn -acodec pcm_s16le -ac 1 -ar 40000 "%s"'
        % (source_path, output_path)
    )
    logger.info("Execute: " + cmd)
    p = Popen(cmd, shell=True, cwd=now_dir)
    p.wait()
    if not output_path.exists():
        raise RuntimeError("训练音频转换失败，请确认已安装 ffmpeg。")
    return str(dataset_dir)


def mix_vocal_with_instrumental(vocal_path, instrumental_path, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = (
        'ffmpeg -y -i "%s" -i "%s" '
        '-filter_complex "[0:a][1:a]amix=inputs=2:duration=longest:dropout_transition=0" '
        '-acodec pcm_s16le "%s"'
        % (vocal_path, instrumental_path, output_path)
    )
    logger.info("Execute: " + cmd)
    p = Popen(cmd, shell=True, cwd=now_dir)
    p.wait()
    if not output_path.exists():
        raise RuntimeError("混音失败，请确认伴奏和转换后人声文件有效。")
    return str(output_path)
```

- [ ] **Step 2: Add status formatting helper**

```python
def append_status(statuses, message):
    statuses.append(message)
    return "\n".join(statuses)
```

## Task 4: One-Click Training Wrapper

**Files:**
- Modify: `infer-web.py`

- [ ] **Step 1: Implement `one_click_train_model()`**

```python
def one_click_train_model(model_name, uploaded_audio):
    statuses = []
    try:
        safe_name = sanitize_model_name(model_name)
        yield append_status(statuses, "正在校验输入...")
        if find_latest_model_weight(safe_name) is not None:
            yield append_status(statuses, "已存在同名模型，请换一个模型名称。")
            return
        trainset_dir = prepare_one_click_training_audio(uploaded_audio, safe_name)
        yield append_status(statuses, "训练音频已准备完成。")
        for info in train1key(
            safe_name,
            "40k",
            True,
            trainset_dir,
            0,
            max(1, min(config.n_cpu, 4)),
            "rmvpe",
            5,
            20,
            default_batch_size,
            i18n("是"),
            "assets/pretrained_v2/f0G40k.pth",
            "assets/pretrained_v2/f0D40k.pth",
            gpus,
            i18n("否"),
            i18n("是"),
            "v2",
            gpus if gpus else "-",
        ):
            yield append_status(statuses, info)
        yield append_status(statuses, "模型训练完成，请在下方生成歌曲区域刷新/选择模型。")
    except Exception as exc:
        logger.warning(traceback.format_exc())
        yield append_status(statuses, "训练失败：%s" % exc)
```

## Task 5: One-Click Song Generation Wrapper

**Files:**
- Modify: `infer-web.py`

- [ ] **Step 1: Implement `one_click_generate_song()`**

```python
def one_click_generate_song(song_audio, selected_model):
    statuses = []
    try:
        if song_audio is None:
            raise ValueError("请上传一首歌曲。")
        if not selected_model:
            raise ValueError("请选择一个声音模型。")
        run_dir = ONE_CLICK_OUTPUT_ROOT / str(int(time.time()))
        vocal_dir = run_dir / "vocals"
        instrumental_dir = run_dir / "instrumentals"
        converted_dir = run_dir / "converted"
        for path in [vocal_dir, instrumental_dir, converted_dir]:
            path.mkdir(parents=True, exist_ok=True)
        yield append_status(statuses, "正在分离人声和伴奏...")
        model_name = uvr5_names[0] if uvr5_names else ""
        if not model_name:
            raise RuntimeError("未找到 UVR 模型，请先下载 UVR 权重。")
        for info in uvr(model_name, "", str(vocal_dir), [song_audio], str(instrumental_dir), 10, "wav"):
            yield append_status(statuses, info)
        vocal_path = pick_first_audio_file(vocal_dir)
        instrumental_path = pick_first_audio_file(instrumental_dir)
        if vocal_path is None or instrumental_path is None:
            raise RuntimeError("人声或伴奏分离结果不存在。")
        yield append_status(statuses, "正在加载声音模型并转换人声...")
        vc.get_vc(selected_model)
        index_path = find_index_for_model(Path(selected_model).stem)
        info, audio_opt = vc.vc_single(
            0,
            str(vocal_path),
            0,
            None,
            "rmvpe",
            index_path,
            None,
            0.66,
            3,
            0,
            1,
            0.33,
        )
        yield append_status(statuses, info)
        if audio_opt is None or audio_opt[0] is None:
            raise RuntimeError("人声转换失败。")
        converted_path = converted_dir / "converted_vocal.wav"
        wavfile.write(str(converted_path), audio_opt[0], audio_opt[1])
        yield append_status(statuses, "正在混音生成最终歌曲...")
        final_path = mix_vocal_with_instrumental(
            converted_path,
            instrumental_path,
            run_dir / "final_mix.wav",
        )
        yield append_status(statuses, "生成完成。")
        yield "\n".join(statuses), final_path
    except Exception as exc:
        logger.warning(traceback.format_exc())
        yield append_status(statuses, "生成失败：%s" % exc), None
```

## Task 6: Gradio UI

**Files:**
- Modify: `infer-web.py`

- [ ] **Step 1: Add `一键生成` tab before the existing expert tabs**

```python
        with gr.TabItem(i18n("一键生成")):
            gr.Markdown(i18n("面向普通用户的一键流程：先创建声音模型，再上传歌曲生成成品。请只上传自己拥有权利或已获得授权的声音。"))
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### " + i18n("创建我的声音模型"))
                    one_click_model_name = gr.Textbox(label=i18n("模型名称"), placeholder="例如：我的声音")
                    one_click_voice_audio = gr.Audio(label=i18n("上传一段自己的声音音频"), type="filepath")
                    one_click_train_button = gr.Button(i18n("开始一键训练"), variant="primary")
                    one_click_train_status = gr.Textbox(label=i18n("训练进度"), lines=10)
                with gr.Column():
                    gr.Markdown("### " + i18n("生成我的歌曲"))
                    one_click_song_audio = gr.Audio(label=i18n("上传歌曲"), type="filepath")
                    one_click_model = gr.Dropdown(label=i18n("选择声音模型"), choices=sorted(names))
                    one_click_refresh = gr.Button(i18n("刷新模型列表"))
                    one_click_generate_button = gr.Button(i18n("开始一键生成"), variant="primary")
                    one_click_generate_status = gr.Textbox(label=i18n("生成进度"), lines=10)
                    one_click_output = gr.Audio(label=i18n("最终歌曲"), type="filepath")
            one_click_train_button.click(
                one_click_train_model,
                [one_click_model_name, one_click_voice_audio],
                one_click_train_status,
                api_name="one_click_train_model",
            )
            one_click_refresh.click(
                lambda: change_choices()[0],
                inputs=[],
                outputs=[one_click_model],
            )
            one_click_generate_button.click(
                one_click_generate_song,
                [one_click_song_audio, one_click_model],
                [one_click_generate_status, one_click_output],
                api_name="one_click_generate_song",
            )
```

## Task 7: Verification

**Files:**
- Modify: `infer-web.py`
- Test: `tests/test_one_click_helpers.py`

- [ ] **Step 1: Run helper tests**

Run: `python -m pytest tests/test_one_click_helpers.py -v`

Expected: helper tests pass, or report missing local dependency if pytest is unavailable.

- [ ] **Step 2: Run Python compile check**

Run: `python -m py_compile infer-web.py`

Expected: no syntax errors.

- [ ] **Step 3: Run linter diagnostics in Cursor**

Use ReadLints on `infer-web.py` and `tests/test_one_click_helpers.py`.

Expected: no newly introduced syntax/name errors.

