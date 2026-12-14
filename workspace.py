"""Workspace scanner & safe relative-path resolver for HalluProbe Demo (LLaVA-NeXT-8B).

All model and image directories are strictly confined to subdirectories inside the demo root
(absolute paths and parent traversal `..` are rejected).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
WEIGHT_EXTS = {".safetensors", ".bin", ".pt"}
TRAINER_RUN_RE = re.compile(r"^v\d+-")

try:
    from PIL import Image as PILImage
except Exception:
    PILImage = None


def resolve_path(path_str: str, demo_root: Path) -> Path:
    """Resolve a relative subdirectory strictly inside `demo_root`."""
    raw = (path_str or "").strip().replace("\\", "/")
    if not raw:
        raise ValueError("目录路径不能为空")
    if raw.startswith(("/", "~")) or re.match(r"^[A-Za-z]:", raw):
        raise ValueError("仅支持当前工作目录内的相对路径，不允许使用绝对路径")
    if any(seg == ".." for seg in raw.split("/") if seg):
        raise ValueError("目录路径不能指向或穿越上级目录（..），请使用当前工作目录内的子目录")
    root_abs = os.path.normpath(os.path.abspath(str(demo_root)))
    target_abs = os.path.normpath(os.path.join(root_abs, raw))
    if target_abs != root_abs and not target_abs.startswith(root_abs + os.sep):
        raise ValueError("目录路径超出当前工作目录范围")
    return Path(target_abs)


def to_rel_path(target: Path, demo_root: Path) -> str:
    """Format an in-workspace `target` as a POSIX relative path inside `demo_root`."""
    root_abs = os.path.normpath(os.path.abspath(str(demo_root)))
    target_abs = os.path.normpath(os.path.abspath(str(target)))
    if target_abs != root_abs and not target_abs.startswith(root_abs + os.sep):
        raise ValueError("路径必须位于当前工作目录内")
    rel = os.path.relpath(target_abs, root_abs).replace("\\", "/")
    return rel or "."


def runtime_capabilities() -> Dict[str, Any]:
    """Detect PyTorch / Transformers / PEFT / CUDA runtime readiness."""
    info: Dict[str, Any] = {
        "torch_available": False,
        "transformers_available": False,
        "peft_available": False,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "live_inference_ready": False,
        "supported_arch": "LLaVA-NeXT-8B",
    }
    try:
        import torch  # type: ignore

        info["torch_available"] = True
        info["torch_version"] = getattr(torch, "__version__", "")
        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        import transformers  # type: ignore

        info["transformers_available"] = True
        info["transformers_version"] = getattr(transformers, "__version__", "")
    except Exception:
        pass
    try:
        import peft  # noqa: F401  # type: ignore

        info["peft_available"] = True
    except Exception:
        pass
    info["live_inference_ready"] = bool(info["torch_available"] and info["transformers_available"])
    return info


def default_dirs(demo_root: Path) -> Dict[str, str]:
    """Return default in-workspace relative directories when present."""
    def pick(sub: str) -> str:
        cand = demo_root / sub
        return to_rel_path(cand, demo_root) if cand.is_dir() else ""

    return {
        "base_model_dir": pick("models/base"),
        "lora_dir": pick("models/lora"),
        "images_dir": pick("images/probe_images"),
    }


def _step_number(path: Path) -> int:
    m = re.search(r"checkpoint-(\d+)", path.name)
    return int(m.group(1)) if m else -1


def _is_llava_next_config(cfg_path: Path) -> bool:
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        mtype = str(cfg.get("model_type", "")).lower()
        archs = " ".join(str(a) for a in cfg.get("architectures", [])).lower()
        return mtype == "llava_next" or "llavanextforconditionalgeneration" in archs
    except Exception:
        return False


def _inspect_base_dir(d: Path, demo_root: Path) -> Optional[Dict[str, Any]]:
    if not d.is_dir():
        return None
    cfg_path = d / "config.json"
    if not (cfg_path.is_file() and _is_llava_next_config(cfg_path)):
        return None
    try:
        has_weights = any(f.is_file() and f.suffix.lower() in WEIGHT_EXTS for f in d.iterdir())
    except OSError:
        has_weights = False
    if not has_weights:
        return None
    rel = to_rel_path(d, demo_root)
    return {
        "id": f"base::{d.name}",
        "name": d.name,
        "path": rel,
        "resolved_path": rel,
        "mode": "full",
        "arch": "llava_next",
        "arch_label": "LLaVA-NeXT-8B 原始模型",
        "base_model": rel,
        "selected": True,
    }


def _build_lora_entry(root_dir: Path, ckpt_dir: Path, cfg_path: Path, demo_root: Path) -> Optional[Dict[str, Any]]:
    base_hint = ""
    try:
        base_hint = str(json.loads(cfg_path.read_text(encoding="utf-8")).get("base_model_name_or_path") or "")
    except Exception:
        pass
    low = base_hint.lower()
    if low and not ("llava-next" in low or "llava_next" in low or "llavanext" in low):
        return None
    return {
        "id": f"lora::{root_dir.name}",
        "name": root_dir.name,
        "path": to_rel_path(root_dir, demo_root),
        "resolved_path": to_rel_path(ckpt_dir, demo_root),
        "mode": "lora",
        "arch": "llava_next",
        "arch_label": "LLaVA-NeXT-8B LoRA",
        "base_model": "",
        "selected": True,
    }


def _inspect_lora_dir(d: Path, demo_root: Path) -> Optional[Dict[str, Any]]:
    if not d.is_dir():
        return None
    direct = d / "adapter_config.json"
    if direct.is_file():
        return _build_lora_entry(d, d, direct, demo_root)

    nested: List[Path] = []
    try:
        for child in d.iterdir():
            if not child.is_dir():
                continue
            if child.name.startswith("checkpoint-") and (child / "adapter_config.json").is_file():
                nested.append(child / "adapter_config.json")
            elif TRAINER_RUN_RE.match(child.name):
                for sub in child.iterdir():
                    if sub.is_dir() and sub.name.startswith("checkpoint-") and (sub / "adapter_config.json").is_file():
                        nested.append(sub / "adapter_config.json")
    except OSError:
        pass
    if not nested:
        return None
    nested.sort(key=lambda p: (_step_number(p.parent), p.stat().st_mtime))
    chosen = nested[-1]
    return _build_lora_entry(d, chosen.parent, chosen, demo_root)


def scan_base_model_dir(path_str: str, demo_root: Path) -> Dict[str, Any]:
    """Discover LLaVA-NeXT-8B full checkpoints inside an in-workspace directory."""
    root = resolve_path(path_str, demo_root)
    if not root.is_dir():
        raise FileNotFoundError(f"原始模型目录不存在：{path_str}")

    models: List[Dict[str, Any]] = []
    direct = _inspect_base_dir(root, demo_root)
    if direct is not None:
        models.append(direct)
    else:
        for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not child.name.startswith(".") and child.is_dir():
                entry = _inspect_base_dir(child, demo_root)
                if entry is not None:
                    models.append(entry)

    return {"path": to_rel_path(root, demo_root), "count": len(models), "models": models}


def scan_lora_dir(path_str: str, demo_root: Path) -> Dict[str, Any]:
    """Discover LLaVA-NeXT-8B LoRA adapters inside an in-workspace directory."""
    root = resolve_path(path_str, demo_root)
    if not root.is_dir():
        raise FileNotFoundError(f"LoRA 目录不存在：{path_str}")

    models: List[Dict[str, Any]] = []
    if (root / "adapter_config.json").is_file():
        entry = _build_lora_entry(root, root, root / "adapter_config.json", demo_root)
        if entry is not None:
            models.append(entry)
    else:
        for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not child.name.startswith(".") and child.is_dir():
                entry = _inspect_lora_dir(child, demo_root)
                if entry is not None:
                    models.append(entry)
        if not models:
            self_entry = _inspect_lora_dir(root, demo_root)
            if self_entry is not None:
                models.append(self_entry)

    return {"path": to_rel_path(root, demo_root), "count": len(models), "models": models}


def scan_images_dir(
    path_str: str,
    demo_root: Path,
    preview_limit: int = 12,
    include_all: bool = False,
) -> Dict[str, Any]:
    """Discover clean probe images inside an in-workspace directory."""
    root = resolve_path(path_str, demo_root)
    if not root.is_dir():
        raise FileNotFoundError(f"图像目录不存在：{path_str}")

    root_str = str(root)
    entries: List[tuple[str, str, int]] = []
    recursive = False

    with os.scandir(root_str) as it:
        for de in it:
            if de.is_file() and os.path.splitext(de.name)[1].lower() in IMAGE_EXTS:
                try:
                    sz = de.stat().st_size
                except OSError:
                    sz = 0
                entries.append((de.name, de.path, sz))

    if not entries:
        recursive = True
        root_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root_str):
            if len(Path(dirpath).parts) - root_depth > 3:
                dirnames[:] = []
                continue
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fn in filenames:
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    full_p = os.path.join(dirpath, fn)
                    rel_p = os.path.relpath(full_p, root_str).replace("\\", "/")
                    try:
                        sz = os.path.getsize(full_p)
                    except OSError:
                        sz = 0
                    entries.append((rel_p, full_p, sz))

    entries.sort(key=lambda x: x[0].lower())
    total_count = len(entries)
    out_slice = entries if include_all else entries[: max(preview_limit, 0)]

    images: List[Dict[str, Any]] = []
    for idx, (sub_rel, full_p, sz) in enumerate(out_slice):
        width = height = None
        if idx < preview_limit and PILImage is not None:
            try:
                with PILImage.open(full_p) as im:
                    width, height = im.size
            except Exception:
                pass
        images.append({
            "index": idx,
            "filename": os.path.basename(full_p),
            "path": to_rel_path(Path(full_p), demo_root),
            "sub_path": sub_rel,
            "size_bytes": sz,
            "width": width,
            "height": height,
        })

    return {
        "path": to_rel_path(root, demo_root),
        "count": total_count,
        "recursive": recursive,
        "total_bytes": sum(x[2] for x in entries),
        "preview_count": min(total_count, preview_limit),
        "images": images,
    }


def list_dirs(path_str: Optional[str], demo_root: Path) -> Dict[str, Any]:
    """List subdirectories and quick bookmarks strictly confined inside `demo_root`."""
    root_abs = Path(os.path.normpath(os.path.abspath(str(demo_root))))
    bookmarks: List[Dict[str, str]] = []
    for lbl, sub in (
        ("原始模型目录", "models/base"),
        ("LoRA 模型目录", "models/lora"),
        ("测试图像目录", "images/probe_images"),
        ("工作目录根", "."),
    ):
        cand = root_abs if sub == "." else (root_abs / sub)
        if cand.is_dir():
            bookmarks.append({"label": lbl, "path": to_rel_path(cand, root_abs)})

    target = root_abs
    if path_str and path_str.strip():
        try:
            cand = resolve_path(path_str, root_abs)
            if cand.is_dir():
                target = cand
        except Exception:
            target = root_abs

    cur_rel = to_rel_path(target, root_abs)
    parent = to_rel_path(target.parent, root_abs) if cur_rel != "." else None

    dirs: List[Dict[str, Any]] = []
    img_count = 0
    try:
        with os.scandir(str(target)) as it:
            items = sorted(it, key=lambda de: (not de.is_dir(), de.name.lower()))
        for de in items:
            if de.name.startswith("."):
                continue
            if de.is_dir():
                p = target / de.name
                tag = None
                ac = p / "adapter_config.json"
                if ac.is_file() and _build_lora_entry(p, p, ac, root_abs) is not None:
                    tag = "lora"
                elif (p / "config.json").is_file() and _is_llava_next_config(p / "config.json"):
                    tag = "base"
                dirs.append({"name": de.name, "path": to_rel_path(p, root_abs), "tag": tag})
            elif de.is_file() and os.path.splitext(de.name)[1].lower() in IMAGE_EXTS:
                img_count += 1
    except PermissionError:
        pass

    return {
        "current": cur_rel,
        "parent": parent,
        "bookmarks": bookmarks,
        "image_count_here": img_count,
        "directories": dirs,
    }
