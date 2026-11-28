"""설정 파일 읽기: 정책 사양(json), 설정(yaml).

Pi에 PyYAML이 없어도 돌도록, yaml 모듈이 없으면 이 저장소 설정 파일이 쓰는 단순한 문법
(들여쓰기 맵, '키: 값', 한 줄 리스트 [a, b], # 주석)만 읽는 작은 파서를 쓴다.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import CONFIG_DIR, MODELS_DIR


def load_policy_spec(mode: str, models_dir: Path | str = MODELS_DIR) -> dict:
  """deploy/models/<mode>.json (export_policies.py가 쓴 정책 사양)."""
  with open(Path(models_dir) / f"{mode}.json") as f:
    return json.load(f)


def load_yaml(path: Path | str) -> dict:
  try:
    import yaml  # type: ignore
  except ImportError:
    return parse_simple_yaml(Path(path).read_text())
  with open(path) as f:
    return yaml.safe_load(f)


def load_config(name: str) -> dict:
  """deploy/config/<name>.yaml"""
  return load_yaml(CONFIG_DIR / f"{name}.yaml")


def _strip_comment(line: str) -> str:
  quote = None
  for i, ch in enumerate(line):
    if quote:
      if ch == quote:
        quote = None
    elif ch in "\"'":
      quote = ch
    elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
      return line[:i]
  return line


def _scalar(s: str):
  s = s.strip()
  if s in ("", "~", "null", "None"):
    return None
  if s in ("true", "True"):
    return True
  if s in ("false", "False"):
    return False
  if len(s) >= 2 and s[0] in "\"'" and s[-1] == s[0]:
    return s[1:-1]
  if s.startswith("[") and s.endswith("]"):
    inner = s[1:-1].strip()
    return [_scalar(x) for x in inner.split(",")] if inner else []
  for conv in (lambda x: int(x, 0), float):
    try:
      return conv(s)
    except ValueError:
      pass
  return s


def parse_simple_yaml(text: str) -> dict:
  """들여쓰기 맵 + 스칼라 + 한 줄 리스트만 지원 (블록 리스트 '- ', 여러 줄 문자열, 앵커 없음)."""
  root: dict = {}
  stack: list[tuple[int, dict]] = [(-1, root)]
  for raw in text.splitlines():
    line = _strip_comment(raw).rstrip()
    if not line.strip():
      continue
    indent = len(line) - len(line.lstrip())
    key, sep, val = line.strip().partition(":")
    if not sep:
      raise ValueError(f"yaml 해석 실패 (':' 없음): {raw!r}")
    while stack[-1][0] >= indent:
      stack.pop()
    parent = stack[-1][1]
    if val.strip() == "":
      child: dict = {}
      parent[key.strip()] = child
      stack.append((indent, child))
    else:
      parent[key.strip()] = _scalar(val)
  return root


def apply_overrides(cfg: dict, items: list[str] | None) -> dict:
  """명령줄 덮어쓰기 'section.key=value' (예: machine.stood_up_hold_steps=8)."""
  for it in items or []:
    path, _, val = it.partition("=")
    keys = path.split(".")
    d = cfg
    for k in keys[:-1]:
      d = d.setdefault(k, {})
    d[keys[-1]] = _scalar(val)
  return cfg
