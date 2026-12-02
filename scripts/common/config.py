"""Project configuration (config.toml) and path helpers."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.toml"


@dataclass
class Config:
    raw: dict[str, Any]
    path: Path
    data_dir: Path = field(init=False)
    output_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        paths = self.raw.get("paths", {})
        self.data_dir = _resolve_root(os.environ.get("CT2US_DATA_DIR") or paths.get("data_dir", "DATA"))
        self.output_dir = _resolve_root(os.environ.get("CT2US_OUTPUT_DIR") or paths.get("output_dir", "outputs"))

    # ---- generic accessors -------------------------------------------------
    def section(self, name: str) -> dict[str, Any]:
        return self.raw.get(name, {})

    def data_path(self, rel: str | os.PathLike) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.data_dir / p

    def out(self, *parts: str, mkdir: bool = True) -> Path:
        """Path inside outputs/. Creates the parent folder of a file / the folder itself."""
        p = self.output_dir.joinpath(*parts)
        if mkdir:
            (p.parent if p.suffix else p).mkdir(parents=True, exist_ok=True)
        return p

    # ---- cameras / boards / sessions ---------------------------------------
    @property
    def cameras(self) -> dict[str, dict[str, Any]]:
        return self.raw.get("cameras", {})

    def camera(self, name: str) -> dict[str, Any]:
        if name not in self.cameras:
            raise SystemExit(f"Unknown camera '{name}'. Known: {', '.join(self.cameras)}")
        return self.cameras[name]

    @property
    def boards(self) -> dict[str, dict[str, Any]]:
        return self.raw.get("boards", {})

    def board(self, name: str) -> dict[str, Any]:
        if name not in self.boards:
            raise SystemExit(f"Unknown board '{name}'. Known: {', '.join(self.boards)}")
        return dict(self.boards[name], name=name)

    @property
    def sessions(self) -> dict[str, dict[str, Any]]:
        return self.raw.get("sessions", {})

    def session(self, name: str) -> dict[str, Any]:
        if name not in self.sessions:
            raise SystemExit(f"Unknown session '{name}'. Known: {', '.join(self.sessions)}")
        return self.sessions[name]

    def session_names(self, name: str | None, all_: bool = False) -> list[str]:
        """'all' means [paths].active_sessions when defined, otherwise every session."""
        if all_ or name in (None, "all"):
            active = self.raw.get("paths", {}).get("active_sessions")
            return [s for s in self.sessions if not active or s in active]
        return [name]


def _resolve_root(p: str | os.PathLike) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return Config(raw=raw, path=path)


def add_config_arg(parser) -> None:
    parser.add_argument("--config", default=None, help=f"config file (default: {DEFAULT_CONFIG.name} in the repo root)")
