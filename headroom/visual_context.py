"""Image-first visual context compression for Headroom pipeline payloads.

This extension is intentionally raw-backed: every rendered image has the exact
source text persisted next to it so a model/tool can fall back to bytes when it
needs precise spelling, IDs, URLs, hashes, or diffs.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import textwrap
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from headroom import paths
from headroom.pipeline import PipelineEvent, PipelineStage

log = logging.getLogger(__name__)

_DEFAULT_MIN_CHARS = 2_000
_DEFAULT_MAX_PAGES_PER_UNIT = 4
_DEFAULT_WIDTH = 1600
_DEFAULT_HEIGHT = 2200
_DEFAULT_FONT_SIZE = 24
_DEFAULT_DETAIL = "high"

_URL_RE = re.compile(r"https?://[^\s)\]}>'\"]+")
_HASH_RE = re.compile(r"\b[a-fA-F0-9]{32,128}\b")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_PATH_LINE_RE = re.compile(r"(?:^|\s)([/~]?[\w.\-]+(?:/[\w.\-]+)+(?::\d+(?::\d+)?)?)")
_ID_RE = re.compile(r"\b(?:req|call|msg|run|file|thread|trace|span|sha|commit)[_-][A-Za-z0-9_.:-]{6,}\b")
_NUMBER_RE = re.compile(r"\b\d{4,}(?:\.\d+)?\b")


@dataclass(frozen=True)
class VisualContextArtifact:
    """A raw-backed rendered context artifact."""

    artifact_id: str
    sha256: str
    raw_path: Path
    image_paths: list[Path]
    image_data_urls: list[str]
    original_chars: int
    exact_anchors: list[str]
    truncated: bool


@dataclass(frozen=True)
class VisualContextConfig:
    """Runtime knobs for visual context compression."""

    enabled: bool = False
    min_chars: int = _DEFAULT_MIN_CHARS
    max_pages_per_unit: int = _DEFAULT_MAX_PAGES_PER_UNIT
    detail: str = _DEFAULT_DETAIL
    width: int = _DEFAULT_WIDTH
    height: int = _DEFAULT_HEIGHT
    font_size: int = _DEFAULT_FONT_SIZE
    workspace_dir: Path | None = None
    stages: tuple[PipelineStage, ...] = (PipelineStage.INPUT_COMPRESSED,)


class VisualContextExtension:
    """Render long post-compression text units as images.

    The extension runs after Headroom's existing text compressors by default
    (``INPUT_COMPRESSED``). It keeps exact source text on disk and replaces the
    provider payload with a short marker plus one or more image blocks.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        min_chars: int = _DEFAULT_MIN_CHARS,
        max_pages_per_unit: int = _DEFAULT_MAX_PAGES_PER_UNIT,
        detail: str = _DEFAULT_DETAIL,
        width: int = _DEFAULT_WIDTH,
        height: int = _DEFAULT_HEIGHT,
        font_size: int = _DEFAULT_FONT_SIZE,
        workspace_dir: str | os.PathLike[str] | Path | None = None,
        stages: tuple[PipelineStage, ...] | None = None,
    ) -> None:
        self.config = VisualContextConfig(
            enabled=enabled,
            min_chars=max(1, int(min_chars)),
            max_pages_per_unit=max(1, int(max_pages_per_unit)),
            detail=detail,
            width=max(512, int(width)),
            height=max(512, int(height)),
            font_size=max(10, int(font_size)),
            workspace_dir=Path(workspace_dir).expanduser() if workspace_dir else None,
            stages=stages or (PipelineStage.INPUT_COMPRESSED,),
        )

    @classmethod
    def from_config(cls, config: Any) -> VisualContextExtension:
        """Build from a ProxyConfig-like object."""

        return cls(
            enabled=bool(getattr(config, "visual_context_enabled", False)),
            min_chars=int(getattr(config, "visual_context_min_chars", _DEFAULT_MIN_CHARS)),
            max_pages_per_unit=int(
                getattr(config, "visual_context_max_pages_per_unit", _DEFAULT_MAX_PAGES_PER_UNIT)
            ),
            detail=str(getattr(config, "visual_context_detail", _DEFAULT_DETAIL)),
            workspace_dir=getattr(config, "visual_context_workspace_dir", None) or None,
        )

    def on_pipeline_event(self, event: PipelineEvent) -> PipelineEvent | None:
        if not self.config.enabled or event.stage not in self.config.stages:
            return event
        if paths.process_is_stateless():
            log.debug("visual context skipped: stateless mode forbids raw-backed writes")
            return event

        changed = False
        if event.payload is not None and event.metadata.get("api_style") == "responses":
            changed = self._rewrite_responses_payload(event.payload) or changed
        if event.messages is not None:
            new_messages, messages_changed = self._rewrite_chat_messages(event.messages)
            if messages_changed:
                event.messages = new_messages
                changed = True

        if changed:
            markers = event.metadata.setdefault("transforms_applied", [])
            if isinstance(markers, list) and "visual_context:image" not in markers:
                markers.append("visual_context:image")
        return event

    # ------------------------------------------------------------------
    # Responses API rewriting
    # ------------------------------------------------------------------

    def _rewrite_responses_payload(self, payload: dict[str, Any]) -> bool:
        input_items = payload.get("input")
        if isinstance(input_items, str):
            artifact = self._artifact_for_text(input_items)
            if artifact is None:
                return False
            payload["input"] = [self._responses_image_message(artifact)]
            return True
        if not isinstance(input_items, list):
            return False

        changed = False
        rewritten: list[Any] = []
        pending_image_messages: list[dict[str, Any]] = []
        for item in input_items:
            if not isinstance(item, dict):
                rewritten.append(item)
                continue

            if item.get("type") == "function_call_output" and isinstance(item.get("output"), str):
                artifact = self._artifact_for_text(item["output"])
                if artifact is None:
                    rewritten.append(item)
                    continue
                rewritten_item = dict(item)
                rewritten_item["output"] = self._marker_text(artifact)
                rewritten.append(rewritten_item)
                pending_image_messages.append(self._responses_image_message(artifact))
                changed = True
                continue

            if item.get("type") == "message":
                rewritten_item, item_changed = self._rewrite_responses_message_item(item)
                rewritten.append(rewritten_item)
                changed = changed or item_changed
                continue

            rewritten.append(item)

        if changed:
            if pending_image_messages:
                rewritten.extend(pending_image_messages)
            payload["input"] = rewritten
        return changed

    def _rewrite_responses_message_item(self, item: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        role = str(item.get("role") or "")
        if role in {"system", "developer"}:
            return item, False
        content = item.get("content")
        if isinstance(content, str):
            artifact = self._artifact_for_text(content)
            if artifact is None:
                return item, False
            rewritten = dict(item)
            rewritten["content"] = self._responses_content_blocks(artifact)
            return rewritten, True
        if not isinstance(content, list):
            return item, False

        changed = False
        new_content: list[Any] = []
        for block in content:
            text = self._responses_text_from_block(block)
            if text is None:
                new_content.append(block)
                continue
            artifact = self._artifact_for_text(text)
            if artifact is None:
                new_content.append(block)
                continue
            new_content.extend(self._responses_content_blocks(artifact))
            changed = True

        if not changed:
            return item, False
        rewritten = dict(item)
        rewritten["content"] = new_content
        return rewritten, True

    @staticmethod
    def _responses_text_from_block(block: Any) -> str | None:
        if isinstance(block, str):
            return block
        if not isinstance(block, dict):
            return None
        block_type = block.get("type")
        if block_type in {"input_text", "output_text", "text"} and isinstance(block.get("text"), str):
            return block["text"]
        return None

    def _responses_image_message(self, artifact: VisualContextArtifact) -> dict[str, Any]:
        return {
            "type": "message",
            "role": "user",
            "content": self._responses_content_blocks(artifact),
        }

    def _responses_content_blocks(self, artifact: VisualContextArtifact) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = [{"type": "input_text", "text": self._marker_text(artifact)}]
        for data_url in artifact.image_data_urls:
            blocks.append(
                {
                    "type": "input_image",
                    "image_url": data_url,
                    "detail": self.config.detail,
                }
            )
        return blocks

    # ------------------------------------------------------------------
    # Chat Completions rewriting
    # ------------------------------------------------------------------

    def _rewrite_chat_messages(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        changed = False
        rewritten_messages: list[dict[str, Any]] = []
        pending_image_messages: list[dict[str, Any]] = []

        for message in messages:
            role = str(message.get("role") or "")
            if role in {"system", "developer"}:
                rewritten_messages.append(message)
                continue

            content = message.get("content")
            if isinstance(content, str):
                artifact = self._artifact_for_text(content)
                if artifact is None:
                    rewritten_messages.append(message)
                    continue
                if role == "user":
                    rewritten = dict(message)
                    rewritten["content"] = self._chat_content_blocks(artifact)
                    rewritten_messages.append(rewritten)
                else:
                    rewritten = dict(message)
                    rewritten["content"] = self._marker_text(artifact)
                    rewritten_messages.append(rewritten)
                    pending_image_messages.append(
                        {"role": "user", "content": self._chat_content_blocks(artifact)}
                    )
                changed = True
                continue

            if isinstance(content, list):
                new_content, content_changed = self._rewrite_chat_content_blocks(content)
                if content_changed:
                    rewritten = dict(message)
                    rewritten["content"] = new_content
                    rewritten_messages.append(rewritten)
                    changed = True
                else:
                    rewritten_messages.append(message)
                continue

            rewritten_messages.append(message)

        if pending_image_messages:
            rewritten_messages.extend(pending_image_messages)

        return rewritten_messages, changed

    def _rewrite_chat_content_blocks(self, content: list[Any]) -> tuple[list[Any], bool]:
        changed = False
        new_content: list[Any] = []
        for block in content:
            text = None
            if isinstance(block, str):
                text = block
            elif isinstance(block, dict) and block.get("type") == "text" and isinstance(
                block.get("text"), str
            ):
                text = block["text"]
            if text is None:
                new_content.append(block)
                continue
            artifact = self._artifact_for_text(text)
            if artifact is None:
                new_content.append(block)
                continue
            new_content.extend(self._chat_content_blocks(artifact))
            changed = True
        return new_content, changed

    def _chat_content_blocks(self, artifact: VisualContextArtifact) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = [{"type": "text", "text": self._marker_text(artifact)}]
        for data_url in artifact.image_data_urls:
            blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": data_url, "detail": self.config.detail},
                }
            )
        return blocks

    # ------------------------------------------------------------------
    # Artifact rendering and persistence
    # ------------------------------------------------------------------

    def _artifact_for_text(self, text: str) -> VisualContextArtifact | None:
        if len(text) < self.config.min_chars:
            return None
        if "[visual_context artifact=" in text:
            return None
        try:
            return self._render_text_artifact(text)
        except Exception as exc:  # noqa: BLE001 - visual context must fail open
            log.warning("visual context render failed: %s: %s", type(exc).__name__, exc)
            return None

    def _render_text_artifact(self, text: str) -> VisualContextArtifact:
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError("Pillow is required for visual context rendering") from exc

        sha = hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()
        artifact_id = sha[:16]
        artifact_dir = self._artifact_dir(artifact_id)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        raw_path = artifact_dir / "raw.txt"
        raw_path.write_text(text, encoding="utf-8")

        metadata_path = artifact_dir / "metadata.json"
        exact_anchors = self._extract_exact_anchors(text)
        font = self._load_font(ImageFont)
        page_lines, truncated = self._paginate_text(text, font)
        image_paths: list[Path] = []
        image_data_urls: list[str] = []
        for page_index, lines in enumerate(page_lines, start=1):
            image_bytes = self._render_page(
                Image,
                ImageDraw,
                font,
                lines,
                page_index=page_index,
                page_count=len(page_lines),
                artifact_id=artifact_id,
                sha=sha,
                raw_path=raw_path,
                truncated=truncated and page_index == len(page_lines),
            )
            image_path = artifact_dir / f"page-{page_index:03d}.png"
            image_path.write_bytes(image_bytes)
            image_paths.append(image_path)
            image_data_urls.append(
                "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
            )

        metadata = {
            "artifact_id": artifact_id,
            "sha256": sha,
            "raw_path": str(raw_path),
            "image_paths": [str(path) for path in image_paths],
            "original_chars": len(text),
            "exact_anchors": exact_anchors,
            "truncated": truncated,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        return VisualContextArtifact(
            artifact_id=artifact_id,
            sha256=sha,
            raw_path=raw_path,
            image_paths=image_paths,
            image_data_urls=image_data_urls,
            original_chars=len(text),
            exact_anchors=exact_anchors,
            truncated=truncated,
        )

    def _artifact_dir(self, artifact_id: str) -> Path:
        root = self.config.workspace_dir or (paths.workspace_dir() / "visual-context")
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        return root / today / artifact_id

    def _load_font(self, image_font_module: Any) -> Any:
        candidates = [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Monaco.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
        ]
        for candidate in candidates:
            try:
                if Path(candidate).exists():
                    return image_font_module.truetype(candidate, self.config.font_size)
            except Exception:  # noqa: BLE001 - try next font
                continue
        return image_font_module.load_default()

    def _paginate_text(self, text: str, font: Any) -> tuple[list[list[str]], bool]:
        line_height = self._line_height(font)
        margin_x = 56
        header_height = 138
        footer_height = 56
        usable_width = max(240, self.config.width - margin_x * 2)
        char_width = max(8, self._char_width(font))
        max_cols = max(24, usable_width // char_width)
        usable_height = max(240, self.config.height - header_height - footer_height)
        lines_per_page = max(8, usable_height // line_height)

        wrapped_lines: list[str] = []
        for line in text.splitlines() or [""]:
            if not line:
                wrapped_lines.append("")
                continue
            wrapped = textwrap.wrap(
                line,
                width=max_cols,
                replace_whitespace=False,
                drop_whitespace=False,
                break_long_words=True,
                break_on_hyphens=False,
            )
            wrapped_lines.extend(wrapped or [""])

        max_lines = lines_per_page * self.config.max_pages_per_unit
        truncated = len(wrapped_lines) > max_lines
        visible_lines = wrapped_lines[:max_lines]
        if truncated and visible_lines:
            visible_lines[-1] = "… truncated in image; exact full text is in raw_path."

        pages = [
            visible_lines[index : index + lines_per_page]
            for index in range(0, len(visible_lines), lines_per_page)
        ]
        return pages or [[""]], truncated

    @staticmethod
    def _line_height(font: Any) -> int:
        try:
            bbox = font.getbbox("Ag")
            return max(14, int((bbox[3] - bbox[1]) * 1.45))
        except Exception:  # noqa: BLE001
            return 28

    @staticmethod
    def _char_width(font: Any) -> int:
        try:
            bbox = font.getbbox("M")
            return max(6, bbox[2] - bbox[0])
        except Exception:  # noqa: BLE001
            return 14

    def _render_page(
        self,
        image_module: Any,
        draw_module: Any,
        font: Any,
        lines: list[str],
        *,
        page_index: int,
        page_count: int,
        artifact_id: str,
        sha: str,
        raw_path: Path,
        truncated: bool,
    ) -> bytes:
        image = image_module.new("RGB", (self.config.width, self.config.height), "#fbfaf7")
        draw = draw_module.Draw(image)
        title_font = font
        small_font = font
        margin_x = 56
        y = 36
        draw.text((margin_x, y), "Headroom visual_context", fill="#1f2937", font=title_font)
        y += self._line_height(font)
        header = f"artifact={artifact_id} page={page_index}/{page_count} sha256={sha[:16]} raw_path={raw_path}"
        draw.text((margin_x, y), header, fill="#4b5563", font=small_font)
        y += self._line_height(font) + 22
        draw.line((margin_x, y, self.config.width - margin_x, y), fill="#d1d5db", width=2)
        y += 24

        line_height = self._line_height(font)
        for line in lines:
            draw.text((margin_x, y), line, fill="#111827", font=font)
            y += line_height

        footer = "raw-backed exact text available at raw_path"
        if truncated:
            footer += " · image truncated"
        draw.text((margin_x, self.config.height - 44), footer, fill="#6b7280", font=small_font)
        buf = io.BytesIO()
        image.save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    def _marker_text(self, artifact: VisualContextArtifact) -> str:
        parts = [
            f"[visual_context artifact={artifact.artifact_id}",
            f"sha256={artifact.sha256}",
            f"raw_path={artifact.raw_path}",
            f"chars={artifact.original_chars}",
            f"pages={len(artifact.image_paths)}",
        ]
        if artifact.truncated:
            parts.append("image_truncated=true")
        parts.append("]")
        marker = " ".join(parts)
        if artifact.exact_anchors:
            anchors = "\n".join(f"- {anchor}" for anchor in artifact.exact_anchors)
            marker += "\nExact anchors preserved as text:\n" + anchors
        return marker

    @staticmethod
    def _extract_exact_anchors(text: str, *, max_items: int = 16, max_chars: int = 1_500) -> list[str]:
        anchors: list[str] = []
        seen: set[str] = set()
        for regex in (_URL_RE, _UUID_RE, _HASH_RE, _ID_RE, _PATH_LINE_RE, _NUMBER_RE):
            for match in regex.finditer(text):
                value = match.group(1) if match.lastindex else match.group(0)
                value = value.strip()
                if not value or value in seen:
                    continue
                seen.add(value)
                anchors.append(value[:240])
                if len(anchors) >= max_items or sum(len(item) for item in anchors) >= max_chars:
                    return anchors
        return anchors
