from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class Serializable:
    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ManualDoc(Serializable):
    manual_id: str
    product_name: str
    source_path: str
    text: str
    image_ids: list[str] = field(default_factory=list)
    pic_spans: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class FigureAsset(Serializable):
    image_id: str
    image_path: str
    manual_ids: list[str] = field(default_factory=list)
    product_names: list[str] = field(default_factory=list)
    caption: str = ""
    nearby_text: str = ""


@dataclass
class ManualChunk(Serializable):
    chunk_id: str
    manual_id: str
    product_name: str
    section_path: list[str] = field(default_factory=list)
    chunk_type: str = "text"
    text: str = ""
    nearby_image_ids: list[str] = field(default_factory=list)
    source_path: str = ""
    model_names: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)


@dataclass
class QueryPlan(Serializable):
    question: str
    subquestions: list[str]
    intent: str
    product_name: str | None = None
    session_id: str | None = None


@dataclass
class Evidence(Serializable):
    evidence_id: str
    chunk_id: str
    manual_id: str
    product_name: str
    section_path: list[str]
    text: str
    image_ids: list[str]
    score: float


@dataclass
class EvidencePack(Serializable):
    evidences: list[Evidence]
    selected_image_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0
