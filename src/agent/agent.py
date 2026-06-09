from __future__ import annotations

import base64
import re

from src.agent.answer_generator import AnswerGenerator
from src.agent.memory import ConversationMemory
from src.agent.verifier import AnswerVerifier
from src.common.config import load_config
from src.data.schema import EvidencePack
from src.models.vision_client import VisionClient
from src.rag.image_selector import select_images
from src.rag.query_analyzer import analyze_query
from src.rag.retriever import Retriever


class CustomerServiceAgent:
    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        self.cfg = load_config(config_path)
        self.retriever = Retriever(config_path)
        self.memory = ConversationMemory(config_path)
        self.generator = AnswerGenerator(config_path)
        self.verifier = AnswerVerifier()
        self.vision = VisionClient(config_path)
        self.max_images = int(self.cfg["api"]["max_images"])
        self.max_image_size = int(self.cfg["api"]["max_image_size_mb"]) * 1024 * 1024
        self.max_answer_images = int(self.cfg["generation"]["max_images_per_answer"])

    def answer(self, question: str, images: list[str] | None = None, session_id: str | None = None) -> dict:
        images = images or []
        self.validate_images(images)
        sid = self.memory.get_or_create_session(session_id)
        recent = self.memory.recent_turns(sid)
        image_description, image_errors = self.describe_images(images, question)
        contextual_question = self.contextualize(question, recent, image_description)
        plan = analyze_query(contextual_question, sid)
        pack = self.retriever.retrieve(plan)
        selected = select_images(plan, pack, self.retriever.image_id_map, self.max_answer_images)
        pack.selected_image_ids = selected
        answer = self.generator.generate(plan, pack, selected)
        answer, check_result = self.verifier.verify_and_fix(answer, selected)
        self.memory.add_turn(sid, question, answer, plan.intent, plan.product_name)
        return {
            "answer": answer,
            "session_id": sid,
            "image_ids": selected,
            "evidence_ids": [e.evidence_id for e in pack.evidences],
            "confidence": pack.confidence,
            "intent": plan.intent,
            "llm_used": self.generator.last_used_llm,
            "llm_model": self.generator.llm.last_model_used,
            "check_result": check_result,
            "image_description": image_description,
            "image_errors": image_errors,
        }

    def contextualize(
        self, question: str, recent: list[dict[str, str]], image_description: str = ""
    ) -> str:
        enriched = question
        if image_description:
            enriched = f"{question}\n用户上传图片描述：{image_description}"
        if not recent:
            return enriched
        if any(k in question for k in ["刚才", "上面", "之前", "那个", "再详细"]):
            last = recent[-1]
            product = last.get("product_name")
            if product and product not in question:
                return f"{product} {enriched}。上一轮问题：{last['question']}"
        return enriched

    def describe_images(self, images: list[str], question: str) -> tuple[str, list[str]]:
        if not images:
            return "", []
        description, errors = self.vision.describe_images(images, question)
        return description, errors

    def validate_images(self, images: list[str]) -> None:
        if len(images) > self.max_images:
            raise ValueError(f"images 最多支持 {self.max_images} 张")
        pattern = re.compile(r"^data:image/(png|jpg|jpeg|webp);base64,", re.I)
        for item in images:
            if not pattern.match(item):
                raise ValueError("图片必须使用 data:image/{png/jpg/jpeg/webp};base64,{编码内容} 格式")
            encoded = item.split(",", 1)[1]
            raw = base64.b64decode(encoded, validate=True)
            if len(raw) > self.max_image_size:
                raise ValueError("单张图片不能超过配置的大小限制")
