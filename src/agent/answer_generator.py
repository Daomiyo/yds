from __future__ import annotations

import re
from pathlib import Path

from src.common.config import load_config
from src.data.schema import EvidencePack, QueryPlan
from src.models.llm_client import LLMClient


class AnswerGenerator:
    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        self.cfg = load_config(config_path)
        self.llm = LLMClient(config_path)
        self.answer_prompt_template = self.load_prompt("answer")
        self.last_used_llm = False
        generation_cfg = self.cfg.get("generation", {})
        self.max_evidence_chunks = int(generation_cfg.get("max_evidence_chunks", 6))
        self.max_evidence_chars_per_chunk = int(
            generation_cfg.get("max_evidence_chars_per_chunk", 900)
        )

    def load_prompt(self, name: str) -> str:
        raw_path = self.cfg.get("llm", {}).get("prompts", {}).get(name)
        if not raw_path:
            return ""
        path = Path(raw_path)
        if not path.is_absolute():
            path = self.cfg.root_dir / path
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def generate(self, plan: QueryPlan, evidence_pack: EvidencePack, selected_image_ids: list[str]) -> str:
        if self.llm.enabled:
            answer = self.generate_with_llm(plan, evidence_pack, selected_image_ids)
            if answer:
                self.last_used_llm = True
                return answer
        self.last_used_llm = False
        return self.generate_fallback(plan, evidence_pack, selected_image_ids)

    def generate_with_llm(
        self, plan: QueryPlan, evidence_pack: EvidencePack, selected_image_ids: list[str]
    ) -> str | None:
        evidence_rows = []
        for i, evidence in enumerate(evidence_pack.evidences[: self.max_evidence_chunks]):
            text = evidence.text
            if len(text) > self.max_evidence_chars_per_chunk:
                text = text[: self.max_evidence_chars_per_chunk] + "……"
            evidence_rows.append(
                f"[证据{i+1}] 产品：{evidence.product_name}；章节：{'/'.join(evidence.section_path)}\n{text}"
            )
        evidence_text = "\n\n".join(evidence_rows)
        if self.answer_prompt_template:
            prompt = self.answer_prompt_template.format(
                question=plan.question,
                subquestions=plan.subquestions,
                image_ids=selected_image_ids,
                evidence=evidence_text,
            )
        else:
            prompt = f"""你是严谨的中文客服智能体。只能依据证据回答，不要编造证据中没有的参数、政策或承诺。
用户问题：{plan.question}
子问题：{plan.subquestions}
可用图片ID：{selected_image_ids}
证据：
{evidence_text}

要求：
1. 多个问题逐条回答。
2. 需要配图的位置插入 <PIC>，<PIC> 数量不要超过可用图片数。
3. 不暴露证据编号，不输出内部推理。
4. 如果证据不足，明确说“手册/政策中未明确说明”。
"""
        return self.llm.chat(
            [
                {"role": "system", "content": "你是多模态客服智能体，回答必须忠于证据，并保持客服话术自然清晰。"},
                {"role": "user", "content": prompt},
            ]
        )

    def generate_fallback(self, plan: QueryPlan, evidence_pack: EvidencePack, selected_image_ids: list[str]) -> str:
        if not evidence_pack.evidences:
            return "您好，当前知识库中没有找到足够依据。请补充产品型号、故障现象或上传相关图片，我再帮您进一步确认。"

        if plan.intent in {"logistics", "after_sales"}:
            return evidence_pack.evidences[0].text

        parts: list[str] = ["您好，根据手册信息，可以参考以下内容："]
        for idx, subq in enumerate(plan.subquestions, start=1):
            evidence = evidence_pack.evidences[min(idx - 1, len(evidence_pack.evidences) - 1)]
            summary = self.extract_relevant_text(subq, evidence.text)
            if len(plan.subquestions) > 1:
                parts.append(f"{idx}. 关于“{subq}”：{summary}")
            else:
                parts.append(summary)
        if selected_image_ids:
            pic_count = min(len(selected_image_ids), max(1, len(plan.subquestions)))
            parts.append("<PIC>" * pic_count)
        return "\n".join(parts)

    def extract_relevant_text(self, question: str, text: str) -> str:
        sentences = re.split(r"(?<=[。！？；])|\n+", text)
        q_terms = set(re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]{2,}", question))
        scored: list[tuple[int, str]] = []
        for s in sentences:
            clean = s.strip(" #")
            if not clean:
                continue
            score = sum(1 for term in q_terms if term and term in clean)
            if any(k in clean for k in ["如下", "步骤", "注意", "每两周", "DCB107", "DCB112"]):
                score += 2
            scored.append((score, clean))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [s for score, s in scored[:4] if score > 0] or [text[:260]]
        answer = " ".join(chosen)
        return answer[:700]
