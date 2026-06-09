from __future__ import annotations

from src.common.text_utils import detect_product, split_subquestions
from src.data.schema import QueryPlan


def analyze_query(question: str, session_id: str | None = None) -> QueryPlan:
    q = question.strip()
    product = detect_product(q)
    if any(k in q for k in ["待揽收", "乡镇", "运费", "发货", "物流", "快递"]):
        intent = "logistics"
    elif any(k in q for k in ["售后", "维修", "故障", "退换", "质保", "保修"]) and not product:
        intent = "after_sales"
    elif any(k in q for k in ["刚才", "上面", "之前", "再详细", "那个"]):
        intent = "multiturn"
    elif product:
        intent = "manual_qa"
    else:
        intent = "unknown"
    return QueryPlan(
        question=q,
        subquestions=split_subquestions(q),
        intent=intent,
        product_name=product,
        session_id=session_id,
    )
