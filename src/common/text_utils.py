from __future__ import annotations

import hashlib
import re


CN_PRODUCT_ALIASES: dict[str, list[str]] = {
    "电钻": ["电钻", "DCB107", "DCB112", "充电器", "电池组", "钻"],
    "健身追踪器": ["健身追踪器", "手环", "手表", "表带", "睡眠", "心率"],
    "空调": ["空调", "制冷", "制热", "滤网", "遥控器", "除湿"],
    "相机": ["相机", "拍照", "打印", "相纸", "闪光灯", "快门"],
    "冰箱": ["冰箱", "冷藏", "冷冻", "制冰", "温控"],
    "洗碗机": ["洗碗机", "餐具", "洗涤", "碗篮"],
    "发电机": ["发电机", "燃油", "发动机", "机油"],
    "水泵": ["水泵", "泵", "抽水"],
    "空气净化器": ["空气净化器", "净化", "过滤器"],
    "可编程温控器": ["温控器", "恒温器", "供暖", "制冷系统"],
    "儿童电动摩托车": ["儿童电动摩托车", "电动摩托", "儿童车"],
    "功能键盘": ["功能键盘", "键盘", "键帽", "轴体"],
    "蓝牙激光鼠标": ["蓝牙激光鼠标", "鼠标", "蓝牙"],
    "VR头显": ["VR", "头显", "PS VR"],
    "人体工学椅": ["人体工学椅", "椅子", "扶手"],
    "健身单车": ["健身单车", "单车", "踏板"],
    "吹风机": ["吹风机", "鼓风机", "Blower"],
    "摩托艇": ["摩托艇", "喷射艇", "jetski"],
    "烤箱": ["烤箱", "烘烤", "披萨"],
    "蒸汽清洁机": ["蒸汽清洁机", "蒸汽拖把"],
}


def stable_id(text: str, prefix: str = "id") -> str:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.replace("\u3000", " ")).strip()
    return text


def tokenize(text: str) -> list[str]:
    lower = text.lower()
    tokens = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", lower)
    words: list[str] = []
    for tok in tokens:
        words.append(tok)
    for phrase in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        for n in (2, 3, 4):
            for i in range(max(0, len(phrase) - n + 1)):
                words.append(phrase[i : i + n])
    return words


def detect_product(question: str) -> str | None:
    q = question.lower()
    best: tuple[int, str] | None = None
    for product, aliases in CN_PRODUCT_ALIASES.items():
        score = 0
        for alias in aliases:
            if alias.lower() in q:
                score += max(1, len(alias))
        if score and (best is None or score > best[0]):
            best = (score, product)
    return best[1] if best else None


def split_subquestions(question: str) -> list[str]:
    parts = re.split(r"[？?；;]\s*|(?:，|,)\s*(?=(?:还|另外|以及|多久|需要|怎么|如何|为什么))", question)
    parts = [p.strip(" \n\r\t。") for p in parts if p.strip(" \n\r\t。")]
    return parts or [question.strip()]


def extract_models(text: str) -> list[str]:
    patterns = [
        r"\b[A-Z]{2,}\d{2,}[A-Z0-9-]*\b",
        r"\b[A-Z]+-[A-Z0-9-]+\b",
        r"Manual\d+",
    ]
    found: list[str] = []
    for pat in patterns:
        found.extend(re.findall(pat, text))
    return sorted(set(found))
