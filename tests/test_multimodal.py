from __future__ import annotations

from src.agent.agent import CustomerServiceAgent


ONE_PIXEL_PNG = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


def test_image_description_enters_query(monkeypatch) -> None:
    agent = CustomerServiceAgent("configs/config.yaml")

    def fake_describe(images: list[str], question: str) -> tuple[str, list[str]]:
        return "图片显示健身追踪器表带尺寸说明页面", []

    monkeypatch.setattr(agent, "describe_images", fake_describe)
    result = agent.answer("这张图讲的是什么？", images=[ONE_PIXEL_PNG], session_id="img_test")

    assert result["session_id"] == "img_test"
    assert "健身追踪器" in result["image_description"]
    assert result["answer"]
