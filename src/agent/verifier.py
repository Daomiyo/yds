from __future__ import annotations


class AnswerVerifier:
    def verify_and_fix(self, answer: str, selected_image_ids: list[str]) -> tuple[str, dict]:
        answer = answer.strip()
        max_pics = len(selected_image_ids)
        pic_count = answer.count("<PIC>")
        if max_pics == 0:
            answer = answer.replace("<PIC>", "")
            pic_count = 0
        elif pic_count == 0:
            answer = answer + "\n" + ("<PIC>" * max_pics)
            pic_count = max_pics
        elif pic_count > max_pics:
            extra = pic_count - max_pics
            for _ in range(extra):
                answer = answer[::-1].replace(">CIP<", "", 1)[::-1]
            pic_count = max_pics
        return answer, {"pic_count": pic_count, "image_count": max_pics}
