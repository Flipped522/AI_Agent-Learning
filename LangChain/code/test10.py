# BaseOutputParser
# 场景：AI 推荐歌单解析（竖线 | 分隔格式）

# 练习 1（基础）：假设你让模型按 "歌名 | 歌手 | 推荐理由" 的格式每行输出一首歌，例如：

# Plaintext
# 晴天 | 周杰伦 | 经典青春回忆
# 起风了 | 买辣椒也用券 | 旋律抓耳适合通勤
# 请继承 BaseOutputParser[list[dict]]，重写 parse(self, text: str) 方法，把它解析成如下结构：
# [{"title": "晴天", "artist": "周杰伦", "reason": "经典青春回忆"}, ...]

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser


class PlaylistParser(BaseOutputParser[list[dict]]):
    """解析 '歌名 | 歌手 | 推荐理由' 格式的多行歌单文本。"""

    def parse(self, text: str) -> list[dict]:
        songs: list[dict] = []
        for line in text.strip().splitlines():
            line = line.strip()
            if not line:
                continue

            parts = [part.strip() for part in line.split("|", maxsplit=2)]
            if len(parts) != 3:
                raise OutputParserException(
                    f"格式错误，期望 '歌名 | 歌手 | 推荐理由'，实际收到: {line!r}"
                )

            title, artist, reason = parts
            songs.append({
                "title": title,
                "artist": artist,
                "reason": reason,
            })

        return songs



sample_text = """
晴天 | 周杰伦 | 经典青春回忆
起风了 | 买辣椒也用券 | 旋律抓耳适合通勤
"""

parser = PlaylistParser()
result = parser.invoke(sample_text)  # 等价于 parser.parse(sample_text)

print("返回类型:", type(result))
print("解析结果:", result)