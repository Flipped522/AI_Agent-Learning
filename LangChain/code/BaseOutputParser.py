from langchain_core.output_parsers import BaseOutputParser
from typing import List

class CommaSeparatedListParser(BaseOutputParser[List[str]]):
    """
    自定义解析器：将逗号分隔的文本 → Python 字符串列表。

    举例：
        输入: "苹果, 香蕉, 橘子, 西瓜"
        输出: ['苹果', '香蕉', '橘子', '西瓜']
    """

    def parse(self, text: str) -> List[str]:
        """核心方法：你必须实现这个方法，定义如何把文本转为数据结构"""
        return [item.strip() for item in text.strip().split(",")]

# 使用
parser = CommaSeparatedListParser()
result = parser.parse("苹果, 香蕉, 橘子, 西瓜")
print(result)         # ['苹果', '香蕉', '橘子', '西瓜']
print(type(result))   # <class 'list'>