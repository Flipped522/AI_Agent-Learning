# RAG工程

[TOC]

## 1.1 大模型的局限和RAG概念

大模型可以根据用户的输入来输出对应的答案但是它也有一定的局限性，如下所示：

> **第一，知识滞后。** 训练、微调和发布一个模型需要时间与资源。课程规则或软件文档刚刚更新时，模型已有知识不一定包含这些变化。它能生成流畅的解释，不代表解释对应当前使用的资料。
> **第二，知识缺失。** 学员正在使用的课程资料、课堂记录与当前文件版本，可能没有进入模型训练。模型不知道本地文件的内容，不能因为它回答得像读过，就认定它已经读取了文件。
> **第三，幻觉。** 模型可能生成错误陈述、编造事实，或在复杂推理与语境理解上出错。模型也可能把笔记中没有出现的结论补入整理结果，并误写成学员已经记录的内容。

由此就要引入RAG。RAG中文叫检索增强生成。它把外部信息检索与模型生成结合起来：先找到与问题相关的资料，再把问题和资料一起交给模型。

## 1.2 RAG的主要流程

RAG的第一个流程为索引，这个流程主要是将资料转换成能被检索的形式，如下所示：

```mermaid
flowchart LR
    A[Markdown、Word、PDF] --> B[加载与解析]
    B --> C[切分为文本块]
    C --> D[生成嵌入向量]
    D --> E[保存向量、正文与来源]
```

加载与解析回答“读到了什么”；切分回答“以多大一段作为检索单位”；嵌入回答“怎样把文字表示成可比较的数值”；存储负责保留这些数据及其对应关系。

第二个流程为检索生成，提问之后才去执行这个流程，根据用户的问题找到相关的问题进行检索，如下所示：

```mermaid
flowchart LR
    A[用户问题] --> B[生成查询表示]
    B --> C[检索相关文本块]
    C --> D[问题与片段组成上下文]
    D --> E[模型回答并说明依据]
```

## 1.3 文档加载

### 1.3.1 文档加载器与Document

要载入模型的资料可能有 Markdown、Word 和 PDF。它们在文件层面不同，但后面的切分与嵌入希望接收统一的数据结构。LangChain 的文档加载器是基于 BaseLoader 接口，常见入口有 **load** 和 **lazy_load**。load 一次返回 Document 列表；lazy_load 在支持时以迭代方式逐步提供结果。不过，迭代接口不等于底层每一种解析器都严格按页延迟处理。

Document主要含有以下三个属性：

>- page_content：正文的字符串，这个可以交给后续进行切分、嵌入与生成使用。
>
>- metadata：元数据字典，这个可以保存来源、主题、页码或者位置。
>- id：可选标识，给Document一个标识。

### 1.3.2 加载Markdown

Markdown 是一种半结构化的数据，其原始文本通过特定语法标记出了标题、段落、有序列表、无序列表等相关信息。加载Markdown如下所示：
```python
from pathlib import Path

from langchain_core.documents import Document

# 以脚本所在目录（RAG_ 项目根目录）为检索目标，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent
MARKDOWN_PATH = PROJECT_DIR / "data" / "rag_knowledge_base_guide.md"


def load_markdown(markdown_path):
    """直接读取 Markdown 正文，每个文件生成一个 Document。"""
    # utf-8-sig 是为了防止脏字符影响后续结果
    text = markdown_path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
    if not text:
        raise ValueError(f"{markdown_path.name} 没有读到正文，请检查文件")
    return Document(
        page_content=text,
        metadata={"source": markdown_path.name, "format": "markdown"},
    )


def main():
    # 本步只做加载，不做分段；切分从第 5 步开始讲。
    doc = load_markdown(MARKDOWN_PATH)
    # print(f"metadata: {doc.metadata}")
    print(f"文件：{MARKDOWN_PATH.name}")
    print(f"共 {len(doc.page_content)} 个字符")
    print(doc.page_content[:800])


if __name__ == "__main__":
    main()

```

