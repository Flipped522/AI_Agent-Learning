# RAG工程

[TOC]

## 1 大模型的局限和RAG概念

大模型可以根据用户的输入来输出对应的答案但是它也有一定的局限性，如下所示：

> **第一，知识滞后。** 训练、微调和发布一个模型需要时间与资源。课程规则或软件文档刚刚更新时，模型已有知识不一定包含这些变化。它能生成流畅的解释，不代表解释对应当前使用的资料。
> **第二，知识缺失。** 学员正在使用的课程资料、课堂记录与当前文件版本，可能没有进入模型训练。模型不知道本地文件的内容，不能因为它回答得像读过，就认定它已经读取了文件。
> **第三，幻觉。** 模型可能生成错误陈述、编造事实，或在复杂推理与语境理解上出错。模型也可能把笔记中没有出现的结论补入整理结果，并误写成学员已经记录的内容。

由此就要引入RAG。RAG中文叫检索增强生成。它把外部信息检索与模型生成结合起来：先找到与问题相关的资料，再把问题和资料一起交给模型。

## 2 RAG的主要流程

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

## 3 文档加载

### 3.1 文档加载器与Document

要载入模型的资料可能有 Markdown、Word 和 PDF。它们在文件层面不同，但后面的切分与嵌入希望接收统一的数据结构。LangChain 的文档加载器是基于 BaseLoader 接口，常见入口有 **load** 和 **lazy_load**。load 一次返回 Document 列表；lazy_load 在支持时以迭代方式逐步提供结果。不过，迭代接口不等于底层每一种解析器都严格按页延迟处理。

Document主要含有以下三个属性：

>- page_content：正文的字符串，这个可以交给后续进行切分、嵌入与生成使用。
>
>- metadata：元数据字典，这个可以保存来源、主题、页码或者位置。
>- id：可选标识，给Document一个标识。

### 3.2 加载Markdown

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

### 3.3 加载Word

DOCX 本质上是一个包含 XML 等文件的容器。段落、文字和样式写在其中，程序可以读取。不过，Word 的视觉标题不一定使用真正的标题样式：有人只是把一段正文放大加粗，解析器就未必能恢复出我们看到的层级。

因此，处理 Word 时除了检查文字，还要检查标题与正文的关系。不能假定所有文件都会准确返回章节层级，也不要在没有页码的结果中自行编造页号。

使用示例如下：

```python
from pathlib import Path

from langchain_core.documents import Document

# 以脚本所在目录（RAG_ 项目根目录）为检索目标，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent

SOURCE_DIR = PROJECT_DIR / "data"
DOCX_PATH = SOURCE_DIR / "project_apollo_architecture.docx"


def load_word_for_index(docx_path=DOCX_PATH):
    """按段落、表格在文件中的先后顺序读取 Word 正文。"""
    from docx import Document as WordDocument
    from docx.text.paragraph import Paragraph

    docx_path = Path(docx_path)
    if not docx_path.is_file():
        raise FileNotFoundError(f"找不到资料：{docx_path}")

    document = WordDocument(docx_path)
    blocks = []
    paragraph_count = 0
    table_count = 0
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            if block.text.strip():
                paragraph_count += 1
                blocks.append(block.text.strip())
        else:
            table_count += 1
            # 表格逐行保存单元格关系，避免内容顺序被打乱。
            for row in block.rows:
                values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(values):
                    blocks.append(" | ".join(values))

    content = "\n\n".join(blocks)
    if not content.strip():
        raise ValueError(f"{docx_path.name} 没有读到正文，请检查文件")

    return [Document(
        page_content=content,
        metadata={
            "source": docx_path.name,
            "format": "docx",
            "paragraphs": paragraph_count,
            "tables": table_count,
        },
    )]


def main():
    documents = load_word_for_index()
    print(f"文件：{DOCX_PATH.name}")
    print(f"共 {len(documents)} 个 Document，"
          f"{len(documents[0].page_content)} 个字符；"
          f"段落 {documents[0].metadata['paragraphs']} 个，"
          f"表格 {documents[0].metadata['tables']} 个")
    for doc in documents:
        print("元数据：", doc.metadata)
        print(doc.page_content[:800])
        print()


if __name__ == "__main__":
    main()

```

### 3.4 加载PDF

PDF的加载比Markdown和Word都要复杂，因此采用MinerU来对PDF格式进行解析。

**MinerU** 是一款将 PDF 转化为机器可读格式（如 Markdown、JSON）的开源工具，支持 PDF、Word、PPT、图片等文件的解析。使用如下：

```python
import io
import os
import time
import zipfile
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_core.documents import Document

# 以脚本所在目录（RAG_ 项目根目录）为检索目标，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

SOURCE_DIR = PROJECT_DIR / "data"
RUNTIME_DIR = PROJECT_DIR / ".rag_runtime"
API_ROOT = "https://mineru.net/api/v4"


def api_data(response):
    response.raise_for_status()
    body = response.json()
    if body.get("code") != 0:
        raise RuntimeError(f"解析接口失败：{body.get('msg')}")
    return body["data"]


def parse_pdf(file_path, output_path, max_wait=600):
    """把一份 PDF 上传到 MinerU 解析，保存返回的 Markdown 正文。"""
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    token = os.environ["MINERU_TOKEN"]
    headers = {"Authorization": f"Bearer {token}"}

    result = api_data(requests.post(
        f"{API_ROOT}/file-urls/batch",
        headers=headers,
        json={
            "files": [{"name": file_path.name, "data_id": file_path.stem}],
            "model_version": "vlm",
        },
        timeout=60,
    ))
    batch_id = result["batch_id"]
    upload_urls = result["file_urls"]
    if len(upload_urls) != 1:
        raise RuntimeError("返回的上传地址数量与文件数不一致")
    with file_path.open("rb") as stream:
        upload = requests.put(upload_urls[0], data=stream, timeout=180)
    upload.raise_for_status()
    print(f"{file_path.name} 已上传，任务编号：{batch_id}")

    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        data = api_data(requests.get(
            f"{API_ROOT}/extract-results/batch/{batch_id}",
            headers=headers, timeout=60,
        ))
        items = data.get("extract_result", [])
        if not items:
            time.sleep(3)
            continue
        item = items[0]
        state = item["state"]
        print(f"{file_path.name} 解析状态：{state}")
        if state == "failed":
            raise RuntimeError(item.get("err_msg", "文件解析失败"))
        if state == "done":
            archive_response = requests.get(item["full_zip_url"], timeout=180)
            archive_response.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(archive_response.content)) as archive:
                names = [name for name in archive.namelist()
                         if name == "full.md" or name.endswith("/full.md")]
                if len(names) != 1:
                    raise RuntimeError("结果包中没有找到唯一的 full.md")
                markdown = archive.read(names[0]).decode("utf-8")
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(markdown, encoding="utf-8")
            return markdown
        time.sleep(3)
    raise TimeoutError("等待解析超时，可保留任务编号后再次查询")


def load_pdf_for_index(pdf_path):
    """读取一份 PDF（扫描页由 MinerU OCR），返回整份文档对应的 Document。"""
    pdf_path = Path(pdf_path)
    markdown = parse_pdf(pdf_path, RUNTIME_DIR / f"{pdf_path.stem}.md")
    return Document(
        page_content=markdown,
        metadata={
            "source": pdf_path.name,
            "format": "pdf",
            "parser": "MinerU",
        },
    )


def main():
    pdf_files = sorted(SOURCE_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"找不到资料：{SOURCE_DIR} 下没有 PDF 文件")
    if not os.getenv("MINERU_TOKEN"):
        raise RuntimeError(
            "请先在 .env 中配置 MINERU_TOKEN；"
            "扫描版 PDF 没有文字层，需要 MinerU 做 OCR 解析。"
        )

    print(f"资料目录：{SOURCE_DIR}")
    print(f"共找到 {len(pdf_files)} 份 PDF，逐份交给 MinerU 解析。")

    documents = []
    for number, pdf_path in enumerate(pdf_files, 1):
        print(f"\n[{number}/{len(pdf_files)}] {pdf_path.name}")
        documents.append(load_pdf_for_index(pdf_path))

    print(f"\n共加载 {len(documents)} 份 PDF，"
          f"{sum(len(doc.page_content) for doc in documents)} 个字符。")
    for doc in documents:
        print(f"\n文件：{doc.metadata['source']}")
        print(doc.page_content)
    return documents


if __name__ == "__main__":
    main()

```

如果pdf有可提取的文本层，可以使用pymupdf先在本地按页读取，这样读取的速度也更快。如下所示：

```python
import os
from pathlib import Path

from dotenv import load_dotenv

# 以脚本所在目录（RAG_ 项目根目录）为检索目标，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

from langchain_core.documents import Document

SOURCE_DIR = PROJECT_DIR / "data"
PDF_FILES = sorted(SOURCE_DIR.glob("*.pdf"))


def load_pdf_for_index(pdf_path):
    """用 PyMuPDF 直接读取 PDF 每页的文字层；扫描页没有文字，先跳过。"""
    import pymupdf

    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"找不到资料：{pdf_path}")

    documents = []
    empty_pages = []
    with pymupdf.open(pdf_path) as pdf:
        page_count = len(pdf)
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text("text", sort=True).strip()
            if not content:
                empty_pages.append(page_number)
                continue
            documents.append(Document(
                page_content=content,
                metadata={
                    "source": pdf_path.name,
                    "format": "pdf",
                    "page": page_number,
                    "parser": "PyMuPDF",
                },
            ))
    return documents, page_count, empty_pages


def main():
    if not PDF_FILES:
        raise FileNotFoundError(f"找不到资料：{SOURCE_DIR} 下没有 PDF 文件")

    all_documents = []
    for pdf_path in PDF_FILES:
        documents, page_count, empty_pages = load_pdf_for_index(pdf_path)
        all_documents.extend(documents)

        print(f"\n文件：{pdf_path.name}")
        print(f"总页数：{page_count}，有文字页：{len(documents)}，"
              f"无文字页：{len(empty_pages)}")
        if empty_pages:
            pages = "、".join(str(number) for number in empty_pages)
            print(f"第 {pages} 页没有文字层，需要 OCR"
                  "（可交给 3.加载pdf.py 的 MinerU 解析）。")

    print(f"\n共读到 {len(all_documents)} 页有文字的页面，"
          f"{sum(len(doc.page_content) for doc in all_documents)} 个字符。")
    for doc in all_documents[:3]:
        print("\n元数据：", doc.metadata)
        print(doc.page_content[:600])
    return all_documents


if __name__ == "__main__":
    main()

```

## 4 文档切分

### 4.1 文档切分的必要性

我们已经能够读到资料，但是如果每次都把整份 Document 放进提示词，会有两个问题。第一，无关内容增加干扰，模型不一定稳定利用长上下文中的所有位置。第二，嵌入模型与生成模型都有输入长度限制，过长内容可能被拒绝或截断。

因此需要将文档切分成Chunk，再讲需要的Chunk交给模型。

块大一点，前后文通常更完整，但可能混入多个主题；块小一点，主题更集中，但条件与结论可能分离。因此，**切分不是追求块数最多或最少，而是让后面的检索能带回可独立理解的依据。**

常见的三种切分如下所示：

| 策略       | 怎样切                         | 优点                       | 需要注意                             |
| :--------- | :----------------------------- | :------------------------- | :----------------------------------- |
| 固定长度   | 每隔若干字符或 token 切分      | 规则直观、规模容易控制     | 可能截断句子或代码                   |
| 递归分隔符 | 先按段落，再按换行、标点等细分 | 在长度与结构间折中         | 不能保证任何长句都不被拆开           |
| 语义切分   | 根据相邻内容的语义变化确定边界 | 尝试把语义相关内容放在一起 | 需要额外编码与阈值选择，块长可能不均 |

### 4.2 RecursiveCharacterTextSplitter的执行过程

递归字符切分器按分隔符优先级尝试拆分。先按较大的结构拆；如果仍过长，再使用更细的分隔符；随后把合适的部分合并为块，并尽量保留重叠。执行过程如下所示：

```mermaid
flowchart TD
    A[完整正文] --> B[先按段落尝试切分]
    B --> C{片段是否仍然过长}
    C -->|是| D[继续按换行、标点等细分]
    D --> C
    C -->|否| E[合并为合适长度的块]
    E --> F[保留重叠与来源位置]


```

如果没有明显的分隔符，那就要使用空字符来硬切了。

切分的示例如下所示：

```python
from pathlib import Path

from dotenv import load_dotenv

# 以脚本所在目录（RAG_ 项目根目录）为检索目标，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

from langchain_core.documents import Document

SOURCE_DIR = PROJECT_DIR / "data"
MARKDOWN_FILES = sorted(SOURCE_DIR.glob("*.md"))
WORD_FILES = sorted(SOURCE_DIR.glob("*.docx"))
PDF_FILES = sorted(SOURCE_DIR.glob("*.pdf"))

CHUNK_SIZE = 800      # 单个文本块的最大字符数
CHUNK_OVERLAP = 100   # 相邻文本块之间保留的重叠字符数


def load_markdown_files(paths):
    """直接读取 Markdown 正文，每个文件生成一个 Document。"""
    documents = []
    for markdown_path in paths:
        text = markdown_path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
        if not text:
            continue
        documents.append(Document(
            page_content=text,
            metadata={"source": markdown_path.name, "format": "markdown"},
        ))
    return documents


def load_word_files(paths):
    """按段落、表格在文件中的先后顺序读取 Word 正文，每个文件一个 Document。"""
    from docx import Document as WordDocument
    from docx.text.paragraph import Paragraph

    documents = []
    for docx_path in paths:
        document = WordDocument(docx_path)
        blocks = []
        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                if block.text.strip():
                    blocks.append(block.text.strip())
            else:
                # 表格逐行保存单元格关系，避免内容顺序被打乱。
                for row in block.rows:
                    values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(values):
                        blocks.append(" | ".join(values))
        content = "\n\n".join(blocks)
        if not content.strip():
            raise ValueError(f"{docx_path.name} 没有读到正文，请检查文件")
        documents.append(Document(
            page_content=content,
            metadata={"source": docx_path.name, "format": "docx"},
        ))
    return documents


def load_pdf_files(paths):
    """用 PyMuPDF 逐页读取 PDF 文字层，每页一个 Document；扫描页先跳过。"""
    import pymupdf

    documents = []
    empty_pages = []
    for pdf_path in paths:
        with pymupdf.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                content = page.get_text("text", sort=True).strip()
                if not content:
                    empty_pages.append(f"{pdf_path.name} 第 {page_number} 页")
                    continue
                documents.append(Document(
                    page_content=content,
                    metadata={
                        "source": pdf_path.name,
                        "format": "pdf",
                        "page": page_number,
                    },
                ))
    return documents, empty_pages


def load_study_documents():
    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"找不到资料目录：{SOURCE_DIR}")

    markdown_documents = load_markdown_files(MARKDOWN_FILES)
    word_documents = load_word_files(WORD_FILES)
    pdf_documents, empty_pages = load_pdf_files(PDF_FILES)
    documents = markdown_documents + word_documents + pdf_documents

    print("Markdown 文档单元：", len(markdown_documents))
    print("Word 文档单元：", len(word_documents))
    print("PDF 有文字页：", len(pdf_documents))
    print("资料来源：", sorted({doc.metadata["source"] for doc in documents}))
    if empty_pages:
        print("没有文字层、需要 OCR 的页面：", "、".join(empty_pages))
    return documents


def split_documents(documents):
    """把长文档切成适合检索的文本块，保留来源、页码等元数据。"""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # 中文资料词间没有空格，补充中文标点作为切分点。
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = []
    for document in documents:
        pieces = splitter.split_documents([document])
        for number, piece in enumerate(pieces, 1):
            piece.metadata["chunk"] = number
            chunks.append(piece)
    return chunks


def main():
    documents = load_study_documents()
    print("Document 总数：", len(documents))

    chunks = split_documents(documents)
    print(f"\n切分后文本块总数：{len(chunks)}"
          f"（chunk_size={CHUNK_SIZE}，chunk_overlap={CHUNK_OVERLAP}）")
    for source in sorted({chunk.metadata["source"] for chunk in chunks}):
        count = sum(1 for chunk in chunks if chunk.metadata["source"] == source)
        print(f"  {source}：{count} 块")

    for number, chunk in enumerate(chunks[:5], 1):
        print(f"\n文本块 {number}｜来源：{chunk.metadata['source']}"
              f"｜{len(chunk.page_content)} 字符")
        print(chunk.page_content[:200])
    return chunks


if __name__ == "__main__":
    main()

```

## 5 文档嵌入

之前已经可以将文档切分成块，但是具体怎么匹配到和问题相关的块呢，这时候就要用嵌入模型来解决了。

嵌入模型把文本映射到向量空间，让模型学习到的语义关系参与比较。这里的向量是一组数值。单个坐标通常不能直接命名为“主题”“难度”或“是否讲迭代反馈”；我们要比较整体表示。资料与查询必须使用兼容的模型和处理方式，不能把两个模型输出的同维度向量直接混用。

LangChain 中的 Embeddings 抽象主要提供两个入口：

| 方法            | 输入       | 输出           |
| --------------- | ---------- | -------------- |
| embed_query     | 一个字符串 | 一个浮点数列表 |
| embed_documents | 一组字符串 | 一组浮点数列表 |

因为有些模型会对两侧使用不同前缀或预处理，因此如果只是问题查询，用查询入口，文本块则用文档入口。

选择向量模型时，先写清**四类约束**：资料语言与长度、是否允许调用外部服务、硬件与等待时间、检索中是否依赖术语和代码符号。然后每次选两三个候选做比较。

| 使用场景                             | 首轮候选方案                               | 重点比较                                   |
| ------------------------------------ | ------------------------------------------ | ------------------------------------------ |
| 普通电脑上的中文短笔记               | BGE small 与 base 中文 v1.5                | 能否找回正确依据，CPU 速度与内存是否可接受 |
| 中文短笔记，基础方案仍漏掉重要内容   | base 与 large 中文 v1.5                    | 质量改善是否值得额外计算与存储             |
| 多语言、较长片段或需要稠密与稀疏融合 | BGE-M3 与已有基线                          | 长度处理、真实资源、两路融合是否有收益     |
| 允许外部 API，希望减少本地模型维护   | text-embedding-3-small，再按需要比较 large | 调用费用、网络时延、数据处理条件与实际维度 |

比较时，要遵循以下原则：

> 1. 固定资料与切分
>
> 2. 为片段分配稳定 ID
> 3. 再准备一组人工标注问题。同一个问题可以有多段正确依据
> 4. 问题需要覆盖准确术语、同义改写、代码符号、数字条件、容易混淆的概念，以及资料无法回答的内容。
> 5. 每个候选使用相同资料、相同问题与相同 TopK；查询指令和归一化按各模型要求配置并记录。
> 6. 可以先用精确扫描看模型效果，再加入近似索引，区分表示问题与索引漏召回。

效果可以看**三个指标。**Hit：关心有没有找到；Recall：需要的依据找齐多少；MRR：第一段正确依据出现得多早。

## 6 向量存储和检索

### 6.1 向量数据库

要在资料库中查找和问题相关的内容，这是个相似性的问题，这时候就要把问题编码转换成向量，再到同一空间里找相近的文本块。向量数据库保存的不只是向量，还要管理正文、元数据、索引和查询。向量数据库找的是对应的候选。

选择向量存储工具时，要结合目前已有的工具来进行选择，根据自带的向量能力是否够用、需求大小、是否需要独立服务等来进行选择。

### 6.2 Milvus架构

Milvus 可以先按职责理解：请求接入、数据写入、查询与搜索、索引构建、数据与日志存储。

```mermaid
flowchart TD
    A[Python 客户端 / Attu] --> B[请求接入与协调]
    B --> C[数据写入]
    B --> F[查询与搜索]
    C --> D[数据与日志存储]
    D --> E[索引构建与整理]
    D --> F
    E --> F
```

Milvus Standalone 由如下三个容器组成：

> milvus-standalone：Milvus本体，接收写入和查询请求 
> milvus-etcd：保存元数据                      
> milvus-minio：保存向量和日志等数据文件        

拆成三个，是因为这三个消耗资源的方式不一样，有时候写入和存储压力大，有时候查询压力大，如果作为一个整体，可能其他方面的工作效率也会降低。拆开成三个，当某一个压力大时，单独去拓展即可。

### 6.3 Collection、实体与数据类型

Milvus 按“数据库 → Collection → 实体”组织数据。Collection 可以类比表，字段可以类比列，每个实体可以类比一条记录，但向量字段还要声明维度和检索索引。

Collection Schema 定义字段名称与类型。常见类型如下：

| 类别         | 类型                                         | 保存什么                                     |
| ------------ | -------------------------------------------- | -------------------------------------------- |
| 稠密向量     | FLOAT_VECTOR                                 | 32 位浮点数序列                              |
| 其他稠密表示 | FLOAT16_VECTOR、BFLOAT16_VECTOR、INT8_VECTOR | 不同数值精度或编码的向量，支持情况看服务版本 |
| 稀疏向量     | SPARSE_FLOAT_VECTOR                          | 非零坐标与对应浮点权重                       |
| 二进制向量   | BINARY_VECTOR                                | 按位表示的向量                               |
| 文本         | VARCHAR                                      | 字符串，长度上限按 UTF-8 字节检查            |
| 整数         | INT8、INT16、INT32、INT64                    | 整数数值                                     |
| 浮点数       | FLOAT、DOUBLE                                | 不同精度的浮点数                             |
| 布尔         | BOOL                                         | 真或假                                       |
| 数组         | ARRAY                                        | 同类元素组成的有序集合                       |
| 结构化信息   | JSON                                         | 键值形式的元数据                             |

**主键**用于唯一识别实体，常用 INT64 或 VARCHAR。启用 AutoID 时由服务生成主键，插入时不需要手工传入。

### 6.4 稠密向量和稀疏向量

稠密向量是固定长度的数值序列，通常利用整体表示比较语义。稀疏向量只保存少量非零坐标及其权重，便于保留词项相关的匹配信息。

在实际使用中，由于不同的话术都存在一些专业属于，检索时既要理解整体意思，也要保留这些术语的差异，所以同时使用两类表示。

### 6.5 向量索引

索引是附加在数据之上的搜索结构，用来减少查找代价的。不同字段和数据类型适用的索引不同。

####  6.5.1 HNSW：分层近邻图

HNSW 可以理解为分层的近邻图。上层较稀疏，便于远距离导航；底层更密，帮助细查候选。它减少了全量比较，但需要图结构内存，并且属于近似搜索。

#### 6.5.2 FLAT：精确比较

FLAT 逐一比较查询向量与存储向量。它在给定向量、度量和过滤范围下做精确搜索，可作为小规模基线。这里的“精确”是计算意义上的最近邻，不是说最近的文本一定能回答问题。

#### 6.5.3 SPARSE_INVERTED_INDEX：倒排结构

SPARSE_INVERTED_INDEX 利用倒排结构。把某个非零坐标出现在哪些实体中先记录下来，查询出现相同坐标时，先定位相关候选，再计算分数。

### 6.6 创建Collection

创建资料集合的步骤主要有构建schema字段、配置索引和创建Collection。如下所示：

```python
import os

from dotenv import load_dotenv
from pymilvus import DataType, MilvusClient

load_dotenv()

COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "vibe_course_rag_ch5")
DEMO_NAME = COLLECTION_NAME + "_schema_demo"
DENSE_DIM = 1024
TEXT_MAX_BYTES = 8192

client = MilvusClient(
    uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
    token=os.getenv("MILVUS_TOKEN", ""),
)

if client.has_collection(DEMO_NAME):
    print("复用已有结构：", DEMO_NAME)
else:
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("text", DataType.VARCHAR, max_length=TEXT_MAX_BYTES)
    schema.add_field("metadata", DataType.JSON)

    indexes = client.prepare_index_params()
    indexes.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="L2",
        params={"M": 16, "efConstruction": 128},
    )
    indexes.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
    )
    client.create_collection(DEMO_NAME, schema=schema, index_params=indexes)
    print("已创建：", DEMO_NAME)

print(client.describe_collection(DEMO_NAME))
client.close()

```

### 6.7 插入实体

插入实体的过程如下：

1. **读取**：按文档中段落、表格等元素的先后顺序提取并拼接正文。表格等结构化内容按行展开为分隔格式（如 `a | b | c`），避免单元格之间的对应关系丢失。 
2. **切分**：按设定的块大小和重叠长度对长文本进行递归切分，生成多个语义相对完整、长度受控的文本块。 
3. **编码**：调用嵌入模型对文本块进行批量编码，同时生成稠密向量（用于语义相似度匹配）和稀疏向量（用于关键词/子词精确匹配）。 
4. **配对**：严格按相同顺序将文本块与其对应的稠密向量、稀疏向量进行组装，确保文本与向量一一对应、不会错位。 
5. **清洗**：对向量数据做格式与维度校验（如转换为标准浮点数类型、核对稠密向量维度、将稀疏向量坐标转为整数并剔除零值项）。 
6. **写入**：依次执行数据插入、持久化刷新以及集合加载操作，确保新写入的实体可以被正常检索。 
7. **版本核对**：在元数据中记录嵌入模型标识与语料指纹；后续运行时优先核对版本信息，避免不同模型或不同版本的资料混入同一集合。

使用示例如下：

```python
import hashlib
import math
import os
import time
from functools import lru_cache
from pathlib import Path

from docx import Document as WordDocument
from docx.text.paragraph import Paragraph
from dotenv import load_dotenv
from FlagEmbedding import BGEM3FlagModel
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import AnnSearchRequest, DataType, MilvusClient, RRFRanker

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

SOURCE_DIR = PROJECT_DIR / "data"
DOCX_PATH = SOURCE_DIR / "LangChain.docx"
COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "vibe_course_rag_ch5")
BGE_M3_MODEL = os.getenv("BGE_M3_MODEL", "BAAI/bge-m3")
DENSE_DIM = 1024
TEXT_MAX_BYTES = 8192
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

if not DOCX_PATH.is_file():
    raise FileNotFoundError(f"找不到资料：{DOCX_PATH}")

_fingerprint = hashlib.sha256()
_fingerprint.update(DOCX_PATH.name.encode("utf-8"))
_fingerprint.update(DOCX_PATH.read_bytes())
CORPUS_FINGERPRINT = _fingerprint.hexdigest()


def get_milvus_client():
    return MilvusClient(
        uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
        token=os.getenv("MILVUS_TOKEN", ""),
    )


def load_langchain_docx(docx_path=DOCX_PATH):
    """按段落、表格在文件中的先后顺序读取 Word 正文。"""
    document = WordDocument(docx_path)
    blocks = []
    paragraph_count = 0
    table_count = 0
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            if block.text.strip():
                paragraph_count += 1
                blocks.append(block.text.strip())
        else:
            table_count += 1
            # 表格逐行保存单元格关系，避免内容顺序被打乱。
            for row in block.rows:
                values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(values):
                    blocks.append(" | ".join(values))

    content = "\n\n".join(blocks)
    if not content.strip():
        raise ValueError(f"{docx_path.name} 没有读到正文")

    return [Document(
        page_content=content,
        metadata={
            "source": docx_path.name,
            "subject": "LangChain",
            "format": "docx",
            "paragraphs": paragraph_count,
            "tables": table_count,
        },
    )]


def split_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("要求 0 <= chunk_overlap < chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "……", "，", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = [chunk for chunk in splitter.split_documents(documents)
              if chunk.page_content.strip()]
    counters = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        counters[source] = counters.get(source, 0) + 1
        chunk.metadata["chunk_id"] = counters[source]
    return chunks


@lru_cache(maxsize=1)
def get_bge_m3_model(model_name):
    return BGEM3FlagModel(model_name, use_fp16=False, devices=["cpu"])


def encode_texts(model, texts):
    return model.encode(
        texts,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
        max_length=1024,
        batch_size=8,
    )


def clean_dense(raw):
    vector = [float(value) for value in raw]
    if len(vector) != DENSE_DIM or not all(math.isfinite(v) for v in vector):
        raise ValueError("稠密向量维度或数值异常")
    return vector


def clean_sparse(raw):
    vector = {int(key): float(value) for key, value in raw.items()
              if float(value) != 0}
    if not vector or any(key < 0 or not math.isfinite(value)
                         for key, value in vector.items()):
        raise ValueError("稀疏向量坐标或数值异常")
    return vector


def prepare_rows(chunks, encoded):
    dense_vectors = encoded["dense_vecs"]
    sparse_vectors = encoded["lexical_weights"]
    if len(chunks) != len(dense_vectors) or len(chunks) != len(sparse_vectors):
        raise ValueError("文本块与向量数量不一致")

    rows = []
    for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors):
        if len(chunk.page_content.encode("utf-8")) > TEXT_MAX_BYTES:
            raise ValueError("正文超过数据库字段的 UTF-8 字节上限")
        rows.append({
            "vector": clean_dense(dense),
            "sparse_vector": clean_sparse(sparse),
            "text": chunk.page_content,
            "metadata": {
                **chunk.metadata,
                "embedding_model": BGE_M3_MODEL,
                "corpus_fingerprint": CORPUS_FINGERPRINT,
            },
        })
    return rows


def create_collection(client, name=COLLECTION_NAME):
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("text", DataType.VARCHAR, max_length=TEXT_MAX_BYTES)
    schema.add_field("metadata", DataType.JSON)

    indexes = client.prepare_index_params()
    indexes.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="L2",
        params={"M": 16, "efConstruction": 128},
    )
    indexes.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
    )
    client.create_collection(name, schema=schema, index_params=indexes)
    print("集合已创建：", name)


def collection_field_names(client, name):
    description = client.describe_collection(name)
    return {field["name"] for field in description["fields"]}


def ensure_learning_index(client, name=COLLECTION_NAME):
    """集合不存在就建；已存在则核对结构和资料版本后复用。

    返回 True 表示已有可用索引，本次无需重新入库。
    """
    if not client.has_collection(name):
        create_collection(client, name)
        return False

    fields = collection_field_names(client, name)
    required = {"id", "vector", "sparse_vector", "text", "metadata"}
    if not required.issubset(fields):
        raise RuntimeError(
            f"集合 {name} 的字段为 {sorted(fields)}，不是本章的五字段结构。"
            f"请删除该集合，或设置新的 MILVUS_COLLECTION。"
        )

    client.load_collection(name)
    stored = client.query(
        name,
        filter="id >= 0",
        output_fields=["metadata"],
        limit=1,
        consistency_level="Strong",
    )
    if not stored:
        # 结构正确但集合为空，继续走入库流程。
        return False

    metadata = stored[0].get("metadata") or {}
    if (metadata.get("embedding_model") != BGE_M3_MODEL or
            metadata.get("corpus_fingerprint") != CORPUS_FINGERPRINT):
        raise RuntimeError(
            "现有集合的模型或资料版本与本章不一致。"
            "请设置新的 MILVUS_COLLECTION，或先删除该集合。"
        )

    print("复用已有索引：", name,
          "条数：", client.get_collection_stats(name)["row_count"])
    return True


def main():
    client = get_milvus_client()
    try:
        if ensure_learning_index(client):
            return

        documents = load_langchain_docx()
        chunks = split_documents(documents)
        print(f"文件：{DOCX_PATH.name}，字符 {len(documents[0].page_content)}，"
              f"切块 {len(chunks)}")

        model = get_bge_m3_model(BGE_M3_MODEL)
        print("嵌入模型：", BGE_M3_MODEL)
        print(f"正在编码 {len(chunks)} 个切块……")
        started = time.time()
        encoded = encode_texts(model, [chunk.page_content for chunk in chunks])
        print(f"编码完成，用时 {time.time() - started:.1f} 秒")

        rows = prepare_rows(chunks, encoded)
        if not rows:
            raise ValueError("没有可入库的正文")

        result = client.insert(COLLECTION_NAME, rows)
        client.flush(COLLECTION_NAME)
        client.load_collection(COLLECTION_NAME)
        print("写入条数：", result["insert_count"])
        print("集合统计：", client.get_collection_stats(COLLECTION_NAME))
    finally:
        client.close()


if __name__ == "__main__":
    main()
```

### 6.8 删除实体

删除实体通过实体主键定位。这个独立示例会创建临时集合、插入一条占位记录、取得 AutoID，再删除它。删除的示例如下：

```python
import os
import uuid

from dotenv import load_dotenv
from pymilvus import DataType, MilvusClient

load_dotenv()

DENSE_DIM = 1024
TEXT_MAX_BYTES = 8192
COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "vibe_course_rag_ch5")


def get_milvus_client():
    return MilvusClient(
        uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
        token=os.getenv("MILVUS_TOKEN", ""),
    )


def create_collection(client, name):
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("text", DataType.VARCHAR, max_length=TEXT_MAX_BYTES)
    schema.add_field("metadata", DataType.JSON)

    indexes = client.prepare_index_params()
    indexes.add_index(field_name="vector", index_type="HNSW", metric_type="L2",
                      params={"M": 16, "efConstruction": 128})
    indexes.add_index(field_name="sparse_vector",
                      index_type="SPARSE_INVERTED_INDEX", metric_type="IP")
    client.create_collection(name, schema=schema, index_params=indexes)


def main():
    client = get_milvus_client()
    name = COLLECTION_NAME + "_delete_demo_" + uuid.uuid4().hex[:8]
    created = False
    try:
        create_collection(client, name)
        created = True

        # 只演示增删：占位向量不表示真实语义。
        row = {
            "vector": [0.0] * DENSE_DIM,
            "sparse_vector": {27: 1.0},
            "text": "用于删除演示的占位记录。",
            "metadata": {"source": "1.LangChain.docx", "format": "docx",
                         "demo": "delete-only"},
        }
        inserted = client.insert(name, [row])
        client.flush(name)
        client.load_collection(name)
        entity_id = inserted["ids"][0]

        print("删除前：", list(client.get(
            name, ids=[entity_id],
            output_fields=["id", "text", "metadata"],
            consistency_level="Strong")))

        print("删除结果：", client.delete(name, ids=[entity_id]))
        client.flush(name)

        print("删除后：", list(client.get(
            name, ids=[entity_id],
            output_fields=["id", "text", "metadata"],
            consistency_level="Strong")))
    finally:
        if created:
            client.drop_collection(name)
        client.close()


if __name__ == "__main__":
    main()
```

### 6.9 向量检索

Milvus 可以对向量执行精确或近似检索，实际方式与索引有关。检索前，问题也要经过兼容的编码模型，再交给对应字段。

| 参数          | 含义               | 注意事项                                                 |
| ------------- | ------------------ | -------------------------------------------------------- |
| data          | 一批查询向量       | 一个问题也要放在外层列表中                               |
| anns_field    | 参与比较的向量字段 | 稠密用 `vector`，稀疏用 `sparse_vector`                  |
| limit         | 返回候选数量 TopK  | 不承诺这些候选都足以作答                                 |
| metric_type   | 度量方式           | 与建索引时一致                                           |
| output_fields | 需要返回的实体字段 | 取回 `text` 与 `metadata` 才能构造依据                   |
| ef            | HNSW 查询搜索范围  | 与建索引的 `efConstruction` 区分，通常要大于等于 `limit` |

使用示例如下：

```python
import hashlib
import math
import os
import time
from functools import lru_cache
from pathlib import Path

from docx import Document as WordDocument
from docx.text.paragraph import Paragraph
from dotenv import load_dotenv
from FlagEmbedding import BGEM3FlagModel
from idna import encode
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import DataType, MilvusClient

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

SOURCE_DIR = PROJECT_DIR / "data"
DOCX_PATH = SOURCE_DIR / "LangChain.docx"
COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "vibe_course_rag_ch5")
BGE_M3_MODEL = os.getenv("BGE_M3_MODEL", "BAAI/bge-m3")
DENSE_DIM = 1024
TEXT_MAX_BYTES = 8192
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
DEMO_QUERY = "为什么需要 LangChain 框架"

if not DOCX_PATH.is_file():
    raise FileNotFoundError(f"找不到资料：{DOCX_PATH}")

_fingerprint = hashlib.sha256()
_fingerprint.update(DOCX_PATH.name.encode("utf-8"))
_fingerprint.update(DOCX_PATH.read_bytes())
CORPUS_FINGERPRINT = _fingerprint.hexdigest()


def get_milvus_client():
    return MilvusClient(
        uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
        token=os.getenv("MILVUS_TOKEN", ""),
    )


def load_langchain_docx(docx_path=DOCX_PATH):
    """按段落、表格在文件中的先后顺序读取 Word 正文。"""
    document = WordDocument(docx_path)
    blocks = []
    paragraph_count = 0
    table_count = 0
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            if block.text.strip():
                paragraph_count += 1
                blocks.append(block.text.strip())
        else:
            table_count += 1
            # 表格逐行保存单元格关系，避免内容顺序被打乱。
            for row in block.rows:
                values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(values):
                    blocks.append(" | ".join(values))

    content = "\n\n".join(blocks)
    if not content.strip():
        raise ValueError(f"{docx_path.name} 没有读到正文")

    return [Document(
        page_content=content,
        metadata={
            "source": docx_path.name,
            "subject": "LangChain",
            "format": "docx",
            "paragraphs": paragraph_count,
            "tables": table_count,
        },
    )]


def split_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("要求 0 <= chunk_overlap < chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "……", "，", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = [chunk for chunk in splitter.split_documents(documents)
              if chunk.page_content.strip()]
    counters = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        counters[source] = counters.get(source, 0) + 1
        chunk.metadata["chunk_id"] = counters[source]
    return chunks


@lru_cache(maxsize=1)
def get_bge_m3_model(model_name):
    return BGEM3FlagModel(model_name, use_fp16=False, devices=["cpu"])


def encode_texts(model, texts):
    return model.encode(
        texts,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
        max_length=1024,
        batch_size=8,
    )


def clean_dense(raw):
    vector = [float(value) for value in raw]
    if len(vector) != DENSE_DIM or not all(math.isfinite(v) for v in vector):
        raise ValueError("稠密向量维度或数值异常")
    return vector


def clean_sparse(raw):
    vector = {int(key): float(value) for key, value in raw.items()
              if float(value) != 0}
    if not vector or any(key < 0 or not math.isfinite(value)
                         for key, value in vector.items()):
        raise ValueError("稀疏向量坐标或数值异常")
    return vector

def encode_query(model, query):
    """把问题编码成一对稠密/稀疏向量，供两种检索分别使用"""
    encoded = encode_texts(model, [query])
    return (clean_dense(encoded["dense_vecs"][0]),
            clean_sparse(encoded["lexical_weights"][0]))

def prepare_rows(chunks, encoded):
    dense_vectors = encoded["dense_vecs"]
    sparse_vectors = encoded["lexical_weights"]
    if len(chunks) != len(dense_vectors) or len(chunks) != len(sparse_vectors):
        raise ValueError("文本块与向量数量不一致")

    rows = []
    for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors):
        if len(chunk.page_content.encode("utf-8")) > TEXT_MAX_BYTES:
            raise ValueError("正文超过数据库字段的 UTF-8 字节上限")
        rows.append({
            "vector": clean_dense(dense),
            "sparse_vector": clean_sparse(sparse),
            "text": chunk.page_content,
            "metadata": {
                **chunk.metadata,
                "embedding_model": BGE_M3_MODEL,
                "corpus_fingerprint": CORPUS_FINGERPRINT,
            },
        })
    return rows


def create_collection(client, name=COLLECTION_NAME):
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("text", DataType.VARCHAR, max_length=TEXT_MAX_BYTES)
    schema.add_field("metadata", DataType.JSON)

    indexes = client.prepare_index_params()
    indexes.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="L2",
        params={"M": 16, "efConstruction": 128},
    )
    indexes.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
    )
    client.create_collection(name, schema=schema, index_params=indexes)
    print("集合已创建：", name)


def collection_field_names(client, name):
    description = client.describe_collection(name)
    return {field["name"] for field in description["fields"]}


def ensure_learning_index(client, name=COLLECTION_NAME):
    """集合不存在就建；已存在则核对结构和资料版本后复用。

    返回 True 表示已有可用索引，本次无需重新入库。
    """
    if not client.has_collection(name):
        create_collection(client, name)
        return False

    fields = collection_field_names(client, name)
    required = {"id", "vector", "sparse_vector", "text", "metadata"}
    if not required.issubset(fields):
        raise RuntimeError(
            f"集合 {name} 的字段为 {sorted(fields)}，不是本章的五字段结构。"
            f"请删除该集合，或设置新的 MILVUS_COLLECTION。"
        )

    client.load_collection(name)
    stored = client.query(
        name,
        filter="id >= 0",
        output_fields=["metadata"],
        limit=1,
        consistency_level="Strong",
    )
    if not stored:
        # 结构正确但集合为空，继续走入库流程。
        return False

    metadata = stored[0].get("metadata") or {}
    if (metadata.get("embedding_model") != BGE_M3_MODEL or
            metadata.get("corpus_fingerprint") != CORPUS_FINGERPRINT):
        raise RuntimeError(
            "现有集合的模型或资料版本与本章不一致。"
            "请设置新的 MILVUS_COLLECTION，或先删除该集合。"
        )

    print("复用已有索引：", name,
          "条数：", client.get_collection_stats(name)["row_count"])
    return True

def dense_search(client, model, query, limit=3, name=COLLECTION_NAME):
    dense, _ = encode_query(model, query)
    return client.search(
        name,
        data=[dense],
        anns_field="vector",
        limit=limit,
        search_params={"metric_type": "L2", "params": {"ef": 64}},
        output_fields=["text", "metadata"],
        consistency_level="Strong",
    )


def sparse_search(client, model, query, limit=3, name=COLLECTION_NAME):
    _, sparse = encode_query(model, query)
    return client.search(
        name,
        data=[sparse],
        anns_field="sparse_vector",
        limit=limit,
        search_params={"metric_type": "IP", "params": {}},
        output_fields=["text", "metadata"],
        consistency_level="Strong",
    )


def show_hits(title, results, max_chars=120):
    print("\n" + title)
    hits = results[0] if results else []
    for rank, hit in enumerate(hits, 1):
        entity = hit.get("entity", {})
        text = entity.get("text", "").replace("\n", " ")
        metadata = entity.get("metadata", {})
        print(f"排名 {rank} | 主键 {hit['id']} | 分数/距离 {hit['distance']:.4f}")
        print(f"正文：{text[:max_chars]}")
        print(f"来源：{metadata.get('source')} | 块号：{metadata.get('chunk_id')}")

def main():
    client = get_milvus_client()
    try:
        if not ensure_learning_index(client):

            documents = load_langchain_docx()
            chunks = split_documents(documents)
            print(f"文件：{DOCX_PATH.name}，字符 {len(documents[0].page_content)}，"
                f"切块 {len(chunks)}")

            model = get_bge_m3_model(BGE_M3_MODEL)
            print("嵌入模型：", BGE_M3_MODEL)
            print(f"正在编码 {len(chunks)} 个切块……")
            started = time.time()
            encoded = encode_texts(model, [chunk.page_content for chunk in chunks])
            print(f"编码完成，用时 {time.time() - started:.1f} 秒")

            rows = prepare_rows(chunks, encoded)
            if not rows:
                raise ValueError("没有可入库的正文")

            result = client.insert(COLLECTION_NAME, rows)
            client.flush(COLLECTION_NAME)
            client.load_collection(COLLECTION_NAME)
            print("写入条数：", result["insert_count"])
            print("集合统计：", client.get_collection_stats(COLLECTION_NAME))

        model = get_bge_m3_model(BGE_M3_MODEL)
        print("\n查询：", DEMO_QUERY)
        show_hits("稠密检索（向量语义）", dense_search(client, model, DEMO_QUERY))
        show_hits("稀疏检索（向量语义）", sparse_search(client, model, DEMO_QUERY))

    finally:
        client.close()


if __name__ == "__main__":
    main()
```

### 6.10 RRF

如果稠密检索找到表达相近的段落，稀疏检索突出相关术语，我们可以把两路候选融合。

重排序是在已召回候选中调整顺序，不会凭空补出两路都没找到的资料。这里使用 RRF，也就是倒数排名融合。

**RRF 分为以下三步：**

>1. 收集各路排名；
>2. 把每个排名转换成贡献 `1 / (k + rank)`；
>3. 把同一实体在各路的贡献相加，按总分排序。

总的计算公式为：$$\text{score}(d) = \sum \frac{1}{k + \text{rank}_i(d)}$$，其中k为**平滑参数。**

### 6.11 标量检索与范围筛选

有的查询需求并不要求“语义相近”，而是要按照条件去精确筛选。这时候就要通过query的filter来完成了。如下所示：

```python
def scalar_queries(client, name=COLLECTION_NAME):
    by_text = client.query(
        name,
        filter='text like "%Runnable%"',
        output_fields=["id", "text"],
        limit=3,
        consistency_level="Strong",
    )
    by_format = client.query(
        name,
        filter='metadata["format"] == "docx"',
        output_fields=["id", "metadata"],
        limit=3,
        consistency_level="Strong",
    )
    by_subject = client.query(
        name,
        filter='metadata["subject"] == "LangChain"',
        output_fields=["id", "text", "metadata"],
        limit=3,
        consistency_level="Strong",
    )

    print("正文包含 Runnable 的前 3 条：", len(by_text))
    for row in by_text:
        print(row["id"], row["text"][:60].replace("\n", " "))

    print("format == docx 的前 3 条：", len(by_format))
    for row in by_format:
        metadata = row["metadata"]
        print(row["id"], metadata.get("source"),
              metadata.get("format"), metadata.get("chunk_id"))
    return by_text, by_format, by_subject
```

在这个里面，query是没有向量的，search是有向量的。

## 7 生成

### 7.1 从检索结果构造上下文

检索结果不能原样全部塞给模型。我们应取出实际正文，保留来源，按顺序编号，再与问题组成消息。如下所示：

```python
from pathlib import Path
from dotenv import load_dotenv

# 以脚本所在目录（RAG_ 项目根目录）为基准，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

import hashlib
from langchain_core.documents import Document

SOURCE_DIR = PROJECT_DIR / "学习资料"
DOCX_PATH = SOURCE_DIR / "第一章：什么是 Vibe Coding.docx"
PDF_PATH = SOURCE_DIR / "第一章：什么是 Vibe Coding.pdf"
for source_path in (DOCX_PATH, PDF_PATH):
    if not source_path.is_file():
        raise FileNotFoundError(f"找不到资料：{source_path}；请确认它与脚本同目录")
fingerprint = hashlib.sha256()
for source_path in (DOCX_PATH, PDF_PATH):
    fingerprint.update(source_path.name.encode("utf-8"))
    fingerprint.update(source_path.read_bytes())
CORPUS_FINGERPRINT = fingerprint.hexdigest()

from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_word_for_index():
    from docx import Document as WordDocument
    from docx.text.paragraph import Paragraph

    document = WordDocument(DOCX_PATH)
    blocks = []
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            if block.text.strip():
                blocks.append(block.text.strip())
        else:
            # 依照文件中的段落、表格顺序读取，表格逐行保存单元格关系。
            for row in block.rows:
                values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(values):
                    blocks.append(" | ".join(values))
    content = "\n\n".join(blocks)
    if not content.strip():
        raise ValueError("Word 没有读到正文，请检查文件或选择其他解析方式")
    return [Document(
        page_content=content,
        metadata={"source": DOCX_PATH.name, "subject": "Vibe Coding", "format": "docx"},
    )]

def load_pdf_for_index():
    import pymupdf

    documents = []
    with pymupdf.open(PDF_PATH) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text("text", sort=True).strip()
            if content:
                documents.append(Document(
                    page_content=content,
                    metadata={"source": PDF_PATH.name, "subject": "Vibe Coding",
                              "format": "pdf", "page": page_number},
                ))
    if not documents:
        raise ValueError("PDF 没有可提取的文本，请先使用 OCR 或 MinerU")
    return documents

def load_study_documents():
    word_documents = load_word_for_index()
    pdf_documents = load_pdf_for_index()
    documents = word_documents + pdf_documents
    print("Word 文档单元：", len(word_documents))
    print("PDF 文档单元：", len(pdf_documents))
    print("资料来源：", sorted({doc.metadata["source"] for doc in documents}))
    return documents

def split_documents(documents, chunk_size=400, chunk_overlap=50):
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("要求 0 <= chunk_overlap < chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "……", "，", " ", ""],
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        length_function=len, add_start_index=True,
    )
    chunks = [chunk for chunk in splitter.split_documents(documents)
              if chunk.page_content.strip()]
    counters = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        counters[source] = counters.get(source, 0) + 1
        chunk.metadata["chunk_id"] = counters[source]
    return chunks

def select_local_definition():
    chunks = split_documents(load_study_documents())
    selected = []
    for file_format in ("docx", "pdf"):
        candidates = [chunk for chunk in chunks if chunk.metadata.get("format") == file_format]
        chunk = next((item for item in candidates
                      if "Vibe Coding" in item.page_content and "自然语言" in item.page_content),
                     candidates[0] if candidates else None)
        if chunk is not None:
            selected.append({"id": len(selected) + 1, "distance": 0.0,
                             "entity": {"text": chunk.page_content, "metadata": chunk.metadata}})
    # 这里是从真实文件按词选片段，仅用于演示上下文格式，不声称执行了向量检索。
    return [selected]

def make_context(results, max_chars=6000):
    import re

    hits = results[0] if results else []
    parts, sources, seen_text = [], [], set()
    for hit in hits:
        entity = hit.get("entity", {})
        content = entity.get("text", "").strip()
        normalized = re.sub(r"\s+", "", content)
        if not content or normalized in seen_text:
            continue
        metadata = entity.get("metadata", {})
        number = len(parts) + 1
        page = metadata.get("page")
        location = f"第{page}页；" if page else ""
        block = (f"[{number}] {metadata.get('source', '未知来源')} / "
                 f"{location}块 {metadata.get('chunk_id', '未知')}\n{content}")
        if sum(map(len, parts)) + len(block) + 2 * len(parts) > max_chars:
            break
        parts.append(block)
        seen_text.add(normalized)
        sources.append({"number": number, "id": hit["id"], **metadata})
    return "\n\n".join(parts), sources

def main():
    # 本例专讲上下文格式，因此从真实文件按词选取定义片段。
    results = select_local_definition()
    context, sources = make_context(results)
    print("上下文：\n", context)
    print("来源：", sources)

if __name__ == "__main__":
    main()
```

