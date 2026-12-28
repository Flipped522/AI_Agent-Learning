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

