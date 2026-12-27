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
