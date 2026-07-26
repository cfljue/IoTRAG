"""阿里云 IoT 文档元数据提取 — 遍历所有 MD 提取 title/source_url/category"""

import argparse
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "pre-data" / "raw_doc" / "aliyun-iot-docs"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "pre-data" / "chunks" / "aliyun_metadata.jsonl"

# 目录名 → category 映射
CATEGORY_MAP = {
    "开发参考":   "API参考",
    "操作指南":   "操作指南",
    "产品概述":   "产品介绍",
    "快速入门":   "最佳实践",
    "实践教程":   "最佳实践",
    "服务支持":   "常见问题",
}

# handbook_type 映射（保留兼容，实际不再用于过滤）
HANDBOOK_MAP = {
    "开发参考":   "api",
    "操作指南":   "guide",
    "产品概述":   "concept",
    "快速入门":   "guide",
    "实践教程":   "guide",
    "服务支持":   "faq",
}

URL_PATTERN = re.compile(r'https://help\.aliyun\.com/zh/iot/[^\s\)\?]+')
SPM_PATTERN = re.compile(r'\?spm=.*$')


def extract_from_file(path: Path, source_dir: Path) -> dict | None:
    """提取单个文件的元数据"""
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return None

    # title: 首个 # 标题
    title = path.stem
    m = re.search(r'^#\s+(.+)$', text, re.MULTILINE)
    if m:
        title = m.group(1).strip()

    # source_url: 文件中首个 help.aliyun.com 链接
    source_url = ""
    urls = URL_PATTERN.findall(text)
    if urls:
        source_url = urls[0]  # 取第一个匹配的 URL

    # category + handbook_type：从路径推断
    rel = path.relative_to(source_dir)
    parts = rel.parts
    top_dir = parts[0] if len(parts) > 1 else ""

    category = CATEGORY_MAP.get(top_dir, "产品介绍")
    handbook_type = HANDBOOK_MAP.get(top_dir, "concept")

    # section：从子目录名或第二个 # 标题推断
    section = parts[1] if len(parts) > 2 else ""

    return {
        "file": str(rel),
        "title": title,
        "source_url": source_url,
        "category": category,
        "handbook_type": handbook_type,
        "section": section,
    }


def main():
    parser = argparse.ArgumentParser(description="Extract metadata from an Aliyun IoT Markdown corpus.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    output_file = args.output.expanduser().resolve()
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    md_files = sorted(source_dir.rglob("*.md"))
    print(f"扫描到 {len(md_files)} 个 Markdown 文件")

    results = []
    for f in md_files:
        meta = extract_from_file(f, source_dir)
        if meta:
            results.append(meta)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as out:
        for r in results:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 统计
    cats = {}
    for r in results:
        c = r["category"]
        cats[c] = cats.get(c, 0) + 1

    print(f"提取元数据 {len(results)} 条")
    print(f"  有 source_url: {sum(1 for r in results if r['source_url'])} 条")
    print(f"  分类分布: {cats}")
    print(f"  输出文件: {output_file}")


if __name__ == "__main__":
    main()
