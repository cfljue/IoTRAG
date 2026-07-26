"""阿里云 IoT 文档分片脚本 — 按标题和段落分片，元数据从 JSONL 读取"""

import argparse
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "pre-data" / "raw_doc" / "aliyun-iot-docs"
DEFAULT_META_FILE = PROJECT_ROOT / "pre-data" / "chunks" / "aliyun_metadata.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "pre-data" / "chunks" / "aliyun_chunks.jsonl"

# ── 分片参数 ──
CHUNK_MIN = 150
CHUNK_TARGET_MAX = 800
CHUNK_HARD_MAX = 1500

FAQ_CATEGORY = "常见问题"


def _load_metadata(path: Path) -> dict[str, dict]:
    """加载元数据 JSONL → dict[相对路径, meta]"""
    result = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                meta = json.loads(line)
                result[meta["file"]] = meta
    return result


def _extract_page_id(source_url: str) -> str:
    if not source_url:
        return "unknown"
    parts = source_url.rstrip("/").rsplit("/", 1)[-1]
    return parts.replace(".html", "").replace(".md", "")


def _find_safe_split(lines: list[str], start: int, end: int, max_chars: int) -> int:
    best = end - 1
    count = 0
    for i in range(start, end):
        count += len(lines[i])
        if count >= max_chars:
            best = i
            break
    best = min(best, len(lines) - 1)
    if best <= start:
        return min(start + 1, len(lines) - 1)
    for i in range(best, start - 1, -1):
        stripped = lines[i].strip()
        if stripped == "":
            if i + 1 < len(lines) and not lines[i + 1].strip().startswith("|") and not lines[i + 1].strip().startswith("```"):
                return i
    return best


def _is_qa_page(body: str, meta: dict) -> bool:
    if meta.get("category") == FAQ_CATEGORY:
        return True
    if meta.get("handbook_type") == "faq":
        return True
    h2s = re.findall(r'^## .+$', body, re.MULTILINE)
    if len(h2s) >= 4 and len(body) < 6000:
        return True
    return False


def _split_by_headings(body: str) -> list[str]:
    sections = re.split(r'\n(?=## )', body)
    return [s.strip() for s in sections if s.strip()]


def _split_block(block: str) -> list[str]:
    chunks = []
    pending = ""
    lines = block.split("\n")
    i = 0
    current_lines = []

    while i < len(lines):
        line = lines[i]
        if (line.startswith("## ") or line.startswith("### ")) and current_lines:
            text = "\n".join(current_lines).strip()
            if len(text) >= CHUNK_MIN:
                chunks.append(text)
            else:
                pending = text
            current_lines = []

        current_lines.append(line)
        i += 1

        text = "\n".join(current_lines).strip()
        if len(text) > CHUNK_TARGET_MAX:
            split_point = _find_safe_split(current_lines, 0, len(current_lines), CHUNK_TARGET_MAX)
            if split_point < len(current_lines) - 1:
                chunk = "\n".join(current_lines[:split_point]).strip()
                if len(chunk) >= CHUNK_MIN:
                    if pending:
                        chunk = pending + "\n\n" + chunk
                        pending = ""
                    chunks.append(chunk)
                else:
                    pending = chunk
                current_lines = current_lines[split_point:]
            text2 = "\n".join(current_lines).strip()
            if len(text2) > CHUNK_HARD_MAX:
                split_point = _find_safe_split(current_lines, 0, len(current_lines), CHUNK_HARD_MAX)
                if split_point > 0:
                    chunk = "\n".join(current_lines[:split_point]).strip()
                    if pending:
                        chunk = pending + "\n\n" + chunk
                        pending = ""
                    chunks.append(chunk)
                    current_lines = current_lines[split_point:]

    if current_lines:
        text = "\n".join(current_lines).strip()
        if pending:
            text = pending + "\n\n" + text
        if len(text) >= CHUNK_MIN or chunks == []:
            chunks.append(text)
        else:
            if chunks:
                chunks[-1] = chunks[-1] + "\n\n" + text
            else:
                chunks.append(text)

    return chunks


def _merge_small_chunks(chunks: list[str], is_qa: bool) -> list[str]:
    if is_qa:
        return chunks
    merged = []
    for c in chunks:
        if len(c) < CHUNK_MIN and merged:
            merged[-1] = merged[-1] + "\n\n" + c
        else:
            merged.append(c)
    return merged


def chunk_one_file(path: Path, meta: dict) -> list[dict]:
    body = path.read_text(encoding="utf-8")
    if not body.strip():
        return []

    # 去掉顶部的 # 标题行（已在 meta.title 中）
    lines = body.split("\n")
    if lines and lines[0].startswith("# "):
        body = "\n".join(lines[1:]).strip()

    page_id = _extract_page_id(meta.get("source_url", ""))
    is_qa = _is_qa_page(body, meta)

    h2_count = len(re.findall(r'^## ', body, re.MULTILINE))

    if not h2_count:
        # 无 h2 标题：按空行边界切
        parts = re.split(r'\n\n+', body)
        raw_chunks = []
        current = ""
        for p in parts:
            current += ("\n\n" + p) if current else p
            if len(current) > CHUNK_TARGET_MAX:
                raw_chunks.append(current.strip())
                current = ""
        if current.strip():
            raw_chunks.append(current.strip())
    else:
        raw_chunks = []
        sections = _split_by_headings(body)
        for sec in sections:
            raw_chunks.extend(_split_block(sec))

    raw_chunks = _merge_small_chunks(raw_chunks, is_qa)

    results = []
    for idx, content in enumerate(raw_chunks, 1):
        m = re.match(r'^## (.+)', content)
        section = m.group(1).strip() if m else ""
        results.append({
            "chunk_id": f"ali-{page_id}-{idx:03d}",
            "source_url": meta.get("source_url", ""),
            "title": meta.get("title", ""),
            "section": section,
            "handbook_type": meta.get("handbook_type", ""),
            "category": meta.get("category", ""),
            "content": content,
            "chunk_index": idx,
            "total_chunks": len(raw_chunks),
            "char_count": len(content),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Split an Aliyun IoT Markdown corpus into JSONL chunks.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_META_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    metadata_file = args.metadata.expanduser().resolve()
    output_file = args.output.expanduser().resolve()
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    if not metadata_file.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_file}")

    metadata = _load_metadata(metadata_file)
    print(f"元数据: {len(metadata)} 条")

    all_chunks = []
    stats = {"docs": 0, "chunks": 0, "empty": 0, "errors": 0}

    for file_path in sorted(source_dir.rglob("*.md")):
        if file_path.name == "INDEX.md":
            continue
        rel = str(file_path.relative_to(source_dir))
        meta = metadata.get(rel)
        if not meta:
            # 回退元数据
            meta = {"file": rel, "title": file_path.stem, "source_url": "", "category": "产品介绍", "handbook_type": "concept", "section": ""}

        try:
            chunks = chunk_one_file(file_path, meta)
            if len(chunks) == 0:
                stats["empty"] += 1
            all_chunks.extend(chunks)
            stats["docs"] += 1
            stats["chunks"] += len(chunks)
        except Exception as e:
            print(f"  [ERR] {rel}: {e}")
            stats["errors"] += 1

    # 写入
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 统计
    sizes = [c["char_count"] for c in all_chunks]
    buckets = {"<150": 0, "150-800": 0, "800-1500": 0, ">1500": 0}
    for s in sizes:
        if s < 150: buckets["<150"] += 1
        elif s <= 800: buckets["150-800"] += 1
        elif s <= 1500: buckets["800-1500"] += 1
        else: buckets[">1500"] += 1

    print(f"\n文档数: {stats['docs']}  空文档: {stats['empty']}  错误: {stats['errors']}")
    print(f"总 chunk: {stats['chunks']}  平均: {sum(sizes)//max(len(sizes),1)} chars/chunk")
    for k, v in buckets.items():
        pct = v / max(stats['chunks'], 1) * 100
        print(f"  {k:>8s}: {v:>5d} ({pct:5.1f}%)")

    print(f"\n输出: {output_file}")


if __name__ == "__main__":
    main()
