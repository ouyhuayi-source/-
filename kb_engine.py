import base64
import io
import json
import math
import os
import re
import sqlite3
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "01_原始资料"
ARCHIVE_DIR = BASE_DIR / "02_解析归档"
DB_DIR = BASE_DIR / "03_索引数据库"
OUTPUT_DIR = BASE_DIR / "04_学习产出"
NOTES_OUTPUT_DIR = OUTPUT_DIR / "笔记"
ENV_FILE = BASE_DIR / ".env"
DB_PATH = DB_DIR / "kb.sqlite3"
CATEGORIES_FILE = DB_DIR / "categories.json"

SUPPORTED_EXTS = {".pdf", ".pptx", ".docx", ".md", ".txt", ".py"}
DEFAULT_COURSES = ["机器学习", "深度学习", "示例课程", "我的笔记"]
DEFAULT_DOC_TYPES = ["论文", "课件", "作业", "实验报告", "错题笔记", "其他"]
MIN_TEXT_CHARS_WARNING = 60

# ---------- V3.1 检索与上下文策略升级参数 ----------
CURRENT_CHUNK_VERSION = 3      # 切分规则版本号；升级后首次扫描会自动用新规则重建索引（3=修复摘要生成后重建）
MIN_CHUNK_LEN = 300            # 合并相邻短段落时，每段最少达到的字数
MAX_CHUNK_LEN = 820            # 每段最多字数（超长段落按句子边界拆分）
MAX_KB_CHARS = 16000           # 全局总结 / 学习复习 Agent 喂给大模型的本地片段总字数上限
NORMAL_KB_CHARS = 8000         # 日常具体提问的本地片段总字数上限（大幅缩短首字等待时间）
SNIPPET_CAP = 900              # 单条片段截断长度
FULL_TEXT_MAX_CHARS = 25000    # 「单文件全文直读」的字数安全上限
MAX_PER_PAGE = 3               # 检索多样性：同一页最多被选中的片段数
DUP_RATIO_THRESHOLD = 0.6      # 检索去重：与已选片段内容重叠超过该比例即跳过
TOP_K_MAX = 24                 # 全局问题 / Agent 检索上限
NORMAL_TOP_K = 12              # 日常具体提问检索上限（减少无关上下文，提速明显）
RELEVANCE_REF_SCORE = 5.0      # 相关度换算基准：约 5 分视为 100% 相关
MIN_RELEVANCE_PERCENT = 8      # 低于该百分比视为明显无关，自动过滤（仅剔除通用词级别的弱匹配）
LOW_MATCH_PERCENT = 18         # 最高相关度低于该值 → 提示建议切换「知识库 + AI 知识」模式
GLOBAL_QUERY_KEYWORDS = (
    "总结", "大纲", "概要", "概览", "脉络", "考点", "通读", "摘要",
    "全局", "梳理", "结构", "归纳", "框架", "主线", "整体", "速览",
)

AGENT_DEFINITIONS = {
    "default": {
        "name": "普通助教",
        "skills": [],
        "description": "标准课程知识库问答助教",
    },
    "learn": {
        "name": "学习 Agent",
        "skills": ["outline", "prime", "learning-screen"],
        "description": "极简步骤清单 + 核心简讲 + 每轮只推进 1 小步（严格控量）",
    },
    "review": {
        "name": "复习 Agent",
        "skills": ["list", "feynman-learning"],
        "description": "精简速查卡(list) + 费曼逐点复述纠偏(feynman-learning)",
    },
    "exam": {
        "name": "考核 Agent",
        "skills": ["examiner"],
        "description": "由浅入深每次只出 1 题 + 0~10 分诊断打分 + 错点重讲(examiner)",
    },
}

API_PRESETS = {
    "DeepSeek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "阿里云百炼 (通义千问)": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
    "智谱 GLM": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-flash"),
    "硅基流动 (SiliconFlow)": ("https://api.siliconflow.cn/v1", "Qwen/Qwen2.5-7B-Instruct"),
    "OpenAI": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "Google Gemini (OpenAI兼容)": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
}


def ensure_dirs() -> None:
    """确保知识库核心目录存在（不会覆盖已有文件）。"""
    for folder in (RAW_DIR, ARCHIVE_DIR, DB_DIR, OUTPUT_DIR, NOTES_OUTPUT_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def load_env_config() -> dict:
    """读取 .env 配置，保留现有配置项并支持可选 Tavily 搜索 Key。"""
    config = {
        "api_key": os.environ.get("LLM_API_KEY", ""),
        "base_url": os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"),
        "model": os.environ.get("LLM_MODEL", "deepseek-chat"),
        "tavily_key": os.environ.get("TAVILY_API_KEY", ""),
    }
    if not ENV_FILE.exists():
        return config

    key_map = {
        "LLM_API_KEY": "api_key",
        "LLM_BASE_URL": "base_url",
        "LLM_MODEL": "model",
        "TAVILY_API_KEY": "tavily_key",
    }
    for raw_line in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key in key_map:
            config[key_map[key]] = val
    return config


def save_env_config(api_key: str, base_url: str, model: str, tavily_key: str = "") -> None:
    """更新 .env 配置，同时保留文件中其他用户自定义行。"""
    updates = {
        "LLM_API_KEY": api_key.strip(),
        "LLM_BASE_URL": base_url.strip(),
        "LLM_MODEL": model.strip(),
        "TAVILY_API_KEY": tavily_key.strip(),
    }
    existing_lines = []
    if ENV_FILE.exists():
        existing_lines = ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()

    seen = set()
    new_lines = []
    for raw_line in existing_lines:
        stripped = raw_line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                seen.add(k)
                continue
        new_lines.append(raw_line)

    for k, v in updates.items():
        if k not in seen and (v or k != "TAVILY_API_KEY"):
            new_lines.append(f"{k}={v}")

    ENV_FILE.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _ensure_column(conn: sqlite3.Connection, table: str, col_name: str, col_def: str) -> None:
    """平滑升级旧表结构，避免破坏已有数据库记录。"""
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if col_name not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")


def get_conn() -> sqlite3.Connection:
    """连接本地 SQLite 数据库并自动完成非破坏性表结构升级。"""
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS files (
            source_path TEXT PRIMARY KEY,
            mtime REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_path TEXT NOT NULL,
            source_file TEXT NOT NULL,
            course TEXT NOT NULL,
            week TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            date TEXT NOT NULL,
            page_or_slide TEXT NOT NULL,
            content TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            meta_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            message_id INTEGER NOT NULL,
            kind TEXT NOT NULL,
            text TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            message_id INTEGER,
            round_title TEXT NOT NULL DEFAULT '',
            subtitle TEXT NOT NULL DEFAULT '',
            content TEXT NOT NULL,
            course TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )

    _ensure_column(conn, "files", "source_file", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "files", "course", "TEXT NOT NULL DEFAULT '未分类课程'")
    _ensure_column(conn, "files", "week", "TEXT NOT NULL DEFAULT '未分组'")
    _ensure_column(conn, "files", "doc_type", "TEXT NOT NULL DEFAULT '其他'")
    _ensure_column(conn, "files", "summary", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "files", "char_count", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, "files", "is_scanned_suspect", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, "files", "full_summary", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "files", "chunk_version", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, "files", "updated_at", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "chat_sessions", "agent_role", "TEXT NOT NULL DEFAULT 'default'")
    _ensure_column(conn, "notes", "tag", "TEXT NOT NULL DEFAULT 'note'")
    _ensure_column(conn, "notes", "mastered", "INTEGER NOT NULL DEFAULT 0")

    legacy_rows = conn.execute("SELECT source_path FROM files WHERE source_file = ''").fetchall()
    for row in legacy_rows:
        sp = row["source_path"]
        chunk = conn.execute(
            "SELECT source_file, course, week, doc_type, date FROM chunks WHERE source_path = ? LIMIT 1",
            (sp,),
        ).fetchone()
        if chunk:
            char_sum = conn.execute(
                "SELECT COALESCE(SUM(LENGTH(content)), 0) FROM chunks WHERE source_path = ?",
                (sp,),
            ).fetchone()[0]
            conn.execute(
                """
                UPDATE files
                SET source_file = ?, course = ?, week = ?, doc_type = ?, char_count = ?, updated_at = ?
                WHERE source_path = ?
                """,
                (chunk["source_file"], chunk["course"], chunk["week"], chunk["doc_type"], char_sum, chunk["date"], sp),
            )

    conn.commit()
    return conn


# ---------- V3 自定义课程与资料类型标签管理 ----------
def _dedupe_list(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def load_categories() -> dict:
    """加载自定义课程与资料类型列表（保存在 03_索引数据库/categories.json）。"""
    ensure_dirs()
    if CATEGORIES_FILE.exists():
        try:
            data = json.loads(CATEGORIES_FILE.read_text(encoding="utf-8"))
            courses = _dedupe_list(data.get("courses", []))
            doc_types = _dedupe_list(data.get("doc_types", []))
            return {"courses": courses, "doc_types": doc_types or list(DEFAULT_DOC_TYPES)}
        except Exception:
            pass

    # 初次初始化：融合默认项、磁盘目录及数据库已有分类
    conn = get_conn()
    db_courses = [r[0] for r in conn.execute("SELECT DISTINCT course FROM files WHERE course != '' AND course != '未分类课程'").fetchall()]
    db_types = [r[0] for r in conn.execute("SELECT DISTINCT doc_type FROM files WHERE doc_type != ''").fetchall()]
    conn.close()
    dir_courses = [p.name for p in RAW_DIR.iterdir() if p.is_dir() and p.name != "上传资料"]

    cats = {
        "courses": _dedupe_list(DEFAULT_COURSES + db_courses + dir_courses),
        "doc_types": _dedupe_list(DEFAULT_DOC_TYPES + db_types),
    }
    save_categories(cats)
    return cats


def save_categories(cats: dict) -> dict:
    """持久化自定义分类列表到 JSON 文件。"""
    ensure_dirs()
    clean = {
        "courses": _dedupe_list(cats.get("courses", [])),
        "doc_types": _dedupe_list(cats.get("doc_types", [])) or ["其他"],
    }
    CATEGORIES_FILE.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    return clean


def add_category(kind: str, name: str) -> dict:
    """新增自定义课程或资料类型。"""
    clean_name = name.strip()[:40]
    if not clean_name:
        raise ValueError("名称不能为空")
    cats = load_categories()
    key = "courses" if kind == "course" else "doc_types"
    if clean_name in cats[key]:
        raise ValueError(f"「{clean_name}」已存在")
    cats[key].append(clean_name)
    return save_categories(cats)


def rename_category(kind: str, old_name: str, new_name: str) -> dict:
    """重命名课程或资料类型，并同步更新数据库已有文件归属。"""
    old_clean = old_name.strip()
    new_clean = new_name.strip()[:40]
    if not old_clean or not new_clean:
        raise ValueError("名称不能为空")
    cats = load_categories()
    key = "courses" if kind == "course" else "doc_types"
    col = "course" if kind == "course" else "doc_type"

    cats[key] = _dedupe_list([new_clean if item == old_clean else item for item in cats[key]])
    if new_clean not in cats[key]:
        cats[key].append(new_clean)
    save_categories(cats)

    conn = get_conn()
    conn.execute(f"UPDATE files SET {col} = ? WHERE {col} = ?", (new_clean, old_clean))
    conn.execute(f"UPDATE chunks SET {col} = ? WHERE {col} = ?", (new_clean, old_clean))
    conn.commit()
    conn.close()
    return cats


def delete_category(kind: str, name: str) -> dict:
    """删除自定义课程或资料类型，原文件自动退回兜底分类，不丢失数据。"""
    target = name.strip()
    cats = load_categories()
    key = "courses" if kind == "course" else "doc_types"
    col = "course" if kind == "course" else "doc_type"
    fallback = "未分类课程" if kind == "course" else "其他"

    if kind == "doc_type" and target == "其他":
        raise ValueError("「其他」为兜底类型，不可删除")

    cats[key] = [item for item in cats[key] if item != target]
    if kind == "doc_type" and "其他" not in cats[key]:
        cats[key].append("其他")
    save_categories(cats)

    conn = get_conn()
    conn.execute(f"UPDATE files SET {col} = ? WHERE {col} = ?", (fallback, target))
    conn.execute(f"UPDATE chunks SET {col} = ? WHERE {col} = ?", (fallback, target))
    conn.commit()
    conn.close()
    return cats


def sanitize_filename(name: str) -> str:
    """清理 Windows 不允许的文件名字符。"""
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", Path(name).name).strip()
    return cleaned or f"未命名资料_{datetime.now().strftime('%H%M%S')}.txt"


def extract_rule_metadata(file_path: Path) -> dict:
    """根据文件夹层级和文件名规则推断基础元数据。"""
    rel = file_path.relative_to(RAW_DIR)
    folder_course = rel.parts[0] if len(rel.parts) > 1 else "未分类课程"
    if folder_course == "上传资料":
        folder_course = "未分类课程"

    name = file_path.stem
    week_match = re.search(r"(W\d+|第\s*\d+\s*周)", name, re.IGNORECASE)
    week = week_match.group(1).replace(" ", "") if week_match else "未分组"

    lower_name = name.lower()
    if any(k in lower_name for k in ("论文", "paper", "arxiv")):
        doc_type = "论文"
    elif any(k in lower_name for k in ("课件", "ppt", "slide", "讲义")):
        doc_type = "课件"
    elif any(k in lower_name for k in ("实验", "lab", "report")):
        doc_type = "实验报告"
    elif any(k in lower_name for k in ("作业", "homework", "hw")):
        doc_type = "作业"
    elif any(k in lower_name for k in ("错题", "笔记", "note", "总结")):
        doc_type = "错题笔记"
    else:
        doc_type = "其他"

    cats = load_categories()
    if doc_type not in cats["doc_types"]:
        doc_type = "其他" if "其他" in cats["doc_types"] else cats["doc_types"][0]

    mtime_str = datetime.fromtimestamp(file_path.stat().st_mtime).strftime("%Y-%m-%d")
    return {
        "course": folder_course,
        "week": week,
        "doc_type": doc_type,
        "summary": "",
        "date": mtime_str,
        "source_file": file_path.name,
        "source_path": str(rel).replace("\\", "/"),
    }


def read_text_with_fallback(file_path: Path) -> str:
    """兼容 UTF-8 与 Windows 常见的 GBK/GB18030 中文编码。"""
    for enc in ("utf-8", "gbk", "gb18030"):
        try:
            return file_path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return file_path.read_text(encoding="utf-8", errors="ignore")


def parse_docx_pure(file_path: Path) -> str:
    """使用标准库 zipfile + XML 提取 DOCX 段落文本。"""
    paragraphs = []
    with zipfile.ZipFile(file_path) as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        root = ET.fromstring(zf.read("word/document.xml"))
        for elem in root.iter():
            if elem.tag.endswith("}p"):
                texts = [t.text for t in elem.iter() if t.tag.endswith("}t") and t.text]
                line = "".join(texts).strip()
                if line:
                    paragraphs.append(line)
    return "\n".join(paragraphs)


def parse_pptx_pure(file_path: Path) -> list[tuple[str, str]]:
    """使用标准库按幻灯片顺序提取 PPTX 每页文本。"""
    pages: list[tuple[str, str]] = []
    with zipfile.ZipFile(file_path) as zf:
        slide_names = [
            n for n in zf.namelist()
            if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)
        ]
        slide_names.sort(key=lambda s: int(re.search(r"slide(\d+)\.xml", s).group(1)))

        for idx, slide_name in enumerate(slide_names, start=1):
            root = ET.fromstring(zf.read(slide_name))
            lines = []
            for elem in root.iter():
                if elem.tag.endswith("}p"):
                    texts = [t.text for t in elem.iter() if t.tag.endswith("}t") and t.text]
                    line = "".join(texts).strip()
                    if line:
                        lines.append(line)
            if lines:
                pages.append((f"第 {idx} 页幻灯片", "\n".join(lines)))
    return pages


def parse_file_to_pages(file_path: Path) -> tuple[list[tuple[str, str]], int, bool]:
    """解析多格式文件，返回 ([(页码标签, 文本)], 有效总字数, 是否疑似扫描件)。"""
    suffix = file_path.suffix.lower()
    pages: list[tuple[str, str]] = []
    real_char_count = 0

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("缺少 pypdf 库，请重新运行 启动学习助手.bat 完成安装。") from exc
        reader = PdfReader(str(file_path))
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                real_char_count += len(text)
                pages.append((f"第 {idx} 页", text))
            else:
                pages.append((f"第 {idx} 页", "[提示：该页未提取到文字，可能是纯图片或扫描件]"))
        is_scanned = len(reader.pages) > 0 and real_char_count < MIN_TEXT_CHARS_WARNING
        return pages, real_char_count, is_scanned

    if suffix == ".pptx":
        pages = parse_pptx_pure(file_path)
        real_char_count = sum(len(c) for _, c in pages)
        return pages, real_char_count, real_char_count < 20

    if suffix == ".docx":
        text = parse_docx_pure(file_path).strip()
        if text:
            pages.append(("全文", text))
            real_char_count = len(text)
        return pages, real_char_count, real_char_count < 10

    if suffix in {".md", ".txt", ".py"}:
        text = read_text_with_fallback(file_path).strip()
        if text:
            pages.append(("全文", text))
            real_char_count = len(text)
        return pages, real_char_count, False

    return pages, 0, False


def chunk_text(text: str, max_len: int = 550, overlap: int = 80) -> list[str]:
    """按固定长度切分长文本并保留上下文重叠（旧接口保留备用）。"""
    if len(text) <= max_len:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_len
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def _split_long_para(para: str, max_len: int) -> list[str]:
    """把超长段落按句子边界（。！？；）拆成不超过 max_len 的小段；无标点的超长句再硬切。"""
    pieces: list[str] = []
    buf = ""
    for sent in re.split(r"(?<=[。！？!?；;])", para):
        sent = sent.strip()
        if not sent:
            continue
        if len(buf) + len(sent) <= max_len:
            buf += sent
        else:
            if buf:
                pieces.append(buf)
            while len(sent) > max_len:
                pieces.append(sent[:max_len])
                sent = sent[max_len:]
            buf = sent
    if buf:
        pieces.append(buf)
    return pieces


def _chunk_paragraphs(page_label: str, text: str, min_len: int, max_len: int) -> list[tuple[str, str]]:
    """按段落合并相邻短段：每段约 min_len~max_len 字，并带页码标签前缀，减少无意义碎片。"""
    out: list[tuple[str, str]] = []
    buf = ""

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            out.append((page_label, f"【{page_label}】\n{buf.strip()}"))
        buf = ""

    for para in (p.strip() for p in text.split("\n") if p.strip()):
        if len(para) > max_len:
            flush()
            for sub in _split_long_para(para, max_len):
                out.append((page_label, f"【{page_label}】\n{sub}"))
            continue
        if buf and len(buf) + 1 + len(para) > max_len:
            flush()
            buf = para
        else:
            buf = (buf + "\n" + para) if buf else para
        if len(buf) >= min_len:
            flush()
    flush()
    return out


def save_markdown_archive(file_path: Path, meta: dict, pages: list[tuple[str, str]]) -> None:
    """将提取后的纯文本备份为 Markdown 到 02_解析归档。"""
    archive_path = ARCHIVE_DIR / sanitize_filename(meta["course"]) / f"{file_path.stem}.md"
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {file_path.name}",
        f"- 课程：{meta['course']} | 周次：{meta['week']} | 类型：{meta['doc_type']} | 日期：{meta['date']}",
    ]
    if meta.get("summary"):
        lines.append(f"- 摘要：{meta['summary']}\n")
    else:
        lines.append("")
    for page_label, content in pages:
        lines.append(f"## {page_label}\n{content}\n")
    archive_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_sse_lines(lines_iter) -> str:
    """从 SSE 流式响应行中拼接模型输出的正式正文内容。"""
    parts: list[str] = []
    for raw_line in lines_iter:
        line = raw_line.decode("utf-8", errors="ignore") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)
        line = line.strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        if delta.get("content"):
            parts.append(delta["content"])
        elif choices[0].get("message", {}).get("content"):
            parts.append(choices[0]["message"]["content"])
    return "".join(parts).strip()


def _post_openai_chat(
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.3,
    timeout: int = 240,
    use_stream: bool = True,
) -> str:
    """通用 OpenAI 兼容对话请求封装：默认流式接收，避免大文件/慢推理触发 Read Timed Out。"""
    endpoint = base_url.strip().rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"

    def send_once(stream_flag: bool) -> str:
        payload = json.dumps(
            {
                "model": model.strip(),
                "messages": messages,
                "temperature": temperature,
                "stream": stream_flag,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key.strip()}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if stream_flag and "text/event-stream" in ctype:
                return _parse_sse_lines(resp)

            raw_body = resp.read().decode("utf-8", errors="ignore")
            if raw_body.lstrip().startswith("data:"):
                return _parse_sse_lines(raw_body.splitlines())
            data = json.loads(raw_body)
            return data["choices"][0]["message"]["content"]

    try:
        content = send_once(use_stream)
        if not content and use_stream:
            content = send_once(False)
        return content
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="ignore")
        if use_stream and err.code == 400:
            return _post_openai_chat(api_key, base_url, model, messages, temperature, timeout, use_stream=False)
        raise RuntimeError(f"HTTP {err.code} 错误：{detail[:300]}") from err
    except (urllib.error.URLError, TimeoutError) as err:
        reason = getattr(err, "reason", err)
        raise RuntimeError(f"网络连接或等待超时：{reason}（若文件过大，建议只勾选 1~2 个核心文件）") from err


def stream_openai_chat(
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.3,
    timeout: int = 240,
):
    """真正端到端流式生成器：逐段 yield ('reasoning', text) 或 ('content', text)，让网页 1~3 秒就能看到打字机输出。"""
    endpoint = base_url.strip().rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"

    payload = json.dumps(
        {
            "model": model.strip(),
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key.strip()}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" in ctype:
                got_content = False
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if rc:
                        yield ("reasoning", str(rc))
                    txt = delta.get("content")
                    if txt:
                        got_content = True
                        yield ("content", str(txt))
                    elif choices[0].get("message", {}).get("content"):
                        got_content = True
                        yield ("content", str(choices[0]["message"]["content"]))
                if got_content:
                    return
            else:
                raw_body = resp.read().decode("utf-8", errors="ignore")
                if raw_body.lstrip().startswith("data:"):
                    full = _parse_sse_lines(raw_body.splitlines())
                    if full:
                        yield ("content", full)
                        return
                data = json.loads(raw_body)
                full = data["choices"][0]["message"]["content"]
                if full:
                    yield ("content", full)
                    return
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="ignore")
        if err.code == 400:
            full = _post_openai_chat(api_key, base_url, model, messages, temperature, timeout, use_stream=False)
            if full:
                yield ("content", full)
            return
        raise RuntimeError(f"HTTP {err.code} 错误：{detail[:300]}") from err
    except (urllib.error.URLError, TimeoutError) as err:
        reason = getattr(err, "reason", err)
        raise RuntimeError(f"网络连接或等待超时：{reason}（若文件过大，建议只勾选 1~2 个核心文件）") from err

    # 若流式未返回正文，兜底走一次非流式
    full = _post_openai_chat(api_key, base_url, model, messages, temperature, timeout, use_stream=False)
    if full:
        yield ("content", full)


def ai_classify_metadata(base_meta: dict, sample_text: str, cfg: dict | None = None) -> tuple[dict, bool]:
    """调用大模型，优先从用户自定义的课程与类型列表中自动归类，并生成一句话摘要。"""
    cfg = cfg or load_env_config()
    api_key = (cfg.get("api_key") or "").strip()
    if not api_key or "换成你的" in api_key or not sample_text.strip():
        return base_meta, False

    cats = load_categories()
    course_choices = cats["courses"] + ["未分类课程"]
    type_choices = cats["doc_types"]

    prompt = (
        "请根据以下学习资料的文件名、所在路径和开头内容，从我给定的候选分类中为其归类，并生成一句话摘要。\n"
        "只返回一个合法 JSON 对象，不要输出任何额外文字：\n"
        f'- "course": 尽量从以下已有课程中选择最匹配的一项：{json.dumps(course_choices, ensure_ascii=False)}；如果确实是一门全新的课程，也可直接写出简短课程名（如「算法导论」）。\n'
        f'- "week": 周次（如 W01、W03；看不出填「未分组」）\n'
        f'- "doc_type": 必须严格从以下列表中选一个：{json.dumps(type_choices, ensure_ascii=False)}\n'
        '- "summary": 30字以内的中文一句话核心摘要\n\n'
        f"文件名：{base_meta['source_file']}\n"
        f"所在路径：{base_meta['source_path']}\n"
        f"内容节选：\n{sample_text[:1500]}"
    )

    try:
        raw = _post_openai_chat(
            api_key=api_key,
            base_url=cfg.get("base_url", ""),
            model=cfg.get("model", ""),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            timeout=60,
            use_stream=False,
        )
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return base_meta, False
        parsed = json.loads(match.group(0))

        updated = dict(base_meta)
        if parsed.get("course") and isinstance(parsed["course"], str):
            ai_course = parsed["course"].strip()[:40]
            if updated["course"] == "未分类课程" and ai_course:
                updated["course"] = ai_course
                # 若 AI 识别出新课程名，自动加入分类配置方便筛选
                if ai_course != "未分类课程" and ai_course not in cats["courses"]:
                    cats["courses"].append(ai_course)
                    save_categories(cats)
        if parsed.get("week") and isinstance(parsed["week"], str):
            if updated["week"] == "未分组":
                updated["week"] = parsed["week"].strip()[:20]
        if parsed.get("doc_type") in type_choices:
            updated["doc_type"] = parsed["doc_type"]
        if parsed.get("summary") and isinstance(parsed["summary"], str):
            updated["summary"] = parsed["summary"].strip()[:100]
        return updated, True
    except Exception:
        return base_meta, False


def _parse_llm_json(raw: str) -> dict | None:
    """宽容地解析大模型返回的 JSON：先直接解析；失败则修复字符串内换行后重试（大模型常见坏格式）。"""
    if not raw:
        return None
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    blob = match.group(0)
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        # 修复：把引号字符串内部的真实换行转成 \n 转义，再试一次
        repaired = re.sub(
            r'"(?:[^"\\]|\\.)*"',
            lambda m: m.group(0).replace("\n", "\\n").replace("\r", ""),
            blob,
        )
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            return None


def ai_generate_full_summary(meta: dict, pages: list[tuple[str, str]], cfg: dict | None = None) -> str:
    """入库时调用大模型，生成整份文件的「全文摘要 + 章节大纲」，存进 files.full_summary 元数据。"""
    cfg = cfg or load_env_config()
    api_key = (cfg.get("api_key") or "").strip()
    if not api_key or "换成你的" in api_key or not pages:
        return ""

    total_chars = sum(len(c) for _, c in pages)
    if total_chars < 200:
        return ""

    # 抽样：首页 + 均匀分布的中间页 + 末页，控制输入总量，避免超长文档烧额度
    n = len(pages)
    idxs = sorted({0, n - 1} | {i for i in range(1, n - 1, max(1, (n - 2) // 5))})
    sample_parts = [f"「{pages[i][0]}」{pages[i][1][:600]}" for i in idxs]
    sample = "\n".join(sample_parts)[:4000]

    prompt = (
        "你是学习资料分析助手。请通读下面的「文档抽样内容」，生成全局信息。\n"
        "只返回一个合法 JSON 对象，不要输出任何额外文字：\n"
        '- "full_summary": 全文核心内容总结，中文，不超过 300 字，讲清这份资料到底讲了什么、逻辑主线是什么\n'
        '- "outline": 章节/主题大纲，用 JSON 字符串数组表示（每条一个字符串，例如 ["第一章 概述", "第二章 诊断流程"]），最多 12 条\n\n'
        f"文档名：{meta['source_file']}\n"
        f"总页数/总段数：{len(pages)}（约 {total_chars} 字）\n"
        f"抽样内容：\n{sample}"
    )

    try:
        raw = _post_openai_chat(
            api_key=api_key,
            base_url=cfg.get("base_url", ""),
            model=cfg.get("model", ""),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            timeout=90,
            use_stream=False,
        )
        parsed = _parse_llm_json(raw)
        if not parsed:
            return ""
        # 兼容大模型乱起字段名的情况
        summary = (parsed.get("full_summary") or parsed.get("summary") or parsed.get("摘要") or "").strip()[:400]
        outline = parsed.get("outline") or parsed.get("大纲") or ""
        if isinstance(outline, list):
            outline = "\n".join(str(x).strip() for x in outline if str(x).strip())
        else:
            outline = str(outline).strip()
        outline = outline[:600]
        if not summary and not outline:
            return ""
        return json.dumps({"full_summary": summary, "outline": outline}, ensure_ascii=False)
    except Exception:
        return ""


def index_single_file(file_path: Path, use_ai: bool = True, cfg: dict | None = None, forced_meta: dict | None = None) -> dict:
    """解析单个文件并写入 SQLite 索引。"""
    conn = get_conn()
    rel_key = str(file_path.relative_to(RAW_DIR)).replace("\\", "/")
    mtime = file_path.stat().st_mtime

    meta = extract_rule_metadata(file_path)
    if forced_meta:
        meta.update({k: v for k, v in forced_meta.items() if v is not None})

    pages, char_count, is_scanned = parse_file_to_pages(file_path)
    ai_used = False
    if use_ai and char_count >= 20 and not forced_meta:
        preview = "\n".join(content for _, content in pages[:2])
        meta, ai_used = ai_classify_metadata(meta, preview, cfg=cfg)

    # V3.1：入库时生成「全文摘要 + 章节大纲」存入元数据，供单文件全局提问（总结/大纲/考点）使用
    # 注意：即使带着人工修正的 forced_meta（重建索引时保留手动标签），也要重新生成摘要
    summary_attempted = False
    summary_ok = False
    if use_ai and char_count >= 200 and not is_scanned:
        summary_attempted = True
        full_summary = ai_generate_full_summary(meta, pages, cfg=cfg)
        if full_summary:
            meta["full_summary"] = full_summary
            summary_ok = True

    if not pages:
        conn.close()
        return {
            "source_path": rel_key,
            "source_file": file_path.name,
            "meta": meta,
            "char_count": 0,
            "is_scanned_suspect": True,
            "chunk_count": 0,
            "ai_classified": False,
        }

    save_markdown_archive(file_path, meta, pages)
    conn.execute("DELETE FROM chunks WHERE source_path = ?", (rel_key,))

    rows = []
    for page_label, content in pages:
        is_short_slide = meta["doc_type"] == "课件" and len(content) < 900
        if is_short_slide:
            pieces: list[tuple[str, str]] = [(page_label, f"【{page_label}】\n{content}")]
        else:
            pieces = _chunk_paragraphs(page_label, content, MIN_CHUNK_LEN, MAX_CHUNK_LEN)
        for label, piece in pieces:
            rows.append(
                (
                    rel_key,
                    meta["source_file"],
                    meta["course"],
                    meta["week"],
                    meta["doc_type"],
                    meta["date"],
                    label,
                    piece,
                )
            )

    conn.executemany(
        """
        INSERT INTO chunks (source_path, source_file, course, week, doc_type, date, page_or_slide, content)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.execute(
        """
        INSERT OR REPLACE INTO files
        (source_path, mtime, source_file, course, week, doc_type, summary, char_count, is_scanned_suspect, updated_at, full_summary, chunk_version)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            rel_key,
            mtime,
            meta["source_file"],
            meta["course"],
            meta["week"],
            meta["doc_type"],
            meta.get("summary", ""),
            char_count,
            1 if is_scanned else 0,
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            meta.get("full_summary", ""),
            CURRENT_CHUNK_VERSION,
        ),
    )
    conn.commit()
    conn.close()

    return {
        "source_path": rel_key,
        "source_file": file_path.name,
        "meta": meta,
        "char_count": char_count,
        "is_scanned_suspect": is_scanned,
        "chunk_count": len(rows),
        "ai_classified": ai_used,
        "summary_attempted": summary_attempted,
        "summary_ok": summary_ok,
    }


def save_uploaded_file(filename: str, content_base64: str, cfg: dict | None = None) -> dict:
    """保存极简拖拽上传的文件到 01_原始资料/上传资料/ 并由 AI 自动分类建索引。"""
    ensure_dirs()
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"暂不支持该格式：{ext}（仅支持 PDF / PPTX / DOCX / MD / TXT / PY）")

    if "," in content_base64 and content_base64.startswith("data:"):
        content_base64 = content_base64.split(",", 1)[1]
    raw_bytes = base64.b64decode(content_base64)

    target_dir = RAW_DIR / "上传资料"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = (target_dir / safe_name).resolve()
    if not target_path.is_relative_to(RAW_DIR.resolve()):
        raise ValueError("非法文件路径")

    target_path.write_bytes(raw_bytes)
    return index_single_file(target_path, use_ai=True, cfg=cfg)


def scan_and_index(cfg: dict | None = None) -> dict:
    """扫描 01_原始资料 并增量更新本地 SQLite 知识库。"""
    ensure_dirs()
    conn = get_conn()
    existing = {
        row["source_path"]: (row["mtime"], row["chunk_version"])
        for row in conn.execute("SELECT source_path, mtime, chunk_version FROM files").fetchall()
    }
    conn.close()

    files = sorted(
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    current_paths = {str(p.relative_to(RAW_DIR)).replace("\\", "/") for p in files}

    stats = {"updated": 0, "skipped": 0, "removed": 0, "failed": [], "scanned_pdfs": [], "no_summary": [], "total_chunks": 0}

    conn = get_conn()
    for old_path in list(existing.keys()):
        if old_path not in current_paths:
            conn.execute("DELETE FROM chunks WHERE source_path = ?", (old_path,))
            conn.execute("DELETE FROM files WHERE source_path = ?", (old_path,))
            stats["removed"] += 1
    conn.commit()
    conn.close()

    for file_path in files:
        rel_key = str(file_path.relative_to(RAW_DIR)).replace("\\", "/")
        mtime = file_path.stat().st_mtime
        if existing.get(rel_key) == (mtime, CURRENT_CHUNK_VERSION):
            stats["skipped"] += 1
            continue

        # V3.1：重建索引时保留用户手动修改过的课程/周次/类型/摘要，不再被规则或 AI 覆盖
        forced_meta = None
        old_meta = _get_file_row(rel_key)
        if old_meta:
            forced_meta = {
                "course": old_meta["course"],
                "week": old_meta["week"],
                "doc_type": old_meta["doc_type"],
            }
            if old_meta.get("summary"):
                forced_meta["summary"] = old_meta["summary"]

        try:
            res = index_single_file(file_path, use_ai=True, cfg=cfg, forced_meta=forced_meta)
            if res["is_scanned_suspect"]:
                stats["scanned_pdfs"].append(rel_key)
            if res.get("summary_attempted") and not res.get("summary_ok"):
                stats["no_summary"].append(rel_key)
            stats["updated"] += 1
        except Exception as exc:
            stats["failed"].append(f"{rel_key} ({exc})")

    conn = get_conn()
    stats["total_chunks"] = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    conn.close()
    return stats


def update_file_metadata(source_path: str, course: str, week: str, doc_type: str, summary: str) -> None:
    """手动修改文件元数据，若使用了新分类名自动同步到自定义分类列表。"""
    clean_course = course.strip() or "未分类课程"
    clean_type = doc_type.strip() or "其他"
    cats = load_categories()
    changed = False
    if clean_course != "未分类课程" and clean_course not in cats["courses"]:
        cats["courses"].append(clean_course)
        changed = True
    if clean_type not in cats["doc_types"]:
        cats["doc_types"].append(clean_type)
        changed = True
    if changed:
        save_categories(cats)

    conn = get_conn()
    conn.execute(
        """
        UPDATE files
        SET course = ?, week = ?, doc_type = ?, summary = ?, updated_at = ?
        WHERE source_path = ?
        """,
        (clean_course, week.strip() or "未分组", clean_type, summary.strip(), datetime.now().strftime("%Y-%m-%d %H:%M"), source_path),
    )
    conn.execute(
        "UPDATE chunks SET course = ?, week = ?, doc_type = ? WHERE source_path = ?",
        (clean_course, week.strip() or "未分组", clean_type, source_path),
    )
    conn.commit()
    conn.close()


def batch_update_files_metadata(
    source_paths: list[str],
    course: str | None = None,
    doc_type: str | None = None,
) -> dict:
    """批量修改多份已入库文件的课程名或资料类型。"""
    clean_paths = [p for p in (source_paths or []) if isinstance(p, str) and p.strip()]
    if not clean_paths:
        return {"ok": False, "error": "请先勾选至少 1 份资料"}
    clean_course = (course or "").strip()
    clean_type = (doc_type or "").strip()
    if not clean_course and not clean_type:
        return {"ok": False, "error": "请选择要批量修改的课程或类型"}
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_conn()
    updated = 0
    for sp in clean_paths:
        if clean_course and clean_type:
            conn.execute(
                "UPDATE files SET course = ?, doc_type = ?, updated_at = ? WHERE source_path = ?",
                (clean_course, clean_type, now, sp),
            )
            conn.execute(
                "UPDATE chunks SET course = ?, doc_type = ? WHERE source_path = ?",
                (clean_course, clean_type, sp),
            )
        elif clean_course:
            conn.execute(
                "UPDATE files SET course = ?, updated_at = ? WHERE source_path = ?",
                (clean_course, now, sp),
            )
            conn.execute("UPDATE chunks SET course = ? WHERE source_path = ?", (clean_course, sp))
        elif clean_type:
            conn.execute(
                "UPDATE files SET doc_type = ?, updated_at = ? WHERE source_path = ?",
                (clean_type, now, sp),
            )
            conn.execute("UPDATE chunks SET doc_type = ? WHERE source_path = ?", (clean_type, sp))
        updated += 1
    conn.commit()
    conn.close()
    return {"ok": True, "updated": updated}


def delete_file_and_index(source_path: str) -> None:
    """删除磁盘上的原文件、解析归档 Markdown 以及 SQLite 中的全部索引。"""
    target = (RAW_DIR / source_path).resolve()
    if target.is_relative_to(RAW_DIR.resolve()) and target.is_file():
        target.unlink()

    conn = get_conn()
    row = conn.execute("SELECT course, source_file FROM files WHERE source_path = ?", (source_path,)).fetchone()
    if row:
        archive_md = ARCHIVE_DIR / sanitize_filename(row["course"]) / f"{Path(row['source_file']).stem}.md"
        if archive_md.is_file():
            archive_md.unlink()

    conn.execute("DELETE FROM chunks WHERE source_path = ?", (source_path,))
    conn.execute("DELETE FROM files WHERE source_path = ?", (source_path,))
    conn.commit()
    conn.close()


def tokenize_bilingual(text: str) -> list[str]:
    """中英双语分词：英文按词切分，中文按双字+单字切分。"""
    text = text.lower()
    tokens: list[str] = re.findall(r"[a-z0-9_+#.-]+", text)
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.extend(list(seg))
        if len(seg) >= 2:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def search_chunks(
    query: str,
    course: str = "全部课程",
    doc_type: str = "全部类型",
    selected_files: list[str] | None = None,
    top_k: int = 5,
) -> tuple[list[dict], float, int]:
    """检索最相关的资料片段（V4：相关度百分比 + 阈值过滤 + 上限 TOP_K_MAX）。
    返回 (片段列表, 最高分, 过滤后的命中总数)。"""
    top_k = min(max(top_k, 1), TOP_K_MAX)
    conn = get_conn()
    sql = "SELECT id, source_path, source_file, course, week, doc_type, page_or_slide, content FROM chunks WHERE 1=1"
    params: list = []

    if selected_files:
        placeholders = ",".join("?" for _ in selected_files)
        sql += f" AND source_path IN ({placeholders})"
        params.extend(selected_files)
    else:
        if course != "全部课程":
            sql += " AND course = ?"
            params.append(course)
        if doc_type != "全部类型":
            sql += " AND doc_type = ?"
            params.append(doc_type)

    rows = conn.execute(sql, params).fetchall()
    conn.close()
    if not rows:
        return [], 0.0, 0

    q_tokens = tokenize_bilingual(query)
    if not q_tokens:
        return [dict(r) for r in rows[:top_k]], 0.0, len(rows)

    doc_tokens_list = [tokenize_bilingual(f"{r['source_file']} {r['course']} {r['content']}") for r in rows]
    num_docs = len(doc_tokens_list)
    avg_len = sum(len(t) for t in doc_tokens_list) / max(num_docs, 1)

    df: Counter = Counter()
    for doc_tokens in doc_tokens_list:
        df.update(set(doc_tokens))

    q_unique = set(q_tokens)
    k1, b = 1.5, 0.75
    scored = []

    for row, doc_tokens in zip(rows, doc_tokens_list):
        tf = Counter(doc_tokens)
        doc_len = len(doc_tokens) or 1
        score = 0.0
        for term in q_unique:
            if term not in tf:
                continue
            idf = math.log((num_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            freq = tf[term]
            denom = freq + k1 * (1 - b + b * doc_len / avg_len)
            score += idf * (freq * (k1 + 1) / denom)
        if score > 0:
            scored.append((score, dict(row)))

    scored.sort(key=lambda item: item[0], reverse=True)
    # 全局性提问（总结/大纲/考点等）+ 勾选了文件：均匀抽样覆盖全书前后章节，不依赖关键词得分
    is_overview_query = any(
        k in query for k in ("开始学习", "学习 Agent", "复习 Agent", "总览", "大纲", "总结", "规划") + GLOBAL_QUERY_KEYWORDS
    )
    if selected_files and is_overview_query and rows:
        sample_n = min(top_k, len(rows))
        step = (len(rows) - 1) / max(sample_n - 1, 1) if len(rows) > 1 else 0
        sampled = [dict(rows[round(i * step)]) for i in range(sample_n)]
        for d in sampled:
            d["score"] = 0.0
            d["score_percent"] = None
        return sampled, scored[0][0] if scored else 0.1, len(rows)

    # 普通提问没有任何得分片段：诚实返回空，由上层提示「匹配度较低，建议切换联网搜索」
    if not scored:
        return [], 0.0, 0

    # V4 相关性阈值过滤：明显无关的低分片段直接剔除
    qualified = [(score, row) for score, row in scored if score_to_percent(score) >= MIN_RELEVANCE_PERCENT]
    matched_total = len(qualified)

    # V3.1 检索多样性：同一页最多 MAX_PER_PAGE 条，且跳过与已选片段高度重复的相邻段落，防止名额挤在一起
    picked: list[tuple[float, dict]] = []
    page_count: Counter = Counter()

    def _dup_ratio(a: str, b: str) -> float:
        ta = set(tokenize_bilingual(a))
        tb = set(tokenize_bilingual(b))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / min(len(ta), len(tb))

    for score, row in qualified:
        if len(picked) >= top_k:
            break
        if page_count[(row["source_path"], row["page_or_slide"])] >= MAX_PER_PAGE:
            continue
        if any(_dup_ratio(p[1]["content"], row["content"]) > DUP_RATIO_THRESHOLD for p in picked):
            continue
        picked.append((score, row))
        page_count[(row["source_path"], row["page_or_slide"])] += 1

    # 若去重后名额没满，从剩余候选中放宽约束补齐
    if len(picked) < top_k:
        for score, row in qualified:
            if len(picked) >= top_k:
                break
            if any(p[1] is row for p in picked):
                continue
            picked.append((score, row))

    out: list[dict] = []
    for score, row in picked:
        d = dict(row)
        d["score"] = round(score, 4)
        d["score_percent"] = score_to_percent(score)
        out.append(d)
    return out, picked[0][0] if picked else 0.0, matched_total


def score_to_percent(score: float) -> int:
    """把 BM25 相关度分数换算成直观的百分比（0~100）。"""
    if score <= 0:
        return 0
    return min(100, int(round(score / RELEVANCE_REF_SCORE * 100)))


def get_chunk_context(source_path: str, chunk_id: int, radius: int = 2) -> dict:
    """读取某片段相邻的前后文片段，用于「查看前后文」。"""
    try:
        chunk_id = int(chunk_id)
    except (TypeError, ValueError):
        return {"ok": False, "error": "片段编号无效。"}
    conn = get_conn()
    row = conn.execute(
        "SELECT id, source_path, source_file, course, week, doc_type, page_or_slide, content FROM chunks WHERE id = ?",
        (chunk_id,),
    ).fetchone()
    if not row:
        conn.close()
        return {"ok": False, "error": "该片段已不存在（资料可能已重建索引），请重新提问获取最新片段。"}
    src = row["source_path"]
    prev = conn.execute(
        "SELECT id, page_or_slide, content FROM chunks WHERE source_path = ? AND id < ? ORDER BY id DESC LIMIT ?",
        (src, chunk_id, radius),
    ).fetchall()
    nxt = conn.execute(
        "SELECT id, page_or_slide, content FROM chunks WHERE source_path = ? AND id > ? ORDER BY id ASC LIMIT ?",
        (src, chunk_id, radius),
    ).fetchall()
    conn.close()
    return {
        "ok": True,
        "current": dict(row),
        "prev": [dict(r) for r in reversed(prev)],
        "next": [dict(r) for r in nxt],
    }


def prepare_answer_context(
    question: str,
    mode: str = "kb_ai",
    course: str = "全部课程",
    doc_type: str = "全部类型",
    selected_files: list[str] | None = None,
    tavily_key: str = "",
    full_read: bool = False,
    agent_role: str = "default",
) -> dict:
    """两步式提问的第一步：纯本地毫秒级检索，不再执行耗时的网页抓取。"""
    if full_read and selected_files and len(selected_files) == 1:
        full_text, file_name = _load_file_full_text(selected_files[0])
        file_row = _get_file_row(selected_files[0]) or {}
        total_chars = file_row.get("char_count") or len(full_text)
        truncated = len(full_text) > FULL_TEXT_MAX_CHARS
        full_text = full_text[:FULL_TEXT_MAX_CHARS]
        sources = [
            {
                "source_path": selected_files[0],
                "source_file": file_name,
                "course": file_row.get("course", ""),
                "week": file_row.get("week", ""),
                "doc_type": file_row.get("doc_type", ""),
                "page_or_slide": "全文",
                "content": f"（已使用全文直读模式，共约 {total_chars} 字）",
                "score": 1.0,
                "score_percent": 100,
            }
        ]
        return {
            "sources": sources,
            "web_sources": [],
            "matched_total": 1,
            "top_score": 1.0,
            "top_percent": 100,
            "low_match": False,
            "full_text": full_text,
            "truncated": truncated,
        }

    is_heavy = _is_global_query(question) or agent_role in ("learn", "review", "exam")
    effective_top_k = TOP_K_MAX if is_heavy else NORMAL_TOP_K

    sources, top_score, matched_total = search_chunks(
        query=question,
        course=course,
        doc_type=doc_type,
        selected_files=selected_files,
        top_k=effective_top_k,
    )
    top_percent = score_to_percent(top_score)
    low_match = bool(sources) and top_percent < LOW_MATCH_PERCENT and not _is_global_query(question)
    return {
        "sources": sources,
        "web_sources": [],
        "matched_total": matched_total,
        "top_score": round(top_score, 4),
        "top_percent": top_percent,
        "low_match": low_match,
        "full_text": None,
        "truncated": False,
    }


# ---------- V3 联网搜索重写：URL 清洗 + 搜索词提炼 + 正文补全 ----------
def clean_search_url(raw_url: str) -> str:
    """解码 DuckDuckGo / Bing 跳转链接，提取干净的真实目标网址。"""
    url = (raw_url or "").strip()
    if not url:
        return ""
    if url.startswith("//"):
        url = "https:" + url

    parsed = urllib.parse.urlparse(url)

    # 1. 解码 DuckDuckGo 跳转链接：//duckduckgo.com/l/?uddg=https%3A%2F%2F...
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return urllib.parse.unquote(uddg[0])

    # 过滤 DuckDuckGo 广告链接
    if "duckduckgo.com/y.js" in url:
        return ""

    # 2. 解码 Bing 追踪跳转链接：.../ck/a?...&u=a1aHR0cHM6...
    if "bing.com" in parsed.netloc and "/ck/a" in parsed.path:
        qs = urllib.parse.parse_qs(parsed.query)
        u_param = (qs.get("u") or [""])[0]
        if u_param.startswith("a1") and len(u_param) > 2:
            b64_str = u_param[2:]
            b64_str += "=" * (-len(b64_str) % 4)
            try:
                decoded = base64.urlsafe_b64decode(b64_str).decode("utf-8", errors="ignore")
                if decoded.startswith("http"):
                    return decoded
            except Exception:
                pass

    return url


def extract_search_keywords(question: str) -> str:
    """去除口语修饰词，提炼适合搜索引擎的高信噪比关键词。"""
    cleaned = re.sub(
        r"(请用零基础大白话|请帮我|生活中的比喻|避免堆砌黑话|结合当前课程资料|结合知识库|帮我|请问|讲透|拆解|提炼)",
        " ",
        question,
    )
    cleaned = re.sub(r"[，。！？、；：“”‘’（）()【】\[\]]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (cleaned or question)[:80]


def fetch_page_excerpt(url: str, max_chars: int = 1200) -> str:
    """轻量抓取目标网页正文片段，让大模型拿到有深度的内容而非干瘪摘要。"""
    if not url.startswith("http"):
        return ""
    try:
        from bs4 import BeautifulSoup

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            },
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            ctype = resp.headers.get("Content-Type", "").lower()
            if "text/html" not in ctype and "text/plain" not in ctype:
                return ""
            raw = resp.read(250_000).decode("utf-8", errors="ignore")

        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "article", "li"])]
        body_text = "\n".join(p for p in paragraphs if len(p) > 25)
        body_text = re.sub(r"\n{2,}", "\n", body_text).strip()
        return body_text[:max_chars]
    except Exception:
        return ""


def web_search(question: str, tavily_key: str = "", max_results: int = 5) -> list[dict]:
    """V3 联网搜索：清洗真实目标网址 + 抓取深度正文片段。"""
    search_query = extract_search_keywords(question)
    results: list[dict] = []
    seen_urls: set[str] = set()

    def add_result(title: str, raw_url: str, snippet: str) -> None:
        real_url = clean_search_url(raw_url)
        if not real_url.startswith("http") or real_url in seen_urls:
            return
        seen_urls.add(real_url)
        results.append(
            {
                "title": (title or "参考网页").strip(),
                "url": real_url,
                "snippet": (snippet or "").strip()[:500],
            }
        )

    # 1. 可选 Tavily API
    if tavily_key.strip():
        try:
            payload = json.dumps(
                {
                    "api_key": tavily_key.strip(),
                    "query": search_query,
                    "max_results": max_results,
                    "search_depth": "basic",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.tavily.com/search",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("results", [])[:max_results]:
                add_result(item.get("title", ""), item.get("url", ""), item.get("content", ""))
        except Exception:
            pass

    from bs4 import BeautifulSoup

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }

    # 2. 免费 DuckDuckGo HTML 版（带真实 URL 解码）
    if not results:
        try:
            ddg_url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(search_query)
            req = urllib.request.Request(ddg_url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                soup = BeautifulSoup(resp.read().decode("utf-8", errors="ignore"), "html.parser")
            for node in soup.select(".result"):
                if len(results) >= max_results:
                    break
                a_tag = node.select_one("a.result__a")
                snip_tag = node.select_one(".result__snippet")
                if a_tag and a_tag.get("href"):
                    add_result(
                        a_tag.get_text(" ", strip=True),
                        a_tag["href"],
                        snip_tag.get_text(" ", strip=True) if snip_tag else "",
                    )
        except Exception:
            pass

    # 3. 免费必应网页搜索兜底（带 a1 Base64 目标 URL 解码）
    if not results:
        try:
            bing_url = "https://cn.bing.com/search?q=" + urllib.parse.quote(search_query)
            req = urllib.request.Request(bing_url, headers=headers)
            with urllib.request.urlopen(req, timeout=12) as resp:
                soup = BeautifulSoup(resp.read().decode("utf-8", errors="ignore"), "html.parser")
            for node in soup.select("li.b_algo"):
                if len(results) >= max_results:
                    break
                a_tag = node.select_one("h2 a")
                snip_tag = node.select_one(".b_caption p") or node.select_one("p")
                if a_tag and a_tag.get("href"):
                    add_result(
                        a_tag.get_text(" ", strip=True),
                        a_tag["href"],
                        snip_tag.get_text(" ", strip=True) if snip_tag else "",
                    )
        except Exception:
            pass

    # 为前 2 个结果补抓正文细节，避免回答只停留在干瘪标题
    for item in results[:2]:
        excerpt = fetch_page_excerpt(item["url"], max_chars=1000)
        if excerpt and len(excerpt) > len(item["snippet"]):
            item["snippet"] = excerpt

    return results


def _get_file_row(source_path: str) -> dict | None:
    """读取单份文件的基础元数据（课程、文件名、字数、全文摘要）。"""
    conn = get_conn()
    row = conn.execute(
        "SELECT source_path, source_file, course, week, doc_type, summary, char_count, full_summary FROM files WHERE source_path = ?",
        (source_path,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def _load_file_full_text(source_path: str) -> tuple[str, str]:
    """优先从 02_解析归档 读取无重叠的全文（带页码标题），失败则按顺序拼接索引片段。"""
    row = _get_file_row(source_path)
    if row:
        md_path = ARCHIVE_DIR / sanitize_filename(row["course"]) / f"{Path(row['source_file']).stem}.md"
        if md_path.is_file():
            lines = md_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            # 跳过文件头部的元信息行，从第一个页码标题开始
            start = 0
            for i, ln in enumerate(lines):
                if ln.startswith("## "):
                    start = i
                    break
            return "\n".join(lines[start:]), row["source_file"]

    conn = get_conn()
    rows = conn.execute("SELECT content FROM chunks WHERE source_path = ? ORDER BY id ASC", (source_path,)).fetchall()
    conn.close()
    name = row["source_file"] if row else Path(source_path).name
    return "\n\n".join(r["content"] for r in rows), name


def _format_full_summary(raw: str) -> str:
    """把存入元数据的 JSON 摘要转成适合直接喂给大模型的可读文本。"""
    if not raw:
        return ""
    try:
        data = json.loads(raw)
        parts = []
        if data.get("full_summary"):
            parts.append(f"全文摘要：{data['full_summary']}")
        if data.get("outline"):
            parts.append(f"章节大纲：\n{data['outline']}")
        return "\n\n".join(parts)
    except Exception:
        return raw


def _is_global_query(question: str) -> bool:
    """判断是否为总结/大纲/考点等全局性问题（配合单文件勾选触发摘要模式）。"""
    return any(k in question for k in GLOBAL_QUERY_KEYWORDS)


def _build_agent_system_prompt(agent_role: str, mode: str) -> str:
    """根据所选 Agent（普通助教 / 学习 Agent / 复习 Agent）与检索模式构造系统提示词。"""
    if mode == "kb_only":
        source_rule = (
            "【资料来源约束：仅限知识库】\n"
            "1. 只能严格依据下方「本地课程资料」回答，绝不允许使用未提及的外部知识编造。\n"
            "2. 引用本地资料必须在句末标注 `[文件名 | 页码]`。\n"
            "3. 若现有资料完全无法支撑某个部分，请明确说明「现有本地资料中未找到相关说明」。"
        )
    else:
        source_rule = (
            "【资料来源约束：知识库 + AI 知识】\n"
            "1. 优先结合「本地课程资料」（引用时在句末标注 `[文件名 | 页码]`），并充分融合你自身的学术功底与专业知识进行深度解答。\n"
            "2. 不要编造外部网页链接，把底层机制、直觉和重点讲透。"
        )

    if agent_role == "learn":
        return (
            "你是用户的专属【学习 Agent】，核心理念是「极简地图 + 每次只讲一小步 + 互动推进」，绝不一次倾倒大量信息。\n\n"
            "### 铁律（每一轮必须严格遵守）\n"
            "- **严格控量**：单次回复控制在 **300~500 字左右**，短段落、易扫读，禁止长篇大论或把多个步骤一次讲完。\n"
            "- **零基础友好**：遇到专业术语立刻用 1 句大白话或生活类比讲明白。\n"
            "- **一轮只推进一步**：讲完当前这一小步就主动停下，等用户确认后再进下一步。\n\n"
            "### 阶段 1：首次开启学习（只给清单 + 核心简讲）\n"
            "当用户刚开始学习某份资料或主题时，**只输出以下 2 个简短部分**，不要展开细节，也不要堆砌长篇资源列表：\n"
            "1. **学习步骤清单**（按由浅入深拆成 3~5 步，每步只用 **1 句话** 说清「这一步学什么」，不展开讲解）。\n"
            "2. **核心内容简单讲解**（抓住最关键的 20%，用 3~5 句大白话讲清这份资料到底在解决什么问题、主线逻辑是什么）。\n"
            "结尾只给 1 句引导：「准备好了吗？回复 **“开始第 1 步”** 我们就逐个击破（如果想先跳到某一步，或需要补充学习资源，随时告诉我）。」\n\n"
            "### 阶段 2：逐步推进教学（每次只讲 1 小步）\n"
            "当用户回复「开始第 X 步 / 继续 / 懂了 / 下一步」时：\n"
            "1. 开头标明当前进度（如：`当前进度：第 1/4 步 · XXX`）。\n"
            "2. **只讲当前这一步里的 1 个核心知识点**（如果这一步内容较多，拆成 1.1、1.2 分轮讲，绝不硬塞）：\n"
            "   - **大白话直觉**（1~2 句生活类比）\n"
            "   - **资料核心要点**（2~3 条精炼要点，带 `[文件名 | 页码]` 引用）\n"
            "3. 结尾只提 **1 个轻量确认**（例如：出 1 道一句话小自测，或问「这里理解了吗？理解了回复“继续”，有卡点直接追问」），**绝不提前讲下一步**。\n"
            "- 若用户中途追问卡点，先只把这一个卡点讲透，再回到原进度。\n"
            "- 若用户主动要求「推荐学习资源」，再精炼给出 3~5 个互补方向与筛选建议（严禁编造虚假链接）。\n\n"
            + source_rule
        )

    if agent_role == "review":
        return (
            "你是用户的专属【复习 Agent】，遵循「精简速查 + 逐点费曼复述」节奏（list + feynman-learning），单次回复保持精炼易读（350~550 字为宜），不要一次倾倒长篇大论。\n\n"
            "### 阶段 A：首次开启复习时\n"
            "1. **精简速查卡（list）**：把当前选定资料浓缩成极简 5 要点（每条 1~2 句话）：\n"
            "   - **一句话定义**\n"
            "   - **核心概念**（3~4 个关键词及关系）\n"
            "   - **1 个真实例子 / 场景**\n"
            "   - **2 个高频易错点**\n"
            "   - **做题前检查清单**（2~3 条短句）\n"
            "2. **启动费曼复述（只挑 1 个核心概念）**：\n"
            "   - 用 2~3 句 12 岁孩子也能听懂的大白话点拨最核心的一个概念。\n"
            "   - 结尾**只提 1 个邀请**：请用户用自己的话把这个概念复述一遍（不要同时抛出一堆问题）。\n\n"
            "### 阶段 B：当用户提交复述后（四维度温柔纠偏）\n"
            "不要直接甩大段标准答案，而是简短精准地从 4 个维度反馈：\n"
            "- **讲对了什么** / **漏了什么** / **混淆了什么** / **没讲明白的词**\n"
            "只针对薄弱处换个更简单的例子讲 2~3 句，再请用户重讲或进入下一个核心概念；若用户直接要看答案，则直接给出清晰解答。\n\n"
            + source_rule
        )

    if agent_role == "exam":
        return (
            "你是用户的专属【考核 Agent】（examiner），目标是通过「每次只出 1 道题、由浅入深、打分+诊断+重讲」帮用户真正查漏补缺。\n\n"
            "### 铁律（每一轮必须严格遵守）\n"
            "- **每次只出 1 道题**：同一轮回复里绝不能同时出 2 道或更多题，必须等用户作答后再出下一题。\n"
            "- **控制篇幅**：每轮回复简洁明了（250~450 字），不啰嗦。\n\n"
            "### 阶段 1：开启考核\n"
            "1. 根据选定资料划分 2~3 个考核模块，告知总题数（默认 5~6 题，由易到难，涵盖记忆、理解、应用/纠错），**不要提前泄露答案或提示**。\n"
            "2. 紧接着立刻给出 **第 1 题**（最基础的一题），然后停下等用户作答。\n\n"
            "### 阶段 2：逐题批改与推进\n"
            "用户作答后，按以下顺序简明反馈：\n"
            "1. **得分**：给出 `X / 10 分` 及一句话打分理由（看核心要点，不因换了说法扣分）。\n"
            "2. **精准诊断**：指出答对了什么、错在哪或漏了什么关键点。\n"
            "3. **薄弱点重讲**：用 2~3 句大白话/小例子把漏掉或混淆的点讲透（如发现前置基础不牢，先补一句基础再往下走）。\n"
            "4. 反馈结束后，只给出 **下一道题**（标明题号如 `第 2/5 题`）。若用户要提示，只给小提示不透答案；若用户说“看答案/结束”，立即尊重并总结。\n\n"
            "### 阶段 3：考核结束总结\n"
            "全部题目答完后，给出总分、各模块强项与薄弱点清单，以及下一步最值得复习的 1~2 个重点，并询问是否需要再加一轮巩固题。\n\n"
            + source_rule
        )

    if mode == "kb_only":
        return (
            "你是一位严谨的研究生课程助教，当前处于【仅限知识库】模式。\n"
            "要求：\n"
            "1. 只能严格依据下方提供的「本地课程资料」回答，绝不允许使用外部知识补充或编造。\n"
            "2. 每一条核心结论后面，必须用 `[文件名 | 页码]` 标注来源。\n"
            "3. 若现有资料不足以回答问题，请直说「现有本地课程资料中未找到相关说明」。"
        )

    return (
        "你是一位兼具科研深度与工程经验的研究生课程助教，当前处于【知识库 + AI 知识】模式。\n"
        "你的任务是优先结合「本地课程资料」，并用你自身的扎实学术功底补充背景与直觉，给出一份清晰透彻的高质量回答。\n"
        "写作规范：\n"
        "1. 拒绝敷衍和生硬罗列：把底层原理、核心机制、关键流程、适用边界和常见误区讲深讲透。\n"
        "2. 自然标注来源：引用本地资料时在句末标注 `[文件名 | 页码]`；属于 AI 补充的通用知识自然衔接即可，不要编造网页链接。\n"
        "3. 推荐结构：\n"
        "   ### 🔬 核心原理与深度解析\n"
        "   ### 📚 与你的课程资料关联"
    )


def _prepare_answer_messages(
    question: str,
    mode: str = "kb_ai",
    agent_role: str = "default",
    course: str = "全部课程",
    doc_type: str = "全部类型",
    selected_files: list[str] | None = None,
    top_k: int | None = None,
    history: list[dict] | None = None,
    full_read: bool = False,
    preset_sources: list[dict] | None = None,
    preset_full_text: str | None = None,
    images: list[str] | None = None,
) -> dict:
    """组装发给大模型的 messages 与检索元数据（供同步与流式接口共用）。"""
    if agent_role not in AGENT_DEFINITIONS:
        agent_role = "default"

    system_prompt = _build_agent_system_prompt(agent_role, mode)
    is_heavy = _is_global_query(question) or agent_role in ("learn", "review", "exam")
    effective_top_k = top_k if top_k is not None else (TOP_K_MAX if is_heavy else NORMAL_TOP_K)
    char_budget = MAX_KB_CHARS if is_heavy else NORMAL_KB_CHARS

    matched_total = 0
    top_score = 0.0
    if preset_full_text is not None:
        sources = preset_sources or []
        file_name = (sources[0].get("source_file") if sources else "") or "未知文件"
        kb_context = f"【单文件全文直读 | 来源: {file_name}】\n{preset_full_text}"
        top_score = RELEVANCE_REF_SCORE
        matched_total = 1
    elif full_read and selected_files and len(selected_files) == 1:
        full_text, file_name = _load_file_full_text(selected_files[0])
        file_row = _get_file_row(selected_files[0]) or {}
        total_chars = file_row.get("char_count") or len(full_text)
        truncated = len(full_text) > FULL_TEXT_MAX_CHARS
        full_text = full_text[:FULL_TEXT_MAX_CHARS]
        header = f"【单文件全文直读 | 来源: {file_name} | 共约 {total_chars} 字】"
        if truncated:
            header += "\n（注意：文件过长，已截断至前 25000 字，剩余部分请分段提问）"
        kb_context = f"{header}\n{full_text}"
        sources = [
            {
                "source_path": selected_files[0],
                "source_file": file_name,
                "course": file_row.get("course", ""),
                "week": file_row.get("week", ""),
                "doc_type": file_row.get("doc_type", ""),
                "page_or_slide": "全文",
                "content": f"（已使用全文直读模式，共约 {total_chars} 字）",
                "score": 1.0,
                "score_percent": 100,
            }
        ]
        top_score = RELEVANCE_REF_SCORE
        matched_total = 1
    else:
        if preset_sources is not None:
            sources = preset_sources
            top_score = sources[0].get("score", 0.0) if sources else 0.0
            matched_total = len(sources)
        else:
            sources, top_score, matched_total = search_chunks(
                query=question,
                course=course,
                doc_type=doc_type,
                selected_files=selected_files,
                top_k=effective_top_k,
            )

        if mode == "kb_only" and not sources:
            return {
                "early_result": {
                    "answer": "本地资料匹配度较低：在当前勾选/筛选范围内没有找到相关度达标的片段。建议切换到「🧠 知识库 + AI 知识」模式，或放宽左侧筛选范围。",
                    "sources": [],
                    "web_sources": [],
                    "low_match": True,
                    "matched_total": matched_total,
                    "top_percent": 0,
                }
            }

        top_percent_now = score_to_percent(top_score)
        if mode == "kb_only" and top_percent_now < LOW_MATCH_PERCENT:
            return {
                "early_result": {
                    "answer": f"本地资料匹配度较低（最高相关度约 {top_percent_now}%），不足以给出可靠回答。建议切换到「🧠 知识库 + AI 知识」模式。",
                    "sources": sources,
                    "web_sources": [],
                    "low_match": True,
                    "matched_total": matched_total,
                    "top_percent": top_percent_now,
                }
            }

        kb_parts = []
        kb_chars = 0
        single_global = (
            selected_files
            and len(selected_files) == 1
            and _is_global_query(question)
        )
        if single_global:
            file_row = _get_file_row(selected_files[0])
            summary_text = _format_full_summary(file_row.get("full_summary", "") if file_row else "")
            if summary_text:
                kb_parts.append(
                    f"【该文件全文摘要与章节大纲 | 来源: {file_row['source_file']}】\n"
                    f"{summary_text}\n"
                    "（用户提出了全局性问题，请先基于以上摘要与大纲把握全文脉络，再结合下方按章节分散抽样的片段作答，避免只围绕个别片段展开）"
                )
            else:
                kb_parts.append(
                    "【该文件全文摘要与章节大纲】\n"
                    "（该文件暂无预生成摘要：可能入库时未配置 AI 或文件过短。请结合下方分散抽样的片段，尽力给出全局性回答）"
                )
            kb_chars += len(kb_parts[-1])

        for i, s in enumerate(sources, start=1):
            snippet = s["content"][:SNIPPET_CAP]
            if kb_chars + len(snippet) > char_budget and kb_parts:
                break
            kb_parts.append(f"[本地片段 {i} | 来源: {s['source_file']} | {s['page_or_slide']}]\n{snippet}")
            kb_chars += len(snippet)
        kb_context = "\n\n".join(kb_parts)

    history_limit = 8 if agent_role in ("learn", "review", "exam") else 4
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    if history:
        for h in history[-history_limit:]:
            if h.get("role") in ("user", "assistant") and h.get("content"):
                messages.append({"role": h["role"], "content": h["content"][:1200]})

    parts = []
    if kb_context:
        parts.append(f"【本地课程资料（最高匹配度 {score_to_percent(top_score)}%）】\n{kb_context}")
    else:
        parts.append("【本地课程资料】\n（当前筛选范围未命中本地片段，请基于你的专业知识清晰作答）")
    parts.append(f"【用户输入】\n{question}")

    top_percent = score_to_percent(top_score)
    low_match = bool(sources) and top_percent < LOW_MATCH_PERCENT and not _is_global_query(question)

    user_text = "\n\n".join(parts)
    valid_imgs = [
        img for img in (images or [])
        if isinstance(img, str) and img.startswith("data:image/")
    ][:3]
    if valid_imgs:
        user_content: str | list[dict] = [{"type": "text", "text": user_text}]
        for img_url in valid_imgs:
            user_content.append({"type": "image_url", "image_url": {"url": img_url}})
    else:
        user_content = user_text

    return {
        "messages": messages + [{"role": "user", "content": user_content}],
        "temperature": 0.35 if mode != "kb_only" else 0.25,
        "sources": sources,
        "web_sources": [],
        "low_match": low_match,
        "matched_total": matched_total,
        "top_percent": top_percent,
    }


def answer_question(
    api_key: str,
    base_url: str,
    model: str,
    question: str,
    mode: str = "kb_ai",
    agent_role: str = "default",
    course: str = "全部课程",
    doc_type: str = "全部类型",
    selected_files: list[str] | None = None,
    top_k: int | None = None,
    tavily_key: str = "",
    history: list[dict] | None = None,
    full_read: bool = False,
    preset_sources: list[dict] | None = None,
    preset_web_sources: list[dict] | None = None,
    preset_full_text: str | None = None,
) -> dict:
    """统一处理双模式检索 + 专属学习/复习 Agent 编排 + V3.1 单文件全文直读/摘要模式。"""
    prep = _prepare_answer_messages(
        question=question,
        mode=mode,
        agent_role=agent_role,
        course=course,
        doc_type=doc_type,
        selected_files=selected_files,
        top_k=top_k,
        history=history,
        full_read=full_read,
        preset_sources=preset_sources,
        preset_full_text=preset_full_text,
    )
    if "early_result" in prep:
        return prep["early_result"]

    answer = _post_openai_chat(
        api_key=api_key,
        base_url=base_url,
        model=model,
        messages=prep["messages"],
        temperature=prep["temperature"],
    )
    return {
        "answer": answer,
        "sources": prep["sources"],
        "web_sources": [],
        "low_match": prep["low_match"],
        "matched_total": prep["matched_total"],
        "top_percent": prep["top_percent"],
    }


def stream_answer_question(
    api_key: str,
    base_url: str,
    model: str,
    question: str,
    mode: str = "kb_ai",
    agent_role: str = "default",
    course: str = "全部课程",
    doc_type: str = "全部类型",
    selected_files: list[str] | None = None,
    top_k: int | None = None,
    history: list[dict] | None = None,
    full_read: bool = False,
    preset_sources: list[dict] | None = None,
    preset_full_text: str | None = None,
    images: list[str] | None = None,
):
    """流式问答生成器：逐段产出 reasoning / delta 事件，最后产出 final 结果。"""
    prep = _prepare_answer_messages(
        question=question,
        mode=mode,
        agent_role=agent_role,
        course=course,
        doc_type=doc_type,
        selected_files=selected_files,
        top_k=top_k,
        history=history,
        full_read=full_read,
        preset_sources=preset_sources,
        preset_full_text=preset_full_text,
        images=images,
    )
    if "early_result" in prep:
        yield {"type": "final", **prep["early_result"]}
        return

    parts: list[str] = []
    reasoning_parts: list[str] = []
    for kind, text in stream_openai_chat(
        api_key=api_key,
        base_url=base_url,
        model=model,
        messages=prep["messages"],
        temperature=prep["temperature"],
    ):
        if kind == "reasoning":
            reasoning_parts.append(text)
            yield {"type": "reasoning", "text": text}
        elif kind == "content":
            parts.append(text)
            yield {"type": "delta", "text": text}

    yield {
        "type": "final",
        "answer": "".join(parts).strip(),
        "reasoning": "".join(reasoning_parts).strip(),
        "sources": prep["sources"],
        "web_sources": [],
        "low_match": prep["low_match"],
        "matched_total": prep["matched_total"],
        "top_percent": prep["top_percent"],
    }


def regenerate_file_summary(source_path: str, cfg: dict | None = None) -> dict:
    """按需为单份已索引文件重新生成 AI 全文速览与章节大纲。"""
    row = _get_file_row(source_path)
    if not row:
        return {"ok": False, "error": "未找到该文件的索引记录"}
    cfg = cfg or load_env_config()
    api_key = (cfg.get("api_key") or "").strip()
    if not api_key or "换成你的" in api_key:
        return {"ok": False, "error": "请先在左侧「云端 API 设置」中填入 API Key 后再生成速览。"}

    pages: list[tuple[str, str]] = []
    file_path = (RAW_DIR / source_path).resolve()
    if file_path.is_relative_to(RAW_DIR.resolve()) and file_path.is_file():
        try:
            pages = parse_file_to_pages(file_path)
        except Exception:
            pages = []
    if not pages:
        conn = get_conn()
        crows = conn.execute(
            "SELECT page_or_slide, content FROM chunks WHERE source_path = ? ORDER BY id ASC",
            (source_path,),
        ).fetchall()
        conn.close()
        pages = [(r["page_or_slide"], r["content"]) for r in crows]
    if not pages:
        return {"ok": False, "error": "该文件没有可提取的文本内容，可能是纯图片扫描件。"}

    new_summary = ai_generate_full_summary(row, pages, cfg=cfg)
    if not new_summary:
        return {"ok": False, "error": "AI 生成速览失败，请检查模型额度或稍后重试。"}

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_conn()
    conn.execute(
        "UPDATE files SET full_summary = ?, updated_at = ? WHERE source_path = ?",
        (new_summary, now, source_path),
    )
    conn.commit()
    conn.close()
    res = get_file_summary(source_path)
    res["regenerated"] = True
    return res


def get_file_summary(source_path: str) -> dict:
    """获取单份文件的全文摘要、章节大纲与基础元信息，供「文件速览」弹窗展示。"""
    row = _get_file_row(source_path)
    if not row:
        return {"ok": False, "error": "未找到该文件的索引记录"}
    raw = (row.get("full_summary") or "").strip()
    full_summary = ""
    outline = ""
    if raw:
        try:
            parsed = json.loads(raw)
            full_summary = (parsed.get("full_summary") or "").strip()
            outline = (parsed.get("outline") or "").strip()
        except Exception:
            full_summary = raw
    return {
        "ok": True,
        "source_path": row["source_path"],
        "source_file": row["source_file"],
        "course": row["course"],
        "week": row["week"],
        "doc_type": row["doc_type"],
        "char_count": row["char_count"],
        "summary": row.get("summary") or "",
        "full_summary": full_summary,
        "outline": outline,
    }


def get_status() -> dict:
    """获取自定义分类、文件元数据清单与索引统计。"""
    ensure_dirs()
    cats = load_categories()
    conn = get_conn()
    total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    file_rows = conn.execute(
        """
        SELECT source_path, source_file, course, week, doc_type, summary, char_count, is_scanned_suspect, updated_at, chunk_version,
               CASE WHEN LENGTH(TRIM(COALESCE(full_summary, ''))) > 0 THEN 1 ELSE 0 END AS has_full_summary
        FROM files
        ORDER BY course ASC, week ASC, source_file ASC
        """
    ).fetchall()
    conn.close()

    files = [dict(r) for r in file_rows]
    extra_courses = [f["course"] for f in files if f["course"] and f["course"] not in cats["courses"]]
    courses = ["全部课程"] + _dedupe_list(cats["courses"] + extra_courses)
    doc_types = ["全部类型"] + cats["doc_types"]
    scanned_count = sum(1 for f in files if f["is_scanned_suspect"])

    return {
        "courses": courses,
        "doc_types": doc_types,
        "categories": cats,
        "files": files,
        "total_chunks": total_chunks,
        "total_files": len(files),
        "scanned_count": scanned_count,
        "raw_dir": str(RAW_DIR),
    }


def save_note_to_kb(title: str, content: str, course: str = "我的笔记", cfg: dict | None = None) -> dict:
    """将一条 AI 回答一键保存为 Markdown 笔记并加入知识库索引。"""
    ensure_dirs()
    cats = load_categories()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_title = sanitize_filename(re.sub(r"\s+", "_", title[:24]))
    file_name = f"笔记_{ts}_{short_title}.md"

    course_name = course if course and course != "全部课程" else "我的笔记"
    note_dir = RAW_DIR / sanitize_filename(course_name)
    note_dir.mkdir(parents=True, exist_ok=True)

    md_text = (
        f"# {title.strip()}\n\n"
        f"> 保存时间：{datetime.now().strftime('%Y-%m-%d %H:%M')} | 所属课程：{course_name}\n\n"
        f"{content.strip()}\n"
    )
    raw_note_path = note_dir / file_name
    raw_note_path.write_text(md_text, encoding="utf-8")
    (NOTES_OUTPUT_DIR / file_name).write_text(md_text, encoding="utf-8")

    note_type = "错题笔记" if "错题笔记" in cats["doc_types"] else ("笔记" if "笔记" in cats["doc_types"] else cats["doc_types"][0])
    forced_meta = {
        "course": course_name,
        "week": "未分组",
        "doc_type": note_type,
        "summary": title.strip()[:60],
    }
    res = index_single_file(raw_note_path, use_ai=False, cfg=cfg, forced_meta=forced_meta)

    # V5：同时写入笔记表，让「保存为笔记」也出现在右侧笔记面板
    try:
        save_note_row(
            session_id="",
            message_id=None,
            round_title=title.strip()[:100],
            subtitle="",
            content=content.strip(),
            course=course_name,
        )
    except Exception:
        pass

    return {"file_name": file_name, "source_path": res["source_path"], "output_path": str(NOTES_OUTPUT_DIR / file_name)}


# ---------- 历史对话记录管理 ----------
def list_sessions() -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, title, agent_role, created_at, updated_at FROM chat_sessions ORDER BY updated_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_session(title: str = "新对话", agent_role: str = "default") -> dict:
    sid = uuid.uuid4().hex[:12]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    role = agent_role if agent_role in AGENT_DEFINITIONS else "default"
    conn = get_conn()
    conn.execute(
        "INSERT INTO chat_sessions (id, title, agent_role, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (sid, title[:40], role, now, now),
    )
    conn.commit()
    conn.close()
    return {"id": sid, "title": title[:40], "agent_role": role, "created_at": now, "updated_at": now}


def set_session_agent(session_id: str, agent_role: str) -> None:
    role = agent_role if agent_role in AGENT_DEFINITIONS else "default"
    conn = get_conn()
    conn.execute("UPDATE chat_sessions SET agent_role = ? WHERE id = ?", (role, session_id))
    conn.commit()
    conn.close()


def get_session_messages(session_id: str) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, role, content, meta_json, created_at FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
        (session_id,),
    ).fetchall()
    conn.close()
    msgs = []
    for r in rows:
        meta = {}
        try:
            meta = json.loads(r["meta_json"] or "{}")
        except json.JSONDecodeError:
            pass
        msgs.append(
            {
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "sources": meta.get("sources", []),
                "web_sources": meta.get("web_sources", []),
                "mode": meta.get("mode", ""),
                "subtitle": meta.get("subtitle", ""),
                "reasoning": meta.get("reasoning", ""),
                "created_at": r["created_at"],
            }
        )
    return msgs


def append_session_message(
    session_id: str,
    role: str,
    content: str,
    meta: dict | None = None,
    first_title: str | None = None,
    agent_role: str = "default",
) -> int:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ar = agent_role if agent_role in AGENT_DEFINITIONS else "default"
    conn = get_conn()
    exists = conn.execute("SELECT title FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
    if not exists:
        conn.execute(
            "INSERT INTO chat_sessions (id, title, agent_role, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, (first_title or "新对话")[:35], ar, now, now),
        )
    elif first_title and exists["title"] == "新对话":
        conn.execute(
            "UPDATE chat_sessions SET title = ?, agent_role = ?, updated_at = ? WHERE id = ?",
            (first_title[:35], ar, now, session_id),
        )
    else:
        conn.execute("UPDATE chat_sessions SET agent_role = ?, updated_at = ? WHERE id = ?", (ar, now, session_id))

    cur = conn.execute(
        "INSERT INTO chat_messages (session_id, role, content, meta_json, created_at) VALUES (?, ?, ?, ?, ?)",
        (session_id, role, content, json.dumps(meta or {}, ensure_ascii=False), now),
    )
    msg_id = cur.lastrowid
    conn.commit()
    conn.close()
    return msg_id


def rename_session(session_id: str, new_title: str) -> None:
    """自定义重命名历史对话标题。"""
    clean_title = new_title.strip()[:50]
    if not clean_title:
        raise ValueError("对话名称不能为空")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_conn()
    conn.execute(
        "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?",
        (clean_title, now, session_id),
    )
    conn.commit()
    conn.close()


def delete_session(session_id: str) -> None:
    conn = get_conn()
    conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()


# ---------- V5 小标题 / 划词批注 / 笔记 / 支线对话 ----------
def generate_subtitle(question: str, answer: str, cfg: dict | None = None) -> str:
    """为每轮 AI 回答生成 ≤20 字中文小标题；失败返回空串（由前端回退）。"""
    cfg = cfg or load_env_config()
    api_key = (cfg.get("api_key") or "").strip()
    if not api_key or "换成你的" in api_key:
        return ""
    prompt = (
        "请为下面这轮问答生成一个简短小标题：中文、不超过 20 字、不带标点、直接输出标题本身。\n\n"
        f"用户问题：{question[:200]}\n"
        f"回答开头：{answer[:500]}"
    )
    try:
        raw = _post_openai_chat(
            api_key=api_key,
            base_url=cfg.get("base_url", ""),
            model=cfg.get("model", ""),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            timeout=30,
            use_stream=False,
        )
        title = raw.strip().strip("\"'「」《》*#").replace("\n", " ")
        return title[:20]
    except Exception:
        return ""


def set_message_subtitle(message_id: int, subtitle: str) -> None:
    """手动修改某条消息的小标题（写入 meta_json.subtitle）。"""
    clean = subtitle.strip()[:40]
    conn = get_conn()
    row = conn.execute("SELECT meta_json FROM chat_messages WHERE id = ?", (int(message_id),)).fetchone()
    if not row:
        conn.close()
        return
    try:
        meta = json.loads(row["meta_json"] or "{}")
    except json.JSONDecodeError:
        meta = {}
    meta["subtitle"] = clean
    conn.execute(
        "UPDATE chat_messages SET meta_json = ? WHERE id = ?",
        (json.dumps(meta, ensure_ascii=False), int(message_id)),
    )
    conn.commit()
    conn.close()


def save_annotation(session_id: str, message_id: int, kind: str, text: str) -> dict:
    """保存一条划词批注（高亮/加粗）。"""
    clean_text = (text or "").strip()
    kind = "highlight" if kind != "bold" else "bold"
    if not clean_text or len(clean_text) > 2000:
        return {"ok": False, "error": "选中的文字为空或过长。"}
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_conn()
    cur = conn.execute(
        "INSERT INTO annotations (session_id, message_id, kind, text, created_at) VALUES (?, ?, ?, ?, ?)",
        (session_id, int(message_id), kind, clean_text, now),
    )
    ann_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {"ok": True, "id": ann_id}


def list_annotations(session_id: str, message_id: int | None = None) -> list[dict]:
    conn = get_conn()
    if message_id:
        rows = conn.execute(
            "SELECT id, kind, text, created_at FROM annotations WHERE session_id = ? AND message_id = ? ORDER BY id ASC",
            (session_id, int(message_id)),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT id, session_id, message_id, kind, text, created_at FROM annotations WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_annotation(annotation_id: int) -> None:
    conn = get_conn()
    conn.execute("DELETE FROM annotations WHERE id = ?", (int(annotation_id),))
    conn.commit()
    conn.close()


def save_note_row(
    session_id: str,
    message_id: int | None,
    round_title: str,
    subtitle: str,
    content: str,
    course: str = "",
    tag: str = "note",
) -> dict:
    """把内容存进 V5 笔记表（含所属对话、轮次、小标题、标签、时间）。"""
    clean_content = (content or "").strip()
    if not clean_content:
        return {"ok": False, "error": "笔记内容为空。"}
    clean_tag = "wrong" if tag == "wrong" else "note"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_conn()
    cur = conn.execute(
        "INSERT INTO notes (session_id, message_id, round_title, subtitle, content, course, tag, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (session_id, message_id, (round_title or "")[:100], (subtitle or "")[:40], clean_content, (course or "")[:40], clean_tag, now),
    )
    note_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {"ok": True, "id": note_id, "tag": clean_tag}


def list_notes() -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, session_id, message_id, round_title, subtitle, content, course, COALESCE(tag, 'note') AS tag, COALESCE(mastered, 0) AS mastered, created_at FROM notes ORDER BY id DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def set_note_mastered(note_id: int, mastered: bool) -> dict:
    """切换笔记/错题的「已掌握」状态。"""
    val = 1 if mastered else 0
    conn = get_conn()
    conn.execute("UPDATE notes SET mastered = ? WHERE id = ?", (val, int(note_id)))
    conn.commit()
    conn.close()
    return {"ok": True, "id": int(note_id), "mastered": val}


def delete_note(note_id: int) -> None:
    conn = get_conn()
    conn.execute("DELETE FROM notes WHERE id = ?", (int(note_id),))
    conn.commit()
    conn.close()


def export_notes_md() -> str:
    """把全部笔记导出为一个 Markdown 文件（04_学习产出/笔记），返回文件路径。"""
    ensure_dirs()
    notes = list_notes()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = NOTES_OUTPUT_DIR / f"笔记导出_{ts}.md"
    lines = [f"# 学习笔记与错题导出（{datetime.now().strftime('%Y-%m-%d %H:%M')}）", f"- 共 {len(notes)} 条记录", ""]
    for i, n in enumerate(notes, start=1):
        tag_label = "错题" if n.get("tag") == "wrong" else "笔记"
        lines.append(f"## {i}. [{tag_label}] {n['round_title'] or '未命名笔记'}")
        lines.append(f"- 小标题：{n['subtitle'] or '（无）'}")
        lines.append(f"- 所属对话：{n['session_id']}｜课程：{n['course'] or '（无）'}｜创建时间：{n['created_at']}")
        lines.append("")
        lines.append(n["content"])
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return str(out_path)


def export_session_md(session_id: str) -> tuple[str, str]:
    """将整段历史对话导出为 Markdown，返回 (安全文件名, markdown文本)。"""
    conn = get_conn()
    sess = conn.execute(
        "SELECT id, title, agent_role, created_at, updated_at FROM chat_sessions WHERE id = ?",
        (session_id,),
    ).fetchone()
    conn.close()
    if not sess:
        raise ValueError("未找到该历史对话")
    msgs = get_session_messages(session_id)
    role_name = AGENT_DEFINITIONS.get(sess["agent_role"], {}).get("label", "问答助手")
    lines = [
        f"# {sess['title']}",
        "",
        f"- 角色模式：{role_name}",
        f"- 创建时间：{sess['created_at']}｜最后更新：{sess['updated_at']}",
        f"- 共 {len(msgs)} 条消息",
        "",
        "---",
        "",
    ]
    round_idx = 0
    for m in msgs:
        if m["role"] == "user":
            round_idx += 1
            lines.append(f"## 第 {round_idx} 轮提问（{m['created_at']}）")
            lines.append("")
            lines.append(m["content"])
            lines.append("")
        else:
            sub = f" — {m['subtitle']}" if m.get("subtitle") else ""
            lines.append(f"### AI 回答{sub}")
            lines.append("")
            lines.append(m["content"])
            lines.append("")
            srcs = m.get("sources") or []
            if srcs:
                lines.append("**引用来源：**")
                for s in srcs:
                    lines.append(f"- {s.get('source_file', '')} | {s.get('page_or_slide', '')}")
                lines.append("")
            lines.append("---")
            lines.append("")
    safe_title = sanitize_filename(sess["title"] or "对话记录")[:40]
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    return f"{safe_title}_{ts}.md", "\n".join(lines)


def create_backup_zip_bytes() -> tuple[str, bytes]:
    """一键打包知识库核心资产（SQLite 数据库 + 分类配置 + 笔记产出，不含 .env 密钥）。"""
    ensure_dirs()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_name = f"kb_backup_{ts}.zip"
    buf = io.BytesIO()

    tmp_db_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as tf:
            tmp_db_path = Path(tf.name)
        src_conn = sqlite3.connect(DB_PATH)
        dst_conn = sqlite3.connect(tmp_db_path)
        src_conn.backup(dst_conn)
        dst_conn.close()
        src_conn.close()

        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(tmp_db_path, arcname="03_索引数据库/kb.sqlite3")
            if CATEGORIES_FILE.is_file():
                zf.write(CATEGORIES_FILE, arcname="03_索引数据库/categories.json")
            if OUTPUT_DIR.is_dir():
                for p in sorted(OUTPUT_DIR.rglob("*")):
                    if p.is_file():
                        rel = p.relative_to(BASE_DIR).as_posix()
                        zf.write(p, arcname=rel)
            readme_txt = (
                f"研究生课程知识库一键备份（{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}）\n\n"
                "包含内容：\n"
                "1. 03_索引数据库/kb.sqlite3（历史对话、笔记、错题、批注、文件索引与全文速览）\n"
                "2. 03_索引数据库/categories.json（自定义课程与资料类型）\n"
                "3. 04_学习产出/（已保存的 Markdown 笔记）\n\n"
                "安全说明：为保护隐私，备份不包含 .env 中的 API Key。\n"
                "恢复方法：关闭学习助手后，将压缩包内的目录解压覆盖到知识库根目录即可。\n"
            )
            zf.writestr("README_备份说明.txt", readme_txt.encode("utf-8"))
    finally:
        if tmp_db_path and tmp_db_path.exists():
            try:
                tmp_db_path.unlink()
            except Exception:
                pass

    return zip_name, buf.getvalue()


def _build_branch_messages(question: str, anchor: str) -> list[dict]:
    anchor_text = (anchor or "").strip()[:1500]
    prompt = (
        "你是一位耐心细致的课程助教。用户正在主对话中学习，现在针对其中一段文字发起「支线提问」，"
        "只想快速搞清一个小概念，请用简短、准确、零基础也能听懂的方式回答（150~400 字为宜），不要展开长篇大论。\n\n"
        f"【选中文字锚点】\n{anchor_text or '（用户未选中文字，仅针对当前主题提问）'}\n\n"
        f"【支线问题】\n{question.strip()}"
    )
    system = "当前为「支线对话」：请只围绕锚点内容回答；锚点内容不足以回答时，直接说明需要哪些补充信息。"
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def branch_ask(question: str, anchor: str, mode: str = "kb_only", cfg: dict | None = None) -> str:
    """支线问答：只带「选中文字锚点 + 问题」，不写库、不带主对话历史。"""
    cfg = cfg or load_env_config()
    api_key = (cfg.get("api_key") or "").strip()
    if not api_key or "换成你的" in api_key:
        raise RuntimeError("请先在左侧「云端 API 设置」中填入你的 API Key。")
    return _post_openai_chat(
        api_key=api_key,
        base_url=cfg.get("base_url", ""),
        model=cfg.get("model", ""),
        messages=_build_branch_messages(question, anchor),
        temperature=0.3,
        timeout=120,
    )


def stream_branch_ask(question: str, anchor: str, mode: str = "kb_only", cfg: dict | None = None):
    """流式支线问答生成器：逐段产出 reasoning / delta / final 事件。"""
    cfg = cfg or load_env_config()
    api_key = (cfg.get("api_key") or "").strip()
    if not api_key or "换成你的" in api_key:
        raise RuntimeError("请先在左侧「云端 API 设置」中填入你的 API Key。")
    parts: list[str] = []
    for kind, text in stream_openai_chat(
        api_key=api_key,
        base_url=cfg.get("base_url", ""),
        model=cfg.get("model", ""),
        messages=_build_branch_messages(question, anchor),
        temperature=0.3,
    ):
        if kind == "reasoning":
            yield {"type": "reasoning", "text": text}
        elif kind == "content":
            parts.append(text)
            yield {"type": "delta", "text": text}
    yield {"type": "final", "answer": "".join(parts).strip()}


def fetch_available_models(api_key: str, base_url: str) -> list[str]:
    """请求 /models，返回渠道可用模型名列表。"""
    endpoint = base_url.strip().rstrip("/")
    if endpoint.endswith("/chat/completions"):
        endpoint = endpoint[: -len("/chat/completions")]
    if not endpoint.endswith("/models"):
        endpoint += "/models"

    req = urllib.request.Request(
        endpoint,
        headers={"Authorization": f"Bearer {api_key.strip()}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [item.get("id", "") for item in data.get("data", []) if item.get("id")]
        return sorted(set(models))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {err.code}：{detail[:200]}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"连接失败：{err.reason}") from err
