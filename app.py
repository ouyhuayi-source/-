import json
import os
import socket
import threading
import time
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from kb_engine import (
    AGENT_DEFINITIONS,
    API_PRESETS,
    TOP_K_MAX,
    RAW_DIR,
    add_category,
    answer_question,
    append_session_message,
    batch_update_files_metadata,
    branch_ask,
    create_backup_zip_bytes,
    create_session,
    delete_annotation,
    delete_category,
    delete_file_and_index,
    delete_note,
    delete_session,
    ensure_dirs,
    export_notes_md,
    export_session_md,
    fetch_available_models,
    generate_subtitle,
    get_chunk_context,
    get_file_summary,
    get_session_messages,
    get_status,
    list_annotations,
    list_notes,
    list_sessions,
    load_env_config,
    prepare_answer_context,
    regenerate_file_summary,
    rename_category,
    rename_session,
    save_annotation,
    save_env_config,
    save_note_row,
    save_note_to_kb,
    stream_answer_question,
    stream_branch_ask,
    save_uploaded_file,
    scan_and_index,
    set_message_subtitle,
    set_note_mastered,
    set_session_agent,
    update_file_metadata,
)

UI_FILE = Path(__file__).parent / "web_ui.html"

# ---------- V4 两步式提问：检索结果暂存（内存，随程序重启清空） ----------
SEARCH_STASH: dict = {}
STASH_TTL = 600.0  # 检索结果 10 分钟内有效


def _stash_put(payload: dict) -> str:
    token = uuid.uuid4().hex[:16]
    now = time.time()
    for old in [t for t, v in SEARCH_STASH.items() if v.get("expires", 0) < now]:
        SEARCH_STASH.pop(old, None)
    SEARCH_STASH[token] = {"payload": payload, "expires": now + STASH_TTL}
    return token


def _stash_get(token: str) -> dict | None:
    item = SEARCH_STASH.pop(token, None)
    if not item:
        return None
    if item.get("expires", 0) < time.time():
        return None
    return item["payload"]


class KnowledgeBaseHandler(BaseHTTPRequestHandler):
    """V3 本地知识库网页与 JSON 接口处理器。"""

    def log_message(self, format: str, *args) -> None:
        return  # 保持控制台整洁

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path

        if route == "/":
            html = UI_FILE.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if route == "/api/config":
            self._send_json({"config": load_env_config(), "presets": API_PRESETS, "agents": AGENT_DEFINITIONS})
            return

        if route == "/api/status":
            self._send_json(get_status())
            return

        if route == "/api/sessions":
            self._send_json({"sessions": list_sessions()})
            return

        if route == "/api/sessions/messages":
            qs = urllib.parse.parse_qs(parsed.query)
            sid = (qs.get("session_id") or [""])[0]
            self._send_json({"messages": get_session_messages(sid) if sid else []})
            return

        if route == "/api/notes/list":
            self._send_json({"notes": list_notes()})
            return

        if route == "/api/files/summary":
            qs = urllib.parse.parse_qs(parsed.query)
            sp = (qs.get("source_path") or [""])[0]
            self._send_json(get_file_summary(sp) if sp else {"ok": False, "error": "缺少文件路径"})
            return

        if route == "/api/sessions/export":
            qs = urllib.parse.parse_qs(parsed.query)
            sid = (qs.get("session_id") or [""])[0]
            if not sid:
                self._send_json({"ok": False, "error": "缺少对话 ID"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                filename, md_text = export_session_md(sid)
                raw = md_text.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{urllib.parse.quote(filename)}")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.NOT_FOUND)
            return

        if route == "/api/backup/zip":
            try:
                zip_name, raw = create_backup_zip_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{zip_name}"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self._send_json({"error": "Not Found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        route = urllib.parse.urlparse(self.path).path
        data = self._read_json()

        if route == "/api/config":
            save_env_config(
                data.get("api_key", ""),
                data.get("base_url", ""),
                data.get("model", ""),
                data.get("tavily_key", ""),
            )
            self._send_json({"message": "已保存到 .env，原有配置已保留且下次自动加载！"})
            return

        if route == "/api/models":
            api_key = (data.get("api_key") or "").strip()
            base_url = (data.get("base_url") or "").strip()
            if not api_key or not base_url:
                self._send_json({"error": "请先填写 API Key 和 Base URL"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                models = fetch_available_models(api_key, base_url)
                self._send_json({"models": models})
            except Exception as exc:
                self._send_json({"error": str(exc)})
            return

        if route == "/api/upload":
            try:
                cfg = {
                    "api_key": data.get("api_key") or load_env_config().get("api_key", ""),
                    "base_url": data.get("base_url") or load_env_config().get("base_url", ""),
                    "model": data.get("model") or load_env_config().get("model", ""),
                }
                res = save_uploaded_file(
                    filename=data.get("filename", ""),
                    content_base64=data.get("content_base64", ""),
                    cfg=cfg,
                )
                self._send_json({"ok": True, **res})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/scan":
            cfg = load_env_config()
            if data.get("api_key"):
                cfg.update(
                    {
                        "api_key": data.get("api_key", ""),
                        "base_url": data.get("base_url", ""),
                        "model": data.get("model", ""),
                    }
                )
            self._send_json(scan_and_index(cfg=cfg))
            return

        if route == "/api/categories/add":
            try:
                cats = add_category(data.get("kind", "course"), data.get("name", ""))
                self._send_json({"ok": True, "categories": cats})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/categories/rename":
            try:
                cats = rename_category(
                    data.get("kind", "course"),
                    data.get("old_name", ""),
                    data.get("new_name", ""),
                )
                self._send_json({"ok": True, "categories": cats})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/categories/delete":
            try:
                cats = delete_category(data.get("kind", "course"), data.get("name", ""))
                self._send_json({"ok": True, "categories": cats})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/files/update":
            source_path = data.get("source_path", "")
            if not source_path:
                self._send_json({"ok": False, "error": "缺少 source_path"}, HTTPStatus.BAD_REQUEST)
                return
            update_file_metadata(
                source_path=source_path,
                course=data.get("course", "未分类课程"),
                week=data.get("week", "未分组"),
                doc_type=data.get("doc_type", "其他"),
                summary=data.get("summary", ""),
            )
            self._send_json({"ok": True})
            return

        if route == "/api/files/delete":
            source_path = data.get("source_path", "")
            if not source_path:
                self._send_json({"ok": False, "error": "缺少 source_path"}, HTTPStatus.BAD_REQUEST)
                return
            delete_file_and_index(source_path)
            self._send_json({"ok": True})
            return

        if route == "/api/sessions":
            session = create_session(data.get("title", "新对话"), data.get("agent_role", "default"))
            self._send_json({"session": session})
            return

        if route == "/api/sessions/agent":
            sid = data.get("session_id", "")
            role = data.get("agent_role", "default")
            if sid:
                set_session_agent(sid, role)
            self._send_json({"ok": True})
            return

        if route == "/api/sessions/rename":
            sid = data.get("session_id", "")
            new_title = data.get("title", "")
            try:
                rename_session(sid, new_title)
                self._send_json({"ok": True})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/sessions/delete":
            sid = data.get("session_id", "")
            if sid:
                delete_session(sid)
            self._send_json({"ok": True})
            return

        if route == "/api/notes/save":
            try:
                res = save_note_to_kb(
                    title=data.get("title", "学习笔记"),
                    content=data.get("content", ""),
                    course=data.get("course", "我的笔记"),
                )
                self._send_json({"ok": True, **res})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/subtitle":
            try:
                cfg = {
                    "api_key": data.get("api_key") or load_env_config().get("api_key", ""),
                    "base_url": data.get("base_url") or load_env_config().get("base_url", ""),
                    "model": data.get("model") or load_env_config().get("model", ""),
                }
                title = generate_subtitle(data.get("question", ""), data.get("answer", ""), cfg=cfg)
                if title and data.get("message_id"):
                    set_message_subtitle(int(data["message_id"]), title)
                self._send_json({"ok": True, "subtitle": title})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/subtitle/rename":
            try:
                set_message_subtitle(int(data.get("message_id", 0)), data.get("subtitle", ""))
                self._send_json({"ok": True})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/annotations/save":
            try:
                self._send_json(save_annotation(
                    data.get("session_id", ""),
                    int(data.get("message_id", 0)),
                    data.get("kind", "highlight"),
                    data.get("text", ""),
                ))
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/annotations/list":
            self._send_json({"annotations": list_annotations(
                data.get("session_id", ""),
                int(data["message_id"]) if data.get("message_id") else None,
            )})
            return

        if route == "/api/annotations/delete":
            delete_annotation(data.get("id", 0))
            self._send_json({"ok": True})
            return

        if route == "/api/notes/save_row":
            self._send_json(save_note_row(
                data.get("session_id", ""),
                data.get("message_id") or None,
                data.get("round_title", ""),
                data.get("subtitle", ""),
                data.get("content", ""),
                data.get("course", ""),
                tag=data.get("tag", "note"),
            ))
            return

        if route == "/api/notes/list":
            self._send_json({"notes": list_notes()})
            return

        if route == "/api/notes/delete":
            delete_note(data.get("id", 0))
            self._send_json({"ok": True})
            return

        if route == "/api/notes/mastered":
            self._send_json(set_note_mastered(data.get("id", 0), bool(data.get("mastered"))))
            return

        if route == "/api/files/batch_update":
            self._send_json(batch_update_files_metadata(
                data.get("source_paths") or [],
                course=data.get("course", ""),
                doc_type=data.get("doc_type", ""),
            ))
            return

        if route == "/api/notes/export":
            try:
                path = export_notes_md()
                self._send_json({"ok": True, "path": path})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/files/summary/regenerate":
            sp = (data.get("source_path") or "").strip()
            if not sp:
                self._send_json({"ok": False, "error": "缺少文件路径"})
                return
            cfg = {
                "api_key": data.get("api_key") or load_env_config().get("api_key", ""),
                "base_url": data.get("base_url") or load_env_config().get("base_url", ""),
                "model": data.get("model") or load_env_config().get("model", ""),
            }
            self._send_json(regenerate_file_summary(sp, cfg=cfg))
            return

        if route == "/api/branch/ask":
            try:
                cfg = {
                    "api_key": data.get("api_key") or load_env_config().get("api_key", ""),
                    "base_url": data.get("base_url") or load_env_config().get("base_url", ""),
                    "model": data.get("model") or load_env_config().get("model", ""),
                }
                answer = branch_ask(
                    data.get("question", ""),
                    data.get("anchor", ""),
                    mode=data.get("mode", "kb_only"),
                    cfg=cfg,
                )
                self._send_json({"ok": True, "answer": answer})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if route == "/api/branch/ask/stream":
            def send_branch_sse(obj: dict) -> None:
                chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            try:
                cfg = {
                    "api_key": data.get("api_key") or load_env_config().get("api_key", ""),
                    "base_url": data.get("base_url") or load_env_config().get("base_url", ""),
                    "model": data.get("model") or load_env_config().get("model", ""),
                }
                final_answer = ""
                for ev in stream_branch_ask(
                    data.get("question", ""),
                    data.get("anchor", ""),
                    mode=data.get("mode", "kb_only"),
                    cfg=cfg,
                ):
                    if ev["type"] == "final":
                        final_answer = ev.get("answer", "")
                    else:
                        send_branch_sse(ev)
                send_branch_sse({"type": "done", "answer": final_answer})
            except Exception as exc:
                try:
                    send_branch_sse({"type": "error", "message": str(exc)})
                except Exception:
                    pass
            return

        if route == "/api/chat/search":
            question = (data.get("question") or "").strip()
            if not question:
                self._send_json({"error": "请输入你想提问的内容。"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                payload = prepare_answer_context(
                    question=question,
                    mode=data.get("mode", "kb_ai"),
                    course=data.get("course", "全部课程"),
                    doc_type=data.get("doc_type", "全部类型"),
                    selected_files=data.get("selected_files") or [],
                    tavily_key=(data.get("tavily_key") or "").strip(),
                    full_read=bool(data.get("full_read")),
                    agent_role=data.get("agent_role", "default"),
                )
            except Exception as exc:
                self._send_json({"error": f"检索失败：{exc}"})
                return
            token = _stash_put(payload)
            resp = {k: v for k, v in payload.items() if k != "full_text"}
            resp["token"] = token
            self._send_json(resp)
            return

        if route == "/api/chat/stream":
            question = (data.get("question") or "").strip()
            api_key = (data.get("api_key") or "").strip()
            base_url = (data.get("base_url") or "").strip()
            model = (data.get("model") or "").strip()
            mode = data.get("mode", "kb_ai")
            agent_role = data.get("agent_role", "default")
            session_id = (data.get("session_id") or "").strip()
            selected_files = data.get("selected_files") or []
            course = data.get("course", "全部课程")
            doc_type = data.get("doc_type", "全部类型")
            full_read = bool(data.get("full_read"))
            raw_images = data.get("images") or []
            images = [
                img for img in raw_images
                if isinstance(img, str) and img.startswith("data:image/")
            ][:3]

            def send_sse(obj: dict) -> None:
                chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            if not question and not images:
                send_sse({"type": "error", "message": "请输入你想提问的内容或粘贴一张截图。"})
                return
            if not question and images:
                question = "请帮我解析图片中的核心内容（如果是题目、代码或公式，请分步清晰讲解）。"

            if not api_key or "换成你的" in api_key:
                send_sse({"type": "error", "message": "请先在左侧「⚙️ 云端 API 设置」中填入你的 API Key。"})
                return

            stashed = _stash_get((data.get("token") or "").strip())
            preset_sources = stashed.get("sources") if stashed else None
            preset_full_text = stashed.get("full_text") if stashed else None

            if not session_id:
                session_id = create_session(question[:30], agent_role=agent_role)["id"]

            history = get_session_messages(session_id)
            stored_q = question if not images else f"{question}\n[附带 {len(images)} 张截图]"
            append_session_message(
                session_id,
                "user",
                stored_q,
                meta={"mode": mode, "agent_role": agent_role, "image_count": len(images)},
                first_title=question[:30],
                agent_role=agent_role,
            )

            try:
                final_res = None
                for ev in stream_answer_question(
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    question=question,
                    mode=mode,
                    agent_role=agent_role,
                    course=course,
                    doc_type=doc_type,
                    selected_files=selected_files,
                    history=history,
                    full_read=full_read,
                    preset_sources=preset_sources,
                    preset_full_text=preset_full_text,
                    images=images,
                ):
                    if ev["type"] == "final":
                        final_res = ev
                    else:
                        send_sse(ev)

                if final_res is None:
                    final_res = {
                        "answer": "未收到回复",
                        "sources": preset_sources or [],
                        "web_sources": [],
                        "low_match": False,
                        "matched_total": len(preset_sources or []),
                        "top_percent": 0,
                    }

                assistant_msg_id = append_session_message(
                    session_id,
                    "assistant",
                    final_res["answer"],
                    meta={
                        "mode": mode,
                        "agent_role": agent_role,
                        "sources": final_res["sources"],
                        "web_sources": [],
                        "reasoning": final_res.get("reasoning", ""),
                    },
                    agent_role=agent_role,
                )
                send_sse({
                    "type": "done",
                    "session_id": session_id,
                    "agent_role": agent_role,
                    "assistant_msg_id": assistant_msg_id,
                    "answer": final_res["answer"],
                    "reasoning": final_res.get("reasoning", ""),
                    "sources": final_res["sources"],
                    "web_sources": [],
                    "low_match": final_res.get("low_match", False),
                    "matched_total": final_res.get("matched_total", 0),
                    "top_percent": final_res.get("top_percent", 0),
                })
            except Exception as exc:
                err_msg = f"调用云端 API 出错了：{exc}\n请检查 API Key、Base URL（通常以 /v1 结尾）、模型名以及网络设置。"
                append_session_message(session_id, "assistant", err_msg, meta={"mode": mode, "agent_role": agent_role}, agent_role=agent_role)
                try:
                    send_sse({"type": "error", "session_id": session_id, "message": err_msg})
                except Exception:
                    pass
            return

        if route == "/api/chat/answer":
            question = (data.get("question") or "").strip()
            api_key = (data.get("api_key") or "").strip()
            base_url = (data.get("base_url") or "").strip()
            model = (data.get("model") or "").strip()
            tavily_key = (data.get("tavily_key") or "").strip()
            mode = data.get("mode", "web_search")
            agent_role = data.get("agent_role", "default")
            session_id = (data.get("session_id") or "").strip()
            selected_files = data.get("selected_files") or []
            course = data.get("course", "全部课程")
            doc_type = data.get("doc_type", "全部类型")
            full_read = bool(data.get("full_read"))

            if not question:
                self._send_json({"answer": "请输入你想提问的内容。", "sources": [], "web_sources": []})
                return

            if not api_key or "换成你的" in api_key:
                self._send_json({"answer": "请先在左侧「云端 API 与联网搜索设置」中填入你的 API Key。", "sources": [], "web_sources": []})
                return

            stashed = _stash_get((data.get("token") or "").strip())
            preset_sources = stashed.get("sources") if stashed else None
            preset_web_sources = stashed.get("web_sources") if stashed else None
            preset_full_text = stashed.get("full_text") if stashed else None

            if not session_id:
                session_id = create_session(question[:30], agent_role=agent_role)["id"]

            history = get_session_messages(session_id)
            append_session_message(
                session_id,
                "user",
                question,
                meta={"mode": mode, "agent_role": agent_role},
                first_title=question[:30],
                agent_role=agent_role,
            )

            try:
                result = answer_question(
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    question=question,
                    mode=mode,
                    agent_role=agent_role,
                    course=course,
                    doc_type=doc_type,
                    selected_files=selected_files,
                    top_k=TOP_K_MAX,
                    tavily_key=tavily_key,
                    history=history,
                    full_read=full_read,
                    preset_sources=preset_sources,
                    preset_web_sources=preset_web_sources,
                    preset_full_text=preset_full_text,
                )
                assistant_msg_id = append_session_message(
                    session_id,
                    "assistant",
                    result["answer"],
                    meta={
                        "mode": mode,
                        "agent_role": agent_role,
                        "sources": result["sources"],
                        "web_sources": result["web_sources"],
                    },
                    agent_role=agent_role,
                )
                self._send_json({"session_id": session_id, "agent_role": agent_role, "assistant_msg_id": assistant_msg_id, **result})
            except Exception as exc:
                err_msg = f"调用云端 API 出错了：{exc}\n请检查 API Key、Base URL（通常以 /v1 结尾）、模型名以及网络设置。"
                append_session_message(session_id, "assistant", err_msg, meta={"mode": mode, "agent_role": agent_role}, agent_role=agent_role)
                self._send_json({"session_id": session_id, "answer": err_msg, "sources": [], "web_sources": []})
            return

        if route == "/api/chunks/context":
            self._send_json(get_chunk_context(
                source_path=data.get("source_path", ""),
                chunk_id=data.get("chunk_id", 0),
            ))
            return

        if route == "/api/files/open":
            source_path = data.get("source_path", "")
            try:
                target = (RAW_DIR / source_path).resolve()
                if not target.is_relative_to(RAW_DIR.resolve()) or not target.is_file():
                    self._send_json({"ok": False, "error": "原文件不存在或路径非法。"})
                    return
                os.startfile(str(target))
                self._send_json({"ok": True})
            except Exception as exc:
                self._send_json({"ok": False, "error": f"打开失败：{exc}"})
            return

        if route == "/api/chat":
            question = (data.get("question") or "").strip()
            api_key = (data.get("api_key") or "").strip()
            base_url = (data.get("base_url") or "").strip()
            model = (data.get("model") or "").strip()
            tavily_key = (data.get("tavily_key") or "").strip()
            mode = data.get("mode", "web_search")
            agent_role = data.get("agent_role", "default")
            session_id = (data.get("session_id") or "").strip()
            selected_files = data.get("selected_files") or []
            full_read = bool(data.get("full_read"))

            if not question:
                self._send_json({"answer": "请输入你想提问的内容。", "sources": [], "web_sources": []})
                return

            if not api_key or "换成你的" in api_key:
                self._send_json({"answer": "请先在左侧「云端 API 与联网搜索设置」中填入你的 API Key。", "sources": [], "web_sources": []})
                return

            status = get_status()
            if mode == "kb_only" and status["total_chunks"] == 0:
                self._send_json(
                    {
                        "answer": "知识库目前还是空的！请先在左侧拖拽上传资料（或切换为「联网搜索（结合知识库）」模式）。",
                        "sources": [],
                        "web_sources": [],
                    }
                )
                return

            if not session_id:
                session_id = create_session(question[:30], agent_role=agent_role)["id"]

            history = get_session_messages(session_id)
            append_session_message(
                session_id,
                "user",
                question,
                meta={"mode": mode, "agent_role": agent_role},
                first_title=question[:30],
                agent_role=agent_role,
            )

            try:
                result = answer_question(
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    question=question,
                    mode=mode,
                    agent_role=agent_role,
                    course=data.get("course", "全部课程"),
                    doc_type=data.get("doc_type", "全部类型"),
                    selected_files=selected_files,
                    top_k=int(data.get("top_k", 5)),
                    tavily_key=tavily_key,
                    history=history,
                    full_read=full_read,
                )
                append_session_message(
                    session_id,
                    "assistant",
                    result["answer"],
                    meta={
                        "mode": mode,
                        "agent_role": agent_role,
                        "sources": result["sources"],
                        "web_sources": result["web_sources"],
                    },
                    agent_role=agent_role,
                )
                self._send_json({"session_id": session_id, "agent_role": agent_role, **result})
            except Exception as exc:
                err_msg = f"调用云端 API 出错了：{exc}\n请检查 API Key、Base URL（通常以 /v1 结尾）、模型名以及网络设置。"
                append_session_message(session_id, "assistant", err_msg, meta={"mode": mode, "agent_role": agent_role}, agent_role=agent_role)
                self._send_json({"session_id": session_id, "answer": err_msg, "sources": [], "web_sources": []})
            return

        self._send_json({"error": "Not Found"}, HTTPStatus.NOT_FOUND)


def find_free_port(preferred: int = 8501) -> int:
    """优先使用 8501 端口，若被占用则自动分配可用端口。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    ensure_dirs()
    port = find_free_port(8501)
    url = f"http://127.0.0.1:{port}"
    server = ThreadingHTTPServer(("127.0.0.1", port), KnowledgeBaseHandler)
    print(f"[运行中] V3 网页已就绪：{url}")
    print("[提示] 使用期间请勿关闭此黑框；按 Ctrl+C 或直接关闭窗口即可停止。")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[已停止] 知识库服务已关闭。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
