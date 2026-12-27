#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "=========================================="
echo "  研究生课程知识库与学习助手 v1.0.0 (macOS/Linux)"
echo "=========================================="

if command -v python3 >/dev/null 2>&1; then
  PY_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="$(command -v python)"
else
  echo "[报错] 未检测到 Python 3，请先前往 https://www.python.org/downloads/ 安装。"
  read -p "按回车键退出..."
  exit 1
fi

echo "[已找到 Python] $($PY_BIN --version) | $PY_BIN"

if [ ! -d ".venv" ]; then
  echo "[首次运行] 正在创建独立环境并安装纯 Python 工具包，约需 30 秒..."
  "$PY_BIN" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple >/dev/null 2>&1 || true
  .venv/bin/pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

echo ""
echo "[启动中] 浏览器将自动打开；使用期间请勿关闭此终端窗口..."
echo ""
.venv/bin/python app.py
