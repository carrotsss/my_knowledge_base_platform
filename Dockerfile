# ============================================================ # 知识中台 - Docker 镜像 # ============================================================ # 构建: docker build -t knowledge-base-platform . # 运行: docker run -p 8000:8000 knowledge-base-platform # ============================================================
# FROM python:3.12-slim # 基础镜像按需选，这里用python3.10
FROM harbor.cnstack.local/knowledge-test/python:3.12-slim

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# pip 源（构建时可用 --build-arg 覆盖）
ARG PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_INDEX_URL=${PIP_INDEX_URL}

# 安装系统依赖：curl + LibreOffice（liboffice，文档转换必备）
RUN set -eux; \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        curl \
        libreoffice \
        libreoffice-writer \
        libreoffice-calc \
        libreoffice-impress \
        fonts-wqy-zenhei \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 暴露端口 提前减少拷贝时间
EXPOSE 8000

# 复制依赖文件
COPY codes/requirements.txt .

# 安装 Python 依赖
# 创建日志目录（合并进本步，减少一层，vfs 下可省一次全量拷贝）
RUN pip install --no-cache-dir --no-compile --root-user-action=ignore -r requirements.txt && \
    mkdir -p /app/logs

# 复制全部代码
COPY . .

WORKDIR /app/codes

# 启动命令
# --host 0.0.0.0: 监听所有网络接口
# --port 8000: 容器内端口
# --workers 4: 4个工作进程
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
