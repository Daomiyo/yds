# 多模态客服智能体 API+RAG MVP

本工程用于研电赛赛题三：具有多模态能力的客服智能体设计。

## 快速启动

```powershell
pip install -r requirements.txt
$env:KNOWLEDGE_DIR="C:/Users/lenovo/Desktop/RAG/知识库资料"
$env:IMAGE_DIR="C:/Users/lenovo/Desktop/RAG/知识库资料/插图"
python -m src.data.build_kb --config configs/config.yaml
python -m src.indexes.build_indexes --config configs/config.yaml
$env:KAFU_API_TOKEN="your_local_chat_token"
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

测试接口：

```powershell
curl -X POST "http://127.0.0.1:8000/chat" `
  -H "Content-Type: application/json" `
  -H "Authorization: Bearer your_local_chat_token" `
  -d "{\"question\":\"我想更换健身追踪器的表带，有其他尺寸可选吗？\",\"session_id\":\"demo\"}"
```

## 模型配置

默认使用 BM25 + 稳定哈希向量 + 词法 reranker + 本地证据抽取式回答，不配置外部模型也可运行。

推荐冲榜增强：

```powershell
$env:EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B"
$env:RERANKER_MODEL="Qwen/Qwen3-Reranker-4B"
```

然后在 `configs/config.yaml` 中将 `embedding.provider` 和 `reranker.provider` 设置为 `sentence_transformers` 后重建索引。

需要 OpenAI 兼容模型增强答案生成时，配置：

```powershell
$env:LLM_BASE_URL="https://your-compatible-endpoint/v1"
$env:LLM_API_KEY="your-key"
$env:LLM_MODEL="your-model"
```

需要 OpenAI 兼容 VLM 为用户上传图片生成描述时，配置：

```powershell
$env:VISION_BASE_URL="https://your-compatible-endpoint/v1"
$env:VISION_API_KEY="your-key"
$env:VISION_MODEL="your-vlm-model"
```

并将 `configs/config.yaml` 中 `vision.provider` 设置为 `openai_compatible`。

## 本地评测

```powershell
python -m scripts.evaluate_samples --config configs/config.yaml
```

评测结果输出到 `data/eval/latest_eval.jsonl`，包含答案、图片 ID、证据 ID、命中情况和置信度。

## 稳定性说明

- `/health` 不依赖索引是否已构建，会返回 `index_ready`。
- `/chat` 在索引缺失时返回 503，并提示先运行知识库和索引构建命令。
- `KNOWLEDGE_DIR`、`IMAGE_DIR`、`PROCESSED_DIR`、`INDEX_DIR` 等环境变量可覆盖默认路径，便于服务器部署。
- 上传图片会先校验格式和大小；若配置了 VLM，会生成图片描述并进入检索 query；VLM 失败不会阻断纯文本问答。

## 产物

- `data/processed/manuals.jsonl`
- `data/processed/figures.jsonl`
- `data/processed/chunks.jsonl`
- `data/processed/image_id_map.json`
- `data/indexes/index.json`
