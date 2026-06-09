# 多模态客服智能体 API+RAG MVP

本工程用于研电赛赛题三：具有多模态能力的客服智能体设计。

## 快速启动

```powershell
pip install -r requirements.txt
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

默认使用本地证据抽取式回答，不配置 LLM 也可运行。需要 OpenAI 兼容模型增强生成时，配置：

```powershell
$env:LLM_BASE_URL="https://your-compatible-endpoint/v1"
$env:LLM_API_KEY="your-key"
$env:LLM_MODEL="your-model"
```

## 产物

- `data/processed/manuals.jsonl`
- `data/processed/figures.jsonl`
- `data/processed/chunks.jsonl`
- `data/processed/image_id_map.json`
- `data/indexes/index.json`
