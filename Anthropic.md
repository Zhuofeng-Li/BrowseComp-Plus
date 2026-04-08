# Anthropic API + MCP Setup Guide

This guide explains how to use the Anthropic API (Claude models) with a retrieval server to run evaluations on BrowseComp-Plus.

---

## Prerequisites

1. **Install dependencies**

```bash
uv sync
source .venv/bin/activate
```

3. **Install Java 21** (required for BM25)

With sudo:

```bash
sudo apt update && sudo apt install -y openjdk-21-jdk
```

Without sudo, use conda:

```bash
conda install -c conda-forge openjdk=21
```

Or via SDKMAN (no sudo required):

```bash
curl -s "https://get.sdkman.io" | bash
source "$HOME/.sdkman/bin/sdkman-init.sh"
sdk install java 21-tem
```

Verify installation:

```bash
java -version
```

4. **Set your Anthropic API key**

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Run

### Pre-configured command

```bash
python search_agent/anthropic_client.py \
  --model claude-sonnet-4-6 \
  --mcp-url  https://geodic-kaylin-condemningly.ngrok-free.dev/mcp \
  --output-dir runs/bm25/sonnet_4_6_sample 
```

---
