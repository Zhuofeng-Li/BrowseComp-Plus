#!/usr/bin/env bash
# =============================================================================
# Launch: Wiki-18 BM25 retrieval server
#
# Uses the pre-built Lucene index from PeterJinGo/wiki-18-bm25-index with the
# existing BM25Searcher (Pyserini / LuceneSearcher). No embedding model needed.
#
# Usage:
#   bash run_wiki18_bm25.sh [OPTIONS]
#
# Options:
#   --port PORT          MCP server port (default: 8080)
#   --k K                Results per search (default: 5)
#   --skip-download      Skip downloading the index
#   --index-dir DIR      Local index directory (default: indexes/wiki18-bm25)
#   --hf-token TOKEN     HuggingFace token (or set HF_TOKEN env var)
#   --transport TYPE     sse|streamable-http|stdio (default: sse)
#   --get-document       Also register the get_document tool
#   --public             Expose server publicly via ngrok
# =============================================================================

set -euo pipefail

PORT=8082
K=5
SKIP_DOWNLOAD=false
INDEX_DIR="indexes/wiki18-bm25"
HF_DATASET="PeterJinGo/wiki-18-bm25-index"
TRANSPORT="sse"
GET_DOC_FLAG=""
PUBLIC_FLAG=""
HF_TOKEN_ARG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --port)          PORT="$2"; shift 2 ;;
        --k)             K="$2"; shift 2 ;;
        --skip-download) SKIP_DOWNLOAD=true; shift ;;
        --index-dir)     INDEX_DIR="$2"; shift 2 ;;
        --hf-token)      export HF_TOKEN="$2"; HF_TOKEN_ARG="--hf-token $2"; shift 2 ;;
        --transport)     TRANSPORT="$2"; shift 2 ;;
        --get-document)  GET_DOC_FLAG="--get-document"; shift ;;
        --public)        PUBLIC_FLAG="--public"; shift ;;
        *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# ---------- download ---------------------------------------------------------
if [[ "$SKIP_DOWNLOAD" == false ]]; then
    echo "============================================="
    echo " Downloading BM25 index from HuggingFace"
    echo " Dataset : $HF_DATASET"
    echo " Local   : $INDEX_DIR"
    echo "============================================="
    mkdir -p "$INDEX_DIR"
    huggingface-cli download \
        "$HF_DATASET" \
        --repo-type dataset \
        --local-dir "$INDEX_DIR"
    echo "[OK] Download complete."
else
    echo "[SKIP] Download skipped."
fi

# ---------- locate the Lucene index directory --------------------------------
# The dataset puts Lucene files under a 'bm25/' subdirectory.
if [[ -d "$INDEX_DIR/bm25" ]]; then
    LUCENE_PATH="$INDEX_DIR/bm25"
elif [[ -d "$INDEX_DIR" ]]; then
    LUCENE_PATH="$INDEX_DIR"
else
    echo "[ERROR] Cannot find Lucene index at $INDEX_DIR" >&2
    exit 1
fi

echo ""
echo "============================================="
echo " Starting BM25 MCP retrieval server"
echo " Index     : $LUCENE_PATH"
echo " Port      : $PORT  |  k : $K  |  Transport : $TRANSPORT"
echo "============================================="
echo ""

# ---------- start server -----------------------------------------------------
# shellcheck disable=SC2086
uv run python searcher/mcp_server.py \
    --searcher-type bm25 \
    --index-path "$LUCENE_PATH" \
    --port "$PORT" \
    --k "$K" \
    --transport "$TRANSPORT" \
    --snippet-max-tokens 512 \
    $GET_DOC_FLAG \
    $PUBLIC_FLAG \
    ${HF_TOKEN_ARG}
