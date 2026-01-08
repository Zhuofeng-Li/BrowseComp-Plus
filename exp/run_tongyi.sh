# vllm serve Alibaba-NLP/Tongyi-DeepResearch-30B-A3B --port 6008 --tensor-parallel-size {num_gpus}

python search_agent/tongyi_client.py --output-dir runs/qwen3-8/tongyi --searcher-type faiss --index-path "/home/ubuntu/jianwen-us-midwest-1/panlu/zhuofeng-tamu/GPT-OSS-BrowseCompPlus-Eval/tevatron/indexes/qwen3-embedding-8b/corpus.shard*.pkl" --model-name "Qwen/Qwen3-Embedding-8B" --normalize --num-threads 32
