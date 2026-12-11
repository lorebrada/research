"""Public LLM request traces: prompt and output token counts.

Every loader returns (prompts, outputs) as integer arrays, keeping only requests with at
least one output token. Sources (downloaded by `fetch`, not redistributed here):

  azure-conv, azure-code   Azure LLM inference traces 2023 (Patel et al., Splitwise, ISCA 2024)
                           github.com/Azure/AzurePublicDataset
  burstgpt-chatgpt, -gpt4  BurstGPT (Wang et al., KDD 2025), file BurstGPT_1.csv
                           github.com/HPMLL/BurstGPT
  mooncake-conversation, -toolagent   Mooncake traces (Qin et al., FAST 2025)
                           github.com/kvcache-ai/Mooncake, FAST25-release/traces
  servegen-offline-d, -e, -f   ServeGen offline batch traces (Xiang et al., NSDI 2026)
                           github.com/alibaba/ServeGen, data/offline
  servegen-r1, servegen-m-large   ServeGen per-window length distributions (marginals)
"""

from __future__ import annotations

import ast
import csv
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

RAW = "https://raw.githubusercontent.com"
SOURCES = {
    "azure2023_conv.csv": f"{RAW}/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv",
    "azure2023_code.csv": f"{RAW}/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_code.csv",
    "burstgpt_1.csv": f"{RAW}/HPMLL/BurstGPT/main/data/BurstGPT_1.csv",
    "mooncake_conversation.jsonl": f"{RAW}/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl",
    "mooncake_toolagent.jsonl": f"{RAW}/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl",
    "servegen_offline_d.jsonl": f"{RAW}/alibaba/ServeGen/main/data/offline/trace_d.jsonl",
    "servegen_offline_e.jsonl": f"{RAW}/alibaba/ServeGen/main/data/offline/trace_e.jsonl",
    "servegen_offline_f.jsonl": f"{RAW}/alibaba/ServeGen/main/data/offline/trace_f.jsonl",
    "servegen_r1_chunk1.json": f"{RAW}/alibaba/ServeGen/main/data/reason/deepseek-r1/chunk-1-dataset.json",
    "servegen_mlarge_chunk1.json": f"{RAW}/alibaba/ServeGen/main/data/language/m-large/chunk-1-dataset.json",
}


def fetch(folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    for name, url in SOURCES.items():
        path = os.path.join(folder, name)
        if os.path.exists(path):
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "kvstab"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        with open(path, "wb") as fh:
            fh.write(data)


def _csv_columns(path, cols, filt=None):
    out = {c: [] for c in cols}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if filt and not filt(row):
                continue
            for c in cols:
                out[c].append(row[c])
    return out


def _clean(p, l):
    p = np.asarray(p, dtype=np.int64)
    l = np.asarray(l, dtype=np.int64)
    keep = (l >= 1) & (p >= 0)
    return p[keep], l[keep]


def load(name: str, folder: str):
    f = lambda x: os.path.join(folder, x)
    if name in ("azure-conv", "azure-code"):
        c = _csv_columns(f(f"azure2023_{name.split('-')[1]}.csv"), ["ContextTokens", "GeneratedTokens"])
        return _clean(c["ContextTokens"], c["GeneratedTokens"])
    if name.startswith("burstgpt-"):
        model = {"burstgpt-chatgpt": "ChatGPT", "burstgpt-gpt4": "GPT-4"}[name]
        c = _csv_columns(f("burstgpt_1.csv"), ["Request tokens", "Response tokens"],
                         filt=lambda r: r["Model"] == model)
        return _clean(c["Request tokens"], c["Response tokens"])
    if name.startswith("mooncake-") or name.startswith("servegen-offline-"):
        fn = {"mooncake-conversation": "mooncake_conversation.jsonl",
              "mooncake-toolagent": "mooncake_toolagent.jsonl",
              "servegen-offline-d": "servegen_offline_d.jsonl",
              "servegen-offline-e": "servegen_offline_e.jsonl",
              "servegen-offline-f": "servegen_offline_f.jsonl"}[name]
        p, l = [], []
        with open(f(fn)) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    p.append(r["input_length"]); l.append(r["output_length"])
        return _clean(p, l)
    raise KeyError(name)


def load_marginals(name: str, folder: str, window: str = "0"):
    """ServeGen per-window marginal pmfs of input and output tokens: (prompt_pmf, output_pmf)."""
    fn = {"servegen-r1": "servegen_r1_chunk1.json", "servegen-m-large": "servegen_mlarge_chunk1.json"}[name]
    d = json.load(open(os.path.join(folder, fn)))[window]
    pin = ast.literal_eval(d["input_tokens"])
    pout = ast.literal_eval(d["output_tokens"])
    norm = lambda pm: {int(k): float(v) / sum(pm.values()) for k, v in pm.items() if int(k) >= 0}
    po = {k: v for k, v in norm(pout).items() if k >= 1}
    tot = sum(po.values())
    return norm(pin), {k: v / tot for k, v in po.items()}


TRACES = ["azure-conv", "azure-code", "burstgpt-chatgpt", "burstgpt-gpt4", "mooncake-conversation",
          "mooncake-toolagent", "servegen-offline-d", "servegen-offline-e", "servegen-offline-f"]
MARGINALS = ["servegen-r1", "servegen-m-large"]
