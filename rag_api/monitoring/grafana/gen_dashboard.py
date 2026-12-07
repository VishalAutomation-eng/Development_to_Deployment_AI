"""Generate the RAG API Grafana dashboard JSON (dashboard as code).

    python monitoring/grafana/gen_dashboard.py monitoring/grafana/dashboards/rag-api.json

Grafana provisioning ise startup pe load karta hai. JSON haath se edit mat karo: yahan badlo, regenerate karo.
"""
import json
import sys

PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}
panels = []
_id = 0
y = 0


def nid():
    global _id
    _id += 1
    return _id


def row(title):
    global y
    panels.append({"type": "row", "title": title, "id": nid(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}, "panels": []})
    y += 1


def thresholds(steps):
    return {"mode": "absolute", "steps": [{"color": c, "value": v} for c, v in steps]}


def stat(title, expr, x, w, unit="none", steps=(("green", None),), desc="", mappings=None, decimals=None):
    d = {"unit": unit, "thresholds": thresholds(steps), "color": {"mode": "thresholds"}}
    if mappings:
        d["mappings"] = mappings
    if decimals is not None:
        d["decimals"] = decimals
    return {"type": "stat", "title": title, "description": desc, "id": nid(), "datasource": PROM,
            "gridPos": {"h": 4, "w": w, "x": x, "y": y},
            "targets": [{"refId": "A", "expr": expr, "instant": True}],
            "fieldConfig": {"defaults": d, "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "colorMode": "background", "graphMode": "none", "textMode": "value"}}


def ts(title, targets, x, w, unit="none", desc="", h=8, stack=False):
    return {"type": "timeseries", "title": title, "description": desc, "id": nid(), "datasource": PROM,
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "targets": [{"refId": chr(65 + i), "expr": e, "legendFormat": l} for i, (e, l) in enumerate(targets)],
            "fieldConfig": {"defaults": {"unit": unit, "custom": {
                "fillOpacity": 15, "lineWidth": 2, "showPoints": "never",
                "stacking": {"mode": "normal" if stack else "none"}}}, "overrides": []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"},
                        "tooltip": {"mode": "multi", "sort": "desc"}}}


R = "$__rate_interval"

# ------------------------------------------------------------------ overview
row("Overview (abhi ka haal)")
up_map = [{"type": "value", "options": {"0": {"text": "DOWN", "color": "red"},
                                         "1": {"text": "UP", "color": "green"}}}]
panels += [
    stat("API status", 'up{job="rag-api"}', 0, 4, steps=(("red", None), ("green", 1)), mappings=up_map,
         desc="Prometheus api:8010/metrics tak pahunch pa raha hai?"),
    stat("Requests / sec", f'sum(rate(http_requests_total{{job="rag-api"}}[{R}]))', 4, 4, "reqps", decimals=2),
    stat("5xx error rate", f'(sum(rate(http_requests_total{{job="rag-api",status="5xx"}}[{R}])) or vector(0))'
         f' / clamp_min(sum(rate(http_requests_total{{job="rag-api"}}[{R}])), 1e-9)',
         8, 4, "percentunit", (("green", None), ("orange", 0.01), ("red", 0.05)), decimals=1),
    stat("p95 latency (non-chat)", f'histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket'
         f'{{job="rag-api",handler!="/chat"}}[{R}])))', 12, 4, "s", (("green", None), ("orange", 1), ("red", 2))),
    stat("Chats (1h)", 'sum(increase(rag_chat_requests_total[1h]))', 16, 4, decimals=0),
    stat("Failed ingestions (1h)", 'sum(increase(rag_ingestion_jobs_total{status="failed"}[1h]))', 20, 4,
         steps=(("green", None), ("red", 1)), decimals=0),
]
y += 4

# ------------------------------------------------------------------ HTTP (RED method)
row("HTTP: Rate, Errors, Duration")
panels += [
    ts("Requests / sec by endpoint",
       [(f'sum by (handler, status) (rate(http_requests_total{{job="rag-api"}}[{R}]))', "{{handler}} {{status}}")],
       0, 12, "reqps"),
    ts("Latency by endpoint (p50 / p95)",
       [(f'histogram_quantile(0.50, sum by (le, handler) (rate(http_request_duration_seconds_bucket{{job="rag-api",handler!="/chat"}}[{R}])))', "p50 {{handler}}"),
        (f'histogram_quantile(0.95, sum by (le, handler) (rate(http_request_duration_seconds_bucket{{job="rag-api",handler!="/chat"}}[{R}])))', "p95 {{handler}}")],
       12, 12, "s", desc="/chat streaming hai: uska asli time neeche 'Chat' row mein"),
]
y += 8

# ------------------------------------------------------------------ business metrics
row("Chat + Ingestion (business metrics)")
panels += [
    ts("Chat outcomes / min",
       [(f'sum by (outcome) (rate(rag_chat_requests_total[{R}])) * 60', "{{outcome}}")], 0, 8, "none", stack=True,
       desc="HTTP hamesha 200 deta hai; asli result yahan: ok / no_context / error / client_disconnected"),
    ts("Chat timing (p50 / p95)",
       [(f'histogram_quantile(0.50, sum by (le) (rate(rag_chat_time_to_first_token_seconds_bucket[{R}])))', "first token p50"),
        (f'histogram_quantile(0.95, sum by (le) (rate(rag_chat_time_to_first_token_seconds_bucket[{R}])))', "first token p95"),
        (f'histogram_quantile(0.95, sum by (le) (rate(rag_chat_duration_seconds_bucket[{R}])))', "full answer p95")],
       8, 8, "s", desc="First token = user ko jawab shuru hota dikhta hai. Full answer = poora stream."),
    ts("Ingestion jobs / min + duration p95",
       [(f'sum by (status) (rate(rag_ingestion_jobs_total[{R}])) * 60', "{{status}} / min"),
        (f'histogram_quantile(0.95, sum by (le) (rate(rag_ingestion_duration_seconds_bucket[{R}])))', "duration p95 (s)")],
       16, 8),
]
y += 8
panels += [
    ts("Retrieval latency by stage (p50 / p95)",
       [(f'histogram_quantile(0.50, sum by (le, stage) (rate(rag_retrieval_duration_seconds_bucket[{R}])))', "p50 {{stage}}"),
        (f'histogram_quantile(0.95, sum by (le, stage) (rate(rag_retrieval_duration_seconds_bucket[{R}])))', "p95 {{stage}}")],
       0, 24, "s", h=7, desc="Task 3: search = embed + Milvus hybrid (dense + BM25, RRF); rerank = cross-encoder (top-20 -> top-5)"),
]
y += 7
panels += [
    ts("Extractions / min by status (Task 4)",
       [(f'sum by (status) (rate(rag_extractions_total[{R}])) * 60', "{{status}}")], 0, 12, "none", stack=True, h=7,
       desc="ok / ok_after_retry = LLM output valid. needs_review = document ki arithmetic galat. "
            "fallback / failed = LLM se valid JSON nahi mila (server down?), sirf regex fields."),
    ts("Extraction attempts + duration (p95)",
       [(f'sum(rate(rag_extraction_attempts_sum[{R}])) / clamp_min(sum(rate(rag_extraction_attempts_count[{R}])), 1e-9)', "avg attempts"),
        (f'histogram_quantile(0.95, sum by (le) (rate(rag_extraction_duration_seconds_bucket[{R}])))', "duration p95 (s)")],
       12, 12, "none", h=7, desc="avg attempts > 1 = retries ho rahe hain (model ya prompt kamzor)"),
]
y += 7
panels += [
    ts("Agent runs / min by status (Task 5)",
       [(f'sum by (status) (rate(rag_agent_runs_total[{R}])) * 60', "{{status}}")], 0, 8, "none", stack=True, h=7,
       desc="awaiting_approval = draft bana, insaan ka intezaar. timed_out / failed / stopped = guardrail ya error."),
    ts("Agent node latency p95",
       [(f'histogram_quantile(0.95, sum by (le, node) (rate(rag_agent_node_duration_seconds_bucket[{R}])))', "{{node}}")],
       8, 8, "s", h=7, desc="plan + draft = LLM calls; retrieve = har sub-question ka search (parallel)"),
    ts("Agent LLM tokens / min",
       [(f'sum by (node) (rate(rag_agent_tokens_total[{R}])) * 60', "{{node}}")], 16, 8, "none", stack=True, h=7,
       desc="Cost proxy. Per-run budget guardrail: RAG_AGENT_TOKEN_BUDGET"),
]
y += 7

# ------------------------------------------------------------------ containers
row("Containers (cAdvisor)")
panels += [
    ts("CPU per container (cores), top 10",
       [(f'topk(10, sum by (container_app, name) (rate(container_cpu_usage_seconds_total{{name!=""}}[{R}])))',
         "{{container_app}} ({{name}})")],
       0, 12, "none", desc="Machine ke saare Docker containers. Naam = image, bracket mein container ID (docker ps)"),
    ts("Memory per container, top 10",
       [('topk(10, sum by (container_app, name) (container_memory_working_set_bytes{name!=""}))', "{{container_app}} ({{name}})"),
        ('max(container_spec_memory_limit_bytes{container_app="rag-api"})', "rag-api LIMIT")],
       12, 12, "bytes"),
]
y += 8

# ------------------------------------------------------------------ host
row("Host machine (Node Exporter)")
panels += [
    ts("CPU used %", [(f'1 - avg(rate(node_cpu_seconds_total{{mode="idle"}}[{R}]))', "cpu")], 0, 8, "percentunit"),
    ts("RAM used %", [('1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes', "ram")], 8, 8, "percentunit"),
    ts("Disk used % (/)",
       [('1 - node_filesystem_avail_bytes{mountpoint="/",fstype!~"tmpfs|overlay"} / node_filesystem_size_bytes{mountpoint="/",fstype!~"tmpfs|overlay"}', "/")],
       16, 8, "percentunit"),
]
y += 8

# ------------------------------------------------------------------ logs
row("Logs (Loki)")
panels.append({"type": "logs", "title": "RAG stack logs (api + nginx)", "id": nid(), "datasource": LOKI,
               "gridPos": {"h": 12, "w": 24, "x": 0, "y": y},
               "targets": [{"refId": "A", "expr": '{project="rag"}'}],
               "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending",
                           "enableLogDetails": True, "dedupStrategy": "none"}})
y += 12
panels.append({"type": "logs", "title": "Errors only (WARNING / ERROR, all containers)", "id": nid(), "datasource": LOKI,
               "gridPos": {"h": 8, "w": 24, "x": 0, "y": y},
               "targets": [{"refId": "A", "expr": '{level=~"WARNING|ERROR|CRITICAL"}'}],
               "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending",
                           "enableLogDetails": True, "dedupStrategy": "none"}})

dash = {"uid": "rag-api", "title": "RAG API - Production Overview", "tags": ["rag", "api"],
        "timezone": "browser", "schemaVersion": 39, "version": 1, "editable": True,
        "refresh": "30s", "time": {"from": "now-1h", "to": "now"},
        "panels": panels, "templating": {"list": []}, "annotations": {"list": []}}
json.dump(dash, open(sys.argv[1], "w"), indent=2)
print(f"{len(panels)} panels")
