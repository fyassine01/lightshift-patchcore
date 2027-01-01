"""System metrics and structured logging for the API (docs/chunk07.md: "métriques système et dérive des scores").

There are no labels in production, so /metrics never reports AUROC: it reports request counts, latency
and, per active calibration, the score-drift alarm of lightshift.methods.threshold.drift_alarm.
Per-process counters: with several workers each reports its own counts (the store is shared).
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections import defaultdict, deque

import numpy as np

LOGGER_NAME = "lightshift.service"


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {"time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)), "level": record.levelname,
                   "logger": record.name, "message": record.getMessage()}
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, sort_keys=True, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if not any(getattr(h, "_lightshift", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        handler._lightshift = True
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def log(event: str, **fields):
    logging.getLogger(LOGGER_NAME).info(event, extra={"fields": {"event": event, **fields}})


class Metrics:
    def __init__(self, window: int = 1000):
        self.started = time.time()
        self.lock = threading.Lock()
        self.counts = defaultdict(int)
        self.latency = defaultdict(lambda: deque(maxlen=window))

    def observe(self, route: str, status: int, seconds: float):
        with self.lock:
            self.counts[f"{route} {status}"] += 1
            self.latency[route].append(seconds * 1000)

    def snapshot(self) -> dict:
        with self.lock:
            lat = {}
            for route, values in self.latency.items():
                v = np.asarray(values)
                lat[route] = {"n": int(len(v)), "p50_ms": float(np.percentile(v, 50)),
                              "p95_ms": float(np.percentile(v, 95)), "max_ms": float(v.max())}
            return {"uptime_s": time.time() - self.started, "requests": dict(self.counts), "latency": lat,
                    "scope": "this worker process", "worker_pid": os.getpid()}
