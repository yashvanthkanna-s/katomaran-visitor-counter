"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort
import psutil

from .detector import Detector
from .recognition import Embedder


def resolve_threads(num_threads):
    if num_threads and num_threads > 0:
        return int(num_threads)
    # Physical core count avoids SMT/hyperthreading contention on CPU ONNX kernels.
    return psutil.cpu_count(logical=False) or max(1, (os.cpu_count() or 2) // 2)


def set_threads(num_threads):
    n = resolve_threads(num_threads)
    cv2.setNumThreads(n)
    return n


def _session(path, intra_threads, inter_threads=1, execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL):
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra_threads
    so.inter_op_num_threads = inter_threads
    so.execution_mode = execution_mode
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = True
    so.enable_cpu_mem_arena = True
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg.get("num_threads", 0))
    det_sess = _session(
        cfg["models"]["detector"],
        intra_threads=n,
        inter_threads=min(2, n),
        execution_mode=ort.ExecutionMode.ORT_PARALLEL,
    )
    rec_sess = _session(
        cfg["models"]["recognizer"],
        intra_threads=n,
        inter_threads=1,
        execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL,
    )
    detector = Detector(cfg["models"]["detector"], cfg["det_input_size"], cfg["det_conf"], session=det_sess)
    embedder = Embedder(rec_sess)
    return detector, embedder
