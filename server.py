# -*- coding: utf-8 -*-
import csv
import json
import math
import random
import sys
import threading
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "forward_model"))
sys.path.insert(0, str(ROOT / "inverse_design"))
sys.path.insert(0, str(ROOT))

from enhanced_causal_model import EnhancedCausalMultiscaleModel
import multi_objective_inverse_design as moid

MODEL_DIR = ROOT / "forward_model" / "enhanced_models_output"
METRICS_PATH = MODEL_DIR / "metrics.json"

PRED_CSV_MAP = {
    "TC": ROOT / "TC_pred_vs_actual.csv",
    "EC": ROOT / "EC_pred_vs_actual.csv",
    "ITRm": ROOT / "ITRm_pred_vs_actual.csv",
    "ITRf": ROOT / "ITRf_pred_vs_actual.csv",
    "deltaH": ROOT / "deltaH_pred_vs_actual.csv",
}

PROPERTY_RANGES = {
    "deltaH": (40, 310),
    "TC": (1.0, 14.0),
}
EC_LOG_RANGE = (-6, 5)

PARAM_BOUNDS = {
    "n": (18, 36),
    "Vf": (0.01, 0.15),
    "t": (20, 100),
    "log_ER": (-15, -3),
}

PHASES = ["am", "gamma", "theta", "alpha"]

_model_cache = None
_jobs = {}
_jobs_lock = threading.Lock()


def load_model():
    global _model_cache
    if _model_cache is None:
        _model_cache = EnhancedCausalMultiscaleModel.load(MODEL_DIR)
    return _model_cache


def parse_json(handler):
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length) if length > 0 else b"{}"
    try:
        return json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError:
        return {}


def respond(handler, status, payload):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def normalize_error(pred, target, prop):
    if prop == "EC":
        pred_log = math.log10(max(float(pred), 1e-30))
        target_log = math.log10(max(float(target), 1e-30))
        denom = EC_LOG_RANGE[1] - EC_LOG_RANGE[0]
        return (pred_log - target_log) / denom

    lo, hi = PROPERTY_RANGES[prop]
    denom = hi - lo
    return (float(pred) - float(target)) / denom


def nsga2_target_search_with_progress(model, targets, phase_constraint, search_strength, job_id):
    pop_size = max(40, min(160, int(search_strength // 8)))
    max_generations = max(40, min(140, int(search_strength // 10)))

    original_evaluate = moid.evaluate_solution

    def evaluate_target(model_ref, n, Vf, t, phase_idx, log_ER):
        phase = (
            phase_constraint
            if phase_constraint in PHASES
            else PHASES[int(min(max(phase_idx, 0), 3))]
        )
        ER = 10 ** log_ER
        try:
            preds = model_ref.predict_all(n=n, Vf=Vf, t=t, Phase=phase, ER=ER)
        except Exception:
            return np.array([1.0, 1.0, 1.0]), {}

        if not all(key in preds for key in ("deltaH", "TC", "EC")):
            return np.array([1.0, 1.0, 1.0]), {}

        errors = np.array([
            abs(normalize_error(preds["deltaH"], targets["deltaH"], "deltaH")),
            abs(normalize_error(preds["TC"], targets["TC"], "TC")),
            abs(normalize_error(preds["EC"], targets["EC"], "EC")),
        ])
        return errors, preds

    moid.evaluate_solution = evaluate_target
    try:
        bounds = [
            PARAM_BOUNDS["n"],
            PARAM_BOUNDS["Vf"],
            PARAM_BOUNDS["t"],
            [0, 3.999],
            PARAM_BOUNDS["log_ER"],
        ]

        population = []
        for _ in range(pop_size):
            params = [np.random.uniform(b[0], b[1]) for b in bounds]
            objectives, _ = evaluate_target(model, *params)
            population.append(moid.Solution(params, objectives))

        reference_point = [1.0, 1.0, 1.0]
        best_hv = -1.0
        best_pareto = []

        for gen in range(max_generations):
            fronts = moid.non_dominated_sort(population)
            for front in fronts:
                moid.calculate_crowding_distance(front)

            hypervolume = moid.calculate_hypervolume(fronts[0], reference_point)
            if hypervolume > best_hv:
                best_hv = hypervolume
                best_pareto = list(fronts[0])

            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["generation"] = gen + 1
                    _jobs[job_id]["max_generations"] = max_generations

            offspring = []
            while len(offspring) < pop_size:
                parent1, parent2 = moid.tournament_selection(population)
                child1_params, child2_params = moid.crossover(parent1, parent2)
                child1_params = moid.mutate(child1_params, bounds)
                child2_params = moid.mutate(child2_params, bounds)
                child1_params = moid.enforce_bounds(child1_params, bounds)
                child2_params = moid.enforce_bounds(child2_params, bounds)
                obj1, _ = evaluate_target(model, *child1_params)
                obj2, _ = evaluate_target(model, *child2_params)
                offspring.append(moid.Solution(child1_params, obj1))
                if len(offspring) < pop_size:
                    offspring.append(moid.Solution(child2_params, obj2))

            combined = population + offspring
            fronts = moid.non_dominated_sort(combined)
            new_population = []
            i = 0
            while i < len(fronts) and len(new_population) + len(fronts[i]) <= pop_size:
                new_population.extend(fronts[i])
                i += 1

            if len(new_population) < pop_size and i < len(fronts):
                fronts[i].sort(key=lambda x: x.crowding_distance, reverse=True)
                needed = pop_size - len(new_population)
                new_population.extend(fronts[i][:needed])

            population = new_population

        if not best_pareto:
            fronts = moid.non_dominated_sort(population)
            best_pareto = fronts[0]

        best = min(best_pareto, key=lambda sol: float(np.mean(sol.objectives)))
        n, Vf, t, phase_idx, log_ER = best.params
        _, preds = evaluate_target(model, n, Vf, t, phase_idx, log_ER)
        phase = (
            phase_constraint
            if phase_constraint in PHASES
            else PHASES[int(min(max(phase_idx, 0), 3))]
        )
        ER = 10 ** log_ER

        return {
            "structure": {
                "n": int(round(n)),
                "Vf": float(Vf),
                "t": float(t),
                "Phase": phase,
                "ER": float(ER),
            },
            "predictions": preds,
            "score": float(np.mean(best.objectives)),
            "meta": {
                "pop_size": pop_size,
                "max_generations": max_generations,
            },
        }
    finally:
        moid.evaluate_solution = original_evaluate


def start_job(targets, phase_constraint, search_strength):
    pop_size = max(40, min(160, int(search_strength // 8)))
    max_generations = max(40, min(140, int(search_strength // 10)))
    job_id = uuid.uuid4().hex
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "running",
            "generation": 0,
            "max_generations": max_generations,
            "result": None,
            "error": None,
            "created": time.time(),
        }

    def worker():
        try:
            model = load_model()
            result = nsga2_target_search_with_progress(
                model, targets, phase_constraint, search_strength, job_id
            )
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "done"
                    _jobs[job_id]["result"] = result
        except Exception as exc:
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "error"
                    _jobs[job_id]["error"] = str(exc)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    return job_id, max_generations


def load_pred_vs_actual(metric):
    path = PRED_CSV_MAP.get(metric)
    if not path or not path.exists():
        return []
    points = []
    use_inverse_log = metric in {"ITRm", "ITRf"}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                actual = float(row.get("actual"))
                predicted = float(row.get("predicted"))
                if use_inverse_log:
                    actual = 10 ** actual
                    predicted = 10 ** predicted
                points.append({
                    "x": actual,
                    "y": predicted,
                })
            except (TypeError, ValueError):
                continue
    return points


class ApiHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/metrics"):
            if not METRICS_PATH.exists():
                respond(self, 404, {"error": "metrics.json not found"})
                return
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            respond(self, 200, data)
            return

        if self.path.startswith("/api/inverse/status"):
            query = self.path.split("?", 1)
            params = {}
            if len(query) == 2:
                for part in query[1].split("&"):
                    if "=" in part:
                        k, v = part.split("=", 1)
                        params[k] = v
            job_id = params.get("id")
            if not job_id:
                respond(self, 400, {"error": "missing id"})
                return
            with _jobs_lock:
                job = _jobs.get(job_id)
            if not job:
                respond(self, 404, {"error": "job not found"})
                return
            respond(self, 200, job)
            return

        if self.path.startswith("/api/pred-vs-actual"):
            query = self.path.split("?", 1)
            params = {}
            if len(query) == 2:
                for part in query[1].split("&"):
                    if "=" in part:
                        k, v = part.split("=", 1)
                        params[k] = v
            metric = params.get("metric", "TC")
            points = load_pred_vs_actual(metric)
            respond(self, 200, {"metric": metric, "points": points})
            return

        super().do_GET()

    def do_POST(self):
        if self.path == "/api/forward":
            payload = parse_json(self)
            model = load_model()
            try:
                preds = model.predict_all(
                    n=payload.get("n"),
                    Vf=payload.get("Vf"),
                    t=payload.get("t"),
                    Phase=payload.get("Phase"),
                    ER=payload.get("ER"),
                )
            except Exception as exc:
                respond(self, 500, {"error": str(exc)})
                return
            respond(self, 200, {"predictions": preds})
            return

        if self.path == "/api/inverse/start":
            payload = parse_json(self)
            targets = payload.get("targets") or {}
            if not all(k in targets for k in ("deltaH", "TC", "EC")):
                respond(self, 400, {"error": "targets.deltaH/TC/EC required"})
                return

            phase_constraint = payload.get("phase_constraint")
            search = int(payload.get("search") or 800)
            search = max(200, min(search, 5000))

            job_id, max_generations = start_job(targets, phase_constraint, search)
            respond(self, 200, {"job_id": job_id, "max_generations": max_generations})
            return

        respond(self, 404, {"error": "Not Found"})


def run():
    server = ThreadingHTTPServer(("0.0.0.0", 8000), ApiHandler)
    print("Server running at http://localhost:8000")
    server.serve_forever()


if __name__ == "__main__":
    run()




