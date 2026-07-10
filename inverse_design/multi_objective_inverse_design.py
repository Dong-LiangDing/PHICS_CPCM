"""
Multi-Objective Inverse Design for Phase Change Materials using NSGA-II
Optimizes deltaH, TC, and EC simultaneously with Pareto front analysis
"""

import numpy as np
from scipy.optimize import differential_evolution
import json
from pathlib import Path
from enhanced_causal_model import EnhancedCausalMultiscaleModel
import warnings
warnings.filterwarnings('ignore')

# Configuration
# Property ranges from training data (used for linear normalization of deltaH and TC)
PROPERTY_RANGES = {
    'deltaH': (40, 310),    # J/g  (data: 40.2 ~ 308.3)
    'TC': (1.0, 14.0),      # W/(m·K)  (data: 0.98 ~ 13.3)
}
# EC spans ~11 orders of magnitude → normalize in log10 space
EC_LOG_RANGE = (-6, 5)      # log10(EC) range covering data (10^-6 ~ 10^4.55 S/m)

PARAM_BOUNDS = {
    'n': (18, 36),
    'Vf': (0.01, 0.15),
    't': (20, 100),
    # ER in training data: 1e-20 ~ 1e-3; keep log10(ER) in (-15, -3) to stay in-distribution
    'ER': (-15, -3)          # log10(ER) range matching training data
}

PHASES = ['am', 'gamma', 'theta', 'alpha']

class Solution:
    """Represents a candidate solution with its objective values."""
    def __init__(self, params, objectives, rank=None, crowding_distance=0.0):
        self.params = params  # [n, Vf, t, phase_idx, log_ER]
        self.objectives = objectives  # [error_deltaH, error_TC, error_EC]
        self.rank = rank
        self.crowding_distance = crowding_distance
        self.domination_count = 0
        self.dominated_solutions = []

    def dominates(self, other):
        """Check if this solution dominates another (Pareto dominance)."""
        # A dominates B if it's better or equal in all objectives
        # and strictly better in at least one
        at_least_one_better = False
        for i in range(len(self.objectives)):
            if self.objectives[i] > other.objectives[i]:  # Lower error is better
                return False
            if self.objectives[i] < other.objectives[i]:
                at_least_one_better = True
        return at_least_one_better

    def __lt__(self, other):
        """Comparison for sorting by rank and crowding distance."""
        if self.rank != other.rank:
            return self.rank < other.rank
        return self.crowding_distance > other.crowding_distance


def evaluate_solution(model, n, Vf, t, phase_idx, log_ER):
    """Evaluate a solution and return objectives (errors to minimize).

    log_ER is the log10 of ER (i.e., the raw optimization variable).
    ER = 10^log_ER is passed to the model's predict_all, which internally
    applies np.log10(ER) = log_ER back as the feature — matching training data.
    """
    phase = PHASES[int(min(phase_idx, 3))]
    ER = 10 ** log_ER

    try:
        predictions = model.predict_all(n=n, Vf=Vf, t=t, Phase=phase, ER=ER)

        # Extract predictions
        pred_values = {}
        for prop in ['deltaH', 'TC', 'EC']:
            if prop in predictions:
                pred_values[prop] = predictions[prop]
            elif prop == 'TC':
                for k in predictions.keys():
                    if 'TC' in k:
                        pred_values['TC'] = predictions[k]
                        break

        # Compute normalized objectives (minimize → lower is better performance)
        objectives = []
        for prop in ['deltaH', 'TC', 'EC']:
            pred_val = pred_values.get(prop)
            if pred_val is None:
                objectives.append(1.0)
                continue

            if prop == 'EC':
                # Normalize EC in log10 space
                log_pred = np.log10(max(float(pred_val), 1e-30))
                norm_pred = np.clip(
                    (log_pred - EC_LOG_RANGE[0]) / (EC_LOG_RANGE[1] - EC_LOG_RANGE[0]),
                    0, 1
                )
            else:
                target_range = PROPERTY_RANGES[prop]
                norm_pred = np.clip(
                    (float(pred_val) - target_range[0]) / (target_range[1] - target_range[0]),
                    0, 1
                )

            objectives.append(1.0 - norm_pred)

        return np.array(objectives), pred_values
    except Exception:
        return np.array([1.0, 1.0, 1.0]), {}


def non_dominated_sort(population):
    """Fast non-dominated sorting for NSGA-II."""
    fronts = []
    front_0 = []

    # Initialize domination counts
    for i, sol_i in enumerate(population):
        sol_i.domination_count = 0
        sol_i.dominated_solutions = []

        for j, sol_j in enumerate(population):
            if i == j:
                continue
            if sol_i.dominates(sol_j):
                sol_i.dominated_solutions.append(j)
            elif sol_j.dominates(sol_i):
                sol_i.domination_count += 1

        if sol_i.domination_count == 0:
            sol_i.rank = 0
            front_0.append(i)

    fronts.append(front_0)

    # Build subsequent fronts
    i = 0
    while i < len(fronts):
        current_front = fronts[i]
        next_front = []

        for member_idx in current_front:
            sol_member = population[member_idx]
            for dominated_idx in sol_member.dominated_solutions:
                population[dominated_idx].domination_count -= 1
                if population[dominated_idx].domination_count == 0:
                    population[dominated_idx].rank = i + 1
                    next_front.append(dominated_idx)

        if next_front:
            fronts.append(next_front)

        i += 1

    # Create list of solution indices for each front
    front_solutions = []
    for front in fronts:
        front_solutions.append([population[i] for i in front])

    return front_solutions


def calculate_crowding_distance(front):
    """Calculate crowding distance for diversity preservation."""
    if len(front) == 0:
        return

    # Initialize crowding distance
    for sol in front:
        sol.crowding_distance = 0.0

    if len(front) <= 2:
        for sol in front:
            sol.crowding_distance = float('inf')
        return

    num_objectives = len(front[0].objectives)

    # For each objective
    for m in range(num_objectives):
        # Sort by objective value
        front.sort(key=lambda x: x.objectives[m])

        # Boundary points have infinite distance
        front[0].crowding_distance = float('inf')
        front[-1].crowding_distance = float('inf')

        # Calculate objective range
        obj_min = front[0].objectives[m]
        obj_max = front[-1].objectives[m]
        obj_range = obj_max - obj_min

        if obj_range == 0:
            continue

        # Update crowding distance for interior points
        for i in range(1, len(front) - 1):
            if front[i].crowding_distance != float('inf'):
                distance = (front[i+1].objectives[m] - front[i-1].objectives[m]) / obj_range
                front[i].crowding_distance += distance


def tournament_selection(population, tournament_size=3):
    """Binary tournament selection for NSGA-II."""
    selected = []

    while len(selected) < 2:
        # Randomly select tournament_size candidates
        candidates = np.random.choice(len(population), tournament_size, replace=False)
        candidates = [population[i] for i in candidates]

        # Find the best (lowest rank, highest crowding distance)
        best = candidates[0]
        for candidate in candidates[1:]:
            if candidate.rank < best.rank:
                best = candidate
            elif candidate.rank == best.rank and candidate.crowding_distance > best.crowding_distance:
                best = candidate

        selected.append(best)

    return selected[0], selected[1]


def crossover(parent1, parent2, crossover_prob=0.9):
    """Simulated binary crossover (SBX)."""
    if np.random.random() > crossover_prob:
        return parent1.params.copy(), parent2.params.copy()

    eta_c = 20  # Distribution index for crossover
    child1 = parent1.params.copy()
    child2 = parent2.params.copy()

    for i in range(len(child1)):
        if np.random.random() <= 0.5:
            if abs(parent1.params[i] - parent2.params[i]) > 1e-14:
                if parent1.params[i] < parent2.params[i]:
                    y1 = parent1.params[i]
                    y2 = parent2.params[i]
                else:
                    y1 = parent2.params[i]
                    y2 = parent1.params[i]

                rand = np.random.random()
                beta = 0.0

                if rand <= 0.5:
                    beta = (2.0 * rand) ** (1.0 / (eta_c + 1.0))
                else:
                    beta = (1.0 / (2.0 * (1.0 - rand))) ** (1.0 / (eta_c + 1.0))

                c1 = 0.5 * ((y1 + y2) - beta * (y2 - y1))
                c2 = 0.5 * ((y1 + y2) + beta * (y2 - y1))

                child1[i] = c1
                child2[i] = c2

    return child1, child2


def mutate(params, bounds, mutation_prob=0.3):
    """Polynomial mutation."""
    eta_m = 10  # Distribution index for mutation (lower = more spread)
    child = params.copy()

    for i in range(len(child)):
        if np.random.random() <= mutation_prob:
            y = child[i]
            yl, yu = bounds[i]

            delta1 = (y - yl) / (yu - yl)
            delta2 = (yu - y) / (yu - yl)

            rand = np.random.random()
            mut_pow = 1.0 / (eta_m + 1.0)

            if rand < 0.5:
                xy = 1.0 - delta1
                val = 2.0 * rand + (1.0 - 2.0 * rand) * (xy ** (eta_m + 1.0))
                deltaq = val ** mut_pow - 1.0
            else:
                xy = 1.0 - delta2
                val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (xy ** (eta_m + 1.0))
                deltaq = 1.0 - val ** mut_pow

            y = y + deltaq * (yu - yl)
            y = np.clip(y, yl, yu)
            child[i] = y

    return child


def enforce_bounds(params, bounds):
    """Ensure parameters stay within bounds."""
    return [np.clip(p, b[0], b[1]) for p, b in zip(params, bounds)]


def _hv2d(points_2d, ref_2d):
    """Exact 2D hypervolume for minimization via staircase integration."""
    if not points_2d:
        return 0.0
    # Sort by obj[0] ascending; keep non-dominated (obj[1] strictly decreasing)
    pts = sorted(points_2d, key=lambda p: p[0])
    nd = []
    min_y = float('inf')
    for p in pts:
        if p[1] < min_y:
            nd.append(p)
            min_y = p[1]
    # Staircase integration from right to left
    hv = 0.0
    right_x = ref_2d[0]
    for p in reversed(nd):
        hv += (right_x - p[0]) * (ref_2d[1] - p[1])
        right_x = p[0]
    return hv


def calculate_hypervolume(front, reference_point):
    """Exact 3D hypervolume using sweep-line algorithm (O(n² log n)).

    Sweeps along obj[0]; at each slice computes the 2D hypervolume of the
    active set projected onto (obj[1], obj[2]) space.
    """
    if len(front) == 0:
        return 0.0

    ref = reference_point
    points = sorted(
        [(s.objectives[0], s.objectives[1], s.objectives[2]) for s in front],
        key=lambda p: p[0]
    )

    # Collect distinct obj[0] breakpoints; append reference as sentinel
    x_vals = sorted(set(p[0] for p in points))
    x_vals.append(ref[0])

    hv = 0.0
    active_2d = []
    pi = 0  # pointer into sorted points

    for i in range(len(x_vals) - 1):
        x_curr = x_vals[i]
        x_next = x_vals[i + 1]

        # Add all points whose obj[0] == x_curr to active set
        while pi < len(points) and points[pi][0] == x_curr:
            active_2d.append((points[pi][1], points[pi][2]))
            pi += 1

        h2 = _hv2d(active_2d, (ref[1], ref[2]))
        hv += h2 * (x_next - x_curr)

    return hv


def nsga2(model, pop_size=100, max_generations=200, bounds=None, verbose=True):
    """
    NSGA-II multi-objective optimization algorithm.

    Args:
        model: EnhancedCausalMultiscaleModel
        pop_size: Population size
        max_generations: Maximum number of generations
        bounds: Parameter bounds [(min,max), ...]
        verbose: Print progress

    Returns:
        pareto_front: List of non-dominated solutions
        history: Optimization history
    """
    if bounds is None:
        bounds = [
            PARAM_BOUNDS['n'],
            PARAM_BOUNDS['Vf'],
            PARAM_BOUNDS['t'],
            [0, 3.999],  # phase_idx: int() maps [0,1)→0 [1,2)→1 [2,3)→2 [3,4)→3 (equal prob)
            PARAM_BOUNDS['ER']
        ]

    def _is_near_duplicate(params_new, population, tol=0.05):
        """True if params_new is within tol (normalised) of any existing solution."""
        ranges = [b[1] - b[0] for b in bounds]
        for sol in population:
            dist = np.sqrt(sum(((a - b) / r) ** 2
                               for a, b, r in zip(params_new, sol.params, ranges)))
            if dist < tol:
                return True
        return False

    # Initialize population
    population = []
    for _ in range(pop_size):
        # Random parameters within bounds
        params = [np.random.uniform(b[0], b[1]) for b in bounds]

        # Evaluate
        objectives, _ = evaluate_solution(
            model,
            params[0], params[1], params[2], params[3], params[4]
        )

        population.append(Solution(params, objectives))

    # History tracking
    history = {
        'hypervolume': [],
        'best_errors': []
    }

    reference_point = [1.0, 1.0, 1.0]  # Worst possible point
    best_hv = -1.0
    best_pareto = []

    # Evolution loop
    for gen in range(max_generations):
        # Non-dominated sort
        fronts = non_dominated_sort(population)

        # Calculate crowding distance for each front
        for front in fronts:
            calculate_crowding_distance(front)

        # Calculate hypervolume
        hypervolume = calculate_hypervolume(fronts[0], reference_point)
        history['hypervolume'].append(hypervolume)

        # Archive best Pareto front ever seen (by hypervolume)
        if hypervolume > best_hv:
            best_hv = hypervolume
            best_pareto = list(fronts[0])

        # Track best error
        best_error = np.mean([s.objectives for s in fronts[0]])
        history['best_errors'].append(best_error)

        if verbose and gen % 10 == 0:
            print(f"Generation {gen}: Hypervolume = {hypervolume:.4f}, "
                  f"Best Error = {best_error:.4f}, Pareto Size = {len(fronts[0])}")

        # Selection, crossover, mutation to create offspring
        offspring = []

        while len(offspring) < pop_size:
            # Tournament selection
            parent1, parent2 = tournament_selection(population)

            # Crossover
            child1_params, child2_params = crossover(parent1, parent2)

            # Mutation
            child1_params = mutate(child1_params, bounds)
            child2_params = mutate(child2_params, bounds)

            # Enforce bounds
            child1_params = enforce_bounds(child1_params, bounds)
            child2_params = enforce_bounds(child2_params, bounds)

            # Replace near-duplicate children with random solutions (10% chance)
            if _is_near_duplicate(child1_params, population[:20]):
                child1_params = [np.random.uniform(b[0], b[1]) for b in bounds]
            if _is_near_duplicate(child2_params, population[:20]):
                child2_params = [np.random.uniform(b[0], b[1]) for b in bounds]

            # Evaluate children
            obj1, _ = evaluate_solution(model, *child1_params)
            obj2, _ = evaluate_solution(model, *child2_params)

            offspring.append(Solution(child1_params, obj1))
            if len(offspring) < pop_size:
                offspring.append(Solution(child2_params, obj2))

        # Combine parent and offspring
        combined = population + offspring

        # Non-dominated sort combined population
        fronts = non_dominated_sort(combined)

        # Select new population
        new_population = []
        i = 0
        while i < len(fronts) and len(new_population) + len(fronts[i]) <= pop_size:
            new_population.extend(fronts[i])
            i += 1

        # Add remaining solutions from next front based on crowding distance
        if len(new_population) < pop_size and i < len(fronts):
            fronts[i].sort(key=lambda x: x.crowding_distance, reverse=True)
            needed = pop_size - len(new_population)
            new_population.extend(fronts[i][:needed])

        population = new_population

        # Diversity injection: if population converges (low obj std), inject random individuals
        if gen > 0 and gen % 30 == 0:
            obj_array = np.array([s.objectives for s in population])
            if obj_array.std(axis=0).mean() < 0.02:
                n_inject = pop_size // 5  # inject 20%
                inject_idx = np.random.choice(len(population), n_inject, replace=False)
                for idx in inject_idx:
                    rnd_params = [np.random.uniform(b[0], b[1]) for b in bounds]
                    rnd_obj, _ = evaluate_solution(model, *rnd_params)
                    population[idx] = Solution(rnd_params, rnd_obj)
                if verbose:
                    print(f"  [Gen {gen}] Diversity injection: added {n_inject} random individuals")

    # Return best-ever Pareto front (highest hypervolume)
    if not best_pareto:
        fronts = non_dominated_sort(population)
        best_pareto = fronts[0]

    if verbose:
        print(f"\nOptimization completed!")
        print(f"Best Pareto front size: {len(best_pareto)}")
        print(f"Best hypervolume: {best_hv:.4f}")

    return best_pareto, history


def run_multi_objective_inverse_design(model_dir='enhanced_models_output',
                                        output_dir='multi_objective_results',
                                        pop_size=100,
                                        max_generations=200):
    """
    Run multi-objective inverse design using NSGA-II.
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    print("=" * 70)
    print("Multi-Objective Inverse Design (NSGA-II)")
    print("=" * 70)
    print(f"Population: {pop_size}, Generations: {max_generations}")

    # Load model
    model = EnhancedCausalMultiscaleModel.load(model_dir)

    # Run NSGA-II
    pareto_front, history = nsga2(model, pop_size, max_generations, verbose=True)

    # Analyze Pareto front
    print("\n" + "=" * 70)
    print("PARETO FRONT ANALYSIS")
    print("=" * 70)

    # Convert to list of dicts
    pareto_solutions = []
    for i, sol in enumerate(pareto_front):
        n, Vf, t, phase_idx, log_ER = sol.params
        phase = PHASES[int(phase_idx)]
        ER = 10 ** log_ER

        # Get predictions
        _, predictions = evaluate_solution(model, n, Vf, t, phase_idx, log_ER)

        sol_dict = {
            'n': int(n),
            'Vf': float(Vf),
            't': float(t),
            'Phase': phase,
            'ER': float(ER),
            'objectives': sol.objectives.tolist(),
            'predictions': predictions,
            'normalized_deltaH': 1.0 - sol.objectives[0],
            'normalized_TC': 1.0 - sol.objectives[1],
            'normalized_EC': 1.0 - sol.objectives[2]
        }
        pareto_solutions.append(sol_dict)

    # Sort by normalized sum (best overall)
    pareto_solutions.sort(key=lambda x: -(x['normalized_deltaH'] + x['normalized_TC'] + x['normalized_EC']))

    print(f"\nTop 5 solutions on Pareto front:")
    print("-" * 70)
    for i, sol in enumerate(pareto_solutions[:5], 1):
        print(f"\nSolution {i}:")
        best_obj = sol['predictions']
        pred_deltaH = best_obj.get('deltaH', 0)
        pred_TC = best_obj.get('TC', 0)
        pred_EC = best_obj.get('EC', 0)

        print(f"  Parameters: n={int(sol['n'])}, Vf={sol['Vf']:.3f}, "
              f"t={int(sol['t'])} nm, Phase={sol['Phase']}, ER={sol['ER']:.2e}")
        print(f"  Predictions: deltaH={pred_deltaH:.2f} J/g, "
              f"TC={pred_TC:.4f} W/(m·K), EC={pred_EC:.2e} S/m")
        print(f"  Normalized scores: deltaH={sol['normalized_deltaH']:.3f}, "
              f"TC={sol['normalized_TC']:.3f}, EC={sol['normalized_EC']:.3f}")

    # Save results
    results = {
        'pareto_front': pareto_solutions,
        'history': {
            'hypervolume': history['hypervolume'],
            'best_errors': history['best_errors']
        },
        'configuration': {
            'population_size': pop_size,
            'max_generations': max_generations,
            'property_ranges': PROPERTY_RANGES
        }
    }

    with open(output_path / 'pareto_front.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Results saved to {output_path}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Multi-Objective Inverse Design (NSGA-II)')
    parser.add_argument('--model', type=str, default='enhanced_models_output',
                       help='Model directory')
    parser.add_argument('--output-dir', type=str, default='multi_objective_results',
                       help='Output directory')
    parser.add_argument('--pop-size', type=int, default=100,
                       help='Population size')
    parser.add_argument('--max-gen', type=int, default=200,
                       help='Maximum generations')

    args = parser.parse_args()

    run_multi_objective_inverse_design(
        model_dir=args.model,
        output_dir=args.output_dir,
        pop_size=args.pop_size,
        max_generations=args.max_gen
    )
