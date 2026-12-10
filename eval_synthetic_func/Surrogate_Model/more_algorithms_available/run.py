"""Synthetic benchmarks using the public DANTE objectives and neural surrogates."""
import argparse
from pathlib import Path
import random
import sys

import numpy as np

# Prefer the checkout containing this script, independently of the working directory.
ROOT = Path(__file__).resolve().parents[3]
if (ROOT / "dante" / "obj_functions.py").is_file():
    sys.path.insert(0, str(ROOT))

from dante import obj_functions as objectives
from dante.utils import Tracker

if __package__:
    from . import search_method as search
else:
    import search_method as search


FUNCTIONS = {
    "ackley": objectives.Ackley,
    "rastrigin": objectives.Rastrigin,
    "rosenbrock": objectives.Rosenbrock,
    "levy": objectives.Levy,
    "schwefel": objectives.Schwefel,
    "michalewicz": objectives.Michalewicz,
    "griewank": objectives.Griewank,
}
METHODS = {
    "DANTE": search.DANTE,
    "DANTE-Greedy": search.DANTE_Greedy,
    "DANTE-eGreedy": search.DANTE_eGreedy,
    "Random": None,
    "DualAnnealing": search.DualAnnealing,
    "DifferentialEvolution": search.DifferentialEvolution,
    "CMA-ES": search.CMAES,
}
ALIASES = {"DOTS": "DANTE", "DOTS-Greedy": "DANTE-Greedy", "DOTS-eGreedy": "DANTE-eGreedy"}


def make_surrogate(func, dims):
    from dante.neural_surrogate import PredefinedSurrogateModel, get_surrogate_model

    model_class = get_surrogate_model(PredefinedSurrogateModel[func.upper()])
    surrogate = model_class(input_dims=dims)
    if func in {"griewank", "levy", "schwefel", "michalewicz"}:
        # Keras 3 rejects anonymous Lambda functions when reloading NN.keras.
        # Keep the package's exact normalization and give it a registered name.
        from tensorflow import keras

        create_model = surrogate.create_model

        def build_model():
            model = create_model()
            first = model.layers[0]
            if isinstance(first, keras.layers.Lambda) and first.function.__name__ == "<lambda>":
                original = first.function

                @keras.utils.register_keras_serializable(package="DANTE", name=func + "_normalize")
                def normalize(x):
                    return original(x)

                first.function = normalize
            return model

        surrogate.create_model = build_model
    return surrogate


def evaluate(f, points, tracker):
    """Record each raw objective once and derive its training target."""
    raw, targets = [], []
    for point in points:
        value = f(point, track=False)
        tracker.track(value, point)
        raw.append(value)
        targets.append(f.scaled(value))
    return np.asarray(raw), np.asarray(targets)


def propose(method, f, func, model, x, y, iteration):
    rounds = 200 if func in ("ackley", "rastrigin") else 100
    cls = METHODS[method]
    if method == "DANTE":
        ratio = 0.1 if func == "ackley" else 1
        return cls(f=f, model=model, name=func).rollout(x, y, rounds, ratio, iteration)
    optimizer = cls(f=f, dims=f.dims, model=model, name=func)
    if method in ("DualAnnealing", "DifferentialEvolution", "CMA-ES"):
        optimizer.mode = "fast"
    return optimizer.rollout(x, y, rounds)


def run(args):
    random.seed(42)
    method = ALIASES.get(args.method, args.method)
    f = FUNCTIONS[args.func](dims=args.dims)
    tracker = Tracker(f"{args.method}-{type(f).__name__}{args.dims}")
    grid = np.arange(f.lb[0], f.ub[0] + f.turn, f.turn).round(5)
    x = np.random.choice(grid, size=(200, args.dims))
    raw, y = evaluate(f, x, tracker)
    if method == "Random":
        new_x = np.random.choice(grid, size=(args.samples, args.dims))
        evaluate(f, new_x, tracker)
        x = np.vstack((x, new_x))
    else:
        nn = make_surrogate(args.func, args.dims)
        # Retain the original preliminary fit and retraining schedule.
        nn(x, y, verbose=1).summary()
        for iteration in range(args.samples // 20):
            model = nn(x, y)
            new_x = propose(method, f, args.func, model, x, y, iteration)
            new_raw, new_y = evaluate(f, new_x, tracker)
            x = np.vstack((x, new_x))
            raw = np.concatenate((raw, new_raw))
            y = np.concatenate((y, new_y))
            if args.func != "michalewicz" and raw[np.argmax(y)] == 0:
                break

    tracker.dump_trace()
    result = Path(tracker.folder_name) / "result.npy"
    print(f"Saved {len(x)} evaluations to {result}")
    if args.plot:
        plot_results(x, np.load(result))


def plot_results(x, trace):
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    plt.figure()
    plt.plot(trace)
    plt.title("Best objective so far")
    points = TSNE(n_components=2, learning_rate="auto", init="random", perplexity=3).fit_transform(x)
    plt.figure()
    plt.scatter(*points[:200].T, s=5, label="Initial data")
    plt.scatter(*points[200:].T, s=5, label="New data")
    plt.scatter(*points[np.argmin(trace)], marker="*", s=100, color="gold", label="Best observed")
    plt.legend()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--func", required=True, choices=FUNCTIONS)
    parser.add_argument("--dims", required=True, type=int)
    parser.add_argument("--samples", required=True, type=int,
                        help="Additional samples after 200 initial points (full rounds of 20 for search)")
    parser.add_argument("--method", required=True, choices=[*METHODS, *ALIASES])
    parser.add_argument("--plot", action="store_true", help="Show progress and t-SNE after the run")
    args = parser.parse_args()
    if args.dims < 1 or args.samples < 1:
        parser.error("--dims and --samples must be positive")
    run(args)


if __name__ == "__main__":
    main()
