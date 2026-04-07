import numpy as np
import matplotlib.pyplot as plt
generators = [
    {"a": 0.00375, "b": 2.00, "c": 0.0, "min": 50, "max": 200},
    {"a": 0.01750, "b": 1.75, "c": 0.0, "min": 20, "max": 80},
    {"a": 0.06250, "b": 1.00, "c": 0.0, "min": 10, "max": 50},
    {"a": 0.00834, "b": 3.25, "c": 0.0, "min": 10, "max": 35},
    {"a": 0.02500, "b": 3.00, "c": 0.0, "min": 10, "max": 30},
    {"a": 0.02500, "b": 3.00, "c": 0.0, "min": 12, "max": 40},
]
lambda_ridge = 0.01
def calculate_cost(P_values, weights, use_ridge=True):
    total_cost = 0.0
    for i, gen in enumerate(generators):
        Pi = P_values[i]
        a, b, c = gen["a"], gen["b"], gen["c"]
        cost = a * Pi**2 + b * Pi + c
        total_cost += cost
    if use_ridge:
        total_cost += lambda_ridge * np.sum(weights**2)
    return total_cost
def simulate_avoa(use_ridge=True, iterations=100):
    best_costs = []
    best_cost = float('inf')
    best_P_values = None
    for _ in range(iterations):
        P_values = np.array([np.random.uniform(gen["min"], gen["max"]) for gen in generators])
        weights = np.random.randn(len(generators))
        cost = calculate_cost(P_values, weights, use_ridge=use_ridge)
        if cost < best_cost:
            best_cost = cost
            best_P_values = P_values.copy()
        best_costs.append(best_cost)

    return best_costs, best_P_values
iterations = 100
ridge_costs, best_ridge_P = simulate_avoa(use_ridge=True, iterations=iterations)
traditional_costs, _ = simulate_avoa(use_ridge=False, iterations=iterations)
plt.figure(figsize=(10, 6))
plt.plot(range(iterations), ridge_costs, 'r-', linewidth=2, label='AVOA + Ridge Regression')
plt.plot(range(iterations), traditional_costs, 'b--', linewidth=2, label='AVOA WITHOUT Ridge Regression')
plt.xlabel('Number of Iterations', fontsize=12)
plt.ylabel('Best Cost (Rs./hr)', fontsize=12)
plt.title('Comparison of AVOA with and without Ridge Regression', fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
print("Generator Power Sharing at Minimum Cost (AVOA + Ridge Regression):")
for i, Pi in enumerate(best_ridge_P):
    print(f"  Generator {i+1}: {Pi:.2f} MW")
