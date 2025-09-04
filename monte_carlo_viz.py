import ctypes
import uuid
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns
import os

sns.set_style("whitegrid")

class MonteCarloSimulator:
    def __init__(self, n_paths=100000):
        lib_path = "./monte_carlo.so"
        if not os.path.exists(lib_path):
            print(f"Library not found at {lib_path}. Compile with:")
            print("nvcc -shared -fPIC -o monte_carlo.so monte_carlo.cu")
            raise FileNotFoundError(f"CUDA library not found at {lib_path}")
        
        self.lib = ctypes.CDLL(lib_path)
        
        self.lib.createSimulator.argtypes = [ctypes.c_int]
        self.lib.createSimulator.restype = ctypes.c_void_p
        
        self.lib.destroySimulator.argtypes = [ctypes.c_void_p]
        
        self.lib.runSingleAsset.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_float, 
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float)
        ]
        
        self.lib.runPortfolio.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.c_float, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float)
        ]
        
        self.lib.getStats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float), ctypes.c_float,
            ctypes.POINTER(ctypes.c_float)
        ]
        
        self.n_paths = n_paths
        self.simulator = self.lib.createSimulator(n_paths)
    
    def __del__(self):
        if hasattr(self, 'simulator'):
            self.lib.destroySimulator(self.simulator)
    
    def simulate_single_asset(self, initial_price, mu, sigma, time_horizon, steps):
        results = np.zeros(self.n_paths, dtype=np.float32)
        self.lib.runSingleAsset(
            self.simulator,
            ctypes.c_float(initial_price),
            ctypes.c_float(mu),
            ctypes.c_float(sigma),
            ctypes.c_float(time_horizon),
            ctypes.c_int(steps),
            results.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        return results
    
    def simulate_portfolio(self, initial_prices, weights, mus, sigmas, 
                          correlation_matrix, time_horizon, steps):
        n_assets = len(initial_prices)
        results = np.zeros(self.n_paths, dtype=np.float32)
        
        initial_prices = np.array(initial_prices, dtype=np.float32)
        weights = np.array(weights, dtype=np.float32)
        mus = np.array(mus, dtype=np.float32)
        sigmas = np.array(sigmas, dtype=np.float32)
        
        if correlation_matrix is not None:
            L = np.linalg.cholesky(correlation_matrix).astype(np.float32)
            corr_ptr = L.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            corr_ptr = None
        
        self.lib.runPortfolio(
            self.simulator,
            initial_prices.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mus.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sigmas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            corr_ptr,
            ctypes.c_int(n_assets),
            ctypes.c_float(time_horizon),
            ctypes.c_int(steps),
            results.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        return results
    
    def get_statistics(self, values, threshold):
        stats = np.zeros(3, dtype=np.float32)
        values = np.array(values, dtype=np.float32)
        
        self.lib.getStats(
            self.simulator,
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(threshold),
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        
        return {
            'mean': stats[0],
            'variance': stats[1],
            'std_dev': np.sqrt(stats[1]),
            'prob_below_threshold': stats[2]
        }

def visualize_results(results, initial_value, title, threshold=None):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    axes[0, 0].hist(results, bins=100, edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(initial_value, color='red', linestyle='--', 
                      label=f'Initial: ${initial_value:.2f}')
    axes[0, 0].axvline(np.mean(results), color='green', linestyle='--', 
                      label=f'Mean: ${np.mean(results):.2f}')
    if threshold:
        axes[0, 0].axvline(threshold, color='orange', linestyle='--', 
                          label=f'Threshold: ${threshold:.2f}')
    axes[0, 0].set_xlabel('Final Value ($)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title(f'{title} - Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    returns = (results / initial_value - 1) * 100
    axes[0, 1].hist(returns, bins=100, edgecolor='black', alpha=0.7, color='purple')
    axes[0, 1].axvline(0, color='red', linestyle='--', label='Break-even')
    axes[0, 1].axvline(np.mean(returns), color='green', linestyle='--', 
                      label=f'Mean: {np.mean(returns):.2f}%')
    axes[0, 1].set_xlabel('Return (%)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Return Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    percentiles = np.percentile(results, range(0, 101))
    axes[1, 0].plot(range(0, 101), percentiles, linewidth=2)
    axes[1, 0].axhline(initial_value, color='red', linestyle='--', 
                       label=f'Initial: ${initial_value:.2f}')
    axes[1, 0].fill_between([5, 95], [min(percentiles)]*2, [max(percentiles)]*2, 
                           alpha=0.2, label='90% Confidence')
    axes[1, 0].set_xlabel('Percentile')
    axes[1, 0].set_ylabel('Final Value ($)')
    axes[1, 0].set_title('Percentile Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    stats.probplot(results, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title('Q-Q Plot (Normal Distribution)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    return fig

def print_statistics(results, initial_value, stats_dict, title):
    returns = (results / initial_value - 1) * 100
    
    print(f"\n{'='*60}")
    print(f"{title} - Statistics")
    print(f"{'='*60}")
    print(f"Initial Value:           ${initial_value:,.2f}")
    print(f"Mean Final Value:        ${stats_dict['mean']:,.2f}")
    print(f"Std Deviation:           ${stats_dict['std_dev']:,.2f}")
    print(f"Mean Return:             {np.mean(returns):.2f}%")
    print(f"Return Std Dev:          {np.std(returns):.2f}%")
    print(f"\nPercentiles:")
    for p in [5, 25, 50, 75, 95]:
        val = np.percentile(results, p)
        ret = (val / initial_value - 1) * 100
        print(f"  {p:3d}th percentile:     ${val:,.2f} ({ret:+.2f}%)")
    
    print(f"\nRisk Metrics:")
    print(f"  Probability of Loss:   {np.mean(results < initial_value)*100:.2f}%")
    if 'prob_below_threshold' in stats_dict and stats_dict['prob_below_threshold'] > 0:
        print(f"  Prob Below Threshold:  {stats_dict['prob_below_threshold']*100:.2f}%")
    
    var_95 = initial_value - np.percentile(results, 5)
    cvar_95 = initial_value - np.mean(results[results <= np.percentile(results, 5)])
    print(f"  VaR (95%):             ${var_95:,.2f}")
    print(f"  CVaR (95%):            ${cvar_95:,.2f}")
    print(f"{'='*60}\n")

def demo_single_asset():
    print("\n" + "="*60)
    print("SINGLE ASSET SIMULATION")
    print("="*60)
    
    sim = MonteCarloSimulator(n_paths=1000000)
    
    initial_price = 100.0
    mu = 0.07
    sigma = 0.15
    time_horizon = 1.0
    steps = 252
    
    print(f"\nSimulation Parameters:")
    print(f"  Initial Price: ${initial_price}")
    print(f"  Annual Return (mu): {mu*100:.1f}%")
    print(f"  Annual Volatility (sigma): {sigma*100:.1f}%")
    print(f"  Time Horizon: {time_horizon} year(s)")
    print(f"  Steps: {steps} (daily)")
    print(f"  Simulations: {sim.n_paths:,}")
    
    print("\nRunning simulation...")
    results = sim.simulate_single_asset(initial_price, mu, sigma, time_horizon, steps)
    
    threshold = initial_price * 0.9
    stats = sim.get_statistics(results, threshold)
    
    print_statistics(results, initial_price, stats, "Single Asset")
    
    fig = visualize_results(results, initial_price, 
                           "Single Asset Monte Carlo Simulation", threshold)
    plt.savefig('single_asset_simulation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return results

def demo_portfolio():
    print("\n" + "="*60)
    print("PORTFOLIO SIMULATION")
    print("="*60)
    
    sim = MonteCarloSimulator(n_paths=1000000)
    
    initial_prices = [100.0, 50.0, 75.0]
    weights = [0.5, 0.3, 0.2]
    mus = [0.08, 0.06, 0.10]
    sigmas = [0.20, 0.15, 0.25]
    
    correlation_matrix = np.array([
        [1.0, 0.3, 0.1],
        [0.3, 1.0, 0.2],
        [0.1, 0.2, 1.0]
    ], dtype=np.float32)
    
    time_horizon = 1.0
    steps = 252
    
    initial_portfolio_value = sum(w * p for w, p in zip(weights, initial_prices))
    
    print(f"\nPortfolio Configuration:")
    print(f"  Number of Assets: {len(initial_prices)}")
    print(f"  Initial Portfolio Value: ${initial_portfolio_value:,.2f}")
    print(f"\nAsset Details:")
    for i in range(len(initial_prices)):
        print(f"  Asset {i+1}:")
        print(f"    Initial Price: ${initial_prices[i]:.2f}")
        print(f"    Weight: {weights[i]*100:.1f}%")
        print(f"    Annual Return: {mus[i]*100:.1f}%")
        print(f"    Annual Volatility: {sigmas[i]*100:.1f}%")
    
    print(f"\nCorrelation Matrix:")
    for i in range(len(initial_prices)):
        print(f"  {correlation_matrix[i]}")
    
    print(f"\nTime Horizon: {time_horizon} year(s)")
    print(f"Steps: {steps} (daily)")
    print(f"Simulations: {sim.n_paths:,}")
    
    print("\nRunning portfolio simulation...")
    results = sim.simulate_portfolio(
        initial_prices, weights, mus, sigmas, 
        correlation_matrix, time_horizon, steps
    )
    
    threshold = initial_portfolio_value * 0.85
    stats = sim.get_statistics(results, threshold)
    
    print_statistics(results, initial_portfolio_value, stats, "Portfolio")
    
    fig = visualize_results(results, initial_portfolio_value, 
                           "Portfolio Monte Carlo Simulation", threshold)
    plt.savefig('portfolio_simulation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return results

def retirement_planning_exmp():
    print("\n" + "="*60)
    print("RETIREMENT PLANNING EXAMPLE")
    print("="*60)
    
    sim = MonteCarloSimulator(n_paths=100000)
    
    initial_portfolio = 1000000.0
    
    initial_prices = [100.0, 100.0, 100.0]
    weights = [0.6, 0.3, 0.1]
    mus = [0.07, 0.04, 0.02]
    sigmas = [0.18, 0.08, 0.02]
    
    correlation_matrix = np.array([
        [1.0, 0.4, -0.1],
        [0.4, 1.0, 0.1],
        [-0.1, 0.1, 1.0]
    ], dtype=np.float32)
    
    time_horizons = [10, 20, 30]
    
    print(f"\nRetirement Portfolio Configuration:")
    print(f"  Initial Portfolio: ${initial_portfolio:,.2f}")
    print(f"  Asset Allocation:")
    print(f"    Stocks: {weights[0]*100:.0f}%")
    print(f"    Bonds: {weights[1]*100:.0f}%")
    print(f"    Cash: {weights[2]*100:.0f}%")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, years in enumerate(time_horizons):
        print(f"\nSimulating {years}-year horizon...")
        
        adjusted_prices = [initial_portfolio * w for w in weights]
        
        results = sim.simulate_portfolio(
            adjusted_prices, [1.0, 1.0, 1.0], mus, sigmas,
            correlation_matrix, years, years * 252
        )
        
        threshold = initial_portfolio
        stats = sim.get_statistics(results, threshold)
        
        print(f"  {years}-Year Results:")
        print(f"    Mean Portfolio Value: ${stats['mean']:,.2f}")
        print(f"    Success Rate (>= Initial): {(1-stats['prob_below_threshold'])*100:.1f}%")
        print(f"    Median Value: ${np.median(results):,.2f}")
        
        axes[idx].hist(results / 1e6, bins=50, edgecolor='black', alpha=0.7)
        axes[idx].axvline(initial_portfolio / 1e6, color='red', linestyle='--', 
                         label='Initial')
        axes[idx].axvline(stats['mean'] / 1e6, color='green', linestyle='--', 
                         label='Mean')
        axes[idx].set_xlabel('Portfolio Value ($M)')
        axes[idx].set_ylabel('Frequency')
        axes[idx].set_title(f'{years}-Year Horizon\nSuccess: {(1-stats["prob_below_threshold"])*100:.1f}%')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.suptitle('Retirement Portfolio Projections', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    random_filename = f'retirement_planning_{uuid.uuid4().hex[:8]}.png'
    plt.savefig(random_filename, dpi=150, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    try:
        print("\n" + "="*60)
        print("MONTE CARLO PORTFOLIO SIMULATION")
        print("GPU-Accelerated Financial Risk Analysis")
        print("="*60)
        
        single_results = demo_single_asset()
        
        portfolio_results = demo_portfolio()
        
        retirement_planning_exmp()
        
        print("\n" + "="*60)
        print("SIMULATION COMPLETE")
        print("Results saved as PNG images")
        print("="*60)
        
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure to compile the CUDA code first:")
        print("nvcc -shared -fPIC -o monte_carlo.so monte_carlo.cu")