import os
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution

from gnbgii import GNBG


def main():
    # Get the current script's directory
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Define the path to the folder where you want to read/write files
    folder_path = os.path.join(current_dir)

    # Initialization
    ProblemIndex = 1  # Choose a problem instance range from f1 to f24

    # Preparation and loading of the GNBG parameters based on the chosen problem instance
    if 1 <= ProblemIndex <= 24:
        filename = f'f{ProblemIndex}.mat'
        GNBG_tmp = loadmat(os.path.join(folder_path, 'mat', filename))['GNBG']
        MaxEvals = np.array([item[0] for item in GNBG_tmp['MaxEvals'].flatten()])[0, 0]
        AcceptanceThreshold = np.array([item[0] for item in GNBG_tmp['AcceptanceThreshold'].flatten()])[0, 0]
        Dimension = np.array([item[0] for item in GNBG_tmp['Dimension'].flatten()])[0, 0]
        CompNum = np.array([item[0] for item in GNBG_tmp['o'].flatten()])[0, 0]  # Number of components
        MinCoordinate = np.array([item[0] for item in GNBG_tmp['MinCoordinate'].flatten()])[0, 0]
        MaxCoordinate = np.array([item[0] for item in GNBG_tmp['MaxCoordinate'].flatten()])[0, 0]
        CompMinPos = np.array(GNBG_tmp['Component_MinimumPosition'][0, 0])
        CompSigma = np.array(GNBG_tmp['ComponentSigma'][0, 0], dtype=np.float64)
        CompH = np.array(GNBG_tmp['Component_H'][0, 0])
        Mu = np.array(GNBG_tmp['Mu'][0, 0])
        Omega = np.array(GNBG_tmp['Omega'][0, 0])
        Lambda = np.array(GNBG_tmp['lambda'][0, 0])
        RotationMatrix = np.array(GNBG_tmp['RotationMatrix'][0, 0])
        OptimumValue = np.array([item[0] for item in GNBG_tmp['OptimumValue'].flatten()])[0, 0]
        OptimumPosition = np.array(GNBG_tmp['OptimumPosition'][0, 0])
    else:
        raise ValueError('ProblemIndex must be between 1 and 24.')

    gnbg = GNBG(MaxEvals, 
                AcceptanceThreshold, 
                Dimension, 
                CompNum, 
                MinCoordinate, 
                MaxCoordinate, 
                CompMinPos, 
                CompSigma, 
                CompH, 
                Mu, 
                Omega, 
                Lambda, 
                RotationMatrix, 
                OptimumValue, 
                OptimumPosition)

    # The following code is an example of how a GNBG's problem instance can be solved using an optimizer
    # The Differential Evolution (DE) optimizer is used here as an example. You can replace it with any other optimizer of your choice.

    # Set a random seed for the optimizer
    np.random.seed()  # This uses a system-based source to seed the random number generator, you should probably save it for debugging/reproductibility purposes 

    # Define the bounds for the optimizer based on the bounds of the problem instance    
    lb = -100 * np.ones(Dimension)
    ub = 100 * np.ones(Dimension)
    bounds = [(lb[i], ub[i]) for i in range(Dimension)]

    # Run the optimizer where the fitness function is gnbg.fitness    

    popsize = 15  # population size for DE
    maxiter = MaxEvals // popsize # number of generations/iterations for DE

    results = differential_evolution(gnbg.fitness_vectorized, bounds=bounds, disp=True, polish=False, popsize=popsize, maxiter=maxiter, vectorized=True)

    # If you use your own algorithm (not from a library), you can use result = gnbg.fitness(X) to calculate the fitness values of multiple solutions stored in a matrix X.
    # The function returns the fitness values of the solutions in the same order as they are stored in the matrix X.

    # After running the algorithm, the best fitness value is stored in gnbg.BestFoundResult.
    # The best found position is stored in gnbg.BestFoundPosition.
    # The function evaluation number where the algorithm reached the acceptance threshold is stored in gnbg.AcceptanceReachPoint. If the algorithm did not reach the acceptance threshold, it is set to infinity.
    # For visualizing the convergence behavior, the history of the objective values is stored in gnbg.FEhistory, however it needs to be processed as follows:

    # its not very pythonic, but it might be easier to follow for students
    convergence = []
    best_error = float('inf')
    for value in gnbg.FEhistory:
        error = abs(value - OptimumValue)
        if error < best_error:
            best_error = error
        convergence.append(best_error)

    # Plotting the convergence
    plt.plot(range(1, len(convergence) + 1), convergence)
    plt.xlabel('Function Evaluation Number (FE)')
    plt.ylabel('Error')
    plt.title('Convergence Plot')
    plt.yscale('log')  # Set y-axis to logarithmic scale
    plt.show()


if __name__ == "__main__":
    main()
