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

    # Initialization < pour un benchmark complet, vous voudrez probablement itérer une liste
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

    # Le code suivant est un exemple de la façon dont une instance de problème du GNBG peut être résolue à l'aide d'un algorithme d'optimisation.
    # L'optimiseur d'Évolution Différentielle (DE) est utilisé ici à titre d'exemple. Vous pouvez le remplacer par l'algorithme de votre choix.

    # Initialisation de la seed pour le générateur de nombres aléatoires.
    # Ceci utilise l'horloge système par défaut. 
    # Il est fortement conseillé de fixer et de sauvegarder cette graine à des fins de débogage et de reproductibilité.
    np.random.seed()  
   
    # Définition des bornes (limites de l'espace de recherche) pour l'optimiseur en fonction de l'instance du problème.   
    lb = -100 * np.ones(Dimension)
    ub = 100 * np.ones(Dimension)
    bounds = [(lb[i], ub[i]) for i in range(Dimension)]

    # Run the optimizer where the fitness function is the vectorized gnbg.fitness    

    popsize = 15  # taille de la population pour DE
    maxiter = MaxEvals // popsize # nombre de générations/itérations pour DE

    results = differential_evolution(gnbg.fitness, bounds=bounds, disp=True, polish=False, popsize=popsize, maxiter=maxiter, vectorized=True)

    # Si vous utilisez votre propre algorithme (plutôt qu'une bibliothèque), vous pouvez utiliser result = gnbg.fitness(X) pour calculer les valeurs de fitness de multiples solutions stockées dans une matrice X.
    # La fonction retourne les valeurs de fitness des solutions dans le même ordre qu'elles sont disposées dans la matrice X.

    # Après l'exécution de l'algorithme, la meilleure valeur de fitness trouvée est conservée dans gnbg.BestFoundResult.
    # La position de ce meilleur résultat est stockée dans gnbg.BestFoundPosition.
    # Le nombre d'évaluations de la fonction (FE) au moment où l'algorithme a atteint le seuil d'acceptation est consigné dans gnbg.AcceptanceReachPoint. 
    # Si l'algorithme n'a jamais atteint ce seuil, cette valeur demeure à l'infini.
    # Pour visualiser le comportement de convergence, l'historique des valeurs de la fonction objectif est stocké dans gnbg.FEhistory. 
    # Cependant, il doit être traité de la façon suivante :

    # L'approche ci-dessous n'est pas la plus "pythonique", mais elle est probablement plus facile à suivre pour les étudiants :
    convergence = []
    best_error = float('inf')
    for value in gnbg.FEhistory:
        error = abs(value - OptimumValue)
        if error < best_error:
            best_error = error
        convergence.append(best_error)

    # Affichage de la courbe de convergence
    plt.plot(range(1, len(convergence) + 1), convergence)
    plt.xlabel('Function Evaluation Number (FE)')
    plt.ylabel('Error')
    plt.title('Convergence Plot')
    plt.yscale('log')  # Set y-axis to logarithmic scale
    plt.show()


if __name__ == "__main__":
    main()
