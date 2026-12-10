#--func can be: ackley rastrigin rosenbrock schwefel michalewicz griewank levy
#--method can be: DANTE DANTE-Greedy DANTE-eGreedy Random DualAnnealing DifferentialEvolution CMA-ES

source $HOME/.bashrc

conda activate tf_25 #your environment

python3 run.py --func ackley --dims 100 --samples 10000 --method CMA-ES


