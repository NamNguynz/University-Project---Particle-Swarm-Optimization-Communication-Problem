import random as r
import math as m  
import copy as v 
import sys as s
import time as h

class Particle:
    def __init__(self, dim, minx, maxx, fitness, seed):
        self.RNG = r.Random(seed)
        self.pos = []
        self.velo = []
        self.bestPos = []
        for i in range(dim):
            self.pos.append(0.0)
            self.velo.append(0.0)
            self.bestPos.append(0.0)

        for i in range(dim):
            self.pos[i] = (maxx - minx)*self.RNG.random() + minx
            self.velo[i] = (maxx - minx)*self.RNG.random() + minx
        
        self.fitness = fitness(self.pos)
        self.bestPos = v.copy(self.pos)
        self.bestFitVal = self.fitness

def PSO (fitness, maxIter, size, dim, minx, maxx, w, c1, c2):
    RNG = r.Random()
    swarm = [Particle(dim, minx, maxx, fitness, i) for i in range(size)]

    globalBestPos = [0.0 for i in range(dim)]
    globalBestFitVal = s.float_info.max

    for i in range(size):
        if swarm[i].fitness < globalBestFitVal:
            globalBestFitVal = swarm[i].fitness
            globalBestPos = v.copy(swarm[i].pos)

    iter = 0
    while iter < maxIter:
        #print("(" + str(iter) + "," + "%.14f" % globalBestFitVal + ")")
        for n in range(size):
            for i in range(dim):
                r1 = RNG.random()
                r2 = RNG.random()

                swarm[n].velo[i] = swarm[n].velo[i]*w + r1*c1*(swarm[n].bestPos[i] - swarm[n].pos[i]) + r2*c2*(globalBestPos[i] - swarm[n].pos[i])
            
            for i in range(dim): 
                swarm[n].pos[i] += swarm[n].velo[i]
                if swarm[n].pos[i] < minx:
                    swarm[n].pos[i] = minx

                if swarm[n].pos[i] > maxx:
                    swarm[n].pos[i] = maxx   

            swarm[n].fitness = fitness(swarm[n].pos)

            if swarm[n].fitness < swarm[n].bestFitVal:
                swarm[n].bestFitVal = swarm[n].fitness
                swarm[n].bestPos = v.copy(swarm[n].pos)

            if swarm[n].fitness < globalBestFitVal:
                globalBestFitVal = swarm[n].fitness
                globalBestPos = v.copy(swarm[n].pos)

        iter += 1

    return globalBestPos, globalBestFitVal

def fitness_rastrigin(position):
    fitnessVal = 0.0
    for i in range(len(position)):
        xi = position[i]
        fitnessVal += (xi * xi) - (10 * m.cos(2 * m.pi * xi)) + 10
    return fitnessVal

if __name__ == "__main__":
    print("-----------PSO Protocol Started-----------")
    start_time = h.time()
    dim = 3
    fitness = fitness_rastrigin

    size = int(input("Choose your prefered size of the swarm (Number of Particles): "))
    maxIter = int(input("How long you want to interate through the swarm: "))
    a, b = eval(input("Choose your prefered min and max size of your variable(s)(Separated by commas):"))
    minx = int(a)
    maxx = int(b)
    w = float(input("Select Inertia (Range: (0,1]): "))
    c1 = float(input("Select Cognitive (Range: [1,2]): "))
    c2 = float(input("Select Social Influence (Range: [1,2]): "))

    print("Protocol Settings:")
    print("Function = Rastrigin Function")
    print("Swarm Size =", size)
    print("Number of Iteration =", maxIter)
    print("Range =", [ minx , maxx])
    print("Inertia =", w)
    print("Cognitive =", c1)
    print("Social Influence =", c2)

    x, y = PSO(fitness, maxIter, size, dim, minx, maxx, w, c1, c2)

    print("PSO Protocol succeed")
    print("Processing Time:", " %s seconds " %(h.time() - start_time))
    print("Best Solution Found: ", end = " ")
    print(["%.14f"%x[k] for k in range(dim)])
    print("Best Solution 's Fitness Value: ", f"{y:.14f}")







    