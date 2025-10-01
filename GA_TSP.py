import random
import math
import numpy as np
import matplotlib.pyplot as plt
import time #used to record the running time
start_time = time.time()

class GA(object):
    def __init__(self, num_city, num_total, iteration, data):
        self.num_city = num_city
        self.num_total = num_total
        self.iteration = iteration
        self.location = data
        self.scores = []
        self.ga_choose_ratio = 0.2 #0.2 is the ratio of elites selected to generate the next generation
        self.mutate_ratio = 0.08 #Probability of mutation
        self.dis_mat = self.dis_mat(num_city, data) #Calculate the distance matrix between cities and store
        self.population = self.greedy_init_(self.dis_mat,num_total,num_city) #Initialize the population using the greedy algorithm
        scores = self.compute_fit(self.population) #Calculate the fitness of the initial population
        sort_index = np.argsort(-scores) #Sort the fitness of the population in descending order and obtain the index.
        # Store the results of each iteration and draw a convergence graph
        self.iter_x = [0] #Stores the x-coordinate of the iteration for use in plotting the convergence curve.
        self.iter_y = [1.0 / scores[sort_index[0]]] #Stores the path length of the optimal solution.
        #Dynamic drawing initialization
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        self.path_line, = self.ax1.plot([], [], 'b-', label="Current Path")  # Initialize the path line
        self.scatter = self.ax1.scatter(data[:, 0], data[:, 1], c='red',label="Cities")  # City Location
        self.ax1.set_title('Path Optimization')
        self.ax1.legend(loc="upper right")

        self.convergence_line, = self.ax2.plot([], [], 'g-', label="Convergence Curve")  # Convergence curve
        self.ax2.set_title('Convergence Curve')
        self.ax2.legend()

    def update_plot(self, current_path, current_length, iteration):
        #Update Path Map
        path_coordinates = np.vstack([self.location[current_path], self.location[current_path[0]]])
        self.path_line.set_data(path_coordinates[:, 0], path_coordinates[:, 1])
        # Update convergence curve
        self.iter_x.append(iteration)
        self.iter_y.append(current_length)
        self.convergence_line.set_data(self.iter_x, self.iter_y)
        # Adjust the graphic display range
        self.ax1.relim()
        self.ax1.autoscale_view()
        self.ax2.relim()
        self.ax2.autoscale_view()
        # Refresh Image
        plt.pause(0.01)
    # Using the nearest neighbor algorithm to generate populations---greedy algorithm optimization
    def greedy_init_(self, dis_mat, num_total, num_city):
        start_index = 0
        result = []
        for i in range(num_total):
            rest = [x for x in range(0, num_city)]
            # If all cities have been used as starting points to generate paths, a city is randomly selected as the new starting point.
            if start_index >= num_city:
                start_index = np.random.randint(0, num_city)
                result.append(result[start_index].copy())
                continue
            current = start_index  # Greedy algorithm to find the path
            rest.remove(current)
            # Find a nearest neighbor path to the nearest unreached city
            result_one = [current]
            while len(rest) != 0:
                tmp_min = math.inf
                tmp_choose = -1
                for x in rest:
                    if dis_mat[current][x] < tmp_min:
                        tmp_min = dis_mat[current][x]
                        tmp_choose = x

                current = tmp_choose
                result_one.append(tmp_choose)
                rest.remove(tmp_choose)
            result.append(result_one)
            start_index += 1
        return result #Output the result after greedy algorithm optimization
    # Calculate the distance between different cities
    def dis_mat(self, num_city, location):
        dis_mat = np.zeros((num_city, num_city))
        for i in range(num_city):
            for j in range(num_city):
                if i == j:
                    dis_mat[i][j] = np.inf
                    continue
                a = location[i]
                b = location[j]
                tmp = np.sqrt(sum([(x[0] - x[1]) ** 2 for x in zip(a, b)]))
                dis_mat[i][j] = tmp
        return dis_mat
    # Calculating path length
    def compute_path_length(self, path, dis_mat):
        a = path[0]
        b = path[-1]
        result = dis_mat[a][b]
        # Traverse the adjacent nodes in the path and accumulate the distance
        for i in range(len(path) - 1):
            a = path[i]
            b = path[i + 1]
            result += dis_mat[a][b]
        return result

    # Calculate the fitness of each path in the population
    def compute_fit(self, population):
        adp = []
        for individual in population:
            length = self.compute_path_length(individual, self.dis_mat)
            adp.append(1.0 / length)
        return np.array(adp)
#crossover process
    def cross(self, x, y):
        #Randomly select crossover intervals
        len_ = len(x)
        assert len(x) == len(y)
        path_list = [t for t in range(len_)]
        order = list(random.sample(path_list, 2))
        order.sort()
        start, end = order

        # Find the conflicting points and store their subscripts. x stores the subscripts in y, and y stores the subscripts that conflict with x. Ensure that the requirements of TSP are met
        tmp = x[start:end]
        x_conflict_index = []
        for sub in tmp:
            index = y.index(sub)
            if not (start <= index < end):
                x_conflict_index.append(index)

        tmp = y[start:end]
        y_confict_index = []
        for sub in tmp:
            index = x.index(sub)
            if not (start <= index < end):
                y_confict_index.append(index)

        assert len(x_conflict_index) == len(y_confict_index)

        # Execute Crossover
        tmp = x[start:end].copy()
        x[start:end] = y[start:end]
        y[start:end] = tmp

        # Resolving Conflicts
        for index in range(len(x_conflict_index)):
            i = x_conflict_index[index]
            j = y_confict_index[index]
            y[i], x[j] = x[j], y[i]

        assert len(set(x)) == len_ and len(set(y)) == len_
        return list(x), list(y)
    #Select elite individuals in the population as parents
    def ga_parent(self, scores, ga_choose_ratio):
        sort_index = np.argsort(-scores).copy()
        sort_index = sort_index[0:int(ga_choose_ratio * len(sort_index))]
        parents = []
        parents_score = []
        for index in sort_index:
            parents.append(self.population[index])
            parents_score.append(scores[index])
        return parents, parents_score
    #Roulette wheel selection method randomly selects parents
    def selection(self, genes_score, genes_choose):
        sum_score = sum(genes_score)
        score_ratio = [sub * 1.0 / sum_score for sub in genes_score]
        rand1, rand2 = np.random.rand(), np.random.rand()
        index1, index2 = None, None
        for i, sub in enumerate(score_ratio):
            if rand1 >= 0:
                rand1 -= sub
                if rand1 < 0:
                    index1 = i
            if rand2 >= 0:
                rand2 -= sub
                if rand2 < 0:
                    index2 = i
            if rand1 < 0 and rand2 < 0:
                break
        return list(genes_choose[index1]), list(genes_choose[index2])
    #Perform a mutation operation, mutating the fragment by inverting it.
    def mutate(self, gene):
        path_list = [t for t in range(len(gene))]
        order = list(random.sample(path_list, 2))
        start, end = min(order), max(order)
        tmp = gene[start:end]
        tmp = tmp[::-1]
        gene[start:end] = tmp
        return list(gene)
    def ga(self):
        # Get high-quality parents
        scores = self.compute_fit(self.population)
        # Select some excellent individuals as the parent candidate set
        parents, parents_score = self.ga_parent(scores, self.ga_choose_ratio)
        tmp_best_one = parents[0]
        tmp_best_score = parents_score[0]
        population = parents.copy()
        # Generate new population
        while len(population) < self.num_total:
            # Roulette wheel method to select parent
            gene_x, gene_y = self.selection(parents_score, parents)
            # Crossover
            if np.random.rand() <= 0.9:# crossover probability
                gene_x_new, gene_y_new = self.cross(gene_x, gene_y)
            else: # If no crossover, copy the parent directly
                gene_x_new, gene_y_new = gene_x.copy(), gene_y.copy()
            # Mutation
            if np.random.rand() < self.mutate_ratio:
                gene_x_new = self.mutate(gene_x_new)
            if np.random.rand() < self.mutate_ratio:
                gene_y_new = self.mutate(gene_y_new)
            x_adp = 1.0 / self.compute_path_length(gene_x_new, self.dis_mat)
            y_adp = 1.0 / self.compute_path_length(gene_y_new, self.dis_mat)
            # Put the ones with high fitness into the population
            if x_adp > y_adp and (not gene_x_new in population):
                population.append(gene_x_new)
            elif x_adp <= y_adp and (not gene_y_new in population):
                population.append(gene_y_new)
        self.population = population
        return tmp_best_one, tmp_best_score

    def run(self):
        BEST_LIST = None
        best_score = -math.inf
        self.best_record = []
        for i in range(1, self.iteration + 1):
            tmp_best_one, tmp_best_score = self.ga()
            self.iter_x.append(i)
            self.iter_y.append(1.0 / tmp_best_score)
            # Dynamic update of paths and convergence curves
            self.update_plot(tmp_best_one, 1.0 / tmp_best_score, i)
            if tmp_best_score > best_score:
                best_score = tmp_best_score
                BEST_LIST = tmp_best_one
            self.best_record.append(1.0/best_score)
            print("Interation:",i,"    Fitness Score:", best_score, "    Path Cost:", 1.0/best_score)
        print("*****The Computation is finished*****")
        print("Final Path Cost:",1.0/best_score)
        plt.show(block=True)
        return self.location[BEST_LIST], 1.0 / best_score
# Read data from the data set
def read_data(path):
    lines = open(path, 'r').readlines()
    assert 'NODE_COORD_SECTION\n' in lines
    index = lines.index('NODE_COORD_SECTION\n')
    data = lines[index + 1:-1]
    tmp = []
    for line in data:
        line = line.strip().split(' ')
        if line[0] == 'EOF':
            continue
        tmpline = []
        for x in line:
            if x == '':
                continue
            else:
                tmpline.append(float(x))
        if tmpline == []:
            continue
        tmp.append(tmpline)
    data = tmp
    return data

data = read_data('data/eil76.tsp')
data = np.array(data)
data = data[:, 1:]
Best, Best_path = math.inf, None
model = GA(num_city=data.shape[0], num_total=100, iteration=300, data=data.copy())
path, path_len = model.run()
if path_len < Best:
    Best = path_len
    Best_path = path
    # running time count end
    end_time = time.time()
    print(f"Running time: {end_time - start_time:.2f} s")
