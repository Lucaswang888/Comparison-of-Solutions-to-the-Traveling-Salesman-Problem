import time
import random
import math
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import multiprocessing

# Start time of the program
start_time = time.time()

# Independently calculate the length of a neighborhood solution
def compute_neighbor_length(dis_mat, path):
    length = 0
    for i in range(len(path) - 1):
        length += dis_mat[path[i]][path[i + 1]]
    length += dis_mat[path[-1]][path[0]]
    return length

class TS(object):
    def __init__(self, num_city, data):
        # Initialize parameters
        self.tabu_size = 30  # Tabu list size
        self.iteration = 1000  # Maximum iterations
        self.num_city = num_city  # Number of cities
        self.location = data  # Location of cities
        self.tabu_list = []  # Tabu list

        # Compute the distance matrix between cities
        self.dis_mat = self.compute_dis_mat()

        # Initialize the path by randomly generating a path
        self.path = self.random_init()
        self.best_path = self.path.copy()
        self.cur_path = self.path.copy()
        self.best_length = self.compute_pathlen(self.path)

        # Used for recording the convergence curve
        self.iter_x = [0]
        self.iter_y = [self.best_length]
        self.converge_step = None  # Convergence step
        self.converge_time = None  # Time to convergence

        # Dynamic plotting initialization
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        self.path_line, = self.ax1.plot([], [], 'b-', label="Current Path")
        self.scatter = self.ax1.scatter(data[:, 0], data[:, 1], c='red')
        self.ax1.set_title('Path Optimization')
        self.ax1.legend(loc="upper right")

        self.convergence_line, = self.ax2.plot([], [], 'g-', label="Convergence Curve")
        self.ax2.set_title('Convergence Curve')
        self.ax2.legend()


    def random_init(self):
        # Generate a random path for initialization
        path = list(range(self.num_city))
        random.shuffle(path)  # Shuffle the list to create a random path
        return path

    def compute_dis_mat(self):
        # Compute the distance matrix
        dis_mat = np.zeros((self.num_city, self.num_city))
        for i in range(self.num_city):
            for j in range(self.num_city):
                if i == j:
                    dis_mat[i][j] = np.inf
                else:
                    a, b = self.location[i], self.location[j]
                    dis_mat[i][j] = np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
        return dis_mat

    def compute_pathlen(self, path):
        # Compute the path length
        length = 0
        for i in range(len(path) - 1):
            length += self.dis_mat[path[i]][path[i + 1]]
        length += self.dis_mat[path[-1]][path[0]]
        return length

    def generate_neighbors(self):
        # Generate neighboring solutions by swapping segments
        neighbors = []
        moves = []
        for i in range(len(self.cur_path) - 1):
            for j in range(i + 1, len(self.cur_path)):
                new_path = self.cur_path.copy()
                new_path[i:j] = reversed(new_path[i:j])  # 2-opt flip
                neighbors.append(new_path)
                moves.append((i, j))
        return neighbors, moves

    def update_plot(self, step):
        # Update the path plot
        current_coords = self.location[self.cur_path]
        current_coords = np.vstack([current_coords, current_coords[0]])
        self.path_line.set_data(current_coords[:, 0], current_coords[:, 1])

        # Update the convergence plot
        self.convergence_line.set_data(self.iter_x, self.iter_y)

        # Adjust axis limits dynamically
        self.ax1.set_xlim(self.location[:, 0].min() - 10, self.location[:, 0].max() + 10)
        self.ax1.set_ylim(self.location[:, 1].min() - 10, self.location[:, 1].max() + 10)
        self.ax2.set_xlim(0, step + 1)
        self.ax2.set_ylim(min(self.iter_y) - 10, max(self.iter_y) + 10)

        plt.pause(0.01)

    def Tabu_Search(self):
        self.search_start_time = time.time()  # Record the start time of the search

        for step in range(self.iteration):
            neighbors, moves = self.generate_neighbors()

            # Use multithreading to parallelize the calculation of the length of the neighborhood solution
            num_cores = multiprocessing.cpu_count()
            neighbor_lengths = Parallel(n_jobs=num_cores)(
                delayed(compute_neighbor_length)(self.dis_mat, path) for path in neighbors
            )

            # Find the best neighbor
            best_neighbor_idx = np.argmin(neighbor_lengths)
            best_path = neighbors[best_neighbor_idx]
            best_move = moves[best_neighbor_idx]
            best_length = neighbor_lengths[best_neighbor_idx]

            # Update best solution
            if best_length < self.best_length:
                self.best_length = best_length
                self.best_path = best_path.copy()
                self.cur_path = best_path.copy()
                self.tabu_list.append(best_move)

            if best_move not in self.tabu_list:
                self.cur_path = best_path.copy()
                self.tabu_list.append(best_move)

            if len(self.tabu_list) > self.tabu_size:
                self.tabu_list.pop(0)

            self.iter_x.append(step + 1)
            self.iter_y.append(self.best_length)

            # Check for convergence
            if step > 0 and abs(self.iter_y[-1] - self.iter_y[-2]) < 1e-4 and self.converge_step is None:
                self.converge_step = step + 1
                self.converge_time = time.time() - self.search_start_time

           
            self.update_plot(step)
            print(f"Step {step + 1}, Best Length: {self.best_length}")

    def run(self):
        self.Tabu_Search()
        return self.best_path, self.best_length, self.converge_step, self.converge_time


# Read TSP data
def read_tsp(path):
    lines = open(path, 'r').readlines()
    assert 'NODE_COORD_SECTION\n' in lines
    index = lines.index('NODE_COORD_SECTION\n')
    data = lines[index + 1:-1]
    tmp = []
    for line in data:
        line = line.strip().split(' ')
        if line[0] == 'EOF':
            continue
        tmp.append([float(x) for x in line if x])
    return np.array(tmp)


# Final Results
data = read_tsp('data/eil76.tsp')
data = data[:, 1:]

model = TS(num_city=data.shape[0], data=data)
best_path, best_length, converge_step, converge_time = model.run()
plt.show()

print(f"Best Path Length: {best_length}")
if converge_step is not None:
    print(f"Converged at step: {converge_step}, Convergence time: {converge_time:.4f} seconds")
else:
    print("Did not converge within the given iterations.")

end_time = time.time()
print(f"Total Runtime: {end_time - start_time:.4f} seconds")
