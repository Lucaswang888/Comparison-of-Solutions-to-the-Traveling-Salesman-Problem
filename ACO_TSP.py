import math
import numpy as np
import matplotlib.pyplot as plt

class ACO(object):
    def __init__(self, num_city, data):
        # Parameter initialization
        self.m = 100  # Number of ants
        self.alpha = 2  # Pheromone Importance Factor
        self.beta = 2   # Heuristic function importance factor
        self.rho = 0.1  # Pheromone Volatilization Factor
        self.Q = 1      # Constant coefficient
        self.num_city = num_city  # Number of cities
        self.location = data      # City coordinates
        self.Tau = np.ones([num_city, num_city]) * 0.1  # Pheromone matrix initialization
        self.Table = np.zeros((self.m, self.num_city), dtype=int)  # The path table of each ant
        self.iter_max = 1000  # Maximum number of iterations
        self.dis_mat = self.compute_dis_mat(self.location)  # Distance matrix between cities
        self.dis_mat[self.dis_mat == 0] = 1e-10  # Preventing division by zero errors
        self.Eta = 1.0 / self.dis_mat  # Heuristic function, using the inverse of the distance
        self.iter_x = []  # Record the number of iterations
        self.iter_y = []  # Record path length
        # Dynamic drawing initialization
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        self.path_line, = self.ax1.plot([], [], 'b-', label="Current Path")
        self.scatter = self.ax1.scatter(data[:, 0], data[:, 1], c='red', label="Cities")
        self.ax1.set_title('Path Optimization')
        self.ax1.legend(loc="upper right")
        self.convergence_line, = self.ax2.plot([], [], 'g-', label="Convergence Curve")
        self.ax2.set_title('Convergence Curve')
        self.ax2.legend()

    def compute_dis_mat(self, location):
        # Calculate the distance matrix between cities
        a = np.expand_dims(location, axis=1)
        b = np.expand_dims(location, axis=0)
        dis_mat = np.sqrt(np.sum((a - b) ** 2, axis=2))
        return dis_mat

    def get_ants(self):
        # Each ant generates a path
        self.Table = np.zeros((self.m, self.num_city), dtype=int)
        for i in range(self.m):
            start = np.random.randint(self.num_city)
            self.Table[i, 0] = start
            unvisited = set(range(self.num_city))
            unvisited.remove(start)
            current_city = start
            for j in range(1, self.num_city):
                P = []
                for next_city in unvisited:
                    tau = self.Tau[current_city][next_city] ** self.alpha
                    eta = self.Eta[current_city][next_city] ** self.beta
                    P.append(tau * eta)
                P = np.array(P)
                P_sum = np.sum(P)
                if P_sum == 0:
                    P = np.ones(len(unvisited)) / len(unvisited)
                else:
                    P = P / P_sum
                next_city = np.random.choice(list(unvisited), p=P)
                self.Table[i, j] = next_city
                unvisited.remove(next_city)
                current_city = next_city


    def compute_paths(self):
        # Calculate the length of all paths
        path_lengths = np.zeros(self.m)
        for i in range(self.m):
            path = self.Table[i]
            length = np.sum(self.dis_mat[path[:-1], path[1:]])
            length += self.dis_mat[path[-1], path[0]]
            path_lengths[i] = length
        return path_lengths

    def update_Tau(self, path_lengths):
        # Update pheromone matrix
        delta_tau = np.zeros((self.num_city, self.num_city))
        for i in range(self.m):
            path = self.Table[i]
            for j in range(self.num_city - 1):
                a, b = path[j], path[j + 1]
                delta_tau[a][b] += self.Q / path_lengths[i]
                delta_tau[b][a] = delta_tau[a][b]
            a, b = path[-1], path[0]
            delta_tau[a][b] += self.Q / path_lengths[i]
            delta_tau[b][a] = delta_tau[a][b]
        self.Tau = (1 - self.rho) * self.Tau + delta_tau

    def update_plot(self, best_path, best_length, iteration):
        # Dynamically update path diagrams and convergence curves
        current_path = self.location[best_path]
        current_path = np.vstack([current_path, current_path[0]])
        self.path_line.set_data(current_path[:, 0], current_path[:, 1])
        self.iter_x.append(iteration)
        self.iter_y.append(best_length)
        self.convergence_line.set_data(self.iter_x, self.iter_y)
        self.ax1.relim()
        self.ax1.autoscale_view()
        self.ax2.relim()
        self.ax2.autoscale_view()
        plt.pause(0.01)

    def aco(self):
        best_length = math.inf
        best_path = None
        for cnt in range(self.iter_max):
            self.get_ants()
            path_lengths = self.compute_paths()
            min_length = np.min(path_lengths)
            min_index = np.argmin(path_lengths)
            if min_length < best_length:
                best_length = min_length
                best_path = self.Table[min_index].copy()
            self.update_Tau(path_lengths)
            self.update_plot(best_path, best_length, cnt)
            if cnt % 10 == 0:
                print(f"Iteration {cnt}, Best Length: {best_length}")
        return best_length, best_path

    def run(self):
        best_length, best_path = self.aco()
        plt.show(block=True)
        return self.location[best_path], best_length

# Reading TSP Data
def read_tsp(path):
    with open(path, 'r') as f:
        lines = f.readlines()
    start_idx = lines.index('NODE_COORD_SECTION\n')
    data = []
    for line in lines[start_idx + 1:]:
        if line.strip() == 'EOF':
            break
        parts = line.strip().split()
        data.append([float(parts[1]), float(parts[2])])
    return np.array(data)

    # Read city coordinate data
data = read_tsp('data/eil76.tsp')
num_city = data.shape[0]
# Instantiating the ACO algorithm
aco = ACO(num_city=num_city, data=data)
best_path, best_length = aco.run()
print(f"Best Length: {best_length}")
