import numpy as np
import matplotlib.pyplot as plt

class TS(object):
    def __init__(self, num_city, data):
        # Initialize parameters
        self.tabu_size = 10000          # Tabu list size
        self.iteration = 1000        # Maximal iterations
        self.num_city = num_city    # Number of cities
        self.location = data        # Location of cities
        self.tabu_list = []         # Tabu list

        # Calculate the distance matrix between cities
        self.dis_mat = self.compute_dis_mat()

        # Initialize the path by greedy algorithm
        self.path = self.greedy_init()
        self.best_path = self.path.copy()
        self.cur_path = self.path.copy()
        self.best_length = self.compute_pathlen(self.path)

        # Used for recording the convergence curve
        self.iter_x = [0]
        self.iter_y = [self.best_length]
        self.converge_step = None   # Convergence iterations

        # Dynamic plotting initialization
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        self.path_line, = self.ax1.plot([], [], 'b-', label="Current Path")
        self.scatter = self.ax1.scatter(data[:, 0], data[:, 1], c='red',label="Cities")
        self.ax1.set_title('Path Optimization')
        self.ax1.legend(loc="upper right")

        self.convergence_line, = self.ax2.plot([], [], 'g-', label="Convergence Curve")
        self.ax2.set_title('Convergence Curve')
        self.ax2.legend()

    def greedy_init(self):
        # Initialize a greedy path
        start_city = 0
        path = [start_city]
        visited = set(path)
        for _ in range(1, self.num_city):
            last_city = path[-1]
            nearest_city = np.argmin(
                [self.dis_mat[last_city][j] if j not in visited else np.inf for j in range(self.num_city)]
            )
            path.append(nearest_city)
            visited.add(nearest_city)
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
                new_path[i:j] = reversed(new_path[i:j])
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
        for step in range(self.iteration):
            neighbors, moves = self.generate_neighbors()
            neighbor_lengths = [self.compute_pathlen(path) for path in neighbors]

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
                self.converge_step = step + 1

            if best_move not in self.tabu_list:
                self.cur_path = best_path.copy()
                self.tabu_list.append(best_move)

            if len(self.tabu_list) > self.tabu_size:
                self.tabu_list.pop(0)

            self.iter_x.append(step + 1)
            self.iter_y.append(self.best_length)

            # Update plot
            self.update_plot(step)
            print(f"Step {step + 1}, Best Length: {self.best_length}")

    def run(self):
        self.Tabu_Search()
        plt.show(block=True)
        return self.best_path, self.best_length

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

# Load and process data
data = read_tsp('data/eil76.tsp')
data = data[:, 1:]

# Run Tabu Search
model = TS(num_city=data.shape[0], data=data)
best_path, best_length = model.run()

# Final Results
best_path_coords = data[best_path]
best_path_coords = np.vstack([best_path_coords, best_path_coords[0]])

plt.show(block=True)
