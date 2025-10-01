import math
import numpy as np
import matplotlib.pyplot as plt

class SA(object):
    def __init__(self, num_city, data):
        self.T0 = 5000
        self.Tend = 1e-3
        self.rate = 0.999
        self.num_city = num_city
        self.location = data
        self.dis_mat = self.compute_dis_mat(num_city, data)
        self.fire = self.greedy_init(self.dis_mat, 100, num_city)  # Initialize the path using the greedy algorithm
        self.best_path = self.fire.copy()
        self.best_length = self.compute_pathlen(self.fire, self.dis_mat)

        # Dynamic drawing initialization
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        self.path_line, = self.ax1.plot([], [], 'b-', label="Current Path")
        self.scatter = self.ax1.scatter(data[:, 0], data[:, 1], c='red', label="Cities")
        self.ax1.set_title('Path Optimization')
        self.ax1.legend(loc="upper right")

        self.convergence_line, = self.ax2.plot([], [], 'g-', label="Convergence Curve")
        self.ax2.set_title('Convergence Curve')
        self.ax2.legend()

        # Store the path length for each iteration
        self.iter_x = [0]
        self.iter_y = [self.best_length]

    def greedy_init(self, dis_mat, num_total, num_city):
        start_index = 0
        result = []
        for i in range(num_total):
            rest = [x for x in range(0, num_city)]
            if start_index >= num_city:
                start_index = np.random.randint(0, num_city)
                result.append(result[start_index].copy())
                continue
            current = start_index
            rest.remove(current)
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
        pathlens = self.compute_paths(result)
        sortindex = np.argsort(pathlens)
        index = sortindex[0]
        return result[index]

    def compute_dis_mat(self, num_city, location):
        dis_mat = np.zeros((num_city, num_city))
        for i in range(num_city):
            for j in range(num_city):
                if i == j:
                    dis_mat[i][j] = np.inf
                    continue
                a = location[i]
                b = location[j]
                dis_mat[i][j] = np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
        return dis_mat

    def compute_pathlen(self, path, dis_mat):
        a = path[0]
        b = path[-1]
        result = dis_mat[a][b]
        for i in range(len(path) - 1):
            a = path[i]
            b = path[i + 1]
            result += dis_mat[a][b]
        return result

    def compute_paths(self, paths):
        result = []
        for one in paths:
            length = self.compute_pathlen(one, self.dis_mat)
            result.append(length)
        return result

    def get_new_fire(self, fire):
        fire = fire.copy()
        t = [x for x in range(len(fire))]
        a, b = np.random.choice(t, 2)
        fire[a:b] = fire[a:b][::-1]
        return fire

    def eval_fire(self, raw, get, temp):
        len1 = self.compute_pathlen(raw, self.dis_mat)
        len2 = self.compute_pathlen(get, self.dis_mat)
        dc = len2 - len1
        p = max(1e-1, np.exp(-dc / temp))
        if len2 < len1:
            return get, len2
        elif np.random.rand() <= p:
            return get, len2
        else:
            return raw, len1

    def update_plot(self, current_path, current_length, iteration):
        path_coordinates = np.vstack([self.location[current_path], self.location[current_path[0]]])
        self.path_line.set_data(path_coordinates[:, 0], path_coordinates[:, 1])

        self.iter_x.append(iteration)
        self.iter_y.append(current_length)
        self.convergence_line.set_data(self.iter_x, self.iter_y)

        self.ax1.relim()
        self.ax1.autoscale_view()
        self.ax2.relim()
        self.ax2.autoscale_view()
        plt.pause(0.01)

    def sa(self):
        iteration = 0
        while self.T0 > self.Tend:
            iteration += 1
            tmp_new = self.get_new_fire(self.fire.copy())
            self.fire, fire_len = self.eval_fire(self.best_path, tmp_new, self.T0)
            if fire_len < self.best_length:
                self.best_length = fire_len
                self.best_path = self.fire
            self.T0 *= self.rate
            self.update_plot(self.best_path, self.best_length, iteration)
            print(f"Iteration {iteration}, Best Length: {self.best_length:.2f}")

    def run(self):
        self.sa()
        plt.show(block=True)
        return self.location[self.best_path], self.best_length


def read_tsp(path):
    with open(path, 'r') as f:
        lines = f.readlines()
    start_idx = lines.index("NODE_COORD_SECTION\n") + 1
    data = []
    for line in lines[start_idx:]:
        if line.strip() == "EOF":
            break
        parts = line.strip().split()
        data.append([float(parts[1]), float(parts[2])])
    return np.array(data)

data = read_tsp('data/eil76.tsp')
num_city = data.shape[0]
model = SA(num_city=num_city, data=data)
best_path, best_length = model.run()
print(f"Best Path Length: {best_length:.2f}")
