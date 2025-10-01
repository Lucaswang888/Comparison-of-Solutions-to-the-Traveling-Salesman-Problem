import random
import math
import numpy as np
import matplotlib.pyplot as plt


class PSO(object):
    def __init__(self, num_city, data):
        self.iter_max = 500  # Maximum number of iterations
        self.num = 300  # Number of particles
        self.num_city = num_city  # Number of cities
        self.location = data  # Coordinates of cities

        # Calculate the distance matrix
        self.dis_mat = self.compute_dis_mat(num_city, self.location)

        # Initialize all particles using the greedy method
        self.particals = self.greedy_init(self.dis_mat, num_total=self.num, num_city=self.num_city)
        self.lenths = self.compute_paths(self.particals)

        # Get the initial best solution
        init_l = min(self.lenths)
        init_index = self.lenths.index(init_l)
        init_path = self.particals[init_index]

        # Initialize the local best for each particle
        self.local_best = self.particals
        self.local_best_len = self.lenths

        # Initialize global best
        self.global_best = init_path
        self.global_best_len = init_l

        # Best solution tracking
        self.best_l = self.global_best_len
        self.best_path = self.global_best

        # Store results for convergence plot
        self.iter_x = [0]
        self.iter_y = [init_l]

        # Dynamic plotting initialization
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        self.path_line, = self.ax1.plot([], [], 'b-', label="Current Path")  # Path line initialization
        self.scatter = self.ax1.scatter(data[:, 0], data[:, 1], c='red',label="Cities")  # City positions
        self.ax1.set_title('Path Optimization')
        self.ax1.legend(loc="upper right")

        self.convergence_line, = self.ax2.plot([], [], 'g-', label="Convergence Curve")  # Convergence curve
        self.ax2.set_title('Convergence Curve')
        self.ax2.legend()

    def update_plot(self, best_path, best_length, iteration):
        """
        Update the path and convergence curve plot dynamically
        """
        path_coordinates = np.vstack([self.location[best_path], self.location[best_path[0]]])
        self.path_line.set_data(path_coordinates[:, 0], path_coordinates[:, 1])

        # Update the convergence curve
        self.iter_x.append(iteration)
        self.iter_y.append(best_length)
        self.convergence_line.set_data(self.iter_x, self.iter_y)

        # Adjust the image view range
        self.ax1.relim()
        self.ax1.autoscale_view()
        self.ax2.relim()
        self.ax2.autoscale_view()

        # Dynamically refresh the plot
        plt.pause(0.01)

    def greedy_init(self, dis_mat, num_total, num_city):
        """
        Generate particles using the greedy method
        """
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
        return result

    def compute_dis_mat(self, num_city, location):
        """
        Compute the distance matrix between cities
        """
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

    def compute_pathlen(self, path, dis_mat):
        """
        Compute the path length
        """
        a = path[0]
        b = path[-1]
        result = dis_mat[a][b]
        for i in range(len(path) - 1):
            a = path[i]
            b = path[i + 1]
            result += dis_mat[a][b]
        return result

    def compute_paths(self, paths):
        """
        Compute the length of paths in the population
        """
        result = []
        for one in paths:
            length = self.compute_pathlen(one, self.dis_mat)
            result.append(length)
        return result

    def eval_particals(self):
        """
        Evaluate the population and update the local best solutions
        """
        min_lenth = min(self.lenths)
        min_index = self.lenths.index(min_lenth)
        cur_path = self.particals[min_index]
        if min_lenth < self.global_best_len:
            self.global_best_len = min_lenth
            self.global_best = cur_path

        for i, l in enumerate(self.lenths):
            if l < self.local_best_len[i]:
                self.local_best_len[i] = l
                self.local_best[i] = self.particals[i]

    def cross(self, cur, best):
        """
        Particle crossover operation
        """
        one = cur.copy()
        l = [t for t in range(self.num_city)]
        t = np.random.choice(l, 2)
        x = min(t)
        y = max(t)
        cross_part = best[x:y]
        tmp = []
        for t in one:
            if t in cross_part:
                continue
            tmp.append(t)
        one = tmp + cross_part
        l1 = self.compute_pathlen(one, self.dis_mat)
        one2 = cross_part + tmp
        l2 = self.compute_pathlen(one2, self.dis_mat)
        if l1 < l2:
            return one, l1
        else:
            return one, l2

    def mutate(self, one):
        """
        Particle mutation operation
        """
        one = one.copy()
        l = [t for t in range(self.num_city)]
        t = np.random.choice(l, 2)
        x, y = min(t), max(t)
        one[x], one[y] = one[y], one[x]
        l2 = self.compute_pathlen(one, self.dis_mat)
        return one, l2

    def pso(self):
        """
        PSO main operation
        """
        for cnt in range(1, self.iter_max):
            # Update particles
            for i, one in enumerate(self.particals):
                tmp_l = self.lenths[i]
                new_one, new_l = self.cross(one, self.local_best[i])
                if new_l < self.best_l:
                    self.best_l = tmp_l
                    self.best_path = one

                if new_l < tmp_l or np.random.rand() < 0.1:
                    one = new_one
                    tmp_l = new_l

                new_one, new_l = self.cross(one, self.global_best)
                if new_l < self.best_l:
                    self.best_l = tmp_l
                    self.best_path = one

                if new_l < tmp_l or np.random.rand() < 0.1:
                    one = new_one
                    tmp_l = new_l

                one, tmp_l = self.mutate(one)
                if new_l < self.best_l:
                    self.best_l = tmp_l
                    self.best_path = one

                if new_l < tmp_l or np.random.rand() < 0.1:
                    one = new_one
                    tmp_l = new_l

                self.particals[i] = one
                self.lenths[i] = tmp_l

            self.eval_particals()
            if self.global_best_len < self.best_l:
                self.best_l = self.global_best_len
                self.best_path = self.global_best

            # Update the plot
            self.update_plot(self.best_path, self.best_l, cnt)
            print(cnt, self.best_l)
            self.iter_x.append(cnt)
            self.iter_y.append(self.best_l)
        return self.best_l, self.best_path

    def run(self):
        best_length, best_path = self.pso()
        plt.show(block=True)
        return self.location[best_path], best_length


# Reading data from the TSP file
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


# Replace this with your actual path
data = read_tsp('data/eil76.tsp')

data = np.array(data)
data = data[:, 1:]

# Initialize the PSO model and run the algorithm
model = PSO(num_city=data.shape[0], data=data.copy())
Best_path, Best = model.run()

Best_path = np.vstack([Best_path, Best_path[0]])

# Plot the path and convergence curve
fig, axs = plt.subplots(2, 1, sharex=False, sharey=False)
axs[0].scatter(Best_path[:, 0], Best_path[:, 1], c='red', label='Cities')
axs[0].plot(Best_path[:, 0], Best_path[:, 1], 'b-', label='Current Path')
axs[0].set_title('Path Optimization')
axs[0].legend(loc="upper right")

iterations = model.iter_x
best_record = model.iter_y
axs[1].plot(iterations, best_record, 'g-', label='Convergence Curve')
axs[1].set_title('Convergence Curve')
axs[1].legend()

