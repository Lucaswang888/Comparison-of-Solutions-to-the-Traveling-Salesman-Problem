import matplotlib.pyplot as plt
import numpy as np
from time import time

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class DP:
    def __init__(self, filepath):
        self.filepath = filepath  # Data source
        self.pos = []  # Coordinates
        self.cityNum = 0  # Number of cities, chromosome length
        self.citySet = 0  # Remaining cities set
        self.dist = []  # Distance matrix
        self.bestDistance = float('inf')  # Best distance (initialized to infinity)
        self.bestPath = []  # Best path
        self.DP = []  # Dynamic programming grid
        self.next_city = []  # Record the next city selected in each state during DP

        # Initialize dynamic plot for path
        self.fig, self.ax1 = plt.subplots(1, 1, figsize=(10, 8))
        self.path_line, = self.ax1.plot([], [], 'b-', label="Current Path")  # Path lines
        self.scatter = self.ax1.scatter([], [], c='red')  # City locations
        self.ax1.set_title('Path Optimization')
        self.ax1.legend(loc="upper right")

        # Initialize iteration tracking
        self.iter_x = []  # Store iteration count
        self.iter_y = []  # Store best path length

    # Read file
    def readfile(self, filepath):
        with open(filepath, 'r') as infile:
            data_section = False
            for line in infile:
                line = line.strip()
                if line == "NODE_COORD_SECTION":
                    data_section = True
                    continue
                if line == "EOF":
                    break
                if data_section:
                    parts = line.split()
                    self.pos.append([float(parts[1]), float(parts[2])])

    # Initialize distance matrix
    def init(self):
        self.cityNum = len(self.pos)
        self.citySet = 1 << (self.cityNum - 1)
        self.next_city = np.zeros([self.cityNum, self.citySet], dtype=int)
        self.dist = np.zeros([self.cityNum, self.cityNum], dtype=float)
        self.DP = np.ones([self.cityNum, self.citySet], dtype=float) * np.inf  # Initialize with infinity
        for i in range(self.cityNum):
            for j in range(i, self.cityNum):
                self.dist[i][j] = self.dist[j][i] = self.distance(self.pos[i], self.pos[j])

    # Calculate Euclidean distance matrix
    @staticmethod
    def distance(pos1, pos2):
        return np.around(np.sqrt(np.sum(np.power(np.array(pos1) - np.array(pos2), 2))))

    # Start DP
    def run(self):
        self.readfile(self.filepath)
        self.init()

        # Initialize base cases for dynamic programming
        for cur_city in range(self.cityNum):
            self.DP[cur_city][0] = self.dist[cur_city][0]

        iteration = 0
        for last_cities in range(1, self.citySet):
            for cur_city in range(self.cityNum):
                self.DP[cur_city][last_cities] = np.inf  # Initialize with infinity for each state
                if cur_city != 0 and ((last_cities >> (cur_city - 1)) & 1) == 1:
                    continue  # Skip if the current city is in the remaining set of cities
                min_k = -1
                for next_city in range(1, self.cityNum):
                    if ((last_cities >> (next_city - 1)) & 1) == 0:
                        continue
                    next_last_cities = last_cities ^ (1 << (next_city - 1))
                    if self.DP[cur_city][last_cities] == np.inf or self.DP[cur_city][last_cities] > self.dist[cur_city][next_city] + self.DP[next_city][next_last_cities]:
                        self.DP[cur_city][last_cities] = self.dist[cur_city][next_city] + self.DP[next_city][next_last_cities]
                        min_k = next_city
                    self.next_city[cur_city][last_cities] = min_k

            # Update the path plot for each iteration
            iteration += 1
            current_best_distance = min(self.DP[cur_city][last_cities] for cur_city in range(self.cityNum))
            self.iter_x.append(iteration)
            self.iter_y.append(current_best_distance)

            # Dynamically update the plot
            self.update_plot(self.bestPath, self.bestDistance, iteration)

            print(f"Iteration {iteration}, Best Length: {current_best_distance:.2f}")

        # Generate the complete path after dynamic programming
        self.bestDistance = self.DP[0][self.citySet - 1]
        cur_city = 0
        last_cities = self.citySet - 1
        self.bestPath.append(cur_city)
        while len(self.bestPath) < self.cityNum:
            cur_city = self.next_city[cur_city][last_cities]
            self.bestPath.append(cur_city)
            last_cities = last_cities ^ (1 << (cur_city - 1))

        # Update the plot with final best path
        self.update_plot(self.bestPath, self.bestDistance, iteration)
        print("Best path:", self.bestPath)
        print("Shortest distance:", self.bestDistance)

    def update_plot(self, best_path, best_distance, iteration):
        # Check if path is valid
        if not best_path or len(best_path) < self.cityNum:
            return  # Skip plotting if the path is invalid

        # Update path plot
        path_coordinates = np.vstack([self.pos[city] for city in best_path] + [self.pos[best_path[0]]])
        self.path_line.set_data(path_coordinates[:, 0], path_coordinates[:, 1])

        # Dynamically adjust display range
        self.ax1.relim()
        self.ax1.autoscale_view()

        # Dynamically refresh the plot
        plt.pause(0.01)

    # Display the final results
    def show(self):
        plt.show()



dp = DP(filepath="data/ulysses16.tsp")
t1 = time()
dp.run()
t2 = time()
print("Time taken:" + str(t2 - t1))
dp.show()


