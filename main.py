
def main():
    # Provide users with path planning method
    print("****TSP Alogorithm System****")
    print("*****************************")
    print("1. Dynamic Planning")
    print("2. Simulated Annealing")
    print("3. Genetic Algorithm")
    print("4. Particle Swarm Optimization")
    print("5. Ant Colony Optimization")
    print("6. Tabu Search")
    choice = input("Enter your choice number : ")

    if choice == "1":
        print("Using Dynamic Programming for TSP...")
        import DP_TSP
    elif choice == "2":
        print("Using SA Algorithm for TSP...")
        import SA_TSP
    elif choice == "3":
        print("Using Genetic Algorithm for TSP...")
        import GA_TSP
    elif choice == "4":
        print("Using PSO for TSP...")
        import PSO_TSP
    elif choice == "5":
        print("Using ACO for TSP...")
        import ACO_TSP
    elif choice == "6":
        print("Using Tabu Search for TSP...")
        import TS_TSP
    else:
        print("Invalid choice!")

if __name__ == "__main__":
    main()
