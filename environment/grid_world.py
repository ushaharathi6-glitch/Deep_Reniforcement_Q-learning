
class GridWorld:

    def __init__(self):

        self.rows = 5
        self.cols = 5

        self.start = (0, 0)
        self.goal = (4, 4)

        self.obstacles = [
            (1, 1),
            (1, 3),
            (3, 0),
            (3, 1)
        ]

        # All accessible cells
        self.free_cells = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.obstacles
        ]

        self.total_cells = len(self.free_cells)

        # Assign a unique bit to each accessible cell
        self.cell_ids = {
            cell: i for i, cell in enumerate(self.free_cells)
        }

        self.actions = [0, 1, 2, 3]

        self.reset()

    def reset(self):

        self.position = self.start

        # Remember visited cells using a bitmask
        self.visited_mask = 0

        self.mark_visited(self.position)

        return self.get_state()

    def mark_visited(self, position):

        cell_id = self.cell_ids[position]

        self.visited_mask |= (1 << cell_id)

    def get_visited_count(self):

        return self.visited_mask.bit_count()

    def get_state(self):

        return (
            self.position[0],
            self.position[1],
            self.visited_mask
        )

    def step(self, action):

        row, col = self.position

        # Select movement
        if action == 0:
            row -= 1

        elif action == 1:
            row += 1

        elif action == 2:
            col -= 1

        elif action == 3:
            col += 1

        new_position = (row, col)

        # Check boundaries
        if (
            row < 0 or row >= self.rows
            or col < 0 or col >= self.cols
        ):
            return self.get_state(), -5, False

        # Check obstacles
        if new_position in self.obstacles:
            return self.get_state(), -5, False

        # Move agent
        self.position = new_position

        # Reward for visiting a new cell
        if not (
            self.visited_mask &
            (1 << self.cell_ids[new_position])
        ):

            reward = 10
            self.mark_visited(new_position)

        else:
            reward = -1

        # Check whether all accessible cells are visited
        all_visited = (
            self.get_visited_count() == self.total_cells
        )

        # Goal is successful only after full coverage
        if self.position == self.goal and all_visited:

            reward += 100
            done = True

        elif self.position == self.goal:

            reward -= 5
            done = False

        else:
            done = False

        return self.get_state(), reward, done

    def display(self):

        for row in range(self.rows):

            for col in range(self.cols):

                position = (row, col)

                if position == self.position:
                    print(" A ", end="")

                elif position == self.goal:
                    print(" G ", end="")

                elif position in self.obstacles:
                    print(" X ", end="")

                elif (
                    self.visited_mask &
                    (1 << self.cell_ids[position])
                ):
                    print(" ✓ ", end="")

                else:
                    print(" . ", end="")

            print()

        print(
            f"\nVisited: {self.get_visited_count()}"
            f"/{self.total_cells}"
        )
