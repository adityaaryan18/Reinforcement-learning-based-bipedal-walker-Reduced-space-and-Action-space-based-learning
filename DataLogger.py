class Logger:  
    def __init__(self):
        self.data = {}
        
    def log_data(self, **kwargs):
        for parameter, value in kwargs.items():
            if parameter not in self.data:
                self.data[parameter] = []
            self.data[parameter].append(value)

    def log_dump(self, filename):
        # Ensure all lists in self.data are of the same length
        if not all(len(lst) == len(next(iter(self.data.values()))) for lst in self.data.values()):
            raise ValueError("All logged data lists must be of the same length")
        
        # Write data to a tab-separated .txt file
        with open(filename, mode='w', newline='') as file:
            # Write the data rows (tab-separated)
            for row in zip(*self.data.values()):
                file.write('\t'.join(map(str, row)) + '\n')